"""Benefit scorecards: sparse integer point systems that rank units by treatment benefit.

Score  S(x) = sum_j w_j b_j(x),  w_j in {-W..W},  ||w||_0 <= k,  b_j binary features.
Objectives (all computed from cross-fitted doubly robust scores phi_i):
  'qini'    : area between the expected DR uplift curve of S and the random-targeting line
              (ties broken at random in expectation; budget-agnostic).
  'welfare' : expected DR gain of treating the top-q fraction ranked by S (one budget q).
  'drloss'  : negative min_{a,m} sum (phi - a - m S)^2   (estimation-focused baseline).
Search: steepest-ascent coordinate moves over (feature, integer weight) with multiple starts.
Evaluating any score vector costs O(n + L) because S takes at most L distinct integer levels.
"""
import numpy as np


# ---------------------------------------------------------------- binarization
def binarize(raw, n_thresholds=4, cat_cols=()):
    """Return (B, names, groups). Continuous columns -> indicators x >= quantile cut;
    binary columns kept; low-cardinality columns one-hot. groups maps each binary
    feature to its source column (used for readability constraints)."""
    import pandas as pd
    cols, names, groups = [], [], []
    for c in raw.columns:
        v = raw[c]
        u = pd.unique(v.dropna())
        numeric = pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v)
        if (not numeric) or (c in cat_cols and len(u) > 2):
            for lev in sorted(u, key=str):
                cols.append((v == lev).astype(np.int8).values); names.append(f"{c}={lev}"); groups.append(c)
        elif len(u) <= 2:
            hi = max(u)
            cols.append((v == hi).astype(np.int8).values); names.append(f"{c}" if hi == 1 else f"{c}={hi}")
            groups.append(c)
        else:
            qs = np.unique(np.quantile(v, np.linspace(0, 1, n_thresholds + 2)[1:-1]))
            for t in qs:
                b = (v >= t).astype(np.int8).values
                if 0.02 < b.mean() < 0.98:
                    cols.append(b); names.append(f"{c}>={t:.4g}"); groups.append(c)
    B = np.column_stack(cols).astype(np.int8)
    # drop duplicate columns
    _, keep = np.unique(B, axis=1, return_index=True)
    keep = np.sort(keep)
    return B[:, keep], [names[i] for i in keep], [groups[i] for i in keep]


# ---------------------------------------------------------------- objectives
def _levels(s):
    lo = s.min()
    return (s - lo).astype(np.int64)


def uplift_curve(s, phi):
    """Expected (random tie-breaking) DR uplift curve of score s.
    Returns breakpoints q (fraction targeted) and G(q) = (1/n) sum of phi over targeted."""
    n = len(phi)
    lev = _levels(s)
    cnt = np.bincount(lev)
    sm = np.bincount(lev, weights=phi)
    nz = cnt > 0
    cnt, sm = cnt[nz][::-1], sm[nz][::-1]  # descending score
    q = np.concatenate([[0.0], np.cumsum(cnt) / n])
    G = np.concatenate([[0.0], np.cumsum(sm) / n])
    return q, G


def qini_area(s, phi):
    q, G = uplift_curve(s, phi)
    area = np.sum(np.diff(q) * (G[1:] + G[:-1]) / 2.0)
    return area - G[-1] / 2.0


def welfare_at(s, phi, q0):
    q, G = uplift_curve(s, phi)
    return float(np.interp(q0, q, G))


def drloss(s, phi):
    sd = s.std()
    if sd == 0:
        return -np.sum((phi - phi.mean()) ** 2)
    m = np.cov(s, phi, bias=True)[0, 1] / sd ** 2
    return -np.sum((phi - phi.mean() - m * (s - s.mean())) ** 2)


def make_objective(kind, q0=0.2):
    if kind == "qini":
        return qini_area
    if kind == "welfare":
        return lambda s, phi: welfare_at(s, phi, q0)
    if kind == "drloss":
        return drloss
    raise ValueError(kind)


# ---------------------------------------------------------------- search
def coordinate_search(B, phi, obj, k=5, W=3, w0=None, max_iter=60, one_per_group=None):
    """Steepest-ascent over single-coordinate integer changes, respecting ||w||_0 <= k.
    one_per_group: optional list mapping columns to source variables; at most one
    threshold per source variable may be active (keeps cards readable)."""
    p = B.shape[1]
    Bf = B.astype(np.int32)
    w = np.zeros(p, dtype=np.int64) if w0 is None else w0.astype(np.int64).copy()
    s = Bf @ w
    best = obj(s, phi)
    vals = [v for v in range(-W, W + 1)]
    for _ in range(max_iter):
        active = np.flatnonzero(w)
        used_groups = {one_per_group[j] for j in active} if one_per_group is not None else set()
        cand, cand_val = None, best
        for j in range(p):
            if w[j] == 0:
                if len(active) >= k:
                    continue
                if one_per_group is not None and one_per_group[j] in used_groups:
                    continue
            col = Bf[:, j]
            for v in vals:
                if v == w[j]:
                    continue
                val = obj(s + (v - w[j]) * col, phi)
                if val > cand_val + 1e-12:
                    cand_val, cand = val, (j, v)
        if cand is None:
            break
        j, v = cand
        s = s + (v - w[j]) * Bf[:, j]
        w[j] = v
        best = cand_val
    return w, best


def swap_polish(B, phi, obj, w, W=3, one_per_group=None, max_rounds=3):
    """Try replacing each active feature by any inactive one (with any weight)."""
    Bf = B.astype(np.int32)
    s = Bf @ w; best = obj(s, phi)
    for _ in range(max_rounds):
        improved = False
        for j in np.flatnonzero(w):
            s_wo = s - w[j] * Bf[:, j]
            groups_wo = {one_per_group[a] for a in np.flatnonzero(w) if a != j} if one_per_group else set()
            for i in range(B.shape[1]):
                if w[i] != 0 or (one_per_group and one_per_group[i] in groups_wo):
                    continue
                for v in range(-W, W + 1):
                    if v == 0:
                        continue
                    val = obj(s_wo + v * Bf[:, i], phi)
                    if val > best + 1e-12:
                        best = val; w = w.copy(); w[i] = v; w[j] = 0; s = s_wo + v * Bf[:, i]
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    return w, best


def orient(B, w, phi):
    """Make more points mean more benefit."""
    s = B.astype(np.int32) @ w
    if s.std() > 0 and np.cov(s, phi)[0, 1] < 0:
        return -w
    return w


def fit_scorecard(B, phi, objective="qini", k=5, W=3, q0=0.2, starts=None, one_per_group=None, polish=True):
    obj = make_objective(objective, q0)
    inits = [None] + list(starts or [])
    best_w, best_val = None, -np.inf
    for w0 in inits:
        w, val = coordinate_search(B, phi, obj, k=k, W=W, w0=w0, one_per_group=one_per_group)
        if polish:
            w, val = swap_polish(B, phi, obj, w, W=W, one_per_group=one_per_group)
        if val > best_val:
            best_w, best_val = w, val
    return orient(B, best_w, phi) if objective == "drloss" else best_w


def rounded_lasso(B, phi, k=5, W=3):
    """Naive route: continuous lasso on DR pseudo-outcomes with ~k terms, then scale so the
    largest |coef| equals W and round to integers."""
    from sklearn.linear_model import Lasso
    Bf = B.astype(float); mu = Bf.mean(0)
    alphas = np.geomspace(np.abs((Bf - mu).T @ (phi - phi.mean())).max() / len(phi), 1e-6, 60)
    coef = np.zeros(B.shape[1])
    for a in alphas:
        c = Lasso(alpha=a, max_iter=5000).fit(Bf, phi).coef_
        if np.count_nonzero(c) > k:
            break
        coef = c
    if np.count_nonzero(coef) == 0:
        return np.zeros(B.shape[1], dtype=np.int64), coef
    w = np.round(coef / np.abs(coef).max() * W).astype(np.int64)
    return w, coef


# ---------------------------------------------------------------- benefit table
def pava(y, wts):
    """Weighted isotonic (non-decreasing) regression by pool-adjacent-violators."""
    y = list(map(float, y)); wts = list(map(float, wts)); blocks = [[y[i], wts[i], 1] for i in range(len(y))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0] + 1e-15:
            a, b = blocks[i], blocks[i + 1]
            wsum = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / wsum, wsum, a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for v, _, c in blocks:
        out += [v] * c
    return np.array(out)


def benefit_table(s_est, phi_est, min_n=200, alpha=0.05):
    """Honest table on the estimation sample: merge adjacent score levels until each band
    has >= min_n units, estimate mean benefit per band with DR scores, Bonferroni
    simultaneous CIs, and a monotone (isotonic) version."""
    from scipy.stats import norm
    levels = np.sort(np.unique(s_est))
    bands, cur = [], []
    for lv in levels:  # ascending
        cur.append(lv)
        if np.sum(np.isin(s_est, cur)) >= min_n:
            bands.append(cur); cur = []
    if cur:
        if bands:
            bands[-1] = bands[-1] + cur
        else:
            bands.append(cur)
    rows = []
    for b in bands:
        m = np.isin(s_est, b)
        x = phi_est[m]
        rows.append(dict(lo=int(min(b)), hi=int(max(b)), n=int(m.sum()), share=m.mean(), est=x.mean(),
                         se=x.std(ddof=1) / np.sqrt(len(x))))
    z = norm.ppf(1 - alpha / (2 * len(rows)))
    iso = pava([r["est"] for r in rows], [r["n"] for r in rows])
    for r, v in zip(rows, iso):
        r["lcl"], r["ucl"], r["iso"] = r["est"] - z * r["se"], r["est"] + z * r["se"], v
    return rows
