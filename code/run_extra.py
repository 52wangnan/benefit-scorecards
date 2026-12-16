"""Extra experiments (checkpointed per unit in results/<mode>/):

  --mode sens : sensitivity of benefit scorecards to k (terms) and W (max |points)),
                direct integer search (DR loss / tie-aware Qini) vs rounded lasso.
  --mode stab : decision stability under bootstrap retraining: pairwise Jaccard of the
                top-20% targeted sets on a fixed test set, share of ambiguous units,
                and (cards) agreement of the selected binary features.
"""
import argparse, sys, time, json, itertools, traceback
import numpy as np, pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scorecard as sc, nuisance as nu
from run_main import DATASETS, dense_rank
from sklearn.tree import DecisionTreeRegressor

RES = HERE.parent / "results"


def split(d, rep):
    n = len(d["Y"]); idx = np.random.default_rng(rep).permutation(n)
    return idx[n // 3:], idx[: n // 3]


def sens_unit(name, rep):
    out = RES / "sens" / f"{name}__{rep}.csv"
    if out.exists():
        return "skip"
    loader, _, sign = DATASETS[name]; d = loader(rep); X, T, Y = d["X"], d["T"], d["Y"]
    tr, te = split(d, rep)
    B, bn, grp = sc.binarize(d["raw"], cat_cols=d.get("cats", ())); Bte = B[te].astype(np.int64)
    phi_tr = sign * nu.aipw_scores(X[tr], T[tr], Y[tr], e=d.get("e"), seed=rep)
    phi_te = sign * nu.aipw_scores(X[te], T[te], Y[te], e=d.get("e"), seed=rep + 7)
    tau = sign * d["tau"][te] if "tau" in d else None
    rows = []
    for W in (1, 2, 3, 5):
        for k in (1, 2, 3, 5, 8):
            res = {}
            t = time.time(); res["BSC-DR"] = (Bte @ sc.fit_scorecard(B[tr], phi_tr, "drloss", k=k, W=W, one_per_group=grp), time.time() - t)
            t = time.time(); res["BSC-Qini"] = (Bte @ sc.fit_scorecard(B[tr], phi_tr, "qini", k=k, W=W, one_per_group=grp), time.time() - t)
            t = time.time(); w, _ = sc.rounded_lasso(B[tr], phi_tr, k=k, W=W); res["RoundLasso"] = (Bte @ w, time.time() - t)
            for m, (s, secs) in res.items():
                r = dict(data=name, rep=rep, W=W, k=k, method=m, sec=secs, levels=len(np.unique(s)),
                         qini_dr=sc.qini_area(s, phi_te))
                if tau is not None:
                    r["qini_true"] = sc.qini_area(s, tau)
                rows.append(r)
    out.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(out, index=False)
    return "done"


def stab_unit(name, B_boot=10):
    out = RES / "stab" / f"{name}.csv"
    if out.exists():
        return "skip"
    loader, _, sign = DATASETS[name]; d = loader(0); X, T, Y = d["X"], d["T"], d["Y"]
    tr, te = split(d, 0)
    B, bn, grp = sc.binarize(d["raw"], cat_cols=d.get("cats", ())); Bte = B[te].astype(np.int64)
    phi_te = sign * nu.aipw_scores(X[te], T[te], Y[te], e=d.get("e"), seed=7)
    tau = sign * d["tau"][te] if "tau" in d else None
    key = np.random.default_rng(12345).random(len(te))  # fixed lottery ticket per test unit
    scores, feats = {}, {}
    for b in range(B_boot):
        bi = np.random.default_rng(500 + b).choice(tr, len(tr), replace=True)
        phi = sign * nu.aipw_scores(X[bi], T[bi], Y[bi], e=d.get("e"), seed=b)
        fits = {}
        w = sc.fit_scorecard(B[bi], phi, "drloss", k=5, W=3, one_per_group=grp); fits["BSC-DR"] = (Bte @ w, w)
        w = sc.fit_scorecard(B[bi], phi, "qini", k=5, W=3, one_per_group=grp); fits["BSC-Qini"] = (Bte @ w, w)
        w, coef = sc.rounded_lasso(B[bi], phi, k=5, W=3); fits["IntCard-RoundLasso"] = (Bte @ w, w)
        fits["Lasso-DR"] = (B[te] @ coef, coef)
        tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(30, len(bi) // 100), random_state=b).fit(X[bi], phi)
        fits["DR-Tree3"] = (tree.predict(X[te]), None)
        fits["T-GB"] = (sign * nu.t_learner(X[bi], T[bi], Y[bi], X[te], seed=b), None)
        fits["X-GB"] = (sign * nu.x_learner(X[bi], T[bi], Y[bi], X[te], seed=b, e=d.get("e")), None)
        fits["DR-GB"] = (nu.dr_learner(X[bi], phi, X[te], seed=b), None)
        fits["CausalForest"] = (sign * nu.causal_forest(X[bi], T[bi], Y[bi], X[te], seed=b), None)
        for m, (s, w) in fits.items():
            scores.setdefault(m, []).append(np.asarray(s, float))
            if w is not None:
                feats.setdefault(m, []).append(set(np.flatnonzero(w)))
        print(name, "boot", b, flush=True)
    rows = []
    m20 = int(0.2 * len(te))
    for m, S in scores.items():
        sets = [set(np.lexsort((-key, -s))[:m20]) for s in S]  # sort by score desc, ties by fixed key
        jac = np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)])
        sel = np.zeros(len(te))
        for st in sets:
            sel[list(st)] += 1
        sel /= len(sets)
        qs = [sc.qini_area(dense_rank(s), phi_te) for s in S]
        r = dict(data=name, method=m, jaccard_top20=jac, ambiguous=np.mean((sel > 0) & (sel < 1)),
                 always=np.mean(sel == 1), qini_dr_mean=np.mean(qs), qini_dr_sd=np.std(qs))
        if tau is not None:
            qt = [sc.qini_area(dense_rank(s), tau) for s in S]; r["qini_true_mean"] = np.mean(qt)
        if m in feats:
            F = feats[m]
            r["feature_jaccard"] = np.mean([len(a & b) / max(1, len(a | b)) for a, b in itertools.combinations(F, 2)])
        rows.append(r)
    out.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(out, index=False)
    return "done"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True); ap.add_argument("--only", default="")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    if a.mode == "sens":
        for name in (a.only or "semi-sparse,semi-smooth,semi-inter,hillstrom-w,twins,ihdp").split(","):
            for rep in range(a.reps):
                try:
                    print(name, rep, sens_unit(name, rep), flush=True)
                except Exception:
                    traceback.print_exc()
    else:
        for name in (a.only or "hillstrom-w,semi-smooth,twins,mimic-ppi").split(","):
            try:
                print(name, stab_unit(name), flush=True)
            except Exception:
                traceback.print_exc()
