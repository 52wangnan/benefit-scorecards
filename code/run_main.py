"""Main experiment: benefit scorecards vs baselines on semi-synthetic and real data.

Unit of work = (dataset, rep). For each unit: split 2/3 train, 1/3 test; cross-fit DR
scores on each part; fit every method on train; evaluate on test. One CSV per unit is
written to results/main/ immediately, so the run can be stopped and resumed.

    python run_main.py --sets semi,real --workers 1
    python run_main.py --summary-only
"""
import argparse, os, sys, time, json, traceback
import numpy as np, pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data, scorecard as sc, nuisance as nu
from sklearn.tree import DecisionTreeRegressor

OUT = HERE.parent / "results" / "main"
OUT.mkdir(parents=True, exist_ok=True)
K, WMAX = 5, 3
BUDGETS = (0.1, 0.2, 0.3)
CRITEO_CACHE = data.DATA / "cache" / "criteo_200k.parquet"   # fixed 200,000-row subsample


# ------------------------------------------------------------------ datasets
def semisynth(kind, seed, n=20000):
    d = data.hillstrom(); rng = np.random.default_rng(1000 + seed)
    idx = rng.choice(len(d["Y"]), n, replace=False)
    raw = d["raw"].iloc[idx].reset_index(drop=True); X = d["X"][idx]
    rec = raw.recency.values; hist = np.log1p(raw.history.values)
    web = (raw.channel == "Web").values; urban = (raw.zip_code == "Urban").values
    newb = raw.newbie.values.astype(bool); wom = raw.womens.values.astype(bool)
    mu0 = 0.10 + 0.04 * (rec <= 4) + 0.03 * (hist > 5)
    if kind == "sparse":      # truth is a points system
        tau = 0.02 * (2 * wom + 1 * (rec <= 3) - 1 * newb + 1 * web)
    elif kind == "smooth":    # smooth nonlinear index
        tau = 0.08 / (1 + np.exp(-(1.5 * (hist - 5) - 0.3 * (rec - 6) + 0.8 * wom))) - 0.01
    else:                     # interactions (tree-like)
        tau = 0.07 * (wom & (rec <= 4)) + 0.04 * ((~web) & urban) - 0.02 * newb
    T = rng.binomial(1, 0.5, n)
    Y = rng.binomial(1, np.clip(mu0 + T * tau, 0, 1)).astype(float)
    return dict(X=X, T=T, Y=Y, raw=raw, tau=tau, e=0.5, meta=f"semi-{kind}")


def criteo_cached(seed):
    if not CRITEO_CACHE.exists():
        CRITEO_CACHE.parent.mkdir(parents=True, exist_ok=True)
        d = data.criteo(n=200_000, seed=0)
        df = pd.DataFrame(d["X"], columns=d["names"]); df["treatment"] = d["T"]; df["visit"] = d["Y"]
        df.to_parquet(CRITEO_CACHE)
    df = pd.read_parquet(CRITEO_CACHE)
    fc = [f"f{i}" for i in range(12)]
    return dict(X=df[fc].values.astype(float), T=df.treatment.values.astype(int), Y=df.visit.values.astype(float),
                raw=df[fc].copy(), e=float(df.treatment.mean()), meta="Criteo 200k, visit")


DATASETS = {
    "semi-sparse": (lambda r: semisynth("sparse", r), 10, +1),
    "semi-smooth": (lambda r: semisynth("smooth", r), 10, +1),
    "semi-inter": (lambda r: semisynth("inter", r), 10, +1),
    "hillstrom-w": (lambda r: data.hillstrom("Womens E-Mail", "visit"), 10, +1),
    "hillstrom-m": (lambda r: data.hillstrom("Mens E-Mail", "visit"), 10, +1),
    "criteo": (criteo_cached, 5, +1),
    "twins": (lambda r: data.twins(r), 10, -1),        # outcome = death -> benefit = -effect
    "ihdp": (lambda r: data.ihdp(r), 20, +1),
    "mimic-ppi": (lambda r: data.mimic_ppi("death_90d"), 5, -1),
}
SETS = {"semi": ["semi-sparse", "semi-smooth", "semi-inter"],
        "real": ["hillstrom-w", "hillstrom-m", "twins", "ihdp", "mimic-ppi", "criteo"]}


# ------------------------------------------------------------------ helpers
def dense_rank(x):
    return pd.Series(np.asarray(x, float)).rank(method="dense").values.astype(np.int64)


def evaluate(score, phi_te, tau_te):
    s = np.asarray(score, dtype=np.int64)
    out = {"qini_dr": sc.qini_area(s, phi_te)}
    for q in BUDGETS:
        out[f"gain{int(q*100)}_dr"] = sc.welfare_at(s, phi_te, q) - q * phi_te.mean()
    if tau_te is not None:
        out["qini_true"] = sc.qini_area(s, tau_te)
        for q in BUDGETS:
            out[f"gain{int(q*100)}_true"] = sc.welfare_at(s, tau_te, q) - q * tau_te.mean()
        # oracle-normalised: share of the best achievable gain at 20%
        best = sc.welfare_at(dense_rank(tau_te), tau_te, 0.2) - 0.2 * tau_te.mean()
        out["gain20_share_of_oracle"] = out["gain20_true"] / best if best > 0 else np.nan
    return out


def risk_card(B, Y, T, sign, k, W, grp=None):
    """Risk-based route: integer points fitted to the outcome of untreated units (more points =
    higher predicted outcome). Ranking: marketing, highest predicted response first; death
    outcomes, highest predicted risk first; IHDP, lowest predicted score first (see run_unit)."""
    ctrl = T == 0
    target = Y[ctrl].astype(float)  # predicted outcome under control: response (marketing) or death risk (medicine)
    w = sc.fit_scorecard(B[ctrl], target - target.mean(), objective="drloss", k=k, W=W, one_per_group=grp)
    # orient: more points = more adverse risk
    s = B[ctrl].astype(int) @ w
    if s.std() > 0 and np.corrcoef(s, target)[0, 1] < 0:
        w = -w
    return w


def run_unit(name, rep):
    f = OUT / f"{name}__{rep}.csv"
    if f.exists():
        return "skip"
    loader, _, sign = DATASETS[name]
    d = loader(rep)
    X, T, Y = d["X"], d["T"], d["Y"]
    n = len(Y); rng = np.random.default_rng(rep); idx = rng.permutation(n)
    te, tr = idx[: n // 3], idx[n // 3:]
    B, bnames, grp = sc.binarize(d["raw"], cat_cols=d.get("cats", ()))
    Btr, Bte = B[tr], B[te].astype(np.int64)
    t0 = time.time()
    phi_tr = sign * nu.aipw_scores(X[tr], T[tr], Y[tr], e=d.get("e"), seed=rep)
    phi_te = sign * nu.aipw_scores(X[te], T[te], Y[te], e=d.get("e"), seed=rep + 7)
    t_phi = time.time() - t0
    tau_te = sign * d["tau"][te] if "tau" in d else None
    rows, cards = [], {}

    def add(method, score, secs, size=np.nan):
        r = dict(data=name, rep=rep, method=method, fit_sec=secs, size=size, n_train=len(tr), n_test=len(te),
                 p_binary=B.shape[1])
        r.update(evaluate(score, phi_te, tau_te)); rows.append(r)

    for obj, label in (("drloss", "BSC-DR"), ("qini", "BSC-Qini")):
        t = time.time(); w = sc.fit_scorecard(Btr, phi_tr, objective=obj, k=K, W=WMAX, q0=0.2, one_per_group=grp)
        add(label, Bte @ w, time.time() - t + t_phi, np.count_nonzero(w)); cards[label] = w
    t = time.time(); w, coef = sc.rounded_lasso(Btr, phi_tr, k=K, W=WMAX)
    add("IntCard-RoundLasso", Bte @ w, time.time() - t + t_phi, np.count_nonzero(w)); cards["IntCard-RoundLasso"] = w
    add("Lasso-DR", dense_rank(Bte @ coef) if np.any(coef) else np.zeros(len(te), int), time.time() - t + t_phi,
        np.count_nonzero(coef))
    t = time.time(); w = risk_card(Btr, Y[tr], T[tr], sign, K, WMAX, grp)
    add("RiskCard", (-1 if name == "ihdp" else 1) * (Bte @ w), time.time() - t, np.count_nonzero(w)); cards["RiskCard"] = w
    t = time.time()
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(30, len(tr) // 100), random_state=rep).fit(X[tr], phi_tr)
    add("DR-Tree3", dense_rank(tree.predict(X[te])), time.time() - t + t_phi, tree.get_n_leaves())
    t = time.time(); add("T-GB", dense_rank(sign * nu.t_learner(X[tr], T[tr], Y[tr], X[te], seed=rep)), time.time() - t)
    t = time.time(); add("X-GB", dense_rank(sign * nu.x_learner(X[tr], T[tr], Y[tr], X[te], seed=rep, e=d.get("e"))),
                         time.time() - t)
    t = time.time(); add("DR-GB", dense_rank(nu.dr_learner(X[tr], phi_tr, X[te], seed=rep)), time.time() - t + t_phi)
    t = time.time()
    try:
        add("CausalForest", dense_rank(sign * nu.causal_forest(X[tr], T[tr], Y[tr], X[te], seed=rep)), time.time() - t)
    except Exception as ex:  # econml missing in this venv
        print("CF failed:", ex, file=sys.stderr)
    add("Random", np.zeros(len(te), int), 0.0, 0)

    # honest benefit table for the main card on the test (estimation) sample
    s_te = Bte @ cards["BSC-DR"]
    tab = sc.benefit_table(s_te, phi_te, min_n=max(100, len(te) // 20))
    if tau_te is not None:
        for r in tab:
            m = (s_te >= r["lo"]) & (s_te <= r["hi"])
            r["true"] = tau_te[m].mean(); r["covered"] = int(r["lcl"] <= r["true"] <= r["ucl"])
    meta = dict(data=name, rep=rep, cards={k: {bnames[j]: int(v[j]) for j in np.flatnonzero(v)} for k, v in cards.items()},
                table=tab, phi_sec=t_phi)
    pd.DataFrame(rows).to_csv(f, index=False)
    (OUT / f"{name}__{rep}.json").write_text(json.dumps(meta, default=float, indent=1))
    return f"done {time.time()-t0:.0f}s"


def summary():
    fs = sorted(OUT.glob("*.csv"))
    if not fs:
        print("no results"); return
    R = pd.concat([pd.read_csv(f) for f in fs])
    cols = [c for c in ("qini_true", "qini_dr", "gain20_true", "gain20_dr", "gain20_share_of_oracle", "size", "fit_sec") if c in R]
    pd.set_option("display.width", 250)
    for dname, g in R.groupby("data"):
        print(f"\n== {dname} (reps={g.rep.nunique()})")
        print(g.groupby("method")[cols].mean().round(4).sort_values(cols[0], ascending=False).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="semi,real")
    ap.add_argument("--only", default="")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if a.summary_only:
        summary(); sys.exit()
    names = a.only.split(",") if a.only else [n for s in a.sets.split(",") for n in SETS[s]]
    for name in names:
        for rep in range(DATASETS[name][1]):
            try:
                print(name, rep, run_unit(name, rep), flush=True)
            except Exception:
                traceback.print_exc()
    summary()
