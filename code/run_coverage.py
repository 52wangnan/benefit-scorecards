"""Coverage of benefit tables over many replications of the semi-synthetic designs.

For each replication: split 2/3 learning, 1/3 estimation; learn BSC-DR (k=5, W=3) on the
learning sample; build the benefit table on the estimation sample with DR scores
cross-fitted there; compare each band interval with the true band effect.
One row per replication is appended to results/coverage/<design>_n<n>.csv (resumable).

    python run_coverage.py --reps 100 --n 20000
"""
import argparse, sys, time
import numpy as np, pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scorecard as sc, nuisance as nu
from run_main import semisynth, K, WMAX

OUT = HERE.parent / "results" / "coverage"
OUT.mkdir(parents=True, exist_ok=True)


def one(kind, rep, n):
    d = semisynth(kind, 500 + rep, n=n)          # seeds disjoint from the main experiment
    X, T, Y = d["X"], d["T"], d["Y"]
    idx = np.random.default_rng(500 + rep).permutation(n); te, tr = idx[: n // 3], idx[n // 3:]
    B, _, grp = sc.binarize(d["raw"])
    phi_tr = nu.aipw_scores(X[tr], T[tr], Y[tr], e=0.5, seed=rep)
    phi_te = nu.aipw_scores(X[te], T[te], Y[te], e=0.5, seed=rep + 7)
    w = sc.fit_scorecard(B[tr], phi_tr, objective="drloss", k=K, W=WMAX, one_per_group=grp)
    s = B[te].astype(np.int64) @ w
    tab = sc.benefit_table(s, phi_te, min_n=max(100, len(te) // 20))
    tau = d["tau"][te]
    cov = []
    for r in tab:
        m = (s >= r["lo"]) & (s <= r["hi"])
        cov.append(r["lcl"] <= tau[m].mean() <= r["ucl"])
    # pointwise (unadjusted) 95% intervals for comparison
    from scipy.stats import norm
    z = norm.ppf(0.975)
    pw = []
    for r in tab:
        m = (s >= r["lo"]) & (s <= r["hi"])
        se = phi_te[m].std(ddof=1) / np.sqrt(m.sum())
        pw.append(abs(phi_te[m].mean() - tau[m].mean()) <= z * se)
    return dict(design=kind, n=n, rep=rep, bands=len(tab), band_cov=np.mean(cov), all_cov=int(all(cov)),
                pw_band_cov=np.mean(pw), pw_all_cov=int(all(pw)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=100); ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--designs", default="sparse,smooth,inter")
    a = ap.parse_args()
    for kind in a.designs.split(","):
        f = OUT / f"{kind}_n{a.n}.csv"
        done = set(pd.read_csv(f).rep) if f.exists() else set()
        for rep in range(a.reps):
            if rep in done:
                continue
            t = time.time(); r = one(kind, rep, a.n)
            pd.DataFrame([r]).to_csv(f, mode="a", header=not f.exists(), index=False)
            print(kind, a.n, rep, f"{time.time()-t:.1f}s", r["bands"], r["all_cov"], flush=True)
