"""Recompute the RiskCard rows of results/main with the corrected definition:
rank by the predicted outcome under control (marketing: highest visit probability,
the conventional response model; medicine: highest risk of death, the PATH risk model).
Uses the same split and test DR scores as run_main (deterministic seeds)."""
import sys, time
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scorecard as sc, nuisance as nu
from run_main import DATASETS, OUT, evaluate, K, WMAX

# Direction of risk-based targeting. Marketing (visit): highest predicted response first.
# Death outcomes (Twins, MIMIC-IV): highest predicted risk of death first (PATH).
# IHDP (cognitive score, higher is better): lowest predicted score first, i.e. highest risk
# of a poor outcome (PATH).
RISK_DIR = {"ihdp": -1}


def risk_card_v2(B, Y, T, k, W, grp=None):
    """Integer card for the outcome of untreated units, with the same constraints as the benefit
    cards (at most k terms, |points| <= W, one cut-off per covariate)."""
    ctrl = T == 0
    target = Y[ctrl].astype(float)
    w = sc.fit_scorecard(B[ctrl], target - target.mean(), objective="drloss", k=k, W=W, one_per_group=grp)
    s = B[ctrl].astype(int) @ w
    if s.std() > 0 and np.corrcoef(s, target)[0, 1] < 0:
        w = -w
    return w


if __name__ == "__main__":
    for f in sorted(OUT.glob("*.csv")):
        df = pd.read_csv(f)
        if "risk_v4" in df.columns and df.risk_v4.fillna(0).max() == 1:
            continue
        name, rep = df.data.iloc[0], int(df.rep.iloc[0])
        loader, _, sign = DATASETS[name]; d = loader(rep); X, T, Y = d["X"], d["T"], d["Y"]
        n = len(Y); idx = np.random.default_rng(rep).permutation(n); te, tr = idx[: n // 3], idx[n // 3:]
        B, bn, grp = sc.binarize(d["raw"], cat_cols=d.get("cats", ()))
        phi_te = sign * nu.aipw_scores(X[te], T[te], Y[te], e=d.get("e"), seed=rep + 7)
        tau_te = sign * d["tau"][te] if "tau" in d else None
        t = time.time(); w = risk_card_v2(B[tr], Y[tr], T[tr], K, WMAX, grp); secs = time.time() - t
        # risk card ranks by predicted outcome; for adverse outcomes (sign=-1) high risk first,
        # for desirable outcomes (sign=+1) high response first: both = +score.
        r = dict(data=name, rep=rep, method="RiskCard", fit_sec=secs, size=np.count_nonzero(w), n_train=len(tr),
                 n_test=len(te), p_binary=B.shape[1])
        r.update(evaluate(RISK_DIR.get(name, 1) * (B[te].astype(np.int64) @ w), phi_te, tau_te))
        df = df[df.method != "RiskCard"]
        df = pd.concat([df, pd.DataFrame([r])], ignore_index=True); df["risk_v2"] = 1; df["risk_v3"] = 1; df["risk_v4"] = 1
        f.write_text(df.to_csv(index=False))
        print(name, rep, "riskcard fixed", round(r.get("qini_true", r["qini_dr"]), 5), flush=True)
