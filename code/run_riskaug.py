"""Risk-augmented benefit scorecards (PATH-style: risk first, then effect modifiers).

The candidate criteria are extended with indicators of the integer risk score
r(x) >= t, where r is the RiskCard fitted to the outcome of untreated learners in the
learning sample and t runs over the 20/40/60/80th percentiles of r in that sample.
The benefit card can then award points for baseline risk and for effect modifiers.
Same splits, DR scores and evaluation as run_main (deterministic seeds); one CSV per
unit in results/riskaug/.

    python run_riskaug.py [--only semi-sparse,hillstrom-m]
"""
import argparse, sys, time, json, traceback
import numpy as np, pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scorecard as sc, nuisance as nu
from run_main import DATASETS, evaluate, K, WMAX


def risk_card_v2(B, Y, T, k, W, grp=None):
    """Same as fix_riskcard.risk_card_v2: integer card for the outcome of untreated units."""
    ctrl = T == 0
    target = Y[ctrl].astype(float)
    w = sc.fit_scorecard(B[ctrl], target - target.mean(), objective="drloss", k=k, W=W, one_per_group=grp)
    s = B[ctrl].astype(int) @ w
    if s.std() > 0 and np.corrcoef(s, target)[0, 1] < 0:
        w = -w
    return w

OUT = HERE.parent / "results" / "riskaug"
OUT.mkdir(parents=True, exist_ok=True)
ORDER = ["semi-sparse", "semi-smooth", "semi-inter", "hillstrom-w", "hillstrom-m", "twins", "ihdp", "mimic-ppi", "criteo"]


def risk_criteria(r_tr, r_te):
    cuts = sorted(set(np.quantile(r_tr, [0.2, 0.4, 0.6, 0.8]).round().astype(int)))
    keep = [t for t in cuts if 0.02 <= np.mean(r_tr >= t) <= 0.98]
    Rtr = np.column_stack([(r_tr >= t) for t in keep]).astype(np.int8) if keep else np.zeros((len(r_tr), 0), np.int8)
    Rte = np.column_stack([(r_te >= t) for t in keep]).astype(np.int8) if keep else np.zeros((len(r_te), 0), np.int8)
    return Rtr, Rte, [f"risk score>={t}" for t in keep]


def run_unit(name, rep):
    f = OUT / f"{name}__{rep}.csv"
    if f.exists():
        return "skip"
    loader, _, sign = DATASETS[name]
    d = loader(rep); X, T, Y = d["X"], d["T"], d["Y"]
    n = len(Y); idx = np.random.default_rng(rep).permutation(n); te, tr = idx[: n // 3], idx[n // 3:]
    B, bnames, grp = sc.binarize(d["raw"], cat_cols=d.get("cats", ()))
    t0 = time.time()
    phi_tr = sign * nu.aipw_scores(X[tr], T[tr], Y[tr], e=d.get("e"), seed=rep)
    phi_te = sign * nu.aipw_scores(X[te], T[te], Y[te], e=d.get("e"), seed=rep + 7)
    t_phi = time.time() - t0
    tau_te = sign * d["tau"][te] if "tau" in d else None
    t = time.time(); wr = risk_card_v2(B[tr], Y[tr], T[tr], K, WMAX, grp); t_risk = time.time() - t
    dr = -1 if name == "ihdp" else 1          # see fix_riskcard.RISK_DIR
    r_tr = dr * (B[tr].astype(np.int64) @ wr); r_te = dr * (B[te].astype(np.int64) @ wr)
    Rtr, Rte, rnames = risk_criteria(r_tr, r_te)
    # candidate terms: binary criteria, risk-score cut-offs, and the integer risk score itself
    Btr = np.hstack([B[tr], Rtr, r_tr[:, None]]); Bte = np.hstack([B[te], Rte, r_te[:, None]]).astype(np.int64)
    g = list(grp) + ["__risk__"] * (Rtr.shape[1] + 1)
    names = list(bnames) + rnames + ["risk score"]
    w_start = np.zeros(Btr.shape[1], dtype=np.int64); w_start[-1] = 1   # start from the RiskCard ranking
    rows, cards = [], {}
    for obj, label in (("drloss", "BSC-DR+Risk"), ("qini", "BSC-Qini+Risk")):
        t = time.time(); w = sc.fit_scorecard(Btr, phi_tr, objective=obj, k=K, W=WMAX, q0=0.2, one_per_group=g,
                                              starts=[w_start])
        r = dict(data=name, rep=rep, method=label, fit_sec=time.time() - t + t_phi + t_risk, size=np.count_nonzero(w),
                 uses_risk=int(np.any(w[B.shape[1]:] != 0)), uses_score=int(w[-1] != 0))
        r.update(evaluate(Bte @ w, phi_te, tau_te)); rows.append(r)
        cards[label] = {names[j]: int(w[j]) for j in np.flatnonzero(w)}
    cards["RiskCard"] = {bnames[j]: int(wr[j]) for j in np.flatnonzero(wr)}
    pd.DataFrame(rows).to_csv(f, index=False)
    (OUT / f"{name}__{rep}.json").write_text(json.dumps(dict(data=name, rep=rep, cards=cards), indent=1))
    return f"done {time.time() - t0:.0f}s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default="")
    a = ap.parse_args()
    names = a.only.split(",") if a.only else ORDER
    for name in names:
        for rep in range(DATASETS[name][1]):
            try:
                print(name, rep, run_unit(name, rep), flush=True)
            except Exception:
                traceback.print_exc()
