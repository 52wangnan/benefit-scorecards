"""Expert revision of a learned card (Hillstrom-W), re-checked on the test sample.

For each replication of run_main (same split and test DR scores), take the BSC-DR card and apply
two edits a marketing manager might make: drop the criterion "rural address" (an allocation by
place of residence) and replace the learned spending cut-off (USD 116.1, a sample percentile) by
the round value USD 100. Report the uplift-curve area of the learned and the revised card on the
test sample, and the benefit table of the revised card in the first replication. Also reports,
for the full Hillstrom-W sample, the visit rate without an e-mail and the effect of the e-mail
within the groups defined by the criteria of RiskCard.

    python run_revision.py      # writes results/revision/hillstrom-w.json
"""
import sys, json
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scorecard as sc, nuisance as nu
from run_main import DATASETS, evaluate

OUT = HERE.parent / "results" / "revision"; OUT.mkdir(parents=True, exist_ok=True)
NAME = "hillstrom-w"


def card_score(raw, card, edit=False):
    s = np.zeros(len(raw), dtype=np.int64)
    for crit, pts in card.items():
        if edit and crit == "zip_code=Rural":
            continue
        if crit.startswith("history>=") and edit:
            ind = raw.history.values >= 100
        elif ">=" in crit:
            c, t = crit.split(">=")
            ind = raw[c].values >= float(t) - 1e-9  # cut-offs printed with 4 significant digits
        elif "=" in crit:
            c, lev = crit.split("=")
            ind = (raw[c].astype(str).values == lev)
        else:
            ind = raw[crit].values == 1
        s += pts * ind.astype(np.int64)
    return s


def main():
    loader, nrep, sign = DATASETS[NAME]
    rows, table0 = [], None
    for rep in range(nrep):
        d = loader(rep); X, T, Y = d["X"], d["T"], d["Y"]
        n = len(Y); idx = np.random.default_rng(rep).permutation(n); te = idx[: n // 3]
        phi_te = sign * nu.aipw_scores(X[te], T[te], Y[te], e=d.get("e"), seed=rep + 7)
        card = json.load(open(HERE.parent / "results" / "main" / f"{NAME}__{rep}.json"))["cards"]["BSC-DR"]
        raw_te = d["raw"].iloc[te].reset_index(drop=True)
        s0, s1 = card_score(raw_te, card), card_score(raw_te, card, edit=True)
        a0, a1 = evaluate(s0, phi_te, None)["qini_dr"], evaluate(s1, phi_te, None)["qini_dr"]
        edited = ("zip_code=Rural" in card) or any(c.startswith("history>=") for c in card)
        rows.append(dict(rep=rep, edited=int(edited), area_learned=a0, area_revised=a1, card=card))
        if rep == 0:
            table0 = sc.benefit_table(s1, phi_te, min_n=max(100, len(te) // 20))
            tab_learned = sc.benefit_table(s0, phi_te, min_n=max(100, len(te) // 20))
    R = pd.DataFrame(rows)
    diff = (R.area_revised - R.area_learned) * 1000
    # risk vs benefit within RiskCard criteria, full sample
    d = loader(0); raw = d["raw"]; T, Y = d["T"], d["Y"]
    groups = {"newbie": raw.newbie == 1, "rural": raw.zip_code == "Rural", "recency>=7": raw.recency >= 7,
              "history>=382": raw.history >= 382, "web": raw.channel == "Web", "womens": raw.womens == 1}
    risk = {}
    for g, m in groups.items():
        m = m.values
        for lab, mm in (("in", m), ("out", ~m)):
            y0, y1 = Y[mm & (T == 0)].mean(), Y[mm & (T == 1)].mean()
            risk[f"{g}_{lab}"] = dict(share=float(mm.mean()), visit_no_email=float(y0), effect=float(y1 - y0))
    res = dict(per_rep=R.drop(columns="card").to_dict("records"), cards=R.card.tolist(),
               mean_learned=float(R.area_learned.mean() * 1000), mean_revised=float(R.area_revised.mean() * 1000),
               diff_mean=float(diff.mean()), diff_se=float(diff.std(ddof=1) / np.sqrt(len(diff))),
               n_edited=int(R.edited.sum()), table_revised_rep0=table0, table_learned_rep0=tab_learned,
               risk_groups=risk)
    (OUT / f"{NAME}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k in ("mean_learned", "mean_revised", "diff_mean", "diff_se", "n_edited")}))
    print(pd.DataFrame(table0).round(4).to_string())
    print(pd.DataFrame(risk).T.round(4).to_string())


if __name__ == "__main__":
    main()
