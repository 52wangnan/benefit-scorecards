"""Build LaTeX tables, figures and a macro file of quoted numbers from results/.

    python make_tables.py      # writes outputs/tables/*.tex, outputs/figures/*.pdf, outputs/tables/numbers.tex
"""
import sys, json, glob
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
RES = ROOT / "results"
TAB = ROOT / "outputs" / "tables"; TAB.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "outputs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)

TASKS = ["semi-sparse", "semi-smooth", "semi-inter", "hillstrom-w", "hillstrom-m", "criteo", "twins", "ihdp", "mimic-ppi"]
TASK_LABEL = {"semi-sparse": "Semi-sparse", "semi-smooth": "Semi-smooth", "semi-inter": "Semi-interaction",
              "hillstrom-w": "Hillstrom-W", "hillstrom-m": "Hillstrom-M", "criteo": "Criteo", "twins": "Twins",
              "ihdp": "IHDP", "mimic-ppi": "MIMIC-IV"}
TRUTH = {"semi-sparse", "semi-smooth", "semi-inter", "twins", "ihdp"}
TRUTH_ORDER = ["semi-sparse", "semi-smooth", "semi-inter", "ihdp", "twins"]
OTHER_ORDER = ["hillstrom-w", "hillstrom-m", "criteo", "mimic-ppi"]
MAIN_ORDER = TRUTH_ORDER + OTHER_ORDER
TASKS = MAIN_ORDER
METHODS = ["BSC-DR", "BSC-Qini", "IntCard-RoundLasso", "RiskCard", "BSC-DR+Risk", "BSC-Qini+Risk", "Lasso-DR", "DR-Tree3", "T-GB", "X-GB", "DR-GB",
           "CausalForest", "Random"]
M_LABEL = {"IntCard-RoundLasso": "RoundLasso", "BSC-Qini": "BSC-Area", "BSC-Qini+Risk": "BSC-Area+Risk"}
BLACKBOX = ["T-GB", "X-GB", "DR-GB", "CausalForest"]
NUM = {}


def _clean(text):
    """Remove negative zeros such as -0.0, -0.00 or [-0] from formatted tables."""
    import re
    return re.sub(r"(?<![\d.])-(0(?:\.0+)?)(?![\d.])", r"\1", text)


def _table_layout(text):
    """Tables: natural size in footnotesize, scaled down only if wider than the text; minus signs."""
    import re
    if r"\resizebox{\textwidth}{!}{%" in text:
        assert text.count(r"\resizebox{\textwidth}{!}{%") == text.count(r"\end{tabular}}")
        text = text.replace(r"\resizebox{\textwidth}{!}{%", r"\footnotesize\setlength{\tabcolsep}{4pt}" + "\n" +
                            r"\begin{adjustbox}{max width=\textwidth}")
        text = text.replace(r"\end{tabular}}", r"\end{tabular}" + "\n" + r"\end{adjustbox}")
    return re.sub(r"(?<![\w$\-{])-(\d)", r"$-$\1", text)


def write(path, text):
    text = _clean(text)
    if path.parent == TAB and path.suffix == ".tex" and path.name != "numbers.tex":
        text = _table_layout(text)
    path.write_text(text)


def lab(m):
    return M_LABEL.get(m, m)


def fmt(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def load_main():
    fs = sorted((RES / "main").glob("*.csv"))
    R = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    fa = sorted((RES / "riskaug").glob("*.csv"))
    if fa:
        A = pd.concat([pd.read_csv(f) for f in fa], ignore_index=True)
        A = A.merge(R[["data", "rep"]].drop_duplicates(), on=["data", "rep"])
        R = pd.concat([R, A], ignore_index=True)
    R["area"] = np.where(R.data.isin(TRUTH), R.qini_true, R.qini_dr)
    R["g20"] = np.where(R.data.isin(TRUTH), R.gain20_true, R.gain20_dr)
    O = oracle_areas(R)
    R = R.merge(O, on=["data", "rep"], how="left")
    R["norm"] = np.where(R.data.isin(TRUTH), R.area / R.oracle, R.area)
    return R


def oracle_areas(R):
    """Area of the ranking by the true effects on the test sample (tasks with known effects).
    Cached in results/oracle.csv; recomputed with the same loaders and splits as run_main."""
    f = RES / "oracle.csv"
    O = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["data", "rep", "oracle"])
    need = R[R.data.isin(TRUTH)][["data", "rep"]].drop_duplicates()
    need = need.merge(O, on=["data", "rep"], how="left")
    need = need[need.oracle.isna()]
    if len(need):
        import scorecard as sc
        from run_main import DATASETS, dense_rank
        rows = []
        for _, r in need.iterrows():
            loader, _, sign = DATASETS[r.data]; d = loader(int(r.rep))
            n = len(d["Y"]); idx = np.random.default_rng(int(r.rep)).permutation(n); te = idx[: n // 3]
            tau = sign * d["tau"][te]
            rows.append(dict(data=r.data, rep=int(r.rep), oracle=sc.qini_area(dense_rank(tau), tau)))
        O = pd.concat([O, pd.DataFrame(rows)], ignore_index=True)
        f.write_text(O.to_csv(index=False))
    O["rep"] = O.rep.astype(int)
    return O


# ------------------------------------------------------------------ Table: data
def table_data():
    import data, scorecard as sc
    from run_main import DATASETS
    rows = []
    info = {"semi-sparse": ("Hillstrom covariates, simulated outcome", "Visit (sim.)"),
            "semi-smooth": ("Hillstrom covariates, simulated outcome", "Visit (sim.)"),
            "semi-inter": ("Hillstrom covariates, simulated outcome", "Visit (sim.)"),
            "hillstrom-w": ("Randomized e-mail campaign", "Website visit"),
            "hillstrom-m": ("Randomized e-mail campaign", "Website visit"),
            "criteo": ("Randomized advertising campaign", "Website visit"),
            "twins": ("Twin births, simulated assignment", "1-year death"),
            "ihdp": ("Semi-synthetic benchmark", "Cognitive score (sim.)"),
            "mimic-ppi": ("ICU cohort (observational)", "90-day death")}
    for t in TASKS:
        d = DATASETS[t][0](0)
        B, _, _ = sc.binarize(d["raw"], cat_cols=d.get("cats", ()))
        rows.append((TASK_LABEL[t], info[t][0], len(d["Y"]), d["raw"].shape[1], B.shape[1], 100 * d["T"].mean(),
                     info[t][1], d["Y"].mean(), "Yes" if t in TRUTH else "No", DATASETS[t][1]))
    L = [r"\begin{table}[t]", r"\centering", r"\caption{Tasks. $n$: individuals per replication; $d$: covariates; $p$: binary criteria offered to the cards; Treated: percentage of individuals treated; Mean: mean outcome (a proportion, except the mean cognitive score for IHDP); Truth: whether the true effects $\\tau(x)$ are known; Reps: replications.}",
         r"\label{tab:data}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llrrrrlrcr}", r"\toprule",
         r"Task & Source & $n$ & $d$ & $p$ & Treated (\%) & Outcome & Mean & Truth & Reps \\", r"\midrule"]
    for r in rows:
        L.append(f"{r[0]} & {r[1]} & {r[2]:,} & {r[3]} & {r[4]} & {r[5]:.1f} & {r[6]} & {r[7]:.3f} & {r[8]} & {r[9]} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write(TAB / "tab_data.tex", "\n".join(L).replace(",", "{,}"))


# ------------------------------------------------------------------ Table: main areas
def scale_for(t):
    return 1000.0 if t not in ("ihdp",) else 10.0


def table_main(R):
    g = R.groupby(["data", "method"]).norm.agg(["mean", "std", "count"]).reset_index()
    g["se"] = g["std"] / np.sqrt(g["count"])
    best_rows = {}
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Uplift-curve area on the test samples, mean (standard error) across replications. Tasks with known effects: area computed with the true effects, as a percentage of the area of the oracle ranking by the true effects. Other tasks: area computed with doubly robust scores of the test sample, multiplied by 1,000. Bold: best interpretable model; underlined: best overall.}",
         r"\label{tab:main}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "r" * len(TASKS) + "}", r"\toprule",
         " & " + r"\multicolumn{%d}{c}{Known effects (\%% of oracle)} & \multicolumn{%d}{c}{Unknown effects (area $\times$1,000)}" % (len(TRUTH_ORDER), len(OTHER_ORDER)) + r" \\",
         r"\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (1 + len(TRUTH_ORDER), 2 + len(TRUTH_ORDER), 1 + len(TASKS)),
         "Method & " + " & ".join(TASK_LABEL[t] for t in MAIN_ORDER) + r" \\", r"\midrule"]
    interp = ["BSC-DR", "BSC-Qini", "IntCard-RoundLasso", "RiskCard", "BSC-DR+Risk", "BSC-Qini+Risk", "Lasso-DR", "DR-Tree3"]
    best_i = {t: g[(g.data == t) & g.method.isin(interp)].sort_values("mean").iloc[-1].method for t in TASKS if (g.data == t).any()}
    best_a = {t: g[(g.data == t) & (g.method != "Random")].sort_values("mean").iloc[-1].method for t in TASKS if (g.data == t).any()}
    for i, m in enumerate(METHODS):
        if m == "T-GB":
            L.append(r"\midrule")
        if m == "Random":
            L.append(r"\midrule")
        cells = []
        for t in MAIN_ORDER:
            r = g[(g.data == t) & (g.method == m)]
            if r.empty:
                cells.append("--"); continue
            s = 100.0 if t in TRUTH else 1000.0
            v = f"{r['mean'].iloc[0]*s:.1f}" if t in TRUTH else f"{r['mean'].iloc[0]*s:.2f}"
            if best_i.get(t) == m:
                v = r"\textbf{" + v + "}"
            if best_a.get(t) == m:
                v = r"\underline{" + v + "}"
            cells.append(f"{v} ({r['se'].iloc[0]*s:.1f})" if t in TRUTH else f"{v} ({r['se'].iloc[0]*s:.2f})")
        L.append(lab(m) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write(TAB / "tab_main.tex", "\n".join(L))
    return g


# ------------------------------------------------------------------ cost of interpretability
def relative(R):
    """Per replication: area of each method and of the best black box in that replication."""
    rows = []
    for (t, rep), d in R.groupby(["data", "rep"]):
        bb = d[d.method.isin(BLACKBOX)].norm.max()
        for _, r in d.iterrows():
            rows.append(dict(data=t, rep=rep, method=r.method, area=r.norm, bb=bb))
    return pd.DataFrame(rows)


def rel_summary(Rel, B=2000, seed=0):
    """Relative area = mean area of the method / mean area of the per-replication best black box,
    with a percentile bootstrap interval over replications."""
    rng = np.random.default_rng(seed); out = []
    for (t, m), d in Rel.groupby(["data", "method"]):
        a, b = d.area.values, d.bb.values
        est = a.mean() / b.mean() if b.mean() > 0 else np.nan
        bs = []
        for _ in range(B):
            i = rng.integers(0, len(a), len(a))
            bs.append(a[i].mean() / b[i].mean() if b[i].mean() > 0 else np.nan)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        out.append(dict(data=t, method=m, rel=est, lo=lo, hi=hi, wins=np.mean(a >= b), reps=len(a)))
    return pd.DataFrame(out)


def fig_relative(RS):
    tasks = [t for t in TASKS if t not in ("twins", "mimic-ppi")]
    meths = ["BSC-DR", "BSC-Qini", "BSC-DR+Risk", "BSC-Qini+Risk", "IntCard-RoundLasso", "Lasso-DR", "DR-Tree3", "RiskCard"]
    colors = ["#1f4e79", "#2e86c1", "#8e44ad", "#c39bd3", "#e67e22", "#7f8c8d", "#27ae60", "#c0392b"]
    marks = ["o", "s", "P", "X", "D", "^", "v", "x"]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for j, (m, c, mk) in enumerate(zip(meths, colors, marks)):
        ys, lo, hi = [], [], []
        for t in tasks:
            r = RS[(RS.data == t) & (RS.method == m)]
            if r.empty:
                ys.append(np.nan); lo.append(0); hi.append(0); continue
            ys.append(100 * r.rel.iloc[0]); lo.append(100 * (r.rel.iloc[0] - r.lo.iloc[0])); hi.append(100 * (r.hi.iloc[0] - r.rel.iloc[0]))
        x = np.arange(len(tasks)) + (j - 3.5) * 0.1
        ax.errorbar(x, ys, yerr=[lo, hi], fmt=mk, ms=4, color=c, label=lab(m), capsize=2, lw=1)
    ax.axhline(100, color="black", lw=0.8, ls="--"); ax.axhline(0, color="grey", lw=0.6, ls=":")
    ax.set_xticks(np.arange(len(tasks)))
    ax.set_xticklabels([TASK_LABEL[t].replace("Semi-", "Semi-\n") for t in tasks], fontsize=9)
    ax.set_ylabel("Area relative to best\nblack-box learner (%)", fontsize=10)
    ax.legend(fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.tick_params(labelsize=9)
    ax.set_ylim(-100, 260)
    fig.tight_layout(); fig.savefig(FIG / "fig_relative.pdf"); plt.close(fig)


def table_regret(R):
    """Mean area of each method as a percentage of the best mean area on the same task, and the
    minimum over tasks (tasks where some method is distinguishable from random)."""
    tasks = ["semi-sparse", "semi-smooth", "semi-inter", "ihdp", "hillstrom-w", "hillstrom-m", "criteo", "mimic-ppi"]
    g = R.groupby(["data", "method"]).norm.mean().unstack()
    meths = [m for m in METHODS if m != "Random" and m in g.columns]
    rel = 100 * g.loc[tasks, meths].div(g.loc[tasks, meths].max(axis=1), axis=0)
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Mean uplift-curve area as a percentage of the largest mean area achieved by any method on the same task, and the minimum over the eight tasks. Twins is omitted because no method achieved more than 1\% of the oracle area there.}",
         r"\label{tab:regret}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "r" * (len(tasks) + 1) + "}", r"\toprule",
         "Method & " + " & ".join(TASK_LABEL[t] for t in tasks) + r" & Minimum \\", r"\midrule"]
    best_min = rel.dropna(axis=1).min().max()
    for m in meths:
        if m == "T-GB":
            L.append(r"\midrule")
        if rel[m].isna().any():
            L.append(lab(m) + " & " + " & ".join(fmt(rel.loc[t, m], 0) for t in tasks) + r" & -- \\"); continue
        mn = rel[m].min()
        cell = f"{mn:.0f}" if abs(mn - best_min) > 1e-9 else r"\textbf{" + f"{mn:.0f}" + "}"
        L.append(lab(m) + " & " + " & ".join(f"{rel.loc[t, m]:.0f}" for t in tasks) + f" & {cell}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write(TAB / "tab_regret.tex", "\n".join(L))
    return rel


def table_paired(R):
    """Paired comparison with the best black-box learner of the same replication."""
    meths = ["BSC-DR", "BSC-Qini", "RiskCard", "BSC-DR+Risk"]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Paired comparison of four cards with the best of the four black-box learners in the same replication. Diff: mean difference in uplift-curve area across replications (standard error of the paired differences), in the units of Table~\ref{tab:main}. Wins: number of replications in which the card had the larger area. Choosing the best black-box learner after the fact favours the black-box learners.}",
         r"\label{tab:paired}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "rr" * len(meths) + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{" + lab(m) + "}" for m in meths) + r" \\",
         " ".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(len(meths))),
         "Task & " + " & ".join(["Diff & Wins"] * len(meths)) + r" \\", r"\midrule"]
    for t in MAIN_ORDER:
        d = R[R.data == t]
        bb = d[d.method.isin(BLACKBOX)].groupby("rep").norm.max()
        sc_ = 100.0 if t in TRUTH else 1000.0
        cells = []
        for m in meths:
            x = d[d.method == m].set_index("rep").norm
            x, b2 = x.align(bb, join="inner")
            if len(x) == 0:
                cells += ["--", "--"]; continue
            diff = (x - b2) * sc_
            se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
            dg = 1 if t in TRUTH else 2
            cells += [f"{diff.mean():+.{dg}f} ({se:.{dg}f})", f"{int((x > b2).sum())}/{len(x)}"]
        L.append(TASK_LABEL[t] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write(TAB / "tab_paired.tex", "\n".join(L))


def table_gain(R):
    """Appendix: gain at a 20% budget (percentage points) and share of the oracle gain."""
    g = R.groupby(["data", "method"]).g20.agg(["mean", "std", "count"]).reset_index()
    g["se"] = g["std"] / np.sqrt(g["count"])
    o = R[R.data.isin(TRUTH)].groupby(["data", "method"]).gain20_share_of_oracle.mean()
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Gain over random targeting at a 20\% budget, in percentage points of the outcome (IHDP: in outcome units), mean (standard error) across replications. In brackets for tasks with known effects: the gain as a percentage of the gain of the oracle ranking by the true effects.}",
         r"\label{tab:gain}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "r" * len(TASKS) + "}", r"\toprule",
         "Method & " + " & ".join(TASK_LABEL[t] for t in TASKS) + r" \\", r"\midrule"]
    for m in METHODS:
        if m == "Random":
            continue
        if m == "T-GB":
            L.append(r"\midrule")
        cells = []
        for t in TASKS:
            r = g[(g.data == t) & (g.method == m)]
            if r.empty:
                cells.append("--"); continue
            s = 100.0 if t != "ihdp" else 1.0
            c = f"{r['mean'].iloc[0]*s:.2f} ({r['se'].iloc[0]*s:.2f})"
            if (t, m) in o.index and not pd.isna(o[(t, m)]):
                c += f" [{100*o[(t, m)]:.0f}]"
            cells.append(c)
        L.append(lab(m) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write(TAB / "tab_gain.tex", "\n".join(L))


# ------------------------------------------------------------------ sensitivity
def fig_sens():
    fs = sorted((RES / "sens").glob("*.csv"))
    if not fs:
        return None
    S = pd.concat([pd.read_csv(f) for f in fs])
    S["area"] = S.qini_true.where(S.data.isin(TRUTH), S.qini_dr)
    O = pd.read_csv(RES / "oracle.csv")
    S = S.merge(O, on=["data", "rep"], how="left")
    S["y"] = np.where(S.data.isin(TRUTH), 100 * S.area / S.oracle, 1000 * S.area)
    tasks = [t for t in ["semi-sparse", "semi-smooth", "semi-inter", "ihdp", "hillstrom-w"] if t in set(S.data)]
    fig, axes = plt.subplots(2, len(tasks), figsize=(7.2, 4.8), sharex=True)
    sty = {"BSC-DR": ("#1f4e79", "o", "-"), "BSC-Qini": ("#5dade2", "s", "--"), "RoundLasso": ("#e67e22", "D", ":")}
    for j, t in enumerate(tasks):
        for i, W in enumerate((1, 3)):
            ax = axes[i, j]
            for m, (c, mk, ls) in sty.items():
                d = S[(S.data == t) & (S.W == W) & (S.method == m)].groupby("k").y.agg(["mean", "std", "count"])
                ax.errorbar(d.index, d["mean"], yerr=d["std"] / np.sqrt(d["count"]), color=c, marker=mk, ms=3, ls=ls,
                            lw=1, capsize=2, label=lab(m))
            ax.set_title(f"{TASK_LABEL[t]}, $W$={W}", fontsize=9); ax.tick_params(labelsize=8)
            ax.set_xticks([1, 2, 3, 5, 8])
            if i == 1:
                ax.set_xlabel("terms $k$", fontsize=9)
            if j == 0:
                ax.set_ylabel("% of oracle area", fontsize=9)
            if t == "hillstrom-w":
                ax.set_ylabel("area $\\times$1,000", fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9, ncol=3, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(FIG / "fig_sens.pdf"); plt.close(fig)
    return S


# ------------------------------------------------------------------ stability
def table_stab():
    fs = sorted((RES / "stab").glob("*.csv"))
    if not fs:
        return None
    S = pd.concat([pd.read_csv(f) for f in fs])
    tasks = [t for t in ["semi-smooth", "twins", "hillstrom-w", "mimic-ppi"] if t in set(S.data)]
    meths = [m for m in METHODS if m in set(S.method)]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Stability under refitting on ten bootstrap resamples of the learning sample: mean pairwise Jaccard index of the top 20\% targeted sets on the test sample (higher is more stable), and, for cards, of the selected criteria. A Jaccard index of 0.111 corresponds to two independent random selections. In every task and method, at most " + f"{100*S.always.max():.1f}" + r"\% of the test individuals were among the top 20\% in all ten refits.}",
         r"\label{tab:stab}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "rr" * len(tasks) + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{" + TASK_LABEL[t] + "}" for t in tasks) + r" \\",
         " ".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(len(tasks))),
         "Method & " + " & ".join(["Targets & Criteria"] * len(tasks)) + r" \\", r"\midrule"]
    for m in meths:
        cells = []
        for t in tasks:
            r = S[(S.data == t) & (S.method == m)]
            cells.append(fmt(r.jaccard_top20.iloc[0]) if len(r) else "--")
            fj = r.feature_jaccard.iloc[0] if len(r) and "feature_jaccard" in r and not pd.isna(r.feature_jaccard.iloc[0]) else np.nan
            cells.append(fmt(fj))
        L.append(lab(m) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write(TAB / "tab_stab.tex", "\n".join(L))
    return S


# ------------------------------------------------------------------ benefit tables: coverage + case studies
def coverage():
    rows = []
    for f in sorted((RES / "main").glob("*.json")):
        m = json.loads(f.read_text())
        if m["data"] not in TRUTH:
            continue
        tab = m["table"]
        if not tab or "covered" not in tab[0]:
            continue
        cov = [r["covered"] for r in tab]
        rows.append(dict(data=m["data"], rep=m["rep"], bands=len(tab), band_cov=np.mean(cov), all_cov=int(all(cov))))
    return pd.DataFrame(rows)


def table_coverage(C):
    """Coverage of benefit-table intervals: 100 replications per semi-synthetic design and
    sample size (results/coverage), Bonferroni-adjusted versus unadjusted 95% intervals."""
    fs = sorted((RES / "coverage").glob("*.csv"))
    if not fs:
        return
    D = pd.concat([pd.read_csv(f) for f in fs])
    lab_d = {"sparse": "Semi-sparse", "smooth": "Semi-smooth", "inter": "Semi-interaction"}
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Coverage of the benefit-table intervals of BSC-DR on the semi-synthetic designs, over 100 replications for each design and each sample size $n$. In each replication the card is learned on two thirds of the sample and the table is estimated on the remaining third. Band: share of band intervals that contain the true band effect. All bands: share of replications in which every interval of the table contains its true effect. Nominal level 95\%.}",
         r"\label{tab:coverage}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Simultaneous (Bonferroni)} & \multicolumn{2}{c}{Unadjusted} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Design & $n$ & Bands & Band & All bands & Band & All bands \\", r"\midrule"]
    for n in sorted(D.n.unique(), reverse=True):
        for k in ["sparse", "smooth", "inter"]:
            d = D[(D.design == k) & (D.n == n)]
            if d.empty:
                continue
            L.append(f"{lab_d[k]} & {n:,} & {d.bands.mean():.1f} & {d.band_cov.mean():.3f} & {d.all_cov.mean():.2f} & "
                     f"{d.pw_band_cov.mean():.3f} & {d.pw_all_cov.mean():.2f} \\\\".replace(",", "{,}"))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write(TAB / "tab_coverage.tex", "\n".join(L))
    return D


PRETTY = {"womens": "Bought women's merchandise", "mens": "Bought men's merchandise", "newbie": "New customer",
          "recency": "Months since last purchase", "history": "Spend in past year (USD)", "zip_code": "Area",
          "channel": "Purchase channel", "prior_liver": "History of liver disease", "prior_betablocker": "Prior beta-blocker use",
          "prior_loop_diuretic": "Prior loop diuretic use", "heart_rate_mean": "Mean heart rate (beats/min)",
          "unit_ccu": "Coronary care unit", "unit_micu": "Medical ICU", "unit_sicu": "Surgical ICU", "unit_cvicu": "Cardiac surgery ICU",
          "sofa": "SOFA score", "age": "Age (years)", "lactate_max": "Maximum lactate (mmol/L)", "prior_ppi": "Prior PPI use",
          "prior_h2ra": "Prior H2RA use", "prior_steroid": "Prior steroid use", "prior_anticoag": "Prior anticoagulant use",
          "prior_cancer": "History of cancer", "prior_renal": "History of renal disease", "prior_chf": "History of heart failure",
          "vasopressor_base": "Vasopressor at baseline", "emergency_admission": "Emergency admission", "male": "Male",
          "risk score": "Risk score (RiskCard points)"}


def pretty(name):
    import re
    if name.startswith("risk score>="):
        return "Risk score $\\ge$ " + name.split(">=")[1]
    m = re.match(r"^(.*?)(>=|<=|=)(.*)$", name)
    if not m:
        return PRETTY.get(name, name.replace("_", r"\_"))
    var, op, val = m.groups(); var = var.strip(); val = val.strip()
    if op == "=":
        return PRETTY.get(var, var.replace("_", r"\_")) + ": " + val.replace("_", r"\_")
    try:
        v = float(val); val = f"{v:.0f}" if abs(v) >= 100 else f"{v:.3g}"
    except ValueError:
        pass
    return PRETTY.get(var, var.replace("_", r"\_")) + (r" $\ge$ " if op == ">=" else r" $\le$ ") + val


def case_table(task, rep=0, scale=100, unit="percentage points", method="BSC-DR", src="main"):
    f = RES / src / f"{task}__{rep}.json"
    if not f.exists():
        return
    m = json.loads(f.read_text())
    card = m["cards"][method]; tab = m.get("table")
    L = [r"\begin{tabular}{lr}", r"\toprule", r"Criterion & Points \\", r"\midrule"]
    for k, v in sorted(card.items(), key=lambda kv: -abs(kv[1])):
        L.append(pretty(k) + f" & {v:+d} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    sfx = "" if method == "BSC-DR" else "_" + method.replace("+", "").replace("-", "").lower()
    if tab is None:
        write(TAB / f"case_{task}{sfx}_card.tex", "\n".join(L)); return m
    T2 = band_table(tab, scale)
    write(TAB / f"case_{task}{sfx}_card.tex", "\n".join(L))
    write(TAB / f"case_{task}{sfx}_table.tex", "\n".join(T2))
    return m


def band_table(tab, scale=100):
    """Benefit table rows, highest band first, with the cumulative share and the cumulative gain per 100
    individuals of the population when everyone down to and including the band is treated."""
    T2 = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
          r"Score band & Share (\%) & Benefit & 95\% simult.\ CI & Monotone & Cum.\ share (\%) & Cum.\ gain \\", r"\midrule"]
    cs = cg = 0.0
    for r in sorted(tab, key=lambda r: -r["lo"]):
        band = f"{r['lo']}" if r["lo"] == r["hi"] else f"{r['lo']} to {r['hi']}"
        cs += r["share"]; cg += r["share"] * r["est"] * scale
        T2.append(f"{band} & {100*r['share']:.1f} & {scale*r['est']:+.1f} & [{scale*r['lcl']:+.1f}, {scale*r['ucl']:+.1f}]"
                  f" & {scale*r['iso']:+.1f} & {100*cs:.1f} & {cg:+.2f} \\\\")
    T2 += [r"\bottomrule", r"\end{tabular}"]
    return T2


def revision_table(task="hillstrom-w"):
    """Card revised by a manager (run_revision.py), first replication, and its benefit table."""
    f = RES / "revision" / f"{task}.json"
    if not f.exists():
        return None
    m = json.loads(f.read_text())
    card = {k: v for k, v in m["cards"][0].items() if k != "zip_code=Rural"}
    card = {("history>=100" if k.startswith("history>=") else k): v for k, v in card.items()}
    L = [r"\begin{tabular}{lr}", r"\toprule", r"Criterion & Points \\", r"\midrule"]
    for k, v in sorted(card.items(), key=lambda kv: -abs(kv[1])):
        L.append(pretty(k) + f" & {v:+d} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(TAB / f"case_{task}_revised_card.tex", "\n".join(L))
    write(TAB / f"case_{task}_revised_table.tex", "\n".join(band_table(m["table_revised_rep0"])))
    return m


def table_runtime(R):
    g = R.groupby(["data", "method"]).fit_sec.mean().unstack(0)
    meths = [m for m in METHODS if m != "Random" and m in g.index]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Mean fitting time in seconds on one CPU core. Times of the methods that use doubly robust scores include the time to compute them, and times of the risk-augmented cards also include fitting the RiskCard. The risk-augmented cards were run in a separate session, so their differences from BSC-DR and BSC-Area, of up to 4.4 seconds, reflect the load of the machine.}",
         r"\label{tab:runtime}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "r" * len(TASKS) + "}", r"\toprule",
         "Method & " + " & ".join(TASK_LABEL[t] for t in TASKS) + r" \\", r"\midrule"]
    for m in meths:
        L.append(lab(m) + " & " + " & ".join(fmt(g.loc[m, t], 1) if t in g.columns else "--" for t in TASKS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write(TAB / "tab_runtime.tex", "\n".join(L))
    return g


def numbers(R, RS, g, C, S_sens, S_stab):
    def put(k, v):
        NUM[k] = v
    inf = [t for t in TASKS if t not in ("twins", "mimic-ppi")]
    for m in ["BSC-DR", "BSC-Qini", "BSC-DR+Risk", "IntCard-RoundLasso", "Lasso-DR", "DR-Tree3", "RiskCard"]:
        v = RS[(RS.method == m) & RS.data.isin(inf)].set_index("data").rel
        put(f"rel_{m}_min", 100 * v.min()); put(f"rel_{m}_max", 100 * v.max())
    lines = [r"% generated by code/make_tables.py"]
    for k, v in NUM.items():
        name = "num" + "".join(ch for ch in k.title() if ch.isalpha())
        lines.append(r"\newcommand{\%s}{%s}" % (name, f"{v:.0f}"))
    write(TAB / "numbers.tex", "\n".join(lines))


if __name__ == "__main__":
    R = load_main()
    print("units:", R.groupby("data").rep.nunique().to_dict())
    if "--data" in sys.argv:
        table_data()
    g = table_main(R)
    Rel = relative(R); RS = rel_summary(Rel)
    fig_relative(RS); table_gain(R); REG = table_regret(R); table_paired(R)
    C = coverage(); table_coverage(C)
    S_sens = fig_sens(); S_stab = table_stab()
    for t in ("hillstrom-w", "hillstrom-m", "mimic-ppi", "criteo", "twins", "semi-sparse"):
        case_table(t)
    for meth in ("BSC-DR+Risk", "RiskCard"):
        case_table("hillstrom-m", method=meth, src="riskaug")
    REV = revision_table()
    if REV is not None:
        print("revision: learned %.2f revised %.2f diff %.2f (%.2f), edited %d" % (
            REV["mean_learned"], REV["mean_revised"], REV["diff_mean"], REV["diff_se"], REV["n_edited"]))
    numbers(R, RS, g, C, S_sens, S_stab)
    pd.set_option("display.width", 250)
    print(g.pivot(index="method", columns="data", values="mean").round(5).to_string())
    print("\nrelative (ratio of means) [lo, hi], wins")
    RS["txt"] = RS.apply(lambda r: f"{100*r.rel:.0f} [{100*r.lo:.0f},{100*r.hi:.0f}] w{r.wins:.1f}", axis=1)
    print(RS.pivot(index="method", columns="data", values="txt").to_string())
    print(C.groupby("data")[["bands", "band_cov", "all_cov"]].agg(["mean", "count"]) if len(C) else "no coverage")
    print(table_runtime(R).round(2).to_string())
    if S_stab is not None:
        print(S_stab.to_string())
