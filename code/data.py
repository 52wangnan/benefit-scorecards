"""Dataset loaders. Each returns a dict with
X (float array), T (0/1), Y (float), names (feature names), raw (DataFrame of
interpretable covariates for binarization), and optionally tau (true ITE/CATE),
e (propensity if known, scalar for RCT), meta (str).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Data locations (see README): set the environment variables or place the files under data/.
ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("BSC_DATA_DIR", ROOT / "data"))
HILL = os.environ.get("HILLSTROM_CSV", str(DATA / "hillstrom" /
                      "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"))
CRITEO = os.environ.get("CRITEO_CSV", str(DATA / "criteo" / "criteo-research-uplift-v2.1.csv.gz"))
BENCH = str(DATA) + "/"                                    # ihdp/ and twins/ folders
MIMIC = str(Path(os.environ.get("MIMIC_WORK_DIR", Path.home() / "mimic")) / "derived") + "/"


def hillstrom(arm="Womens E-Mail", outcome="visit"):
    raw = pd.read_csv(HILL)
    raw = raw[raw.segment.isin([arm, "No E-Mail"])].reset_index(drop=True)
    T = (raw.segment == arm).astype(int).values
    Y = raw[outcome].values.astype(float)
    cov = raw[["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]].copy()
    X = pd.get_dummies(cov, drop_first=True).astype(float)
    X["log_history"] = np.log1p(raw.history)
    return dict(X=X.values, T=T, Y=Y, names=list(X.columns), raw=cov, e=float(T.mean()),
                meta=f"Hillstrom {arm} vs No E-Mail, outcome {outcome}")


def criteo(n=300_000, outcome="visit", seed=0):
    """Random subsample of Criteo uplift v2.1 (read in chunks to save memory)."""
    rng = np.random.default_rng(seed)
    total = 13_979_592
    keep_p = min(1.0, 1.3 * n / total)
    parts = []
    for ch in pd.read_csv(CRITEO, chunksize=1_000_000, dtype="float32"):
        m = rng.random(len(ch)) < keep_p
        parts.append(ch[m])
    d = pd.concat(parts).sample(n=n, random_state=seed).reset_index(drop=True)
    fcols = [f"f{i}" for i in range(12)]
    T = d.treatment.astype(int).values
    Y = d[outcome].astype(float).values
    return dict(X=d[fcols].values.astype(float), T=T, Y=Y, names=fcols, raw=d[fcols].copy(),
                e=float(T.mean()), meta=f"Criteo v2.1 subsample n={n}, outcome {outcome}")


def ihdp(rep=0):
    tr = np.load(BENCH + "ihdp/ihdp_train.npz", allow_pickle=False)
    te = np.load(BENCH + "ihdp/ihdp_test.npz", allow_pickle=False)
    X = np.vstack([tr["x"][:, :, rep], te["x"][:, :, rep]])
    T = np.concatenate([tr["t"][:, rep], te["t"][:, rep]]).astype(int)
    Y = np.concatenate([tr["yf"][:, rep], te["yf"][:, rep]])
    tau = np.concatenate([tr["mu1"][:, rep] - tr["mu0"][:, rep], te["mu1"][:, rep] - te["mu0"][:, rep]])
    names = [f"x{j+1}" for j in range(X.shape[1])]
    return dict(X=X, T=T, Y=Y, names=names, raw=pd.DataFrame(X, columns=names), tau=tau,
                e=None, meta=f"IHDP replication {rep}")


def jobs(split=0):
    """Jobs (LaLonde/DW + PSID). e==1 marks the randomized subsample."""
    tr = np.load(BENCH + "jobs/jobs_DW_bin.new.10.train.npz", allow_pickle=False)
    te = np.load(BENCH + "jobs/jobs_DW_bin.new.10.test.npz", allow_pickle=False)
    X = np.vstack([tr["x"][:, :, split], te["x"][:, :, split]])
    T = np.concatenate([tr["t"][:, split], te["t"][:, split]]).astype(int)
    Y = np.concatenate([tr["yf"][:, split], te["yf"][:, split]]).astype(float)
    rct = np.concatenate([tr["e"][:, split], te["e"][:, split]]).astype(int)
    names = [f"x{j+1}" for j in range(X.shape[1])]
    return dict(X=X, T=T, Y=Y, names=names, raw=pd.DataFrame(X, columns=names), rct=rct,
                e=None, meta=f"Jobs split {split}")


def twins(seed=0):
    """Twins (Louizos et al. 2017 protocol): both twins < 2 kg; treatment = heavier twin;
    outcome = 1-year mortality; confounded assignment simulated from gestation weeks
    plus noise, as in CEVAE. True ITE = mort_heavy - mort_light (observed for both)."""
    Xd = pd.read_csv(BENCH + "twins/twin_pairs_X_3years_samesex.csv").drop(columns=["Unnamed: 0"], errors="ignore")
    Xd = Xd.drop(columns=[c for c in Xd.columns if c.startswith("Unnamed")], errors="ignore")
    Wt = pd.read_csv(BENCH + "twins/twin_pairs_T_3years_samesex.csv").drop(columns=["Unnamed: 0"], errors="ignore")
    Mo = pd.read_csv(BENCH + "twins/twin_pairs_Y_3years_samesex.csv").drop(columns=["Unnamed: 0"], errors="ignore")
    keep = (Wt.dbirwt_0 < 2000) & (Wt.dbirwt_1 < 2000)
    Xd, Mo = Xd[keep].reset_index(drop=True), Mo[keep].reset_index(drop=True)
    drop = [c for c in ("infant_id_0", "infant_id_1", "bord_0", "bord_1", "brstate", "stoccfipb",
                        "mplbir", "data_year") if c in Xd.columns]
    Xd = Xd.drop(columns=drop)
    Xd = Xd.fillna(Xd.median(numeric_only=True))
    rng = np.random.default_rng(seed)
    g = Xd["gestat10"].values.astype(float)
    z = (g - g.mean()) / g.std()
    p = 1 / (1 + np.exp(-(0.5 * z + rng.normal(0, 0.5, len(z)))))
    T = rng.binomial(1, np.clip(p, 0.05, 0.95))
    y0, y1 = Mo.mort_0.values.astype(float), Mo.mort_1.values.astype(float)  # 0 = lighter, 1 = heavier
    Y = np.where(T == 1, y1, y0)
    tau = y1 - y0
    # outcome = death; benefit of treatment = reduction in death -> use -tau as benefit downstream
    cats = [c for c in ("mrace", "frace", "crace", "brstate_reg", "birattnd", "pldel", "ormoth", "orfath")
            if c in Xd.columns]
    return dict(X=Xd.values.astype(float), T=T, Y=Y, names=list(Xd.columns), raw=Xd, tau=tau, cats=cats,
                e=None, meta="Twins <2kg, T=heavier twin, Y=1y mortality")


def mimic_ppi(outcome="death_90d"):
    d = pd.read_parquet(MIMIC + "ppi_cohort_v2.parquet")
    drop = {"subject_id", "hadm_id", "stay_id", "t", "start_h", "death_hosp", "death_28d", "death_90d",
            "death_1y", "insurance_raw"}
    cov = d[[c for c in d.columns if c not in drop]].copy()
    cov = cov.fillna(cov.median(numeric_only=True))
    return dict(X=cov.values.astype(float), T=d.t.astype(int).values, Y=d[outcome].astype(float).values,
                names=list(cov.columns), raw=cov, e=None, meta=f"MIMIC-IV PPI vs H2RA, outcome {outcome}")
