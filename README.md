# Benefit scorecards

Code for the manuscript *Benefit scorecards: Learning integer point systems for interpretable treatment targeting
under a budget* by Nan Wang, Kuankuan Sun (School of Economics and Management, Dalian University of Technology) and
Bo Zhang (School of Management, Zhengzhou University), currently under review. Citation details will be added on
publication.

A benefit scorecard gives integer points to at most *k* yes/no criteria, and the total score ranks individuals by
their expected benefit from a treatment. The code:

1. computes cross-fitted doubly robust (AIPW) scores of the individual treatment effect;
2. learns the integer points by coordinate search with a swap step, under a sparsity limit *k*, a point bound *W*
   and at most one cut-off per covariate, with either a squared-error objective on the doubly robust scores or the
   exact area under the uplift curve (both evaluated from band counts in *O*(*n* + *kW*) time);
3. applies a budget rule that treats whole score levels from the top and uses a lottery within the boundary level;
4. estimates a benefit table on held-out data: the effect in each score band with Bonferroni simultaneous
   confidence intervals, an isotonic version and the cumulative gain of each budget;
5. compares the cards on nine tasks with nine alternatives (a rounded lasso card, a risk card fitted to the
   untreated outcome, a lasso on the doubly robust scores, a depth-3 tree, T-, X- and DR-learners with gradient
   boosting, a causal forest and random targeting) and with two risk-augmented cards, and reproduces every table and
   figure of the manuscript;
6. re-checks a card revised by hand (Hillstrom-W: the rural criterion removed and the spending cut-off rounded to
   USD 100) on the same test samples.

**Method names.** The card learned with the uplift-curve area objective is called BSC-Area in the manuscript and
`BSC-Qini` in the code and in `results/` (`BSC-Qini+Risk` for BSC-Area+Risk); `IntCard-RoundLasso` is RoundLasso.
`make_tables.py` prints the manuscript names.

## Files

| Path | Contents |
|---|---|
| `code/scorecard.py` | binarization of covariates, integer search (both objectives), budget rule, benefit table |
| `code/nuisance.py` | cross-fitted doubly robust scores and the black-box learners |
| `code/data.py` | loaders for the five data sources |
| `code/run_main.py` | main comparison of all methods on the nine tasks |
| `code/fix_riskcard.py` | recomputes the RiskCard rows of `results/main` with the final definition of the risk card |
| `code/run_riskaug.py` | risk-augmented benefit scorecards (+Risk) |
| `code/run_coverage.py` | coverage of the benefit-table intervals over 100 semi-synthetic replications |
| `code/run_extra.py` | sensitivity to *k* and *W* (`--mode sens`) and decision stability (`--mode stab`) |
| `code/run_revision.py` | expert revision of the Hillstrom-W cards, re-checked on the test samples |
| `code/make_tables.py` | builds all LaTeX tables, the figures and the quoted numbers from `results/` |
| `mimic/` | MIMIC-IV database build (`build_db.py`, `safe.py`) and the ICU cohort (`cohort_ppi.py`) |
| `results/` | aggregate results of every run (metrics, fitted cards and band estimates; no individual-level data) |

`results/` holds the runs reported in the manuscript, so `python make_tables.py` rebuilds every table and figure
without rerunning the experiments. The `cards["RiskCard"]` entries in `results/main/*.json` come from the first
definition of the risk card, which ranked in the opposite direction; `fix_riskcard.py` recomputed the RiskCard metrics
in `results/main` but not these stored cards, which no table uses. The RiskCard cards of the final definition are in
`results/riskaug/*.json`.

## Data

| Task | Source | Where the loader looks |
|---|---|---|
| Hillstrom e-mail experiment | MineThatData E-Mail Analytics and Data Mining Challenge (2008), https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html | `HILLSTROM_CSV` |
| Criteo uplift v2.1 | https://ailab.criteo.com/criteo-uplift-prediction-dataset/ (`criteo-research-uplift-v2.1.csv.gz`) | `CRITEO_CSV` |
| IHDP (100 realizations) | `ihdp_npci_1-100.train.npz` and `.test.npz` from https://www.fredjo.com/ (Shalit et al., 2017), saved as `ihdp/ihdp_train.npz` and `ihdp/ihdp_test.npz` | `$BSC_DATA_DIR/ihdp/` |
| Twins | `twin_pairs_{X,T,Y}_3years_samesex.csv` from https://github.com/AMLab-Amsterdam/CEVAE/tree/master/datasets/TWINS | `$BSC_DATA_DIR/twins/` |
| MIMIC-IV v3.1 | PhysioNet, https://physionet.org/content/mimiciv/ (credentialed access) | `$MIMIC_WORK_DIR/derived/ppi_cohort_v2.parquet` |

The three semi-synthetic designs are generated from the Hillstrom covariates inside `run_main.py`.

**MIMIC-IV data are not included.** They are available to credentialed users through PhysioNet under its data use
agreement. The cohort file written by `mimic/cohort_ppi.py` holds individual-level data covered by the same
agreement: keep it on your own machine and do not share it. The MIMIC-IV scripts print only aggregate statistics,
and counts below 10 are suppressed.

`cohort_ppi.py` rebuilt our cohort file with the same 17,839 patients and identical values in 70 of 71 columns.
In 4 patients the most recent albumin value (`albumin_recent`) differed, because two measurements share the same
time stamp and DuckDB breaks such ties arbitrarily.

## Requirements

Python 3.14 and the packages in `requirements.txt` (the versions we used). The MIMIC-IV cohort also needs the
MIT-LCP `mimic-code` repository (https://github.com/MIT-LCP/mimic-code), commit `e3e0310`, and about 10 GB of free
local disk for the DuckDB database.

| Variable | Meaning | Default |
|---|---|---|
| `BSC_DATA_DIR` | folder with `ihdp/` and `twins/`; also holds `cache/` for the Criteo subsample | `data/` in this repository |
| `HILLSTROM_CSV` | path of the Hillstrom CSV file | `$BSC_DATA_DIR/hillstrom/...csv` |
| `CRITEO_CSV` | path of `criteo-research-uplift-v2.1.csv.gz` | `$BSC_DATA_DIR/criteo/...csv.gz` |
| `MIMIC_RAW_DIR` | MIMIC-IV v3.1 folder with `hosp/` and `icu/` (`*.csv.gz` as downloaded) | see `mimic/safe.py` |
| `MIMIC_CODE_DIR` | `mimic-code/mimic-iv` | `~/code/mimic-code/mimic-iv` |
| `MIMIC_WORK_DIR` | local working folder for the DuckDB database and the cohort file | `~/mimic` |

## Run order

```bash
# 0. MIMIC-IV cohort (once): DuckDB views over the raw files, derived concepts, then the cohort
cd mimic
python build_db.py
python cohort_ppi.py            # 17,839 patients: PPI 5,569, H2RA 12,270
cd ../code

# 1. Main comparison: 9 tasks, 5 to 20 replications each; one file per (task, replication), resumable
python run_main.py --sets semi,real
python fix_riskcard.py

# 2. Risk-augmented cards, benefit-table coverage, sensitivity and stability
python run_riskaug.py
python run_coverage.py --reps 100 --n 20000
python run_coverage.py --reps 100 --n 5000
python run_extra.py --mode sens
python run_extra.py --mode stab
python run_revision.py

# 3. Tables, figures and quoted numbers -> outputs/
python make_tables.py
```

Each run writes one file per unit of work to `results/`, so it can be stopped and restarted; delete the matching
files in `results/` to recompute them. All experiments in the manuscript ran on a single CPU core with a 3 GB
memory limit (`OMP_NUM_THREADS=1`). The random seeds are fixed in the scripts.

## License

MIT (see `LICENSE`).
