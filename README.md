# TabuLr Foundation Models on Medical Tabular Data

**Built with PriorLabs-TabPFN**

Simulations comparing logistic regression, Random Forest, XGBoost,
CatBoost, QDA, QUADRO (simulations only), TabPFN (2.5, 2.6, 3, and 3.5),
EXAONE Tabular (pilot only), and TabICL v1/v2.
Experiments use synthetic scenarios or repeated sampling from eight medical datasets.

## 1. Prepare the environment

Clone the repository and enter its directory:

```bash
git clone https://github.com/ghorbani-alireza/medfm
cd medfm
```
 
From the project directory, run:

```bash
uv sync --locked --group notebook
```

This creates the Python 3.13 environment in `.venv` using `uv.lock`.
Use this environment for both terminal commands and the notebook.

Model downloads need tokens in `.secrets/token.py`:

```python
HF_TOKEN = "your_huggingface_token"
TABPFN_TOKEN = "your_tabpfn_token"
```

Setup problems with uv (`uv: command not found`, `No locks available`) are
covered in [docs/uv_diagnose.md](docs/uv_diagnose.md).


### Vendor setup

To set up multiple TabPFN versions in `vendor/`, recreate them with:

```bash
uv run --locked python scripts/setup_vendor.py
```

Existing copies are skipped. This allows the versions to be imported together 
for side-by-side comparison.


## Tabular foundation models included

Default ensemble settings and pretrained checkpoint filenames:

| Model | Ensemble setting | Checkpoint filename |
|--------------------|--------------------|----------------------------------------------------|
| TabPFN 2.5         |    `default = 8`   | `tabpfn-v2.5-classifier-v2.5_default.ckpt`         |
| TabPFN 2.6         |    `default = 8`   | `tabpfn-v2.6-classifier-v2.6_default.ckpt`         |
| TabPFN 3           | `default = "auto"` | `tabpfn-v3-classifier-v3_default.ckpt`             |
| TabPFN 3.5         | `default = "auto"` | `tabpfn-v3.5-20260909.safetensors`                 |
| EXAONE Tabular 1.0 |    `default = 8`   | `exaone-tabular-classifier-v1_default.safetensors` |
| TabICL v1          |    `default = 8`   | `tabicl-classifier-v1-20250208.ckpt`               |
| TabICL v2          |    `default = 8`   | `tabicl-classifier-v2-20260212.ckpt`               |

Checkpoints for both TabICL runners select the original v1 and v2 models using
the [TabICL API](https://tabicl.readthedocs.io/en/latest/api.html).


## Real datasets

For real-data resampling, we used 8 datasets. The information after cleaning is summarized in the table below.

| Dataset | Task (positive class) | Rows | Patients | Pos. patients | DOI |
|---|---|---:|---:|---:|---|
| 1. Echo notes | Abnormal LV systolic report (`-2, -1, 1, 2, 3` vs `0`) | 35,068 | 19,361 | 39.2% | https://doi.org/10.13026/xhrz-ht59 |
| 2. Blood glucose management | Next glucose in 70-180 mg/dL after an insulin event | 84,264 | 8,623 | 93.4% | https://doi.org/10.13026/517s-2q57 |
| 3. Blood gas oximetry | SaO2 < 88% | 49,093 | 44,902 | 5.0% | https://doi.org/10.13026/phvt-3277 |
| 4. Sepsis | Sepsis during ICU stay (Sepsis 2019) | 40,336 | 40,336 | 7.3% | https://doi.org/10.13026/v64v-d857 |
| 5. MIMIC-IV-ED | Hospital admission after an ED stay | 425,087 | 205,504 | 52.3% | https://doi.org/10.13026/5ntk-km72 |
| 6. NWICU | In-hospital mortality (NWICU) | 61,843 | 25,923 | 13.3% | https://doi.org/10.13026/s84w-1829 |
| 7. eICU-CRD | In-hospital mortality (eICU-CRD) | 200,859 | 139,367 | 10.5% | https://doi.org/10.13026/C2WM1R |
| 8. INSPIRE | ICU admission within 24 h of surgery | 130,960 | 99,886 | 14.3% | https://doi.org/10.13026/1eay-yc85 |

*Counts are after loader cleaning and filtering. "Pos. patients" is the share
of patients with at least one positive record.*


The raw records are controlled-access electronic health records and are not
redistributed here. Access is governed by the PhysioNet data-use agreements for
each DOI. The data files in `io/real_data/` used by the loaders must be obtained
separately and are not part of this repository.



## 2. Run the analyses from the terminal

All analyses use one script:

```bash
uv run --locked python scripts/run_analysis.py <analysis> [options]
```

| Analysis | What it runs | Results saved in |
|---|---|---|
| `simulation` | The nine baseline settings (`1`–`8`, `7+`), one repetition after another | `io/sim_results/main/` |
| `sensitivity` | The same settings with larger training samples, repetitions in parallel | `io/sim_results/sensitivity/` |
| `resampling` | The eight real datasets, 1000 training and 1000 test rows split at each dataset's prevalence, in parallel | `io/real_data_results/main/` |
| `report` | Tables and plots from the saved results; no models are fitted | `io/tables/`, `io/plots/` |

| Option | Used by | Meaning (default) |
|---|---|---|
| `--repetitions N` | simulation, sensitivity, resampling | Number of Monte Carlo repetitions (required) |
| `--seed N` | simulation, sensitivity, resampling | Random seed (2025; sensitivity 12025) |
| `--settings ID …` | simulation, sensitivity | Run only these settings, e.g. `--settings 2 5 7+` (all) |
| `--datasets NAME …` | resampling | Run only these datasets: `echo`, `glucose`, `blood_gas`, `sepsis`, `mimic_iv_ed`, `nwicu`, `eicu`, `inspire` (all) |
| `--jobs N` | sensitivity, resampling | Parallel worker processes (10); `simulation` always runs sequentially |
| `--setting-file FILE` | simulation, sensitivity | Run your own setting instead of the study's (see section 4) |
| `--data-file FILE` | resampling | Run your own dataset instead of the study's (see section 4) |
| `--output DIR` | simulation, sensitivity, resampling | Save results somewhere else (the folder in the table above) |
| `--results DIR` | report | Report only this folder; tables and plots are saved inside it |
| `--no-bayes-auc` | report | Hide the Bayes AUC reference in plots |


The commands to use for the full analysis:

```bash
uv run --locked python scripts/run_analysis.py simulation  --repetitions 100
uv run --locked python scripts/run_analysis.py sensitivity --repetitions 100
uv run --locked python scripts/run_analysis.py resampling  --repetitions 500
uv run --locked python scripts/run_analysis.py report
```

The Setting 2 pilot, which also includes EXAONE, is run in
`notebooks/run_analysis.ipynb`.

Before a parallel run (`sensitivity` or `resampling`) starts its workers, each foundation model is loaded once on a tiny fake dataset.
This downloads any missing checkpoint, so no separate download run is needed.

## 3. Tables and plots

`report` without options reports every results folder that exists and saves
the output by analysis. Tables are:

- `measures.csv`: mean ± SD and Monte Carlo SE (MCSE) of every measure per method.
- `best_vs_best.csv`: the paired difference, TabPFN 3.5 or TabICL v2 minus the best
  tree ensemble, as mean, SD and MCSE; the numbers behind the forest plot.

Plots: AUC and Brier violins for each setting or dataset
(`auc_brier_violin_<name>.png`), runtimes (`runtime.png`), a forest plot of
TabPFN 3.5 and TabICL v2 against the best tree (`forest_combined.png`) and, for
sensitivity, the sample-size change heatmaps (`gain_AUC.png`, `gain_Brier.png`).

## 4. Use this framework for your own comparison

Simulation results rarely match the data an applied researcher works with.
Following the idea of [*translational simulation research*](https://arxiv.org/abs/2510.05800),
the comparison can be re-run for your own setting by writing one input file.
The study code itself is not changed.

Write the setting or the data loading in a small Python input file:

- [`examples/my_setting.py`](examples/my_setting.py) defines `SETTING`: class
  means, covariance matrices, Normal or t distribution, and sample sizes.
  `SENSITIVITY_N` gives the larger training sizes used by `sensitivity`.
- [`examples/my_data.py`](examples/my_data.py) defines `load()`, which returns
  the features `X`, the 0/1 outcome `y` and a patient ID per row. It reads a
  CSV and includes a cleaning checklist. Patients are never in both the
  training and the test data.

Fill in the example file, then use the same command as in section 2 with one
of these two new options:

```bash
uv run --locked python scripts/run_analysis.py <analysis> [options]
```

| Option | Example file to fill in | Analyses |
|---|---|---|
| `--setting-file FILE` | `examples/my_setting.py` | `simulation`, `sensitivity` |
| `--data-file FILE` | `examples/my_data.py` | `resampling` |

Results are saved in `io/sim_results/custom/<file name>/` or
`io/real_data_results/custom/<file name>/`; `report` writes their tables and
plots to `io/tables/custom/<file name>/` and `io/plots/custom/<file name>/`.

Limits: simulations support multivariate Normal and t distributions only.
The set of methods is fixed. 



## Files

- `src/medfm/`: data loading, settings, model runners, analysis, and reporting.
- `scripts/`: main function to run analysis and get reports.
- `examples/`: input files for your own simulation setting or dataset.
- `docs/`: dataset predictor decisions and uv troubleshooting.
- `notebooks/run_analysis.ipynb`: model checks, pilot, and reports from saved results.

## Licenses

The project's own code uses the MIT license. The TabPFN copies retain their
upstream licenses in their individual vendor folders; those licenses apply to
the copied sources. See the upstream license texts for
[v6.0.0](https://github.com/PriorLabs/TabPFN/blob/v6.0.0/LICENSE),
[v7.1.1](https://github.com/PriorLabs/TabPFN/blob/v7.1.1/LICENSE),
[v8.5.0](https://github.com/PriorLabs/TabPFN/blob/v8.5.0/LICENSE), and
[v9.0.0](https://github.com/PriorLabs/TabPFN/blob/v9.0.0/LICENSE).

