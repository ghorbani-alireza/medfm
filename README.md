# Foundation vs. Classical Classification Models on Medical Tabular Data

**Built with PriorLabs-TabPFN**

Simulations comparing logistic regression, Random Forest, XGBoost,
CatBoost, QDA, QUADRO, TabPFN (2.5, 2.6, 3, and 3.5), EXAONE Tabular, and TabICL v1/v2.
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

### Troubleshooting

**`uv: command not found`**

If uv is not installed, use the [official installer](https://docs.astral.sh/uv/getting-started/installation/). For Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

If uv is installed but the terminal cannot find it:

```bash
source "$HOME/.local/bin/env"
uv --version
```

**`No locks available` during installation or model download**

On servers with this error, from the project directory, run:

```bash
export MEDFM_CACHE="$(mktemp -d /tmp/medfm-cache-XXXXXXXX)"
export UV_CACHE_DIR="$MEDFM_CACHE/uv"
export TABPFN_MODEL_CACHE_DIR="$MEDFM_CACHE/tabpfn"
export HF_HOME="$MEDFM_CACHE/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export UV_LINK_MODE=copy

uv sync --locked --group notebook
```


### Vendor setup

To set up multiple TabPFN versions in `vendor/`, recreate them with:

```bash
uv run --locked python scripts/setup_vendor.py
```

Existing copies are skipped. This allows the versions to be imported together 
for side-by-side comparison.


## Foundation models included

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


### Credentials belong in the file `.secrets/token.py`:

```python
HF_TOKEN = "your_huggingface_token"
TABPFN_TOKEN = "your_tabpfn_token"
```

### Real Datasets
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

*Counts are after loader cleaning/filtering. Resampling is patient-disjoint: patients (groups) are split so the same patient never appears in both train and test, and each selected patient contributes one row (`src/medfm/resampling_core.py`, `_group_split` / `_take_patient_rows`). “Pos. patients” is the share of patients with at least one positive record.*


The raw records are controlled-access electronic health records and are not
redistributed here. Access is governed by the PhysioNet data-use agreements for
each DOI. The `io/real_data/*.pkl` files used by the loaders must be obtained
separately and are not part of this repository.



## 2. Run the full analyses from the terminal

The pilot includes all foundation models for setting 2, 20 repetitions, using the normal sequential `simulation()` function:

```bash
uv run --locked python scripts/run_analysis.py pilot --output io/sim_results/pilot_setting2_new
```

The pilot also accepts `--repetitions`, `--seed`, and `--settings`. 


Main simulation: all nine baseline settings:

```bash
uv run --locked python scripts/run_analysis.py simulation --repetitions 100 --output io/sim_results/main
```

Sensitivity analysis: the nine sensitivity settings:

```bash
uv run --locked python scripts/run_analysis.py sensitivity --repetitions 100 --output io/sim_results/sensitivity
```

Real-data resampling: all eight datasets:

```bash
uv run --locked python scripts/run_analysis.py resampling --repetitions 500 --output io/real_data_results/main
```

To run a subset, add `--settings 2 5` to simulation/sensitivity or `--datasets echo blood_gas` to
resampling. Each option accepts one or more space-separated values.


**`FileNotFoundError` for a TabPFN checkpoint during a parallel run** 
First run one repetition with a single worker to download and verify the models:

```bash
uv run --locked python scripts/run_analysis.py simulation --settings 1 --repetitions 1 --jobs 1 --output io/sim_results/worker_download
```

After it succeeds, retry.


Main and sensitivity setting IDs are `1` through `8` also accepts `7+`. Dataset
names are `echo`, `glucose`, `blood_gas`, `sepsis`, `mimic_iv_ed`, `nwicu`,
`eicu`, and `inspire`.

## 3. Saved the final results as tables and plots

Reporting uses the saved CSV files, without fitting models or reading raw data:

```bash
uv run --locked python scripts/run_analysis.py report --results io/sim_results/main
uv run --locked python scripts/run_analysis.py report --results io/sim_results/sensitivity
uv run --locked python scripts/run_analysis.py report --results io/real_data_results/main
```


Reports save `tables/` and `plots/` inside the selected results directory. The
same command works for a saved pilot directory.

Tables are `measures.csv` (per-method mean ± SD with Monte Carlo SE),
`best_methods.csv` (best and second-best per group, each with its MCSE), and
`best_vs_best.csv` (the best tree and the selected foundation models per measure,
their mean values, and the paired foundation-minus-tree effect with its MCSE).
Forest plots compare TabPFN 3.5 and TabICL v2 with the best tree; pilot forests
keep their previous top-two view.
When `--baseline` is given, `sample_size_changes.csv` reports the sensitivity-minus-main
change in the mean for AUC, Brier and ClassError only; no change-in-MCSE table is
produced. Both `gain_AUC.png` and `gain_Brier.png` are saved in `plots/`.


## Files

- `src/medfm/`: data loading, settings, model runners, analysis, and reporting.
- `scripts/`: main function to run analysis and get reports.
- `notebooks/run_analysis.ipynb`: model checks, pilot, and reports from saved results.

## Licenses

The project's own code uses the MIT license. The TabPFN copies retain their
upstream licenses in their individual vendor folders; those licenses apply to
the copied sources. See the upstream license texts for
[v6.0.0](https://github.com/PriorLabs/TabPFN/blob/v6.0.0/LICENSE),
[v7.1.1](https://github.com/PriorLabs/TabPFN/blob/v7.1.1/LICENSE),
[v8.5.0](https://github.com/PriorLabs/TabPFN/blob/v8.5.0/LICENSE), and
[v9.0.0](https://github.com/PriorLabs/TabPFN/blob/v9.0.0/LICENSE).

