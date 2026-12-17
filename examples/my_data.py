"""Your own dataset, for `run_analysis.py --data-file`.

    uv run --locked python scripts/run_analysis.py resampling --data-file examples/my_data.py --repetitions 500

load() must return:
  X       numeric feature matrix (DataFrame or array); NaN is allowed and is
          filled with training-set medians inside each repetition
  y       binary outcome, 0/1
  groups  patient ID per row, so a patient is never in both training and test
          data; None when every row is a different patient

Each repetition samples 1000 training and 1000 test rows at the observed
prevalence; define N below to change this. Results are saved in
io/real_data_results/custom/<this file's name>/.

Cleaning checklist (problems found in real EHR extracts):
  * Missing-value codes such as -1, 999 or 9999999 must become NaN; otherwise
    the models treat them as real measurements.
  * Values outside a physiological range (e.g. heart rate 980) are usually
    entry errors; set them to NaN.
  * Check units (e.g. minutes vs hours, inches vs cm).
  * Drop the outcome and anything recorded after the prediction time.
"""

import numpy as np
import pandas as pd

CSV = "io/real_data/my_data.csv"
TARGET = "outcome"          # outcome column
POSITIVE = 1                # value of TARGET that counts as class 1
GROUP = "patient_id"        # patient ID column, or None
MISSING_CODES = [-1, 9999999]

# Optional: rows per repetition (class 0 = n1, class 1 = n2).
# N = {"n1_tr": 500, "n2_tr": 500, "n1_te": 500, "n2_te": 500}


def load():
    df = pd.read_csv(CSV)
    y = (df[TARGET] == POSITIVE).astype(int)
    groups = df[GROUP] if GROUP else None
    X = df.drop(columns=[TARGET] + ([GROUP] if GROUP else []))

    num = X.select_dtypes(include=["number", "bool"]).astype(float)
    num = num.replace(MISSING_CODES, np.nan).replace([np.inf, -np.inf], np.nan)
    cat = X.select_dtypes(exclude=["number", "bool"])
    if not cat.empty:
        # dummy_na keeps a missing category apart from the reference level.
        num = pd.concat([num, pd.get_dummies(cat, drop_first=True, dummy_na=True)], axis=1)
    X = num.loc[:, num.nunique(dropna=True) > 1]   # constant columns carry no information
    return X.astype("float32"), y, groups
