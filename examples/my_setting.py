"""Your own simulation setting, for `run_analysis.py --setting-file`.

    uv run --locked python scripts/run_analysis.py simulation  --setting-file examples/my_setting.py --repetitions 100
    uv run --locked python scripts/run_analysis.py sensitivity --setting-file examples/my_setting.py --repetitions 100

Class 0 (negative) is drawn from mu1/sigma1 and class 1 (positive) from
mu2/sigma2, using a multivariate Normal or t distribution. The Bayes AUC, the
best AUC any method can reach, is computed from these distributions.
Results are saved in io/sim_results/custom/<this file's name>/.
"""

import numpy as np

P = 20  # number of features

SETTING = dict(
    label="My setting",                                     # shown in plots and tables
    n={"n1_tr": 100, "n2_tr": 100,                          # training rows: class 0, class 1
       "n1_te": 500, "n2_te": 500},                         # test rows: class 0, class 1
    mu={"mu1": np.zeros(P),                                 # class 0 mean
        "mu2": np.array([0.5] * 5 + [0.0] * (P - 5))},      # class 1 mean
    sigma1=np.eye(P),                                       # class 0 covariance
    sigma2=np.eye(P),                                       # class 1 covariance
    dist="Normal",                                          # "Normal" or "t"
    df=None,                                                # degrees of freedom for "t" (> 2)
)

# Sample sizes for the sensitivity analysis: the same setting with more training rows.
SENSITIVITY_N = {"n1_tr": 250, "n2_tr": 250, "n1_te": 500, "n2_te": 500}
