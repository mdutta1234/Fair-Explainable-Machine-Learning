# Fair and Explainable Machine Learning

Fair logistic regression with convex optimisation (CVXPY), and LIME explanations of the fairness–accuracy trade-off.

Coursework for CS60016 (AI and Ethics), IIT Kharagpur, Spring 2025-2026.

## Structure

```
README.md
report.pdf          Both assignment reports in one file
results/            Result tables from the reports, as CSV
code/
├── assignment1/    Fair classification (synthetic data and UCI Adult)
│   ├── generate_datasets.py                  Task A
│   ├── covariance_constrained_classifier.py  Task B
│   ├── loss_constrained_classifier.py        Task C
│   └── noisy_label_experiment.py             Task D
└── assignment2/    Interpreting the trade-off (UCI Bank Marketing)
    ├── covariance_constrained_classifier.py  Task B
    ├── loss_constrained_classifier.py        Task C
    ├── generate_local_perturbations.py       Perturbed samples for LIME
    ├── lime_explanations.py                  LIME on five instances
    └── submodular_pick.py                    LIME on all test samples, then submodular pick
```

## Setup

Developed with Python 3.11.

```bash
pip install cvxpy scs numpy "pandas<3" ucimlrepo
```

pandas 3 is not supported: the Bank Marketing preprocessing raises a `TypeError` on it.

An internet connection is needed the first time, to download the datasets.

## Running

The scripts read and write CSV files in the current directory, so run each assignment from inside its own folder.

### Assignment 1

```bash
cd code/assignment1
python generate_datasets.py                    # run this first
python covariance_constrained_classifier.py
python loss_constrained_classifier.py
python noisy_label_experiment.py
```

### Assignment 2

```bash
cd code/assignment2
python covariance_constrained_classifier.py
python loss_constrained_classifier.py
python generate_local_perturbations.py
python lime_explanations.py                    # needs generate_local_perturbations.py
python submodular_pick.py                      # needs the bank_data_*.csv files
```

## Method

**Fairness measure.** p% is the ratio between the positive prediction rates of the two sensitive groups (the smaller of the two ratios). 100% means equal rates.

**Covariance-constrained classifier.** Minimises logistic loss while bounding the covariance between the sensitive attribute and the signed distance from the decision boundary (threshold `c`).

**Loss-constrained classifier.** Minimises that covariance while allowing the loss to be at most `(1 + gamma)` times the unconstrained loss. The scripts use the average-loss version. A stricter per-sample version is also defined, but changing `gamma` had little effect with it.

**Explanations.** LIME with six interpretable features (age, balance, housing, education, marital, loan), followed by feature importance and sample selection.

| Dataset | Sensitive attribute `z` |
|---|---|
| Synthetic | Sampled from a rotated version of the features |
| Adult | Sex |
| Bank Marketing | Age (39 and over, or under 39) |

## Notes

The files in `results/` are copied from the report tables. They were not regenerated with the cleaned code.

`report.pdf` is the original submitted text, so its run instructions use the old script names.

Results can differ between runs because data generation, shuffling and perturbation are random and no seed is set.
