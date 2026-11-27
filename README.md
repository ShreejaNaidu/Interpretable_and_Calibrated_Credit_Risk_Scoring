# Credit Default Calibration Benchmark

This repository contains a reproducible benchmark for probability calibration,
dataset shift, class imbalance, and asymmetric decision costs on the UCI
Default of Credit Card Clients dataset.

## Repository layout

- `src/pd_calib_bench/`: reusable benchmark, data, modeling, calibration, and
  evaluation code.
- `tests/`: focused data and financial-metric sanity checks.
- `data/`: input dataset and download/preparation instructions.
- `notebooks/`: historical exploratory baseline; use the package runner for
  reproducible experiments.
- `results/`: generated experiment outputs (ignored by Git).

The runner is available as `python -m pd_calib_bench.runner` after installing
the project, or through the `pd-calib-bench` command-line entry point. Its
options serve as the experiment configuration, so separate `configs/` and
`scripts/` directories are not needed.

## What is implemented

- Data validation; the ID and target are excluded from model predictors.
- Outer stratified CV and an upper-`LIMIT_BAL` population-shift split. The
  in-distribution CV holds out outer folds and reserves separate
  source-calibration, adaptation-fit, and adaptation-calibration cohorts
  within each outer training fold. The population-shift split keeps target
  adaptation cases separate from its final target test set and evaluates
  multiple adaptation-data budgets.
- Logistic Regression, Explainable Boosting Machine (EBM), XGBoost, LightGBM,
  and TabNet.
- Raw class ratio, random undersampling with prior-probability correction, and
  SMOTE.
- Uncalibrated probabilities, Platt scaling, isotonic regression, spline
  logistic calibration (`spline`), and shallow calibration trees (`tree`).
- ROC AUC, log loss, Brier score, equal-width expected calibration error, and
  reliability diagrams.
- False-negative/false-positive cost curves, cost-optimal thresholds, and
  utility gain against the no-action baseline.
- Optional SHAP feature attributions and cross-fold Spearman rank stability.

## Dataset and population-shift scope

Place `UCI_Credit_Card.csv` in `data/` (or pass `--data`). The source file has
30,000 observations and the binary target `default.payment.next.month`. The ID
column is excluded from model inputs and is not used in split generation or
analysis. The benchmark adds payment-to-bill ratios and standardizes
predictors using training-fold statistics. `population_shift` is a transparent
covariate-shift stress test: it holds out the top 20% of `LIMIT_BAL`; it is not
an estimate of any real deployment population.

For `population_shift`, the target group is split once into a labeled
adaptation pool and a disjoint final test cohort (50% each, stratified by
outcome). The default ablation uses 10%, 25%, 50%, and 100% of the adaptation
pool; the subsets are nested and the target test cohort stays fixed. Each
budget is split into disjoint model-fit and calibration cohorts. Recalibration
uses the full labeled target budget while keeping the source model fixed;
full retraining uses the fit cohort for model training and the calibration
cohort for probability calibration. The unadapted baseline is evaluated once
with no target labels. The source group is split into 80% model training and
20% source calibration. The recorded `target_adaptation_n` is the number of
labeled target cases available to an adaptation strategy. This is a controlled
subpopulation stress test.

## Validation pilot results

The following baseline table is a two-fold validation run (seed 42), not the
final five-fold headline estimate:

| Model | ROC AUC | Log loss | Brier |
|---|---:|---:|---:|
| Logistic Regression | 0.7209 | 0.4684 | 0.1454 |
| EBM | 0.7801 | 0.4312 | 0.1350 |
| XGBoost | 0.7791 | 0.4314 | 0.1355 |
| LightGBM | 0.7719 | 0.4403 | 0.1378 |
| TabNet | 0.7483 | 0.4514 | 0.1407 |

In the Logistic Regression factorial pilot, the in-distribution Spearman
correlation between AUC and utility at `C_FN/C_FP=1` was -0.616 across 45
imbalance/adaptation/calibrator configurations. The highest-AUC condition
(SMOTE, fully retrained, uncalibrated) differed from the highest-utility
condition (raw imbalance, fully retrained, spline calibration). These are
two-fold pilot findings; rerun the documented full command for final
five-fold estimates.

## Installation

Use Python 3.10 or newer. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[all,test]"
```

The optional model and analysis dependencies are listed under the `all` extra.
Missing optional packages raise an actionable import error rather than silently
skipping a requested model or method.

## Run

Quick end-to-end validation:

```powershell
python -m pd_calib_bench.runner --smoke
```

Run the full requested factorial experiment and SHAP stability analysis:

```powershell
python -m pd_calib_bench.runner --explain
```

By default, the full run evaluates all five models, five calibration
conditions, three imbalance variants, and the in-distribution and
population-shift scenarios. For the shift scenario, it evaluates the
unadapted baseline and both target adaptation strategies at each adaptation
budget. Override the default sizes with `--target-adaptation-sizes`, for
example `--target-adaptation-sizes 0.1 0.5 1.0`. In-distribution results use
five outer folds; population shift uses one fixed target holdout per seed. The
default cost sweep is
`C_FN/C_FP = 1, 2, 5, 10, 20` with `C_FP=1`; override
with `--cost-fn` and `--cost-fp`. All settings are configurable, for example:

```powershell
python -m pd_calib_bench.runner --models logistic_regression xgboost --folds 3 --output results\pilot
```

Run just the target-shift calibration and adaptation-size ablation:

```powershell
python -m pd_calib_bench.runner --models logistic_regression --imbalance raw --scenarios population_shift --adaptations unadapted recalibrated_only fully_retrained --target-adaptation-sizes 0.1 0.25 0.5 1.0 --output results\population_shift_logistic
```

The full grid is computationally intensive, especially for EBM and TabNet.
Start with `--smoke` or a subset of models before launching it. Run `--explain`
with at least two in-distribution folds; SHAP uses a bounded background and
evaluation sample to keep model-agnostic computation tractable.

## Outputs

The output directory contains:

- `experiment_results.csv`, `headline_summary.csv`, and
  `economic_results.csv`
- reliability-diagram PNGs for in-distribution and population-shift conditions,
  labeled by target adaptation budget
- `auc_vs_utility.csv` and `auc_vs_economic_utility.png`
- with `--explain`: `shap_feature_ranks.csv` and
  `shap_rank_stability.csv`

Utility is reported as negative realized asymmetric cost and as avoided cost
per observation relative to taking no action. The benchmark does not assume
loan revenue, recovery, or operating costs that are not present in the data.
Each cost row reports both the cost-derived threshold and a fixed 0.5
threshold. The cost-derived threshold is Bayes-optimal when probabilities are
calibrated; on uncalibrated conditions it is a simulated policy, not a claim of
optimality. All reported costs are computed on held-out observations.
`auc_vs_utility.csv` summarizes rank correlation and whether the top-AUC and
top-utility configurations differ for each cost ratio and shift scenario.

## Reproducibility and interpretation

The seed, model, imbalance condition, adaptation method, calibration method,
split scenario, fold, target adaptation fraction, and target adaptation count
are included in output tables. Calibration and adaptation labels are never
taken from the final test cohort. Unadapted calibrators use the
source-calibration cohort. Recalibration-only uses the full labeled adaptation
cohort to fit its mapping while leaving the base model unchanged. Full
retraining fits the base model on the adaptation-fit subset and calibrates on
the disjoint adaptation-calibration subset.

The notebook in `notebooks/ai-in-finance.ipynb` is retained as a historical
baseline; the standalone runner is the reproducible implementation.
