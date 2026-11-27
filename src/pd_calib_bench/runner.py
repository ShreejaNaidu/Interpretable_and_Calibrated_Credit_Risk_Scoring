from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pd_calib_bench.calibration import CALIBRATORS, make_calibrator
from pd_calib_bench.data.loader import load_credit_dataset
from pd_calib_bench.data.splits import (
    ExperimentSplit,
    make_experiment_splits,
)
from pd_calib_bench.evaluation.metrics import (
    evaluate_probabilities,
    plot_reliability_diagrams,
)
from pd_calib_bench.explainability import compute_shap_importance, rank_stability
from pd_calib_bench.models import MODELS, fit_model
from pd_calib_bench.models.factory import IMBALANCE_VARIANTS
from pd_calib_bench.simulation import economic_metrics


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "UCI_Credit_Card.csv"
DEFAULT_OUTPUT = ROOT / "results"
SCENARIOS = ("in_distribution", "population_shift")
ADAPTATIONS = ("unadapted", "recalibrated_only", "fully_retrained")
DEFAULT_COST_FN = (1.0, 2.0, 5.0, 10.0, 20.0)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run calibration, shift, imbalance, and utility experiments."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument(
        "--calibrators",
        nargs="+",
        choices=CALIBRATORS,
        default=list(CALIBRATORS),
    )
    parser.add_argument(
        "--imbalance",
        nargs="+",
        choices=IMBALANCE_VARIANTS,
        default=list(IMBALANCE_VARIANTS),
    )
    parser.add_argument(
        "--scenarios", nargs="+", choices=SCENARIOS, default=None
    )
    parser.add_argument(
        "--adaptations", nargs="+", choices=ADAPTATIONS, default=list(ADAPTATIONS)
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--target-adaptation-sizes",
        nargs="+",
        type=float,
        default=[0.1, 0.25, 0.5, 1.0],
        help="Fractions of the labeled target adaptation pool used in population-shift runs.",
    )
    parser.add_argument("--cost-fn", nargs="+", type=float, default=list(DEFAULT_COST_FN))
    parser.add_argument("--cost-fp", type=float, default=1.0)
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Compute SHAP values and fold rank stability for raw in-distribution models.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a quick LR/Platt/raw two-fold validation instead of the full grid.",
    )
    return parser.parse_args()


def _fit_and_score(
    model_name: str,
    features: pd.DataFrame,
    target: pd.Series,
    split: ExperimentSplit,
    imbalance: str,
    seed: int,
    *,
    retrain: bool = False,
):
    train_indices = split.train
    if retrain:
        train_indices = np.concatenate((split.train, split.adapt_fit))
    fitted = fit_model(
        model_name,
        features.iloc[train_indices],
        target.iloc[train_indices].to_numpy(),
        imbalance=imbalance,
        seed=seed,
    )
    return fitted


def _record_result(
    rows: list[dict],
    costs: list[dict],
    *,
    model_name: str,
    imbalance: str,
    adaptation: str,
    calibrator_name: str,
    scenario: str,
    fold: int,
    target_adaptation_fraction: float | None,
    target_adaptation_n: int,
    labels: np.ndarray,
    probabilities: np.ndarray,
    cost_fn_values: tuple[float, ...],
    cost_fp: float,
) -> None:
    metrics = evaluate_probabilities(labels, probabilities)
    common = {
        "model": model_name,
        "imbalance": imbalance,
        "adaptation": adaptation,
        "calibrator": calibrator_name,
        "scenario": scenario,
        "fold": fold,
        "target_adaptation_fraction": target_adaptation_fraction,
        "target_adaptation_n": target_adaptation_n,
        "n_test": len(labels),
        **metrics,
    }
    rows.append(common)
    for cost_fn in cost_fn_values:
        economic = economic_metrics(
            labels,
            probabilities,
            cost_fn=cost_fn,
            cost_fp=cost_fp,
        )
        fixed_threshold = economic_metrics(
            labels,
            probabilities,
            cost_fn=cost_fn,
            cost_fp=cost_fp,
            threshold=0.5,
        )
        baseline_cost = float(np.sum(labels == 1) * cost_fn)
        costs.append(
            {
                **common,
                "cost_fn": cost_fn,
                "cost_fp": cost_fp,
                "cost_ratio_fn_fp": cost_fn / cost_fp,
                **economic,
                "avoided_cost_vs_no_action": baseline_cost
                - economic["total_cost"],
                "utility_gain_per_observation": (
                    baseline_cost - economic["total_cost"]
                )
                / len(labels),
                "fixed_threshold": 0.5,
                "fixed_threshold_total_cost": fixed_threshold["total_cost"],
                "fixed_threshold_utility_gain_per_observation": (
                    baseline_cost - fixed_threshold["total_cost"]
                )
                / len(labels),
            }
        )


def _configuration_label(row: pd.Series) -> str:
    columns = (
        "model",
        "imbalance",
        "adaptation",
        "calibrator",
        "scenario",
        "target_adaptation_fraction",
    )
    return "|".join(str(row[column]) for column in columns)


def _run_experiments(
    args: argparse.Namespace,
    features: pd.DataFrame,
    target: pd.Series,
    output: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result_rows: list[dict] = []
    cost_rows: list[dict] = []
    shap_importances: dict[str, dict[int, pd.DataFrame]] = {
        name: {} for name in args.models
    }
    calibration_predictions: dict[
        tuple, list[tuple[np.ndarray, np.ndarray]]
    ] = {}
    cost_fn_values = tuple(args.cost_fn)

    for scenario in args.scenarios:
        base_model_cache = {}
        splits = make_experiment_splits(
            features,
            target,
            scenario,
            folds=args.folds,
            seed=args.seed,
            target_adaptation_sizes=tuple(args.target_adaptation_sizes),
        )
        for split in splits:
            y_test = target.iloc[split.test].to_numpy()
            x_test = features.iloc[split.test]
            for model_name in args.models:
                for imbalance in args.imbalance:
                    model_seed = args.seed + split.fold
                    cache_key = (split.fold, model_name, imbalance)
                    if cache_key not in base_model_cache:
                        base_model_cache[cache_key] = _fit_and_score(
                            model_name,
                            features,
                            target,
                            split,
                            imbalance,
                            model_seed,
                        )
                    base_model = base_model_cache[cache_key]
                    base_test = base_model.predict_proba(x_test)

                    if args.explain and scenario == "in_distribution" and imbalance == "raw":
                        shap_importances[model_name][split.fold] = compute_shap_importance(
                            base_model,
                            features.iloc[split.train],
                            x_test,
                            seed=model_seed,
                        )

                    if "unadapted" in args.adaptations and (
                        split.target_adaptation_fraction is None
                        or split.target_adaptation_fraction == 0
                    ):
                        source_calibration = features.iloc[split.source_calibration]
                        source_calibration_labels = target.iloc[
                            split.source_calibration
                        ].to_numpy()
                        source_calibration_probabilities = base_model.predict_proba(
                            source_calibration
                        )
                        for calibrator_name in args.calibrators:
                            calibrator = make_calibrator(
                                calibrator_name, seed=model_seed
                            )
                            calibrated_test = calibrator.fit(
                                source_calibration_probabilities,
                                source_calibration_labels,
                            ).predict(base_test)
                            _record_result(
                                result_rows,
                                cost_rows,
                                model_name=model_name,
                                imbalance=imbalance,
                                adaptation="unadapted",
                                calibrator_name=calibrator_name,
                                scenario=scenario,
                                fold=split.fold,
                                target_adaptation_fraction=split.target_adaptation_fraction,
                                target_adaptation_n=split.target_adaptation_n,
                                labels=y_test,
                                probabilities=calibrated_test,
                                cost_fn_values=cost_fn_values,
                                cost_fp=args.cost_fp,
                            )
                            calibration_predictions.setdefault(
                                (
                                    scenario,
                                    model_name,
                                    imbalance,
                                    "unadapted",
                                    calibrator_name,
                                    split.target_adaptation_fraction,
                                ),
                                [],
                            ).append((y_test, calibrated_test))

                    adaptation_modes = set(args.adaptations).intersection(
                        {"recalibrated_only", "fully_retrained"}
                    )
                    if split.target_adaptation_fraction == 0:
                        adaptation_modes.clear()
                    for adaptation in sorted(adaptation_modes):
                        if adaptation == "fully_retrained":
                            adapted_model = _fit_and_score(
                                model_name,
                                features,
                                target,
                                split,
                                imbalance,
                                model_seed + 1000,
                                retrain=True,
                            )
                        else:
                            adapted_model = base_model

                        if adaptation == "recalibrated_only":
                            calibration_indices = np.concatenate(
                                (split.adapt_fit, split.adapt_calibration)
                            )
                        else:
                            calibration_indices = split.adapt_calibration
                        adapt_features = features.iloc[calibration_indices]
                        adapt_labels = target.iloc[calibration_indices].to_numpy()
                        adapt_probabilities = adapted_model.predict_proba(adapt_features)
                        test_probabilities = adapted_model.predict_proba(x_test)
                        for calibrator_name in args.calibrators:
                            calibrator = make_calibrator(
                                calibrator_name, seed=model_seed
                            )
                            calibrated_test = calibrator.fit(
                                adapt_probabilities, adapt_labels
                            ).predict(test_probabilities)
                            _record_result(
                                result_rows,
                                cost_rows,
                                model_name=model_name,
                                imbalance=imbalance,
                                adaptation=adaptation,
                                calibrator_name=calibrator_name,
                                scenario=scenario,
                                fold=split.fold,
                                target_adaptation_fraction=split.target_adaptation_fraction,
                                target_adaptation_n=split.target_adaptation_n,
                                labels=y_test,
                                probabilities=calibrated_test,
                                cost_fn_values=cost_fn_values,
                                cost_fp=args.cost_fp,
                            )
                            calibration_predictions.setdefault(
                                (
                                    scenario,
                                    model_name,
                                    imbalance,
                                    adaptation,
                                    calibrator_name,
                                    split.target_adaptation_fraction,
                                ),
                                [],
                            ).append((y_test, calibrated_test))

    results = pd.DataFrame(result_rows)
    economic_results = pd.DataFrame(cost_rows)
    if results.empty:
        raise RuntimeError("The experiment grid produced no results.")
    results.to_csv(output / "experiment_results.csv", index=False)
    economic_results.to_csv(output / "economic_results.csv", index=False)
    summary_columns = [
        "model",
        "imbalance",
        "adaptation",
        "calibrator",
        "scenario",
        "target_adaptation_fraction",
        "target_adaptation_n",
    ]
    results.groupby(
        summary_columns,
        as_index=False,
        dropna=False,
    ).agg(
        folds=("fold", "nunique"),
        auc_mean=("auc", "mean"),
        auc_std=("auc", "std"),
        log_loss_mean=("log_loss", "mean"),
        brier_mean=("brier", "mean"),
        ece_mean=("ece", "mean"),
    ).to_csv(output / "headline_summary.csv", index=False)

    reliability_groups: dict[tuple, dict[str, list[tuple[np.ndarray, np.ndarray]]]] = {}
    for (
        scenario,
        model,
        imbalance,
        adaptation,
        calibrator,
        target_adaptation_fraction,
    ), series in calibration_predictions.items():
        if scenario in ("in_distribution", "population_shift"):
            reliability_groups.setdefault(
                (
                    scenario,
                    model,
                    imbalance,
                    adaptation,
                    target_adaptation_fraction,
                ),
                {},
            )[calibrator] = series
    for (
        scenario,
        model,
        imbalance,
        adaptation,
        target_adaptation_fraction,
    ), calibrators in reliability_groups.items():
        first_series = next(iter(calibrators.values()))
        labels = np.concatenate([entry[0] for entry in first_series])
        prediction_values = {}
        for calibrator, series in calibrators.items():
            prediction_values[calibrator] = np.concatenate(
                [entry[1] for entry in series]
            )
        budget_label = (
            "na"
            if target_adaptation_fraction is None
            else f"{target_adaptation_fraction:g}"
        )
        plot_reliability_diagrams(
            labels,
            prediction_values,
            str(
                output
                / f"reliability_{scenario}_{model}_{imbalance}_{adaptation}_"
                f"target_adaptation_{budget_label}.png"
            ),
        )

    if len(economic_results) >= 2:
        configuration_columns = [
            "model",
            "imbalance",
            "adaptation",
            "calibrator",
            "scenario",
            "target_adaptation_fraction",
            "target_adaptation_n",
            "cost_ratio_fn_fp",
        ]
        cost_threshold_results = economic_results[
            configuration_columns + ["auc", "utility_gain_per_observation"]
        ].copy()
        cost_threshold_results["threshold_policy"] = "cost-derived"
        fixed_threshold_results = economic_results[
            configuration_columns
            + ["auc", "fixed_threshold_utility_gain_per_observation"]
        ].rename(
            columns={
                "fixed_threshold_utility_gain_per_observation": "utility_gain_per_observation"
            }
        )
        fixed_threshold_results["threshold_policy"] = "fixed-0.5"
        policy_results = pd.concat(
            [cost_threshold_results, fixed_threshold_results],
            ignore_index=True,
        )
        model_means = policy_results.groupby(
            configuration_columns + ["threshold_policy"],
            as_index=False,
            dropna=False,
        ).agg(
            auc=("auc", "mean"),
            utility_gain_per_observation=("utility_gain_per_observation", "mean"),
        )
        comparison_rows = []
        comparison_columns = [
            "cost_ratio_fn_fp",
            "scenario",
            "target_adaptation_fraction",
            "target_adaptation_n",
            "threshold_policy",
        ]
        for (
            ratio,
            scenario,
            target_adaptation_fraction,
            target_adaptation_n,
            policy,
        ), group in model_means.groupby(
            comparison_columns,
            dropna=False,
        ):
            top_auc = group.loc[group["auc"].idxmax()]
            top_utility = group.loc[
                group["utility_gain_per_observation"].idxmax()
            ]
            comparison_rows.append(
                {
                    "cost_ratio_fn_fp": ratio,
                    "scenario": scenario,
                    "target_adaptation_fraction": target_adaptation_fraction,
                    "target_adaptation_n": target_adaptation_n,
                    "threshold_policy": policy,
                    "spearman_auc_vs_utility": (
                        spearmanr(group["auc"], group["utility_gain_per_observation"]).statistic
                        if group["auc"].nunique() > 1
                        and group["utility_gain_per_observation"].nunique() > 1
                        else np.nan
                    ),
                    "n_configurations": len(group),
                    "top_auc_configuration": _configuration_label(top_auc),
                    "top_utility_configuration": _configuration_label(top_utility),
                    "top_configuration_differs": bool(
                        _configuration_label(top_auc)
                        != _configuration_label(top_utility)
                    ),
                }
            )
        comparison = pd.DataFrame(comparison_rows)
        comparison.to_csv(output / "auc_vs_utility.csv", index=False)

        fig, axis = plt.subplots(figsize=(8, 6))
        for (
            ratio,
            scenario,
            target_adaptation_fraction,
            target_adaptation_n,
            policy,
        ), group in model_means.groupby(
            comparison_columns,
            dropna=False,
        ):
            axis.scatter(
                group["auc"],
                group["utility_gain_per_observation"],
                label=(
                    f"C_FN/C_FP={ratio:g}, {scenario}, {policy}, "
                    f"target-adaptation={target_adaptation_fraction}"
                ),
                alpha=0.8,
            )
        axis.set(
            xlabel="ROC AUC",
            ylabel="Utility gain per observation vs. no action",
            title="Discrimination and economic utility are different objectives",
        )
        axis.grid(alpha=0.2)
        axis.legend()
        fig.tight_layout()
        fig.savefig(output / "auc_vs_economic_utility.png", dpi=160)
        plt.close(fig)

    if args.explain:
        rank_rows = []
        pair_rows = []
        for model_name, fold_importances in shap_importances.items():
            if len(fold_importances) < 2:
                continue
            ranks, pairs = rank_stability(fold_importances)
            ranks.insert(0, "model", model_name)
            pairs.insert(0, "model", model_name)
            rank_rows.append(ranks)
            pair_rows.append(pairs)
        if rank_rows:
            pd.concat(rank_rows, ignore_index=True).to_csv(
                output / "shap_feature_ranks.csv", index=False
            )
            pd.concat(pair_rows, ignore_index=True).to_csv(
                output / "shap_rank_stability.csv", index=False
            )
        else:
            raise RuntimeError(
                "SHAP rank stability requires at least two in-distribution folds."
            )
    return results, economic_results


def main() -> None:
    args = _arguments()
    if args.smoke:
        args.models = ["logistic_regression"]
        args.calibrators = ["none", "platt"]
        args.imbalance = ["raw"]
        args.scenarios = ["in_distribution"]
        args.adaptations = ["unadapted", "recalibrated_only"]
        args.folds = 2
        args.explain = False

    if args.folds < 2:
        raise ValueError("--folds must be at least 2.")
    if args.cost_fp <= 0 or any(value <= 0 for value in args.cost_fn):
        raise ValueError("False-positive and false-negative costs must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = load_credit_dataset(args.data)
    print(
        f"Loaded {len(dataset.target):,} rows and "
        f"{dataset.features.shape[1]} original predictors from {args.data}"
    )
    if args.scenarios is None:
        args.scenarios = ["in_distribution", "population_shift"]
    results, economic = _run_experiments(
        args,
        dataset.features,
        dataset.target,
        args.output,
    )
    print(
        f"Completed {len(results):,} model/calibration evaluations and "
        f"{len(economic):,} cost evaluations. Results: {args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
