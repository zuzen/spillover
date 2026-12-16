"""Compare lag attribution across TTT representations and synthetic scenarios."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.cohorts import terminal_features
from src.dgp import simulate_multiterminal_system

LAGS = (0, 1, 2, 3)
TRUE_FEATURE_LAG = 1
ALPHA = 10.0


def predict_ridge(features, target, train, test):
    training = features[train]
    mean = training.mean(axis=0)
    scale = training.std(axis=0)
    scale[scale == 0] = 1
    design = (training - mean) / scale
    labels = target[train]
    gram = design.T @ design + ALPHA * np.eye(design.shape[1])
    coefficients = np.linalg.solve(gram, design.T @ (labels - labels.mean()))
    return (features[test] - mean) / scale @ coefficients + labels.mean()


def run_scenario(hours, seed, spillover):
    a, b, c, ops = simulate_multiterminal_system(hours, seed, spillover=spillover)
    calibration_end = hours // 4
    train_end = (3 * hours) // 4
    origins = np.arange(calibration_end, hours - 1)
    source_a, _, _ = terminal_features(a, origins, hours, ops["A_load"].to_numpy(), calibration_end, LAGS)
    source_c, _, _ = terminal_features(c, origins, hours, ops["C_load"].to_numpy(), calibration_end, LAGS)
    local, target, available = terminal_features(b, origins, hours, ops["B_load"].to_numpy(), calibration_end, LAGS)
    target = target[origins + 1]
    train = (origins < train_end) & (available[origins + 1] < train_end)
    test = origins >= train_end
    if train.sum() < 30 or test.sum() < 10:
        raise ValueError("Insufficient matured training or test cohorts.")

    local_ops = ops[["weather", "B_load", "B_yor", "B_regime"]].to_numpy()[origins]
    base = np.column_stack([local["in_progress"].reshape(len(origins), -1), local_ops])
    high_regime = ops["B_regime"].to_numpy()[origins]
    observed = target[test]

    def mae(features):
        prediction = predict_ridge(features, target, train, test)
        return float(np.abs(observed - prediction).mean())

    baseline = mae(base)
    rows = []
    for source, representations in (("A", source_a), ("C", source_c)):
        truth = TRUE_FEATURE_LAG if source == "A" and spillover else None
        for representation, block in representations.items():
            # Allow the same source features to have different effects in the high regime.
            block = np.concatenate([block, block * high_regime[:, None, None]], axis=2)
            full_mae = mae(np.column_stack([base, block.reshape(len(origins), -1)]))
            contrasts = {}
            for lag in LAGS:
                reduced = block[:, np.asarray(LAGS) != lag]
                contrasts[lag] = mae(np.column_stack([base, reduced.reshape(len(origins), -1)])) - full_mae

            strongest = max(contrasts, key=contrasts.get)
            tied = sum(np.isclose(val, contrasts[strongest]) for val in contrasts.values()) > 1
            best = strongest if contrasts[strongest] > 0 and not tied else None
            rows.append({
                "seed": seed,
                "scenario": "spillover" if spillover else "no_spillover",
                "source": source,
                "representation": representation,
                "train_rows": int(train.sum()),
                "test_rows": int(test.sum()),
                "mae_local_min": baseline,
                "mae_full_min": full_mae,
                "source_gain_min": baseline - full_mae,
                "true_feature_lag_hours": truth,
                "selected_feature_lag_hours": best,
                "absolute_lag_error_min": 60 * abs(truth - best)
                if truth is not None and best is not None else None,
                "correct_lag": int(best == truth) if truth is not None else None,
                **{f"ablation_lag_{lag}h_min": val for lag, val in contrasts.items()},
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, default=1600)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    parser.add_argument("--out", type=Path, default=Path("results/cohort_poc.csv"))
    args = parser.parse_args()
    if args.hours < 200 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use at least 200 hours and distinct non-negative seeds.")

    results = pd.DataFrame(
        row
        for seed in args.seeds
        for spillover in (True, False)
        for row in run_scenario(args.hours, seed, spillover)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    true = results[results["true_feature_lag_hours"].notna()]
    null = results[results["true_feature_lag_hours"].isna()]
    print("True source, mean per representation:")
    print(true.groupby("representation")[["mae_full_min", "source_gain_min", "correct_lag"]].mean().round(3))
    print("\nNull sources, descriptive mean and maximum gain (minutes):")
    print(null.groupby(["scenario", "source", "representation"])["source_gain_min"].agg(["mean", "max"]).round(3))
    print(f"\nSaved {len(results)} rows to {args.out}")


if __name__ == "__main__":
    main()
