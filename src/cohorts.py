"""Visit-level TTT representations with explicit forecast-time cutoffs."""

import numpy as np


def fit_remaining_time(age, completed, horizon):
    """Integrate a Kaplan–Meier curve up to the restricted horizon."""
    times, groups = np.unique(age, return_inverse=True)
    counts = np.bincount(groups)
    at_risk = np.cumsum(counts[::-1])[::-1]
    events = np.bincount(groups, weights=completed)
    survival = np.cumprod(1 - events / at_risk)
    support = min(float(horizon), float(times[-1]))
    grid = np.r_[0.0, times[times < support], support]
    values = np.r_[1.0, survival[times < support]]
    integral = np.r_[0.0, np.cumsum(np.diff(grid) * values)]

    def expected_total(elapsed):
        elapsed = np.asarray(elapsed, dtype=float)
        idx = np.minimum(np.searchsorted(grid[1:], elapsed, side="right"), len(values) - 1)
        area = integral[idx] + (elapsed - grid[idx]) * values[idx]
        usable = (elapsed < support) & (values[idx] > 0)
        tail = np.divide(integral[-1] - area, values[idx], out=np.zeros_like(elapsed), where=usable)
        return elapsed + np.maximum(tail, 0)

    return expected_total


def terminal_features(visits, origins, hours, load, calibration_end, lags):
    gate_in = visits["gate_in"].to_numpy()
    gate_out = visits["gate_out"].to_numpy()
    duration = visits["ttt_min"].to_numpy()
    cohorts = visits["cohort_hr"].to_numpy()
    cohort_rows = [np.flatnonzero(cohorts == hour) for hour in range(hours)]

    # Learn only from visits that had started when the calibration snapshot closed.
    eligible = gate_in < calibration_end
    completed = gate_out[eligible] <= calibration_end
    age = (np.minimum(gate_out[eligible], calibration_end) - gate_in[eligible]) * 60
    bands = load >= np.median(load[:calibration_end])
    high_load = bands[cohorts[eligible]]
    pooled = fit_remaining_time(age, completed, horizon=360)
    estimators = {
        bool(band): fit_remaining_time(age[high_load == band], completed[high_load == band], 360)
        if (high_load == band).sum() >= 30 else pooled
        for band in (False, True)
    }

    def terminal_snapshot(cutoff):
        exits = (gate_out >= cutoff - 1) & (gate_out < cutoff)
        active = (gate_in < cutoff) & (gate_out >= cutoff)
        elapsed = (cutoff - gate_in[active]) * 60
        return [
            duration[exits].mean() if exits.any() else 0.0,
            exits.sum(),
            elapsed.mean() if elapsed.size else 0.0,
            np.quantile(elapsed, 0.9) if elapsed.size else 0.0,
            elapsed.size,
        ]

    snapshots = np.array([terminal_snapshot(cutoff) for cutoff in range(1, hours + 1)])
    oracle = np.array([duration[rows].mean() for rows in cohort_rows])
    completion = np.array([gate_out[rows].max() for rows in cohort_rows])
    nowcast = np.empty((len(origins), len(lags)))
    for i, origin in enumerate(origins):
        cutoff = origin + 1
        for j, lag in enumerate(lags):
            cohort = origin - lag
            rows = cohort_rows[cohort]
            closed = gate_out[rows] < cutoff
            observed = duration[rows[closed]]
            elapsed = (cutoff - gate_in[rows[~closed]]) * 60
            estimated = estimators[bool(bands[cohort])](elapsed)
            nowcast[i, j] = (observed.sum() + estimated.sum()) / len(rows)

    lag_indices = origins[:, None] - np.asarray(lags)
    return {
        "gate_out": snapshots[lag_indices, :2],
        "in_progress": snapshots[lag_indices],
        "cohort_nowcast": nowcast[:, :, None],
        "oracle": oracle[lag_indices, None],
    }, oracle, completion
