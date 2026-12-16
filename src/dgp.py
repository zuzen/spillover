import numpy as np
import pandas as pd


def simulate_multiterminal_system(T: int = 1600, seed: int = 42, *, spillover: bool = True):
    """
    Simulate a 3-terminal container port system (hourly steps, t = 0..T-1):
      - Terminal A (e.g., JICT): heavy-tailed endogenous TTT (rises sharply during congestion spikes).
      - Terminal B (e.g., Koja): shorter TTT; receives regime-gated spillover from A.
      - Terminal C (e.g., NPCT1): control terminal sharing exogenous conditions, with no direct spillover to B.

    When spillover is enabled:
      x_B(t) depends on x_A(t-2), so when predicting y(t) = B(t+1) at time t,
      the true informative source feature is A(t-1) -> strictly Lag 1h (l = 1).
      Low AR persistence on A's shock ensures Lag 1h is uniquely informative and cannot
      simply be interpolated from Lag 0h or Lag 2h.
    """
    rng = np.random.default_rng(seed)
    hour_of_day = np.arange(T) % 24
    diurnal = 0.5 * (1.0 + np.sin(2 * np.pi * (hour_of_day - 7) / 24.0))

    # Shared port-wide weather/demand factor
    weather = rng.gamma(shape=1.2, scale=0.4, size=T) * (rng.random(T) < 0.25)

    # Operational volumes and active gates
    gates_A = rng.choice([6, 8], size=T, p=[0.25, 0.75])
    gates_B = rng.choice([4, 5], size=T, p=[0.30, 0.70])
    gates_C = rng.choice([5, 6], size=T, p=[0.25, 0.75])

    vol_A = np.maximum(4, np.round(18 + 10 * diurnal + 3 * weather + rng.normal(0, 2.5, T))).astype(int)
    vol_B = np.maximum(4, np.round(12 + 10 * diurnal + 2.5 * weather + rng.normal(0, 3.0, T))).astype(int)
    vol_C = np.maximum(4, np.round(15 + 9 * diurnal + 2.5 * weather + rng.normal(0, 2.5, T))).astype(int)

    load_A = vol_A / gates_A
    load_B = vol_B / gates_B
    load_C = vol_C / gates_C

    load_A_norm = (load_A - load_A.mean()) / load_A.std()
    load_B_norm = (load_B - load_B.mean()) / load_B.std()
    load_C_norm = (load_C - load_C.mean()) / load_C.std()

    yor_A = np.clip(55 + 10 * diurnal + rng.normal(0, 3.5, T), 30, 95)
    yor_B = np.clip(50 + 9 * diurnal + rng.normal(0, 3.5, T), 25, 92)
    yor_C = np.clip(52 + 9 * diurnal + rng.normal(0, 3.5, T), 28, 93)

    # High-regime indicator at B (top 25% of load_B learned on training split)
    thresh_B = np.quantile(load_B[: int(0.75 * T)], 0.75)
    R_B = (load_B >= thresh_B).astype(int)

    xA = np.zeros(T)
    xB = np.zeros(T)
    xC = np.zeros(T)

    # Episodic congestion shocks at A and C (low AR carryover so lag localization is sharp)
    shocks_A = rng.choice([0.0, 2.0, 3.4], size=T, p=[0.84, 0.10, 0.06])
    shocks_C = rng.choice([0.0, 1.8, 3.0], size=T, p=[0.85, 0.10, 0.05])

    for t in range(2, T):
        xA[t] = np.maximum(
            0.0,
            0.15 * xA[t - 1]
            + 0.18 * np.maximum(0, load_A_norm[t])
            + 0.15 * weather[t]
            + shocks_A[t]
            + rng.normal(0, 0.15),
        )
        # Regime-gated spillover from xA[t-2] -> xB[t]
        # At prediction time t (predicting t+1), xA[(t+1)-2] = xA[t-1] -> strictly Lag 1h!
        spill_weight = (0.10 + 0.85 * R_B[t - 1]) if spillover else 0.0
        xB[t] = np.maximum(
            0.0,
            0.35 * xB[t - 1]
            + 0.22 * np.maximum(0, load_B_norm[t])
            + 0.15 * weather[t]
            + spill_weight * xA[t - 2]
            + rng.normal(0, 0.15),
        )
        # Independent terminal C (NO spillover to B)
        xC[t] = np.maximum(
            0.0,
            0.20 * xC[t - 1]
            + 0.18 * np.maximum(0, load_C_norm[t])
            + 0.15 * weather[t]
            + shocks_C[t]
            + rng.normal(0, 0.15),
        )

    def _sim_trucks(x_state, vols, base_min, slope_min, sigma_log):
        records = []
        for t in range(T):
            n = int(vols[t])
            g_in = t + rng.uniform(0, 1, size=n)
            mean_ttt = base_min + slope_min * x_state[t]
            mu_log = np.log(mean_ttt) - 0.5 * sigma_log ** 2
            ttt_min = rng.lognormal(mu_log, sigma_log, size=n)
            g_out = g_in + ttt_min / 60.0
            for gi, go, dur in zip(g_in, g_out, ttt_min):
                records.append((t, gi, go, dur))
        return pd.DataFrame(records, columns=["cohort_hr", "gate_in", "gate_out", "ttt_min"])

    dfA = _sim_trucks(xA, vol_A, base_min=45.0, slope_min=55.0, sigma_log=0.35)
    dfB = _sim_trucks(xB, vol_B, base_min=28.0, slope_min=24.0, sigma_log=0.28)
    dfC = _sim_trucks(xC, vol_C, base_min=38.0, slope_min=24.0, sigma_log=0.28)

    ops_df = pd.DataFrame({
        "hour": hour_of_day,
        "weather": weather,
        "A_vol": vol_A, "A_gates": gates_A, "A_load": load_A, "A_yor": yor_A,
        "B_vol": vol_B, "B_gates": gates_B, "B_load": load_B, "B_yor": yor_B, "B_regime": R_B,
        "C_vol": vol_C, "C_gates": gates_C, "C_load": load_C, "C_yor": yor_C,
    })

    return dfA, dfB, dfC, ops_df
