import numpy as np
import pandas as pd


def build_terminal_panel(df: pd.DataFrame, prefix: str, T: int, train_frac: float = 0.75) -> pd.DataFrame:
    """
    Construct hourly congestion representations strictly as-of time t (end of hour t, timestamp = t + 1):
      - oracle: true gate-in cohort mean TTT (upper bound, unavailable in real time for long visits)
      - gout: mean TTT of visits completing gate-out during (t, t+1]
      - inprog_mean / inprog_p90 / inprog_cnt: elapsed duration stats of active trucks at timestamp t+1
      - surv: empirical residual-life survival nowcast E[T | T > e] for incomplete visits in cohort t
    """
    oracle = df.groupby("cohort_hr")["ttt_min"].mean().reindex(range(T)).values

    df = df.copy()
    df["out_hr"] = np.floor(df["gate_out"]).astype(int)
    gate_out_mean = (
        df[df["out_hr"] < T]
        .groupby("out_hr")["ttt_min"]
        .mean()
        .reindex(range(T))
        .ffill()
        .bfill()
        .values
    )

    in_prog_mean = np.zeros(T)
    in_prog_p90 = np.zeros(T)
    in_prog_cnt = np.zeros(T)
    surv_nowcast = np.zeros(T)

    gi_arr = df["gate_in"].values
    go_arr = df["gate_out"].values
    ttt_arr = df["ttt_min"].values
    ch_arr = df["cohort_hr"].values

    train_ttt = np.sort(ttt_arr[ch_arr < int(train_frac * T)])

    def expected_total_given_elapsed(elapsed_min: np.ndarray) -> np.ndarray:
        out = np.empty_like(elapsed_min, dtype=float)
        for idx, e in enumerate(elapsed_min):
            pos = np.searchsorted(train_ttt, e, side="right")
            if pos < len(train_ttt):
                out[idx] = train_ttt[pos:].mean()
            else:
                out[idx] = e + 15.0
        return out

    for t in range(T):
        now = t + 1.0
        active = (gi_arr <= now) & (go_arr > now)
        if np.any(active):
            elapsed = (now - gi_arr[active]) * 60.0
            in_prog_mean[t] = elapsed.mean()
            in_prog_p90[t] = np.percentile(elapsed, 90)
            in_prog_cnt[t] = active.sum()

        coh = ch_arr == t
        if np.any(coh):
            done = coh & (go_arr <= now)
            cens = coh & (go_arr > now)
            vals = []
            if np.any(done):
                vals.append(ttt_arr[done])
            if np.any(cens):
                el_c = (now - gi_arr[cens]) * 60.0
                vals.append(expected_total_given_elapsed(el_c))
            surv_nowcast[t] = np.concatenate(vals).mean()
        else:
            surv_nowcast[t] = gate_out_mean[t]

    return pd.DataFrame({
        f"{prefix}_oracle": oracle,
        f"{prefix}_gout": gate_out_mean,
        f"{prefix}_inprog_mean": in_prog_mean,
        f"{prefix}_inprog_p90": in_prog_p90,
        f"{prefix}_inprog_cnt": in_prog_cnt,
        f"{prefix}_surv": surv_nowcast,
    })


def make_lagged(df: pd.DataFrame, cols: list, lags=(0, 1, 2, 3)) -> pd.DataFrame:
    out = {}
    for c in cols:
        for l in lags:
            out[f"{c}_lag{l}"] = df[c].shift(l)
    return pd.DataFrame(out, index=df.index)
