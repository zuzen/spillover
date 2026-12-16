import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dgp import simulate_multiterminal_system
from src.features import build_terminal_panel, make_lagged
from src.models import UnrestrictedGBDT


def lag_ablation_profile(panel: pd.DataFrame, target_col: str, local_cols: list, source_cols: list, lags=(0, 1, 2, 3)):
    """
    Compute lag-group ablation contrast D_{A->B, l} = L(-l) - L(all lags)
    for each candidate lag l in {0, 1, 2, 3}.
    True DGP has spillover strictly at lag l = 1 (i.e., A(t-1) -> B(t)).
    """
    y = panel[target_col].shift(-1)
    X_local = make_lagged(panel, local_cols, lags)
    X_src_all = make_lagged(panel, source_cols, lags)
    dummy_reg = pd.Series(0, index=panel.index)

    valid = y.notna() & X_local.notna().all(axis=1) & X_src_all.notna().all(axis=1)
    y = y[valid]
    X_local = X_local[valid]
    X_src_all = X_src_all[valid]
    dummy_reg = dummy_reg[valid]

    n_train = int(len(y) * 0.75)
    y_tr, y_te = y.iloc[:n_train], y.iloc[n_train:]

    m_all = UnrestrictedGBDT(max_depth=4, max_iter=150, seed=42)
    m_all.fit(X_local.iloc[:n_train], X_src_all.iloc[:n_train], dummy_reg.iloc[:n_train], y_tr)
    mae_all = mean_absolute_error(y_te, m_all.predict(X_local.iloc[n_train:], X_src_all.iloc[n_train:], dummy_reg.iloc[n_train:]))

    contrasts = {}
    for l in lags:
        keep_lags = [k for k in lags if k != l]
        X_src_minus = make_lagged(panel, source_cols, keep_lags).loc[valid]
        m_minus = UnrestrictedGBDT(max_depth=4, max_iter=150, seed=42)
        m_minus.fit(X_local.iloc[:n_train], X_src_minus.iloc[:n_train], dummy_reg.iloc[:n_train], y_tr)
        mae_minus = mean_absolute_error(
            y_te, m_minus.predict(X_local.iloc[n_train:], X_src_minus.iloc[n_train:], dummy_reg.iloc[n_train:])
        )
        contrasts[f"Lag {l}h"] = round(mae_minus - mae_all, 3)

    return contrasts


def main():
    T = 1600
    dfA, dfB, dfC, ops_df = simulate_multiterminal_system(T=T, seed=42)
    panel = pd.concat([
        ops_df,
        build_terminal_panel(dfA, "A", T),
        build_terminal_panel(dfB, "B", T),
        build_terminal_panel(dfC, "C", T),
    ], axis=1)

    reprs = {
        "1. Oracle (True Lag = 1h)": {"A": ["A_oracle"], "B": ["B_oracle"]},
        "2. Gate-Out Only": {"A": ["A_gout"], "B": ["B_gout"]},
        "3. Proposal (Gate-Out + In-Progress)": {
            "A": ["A_gout", "A_inprog_mean", "A_inprog_p90", "A_inprog_cnt"],
            "B": ["B_gout", "B_inprog_mean", "B_inprog_p90", "B_inprog_cnt"],
        },
        "4. Survival-Adjusted Nowcast": {
            "A": ["A_gout", "A_inprog_mean", "A_inprog_p90", "A_inprog_cnt", "A_surv"],
            "B": ["B_gout", "B_inprog_mean", "B_inprog_p90", "B_inprog_cnt", "B_surv"],
        },
    }

    print("=== EXPERIMENT 2: LAG IDENTIFICATION / ABLATION (TRUE SPILLOVER AT LAG 1h) ===")
    rows = []
    for name, cols in reprs.items():
        prof = lag_ablation_profile(panel, "B_oracle", cols["B"] + ["B_regime"], cols["A"])
        best_lag = max(prof, key=prof.get)
        rows.append({"Metode": name, **prof, "Lag Terdeteksi": best_lag})

    df_lag = pd.DataFrame(rows)
    print(df_lag.to_string(index=False))

    os.makedirs("results", exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=130)
    lag_cols = ["Lag 0h", "Lag 1h", "Lag 2h", "Lag 3h"]
    x = np.arange(len(lag_cols))
    w = 0.20
    colors = ["#2ca02c", "#d62728", "#ff7f0e", "#1f77b4"]
    for idx, (_, row) in enumerate(df_lag.iterrows()):
        vals = [row[c] for c in lag_cols]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=row["Metode"], color=colors[idx])

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(lag_cols, fontsize=10)
    ax.set_ylabel("Kontras Ablasi Lag D_{A->B, l} (menit)")
    ax.set_title("Eksperimen 2: Distorsi Identifikasi Lag Akibat Observasi TTT Tertunda (Ground Truth = Lag 1h)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("results/exp2_lag_ablation.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
