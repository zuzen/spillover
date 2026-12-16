import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dgp import simulate_multiterminal_system
from src.features import build_terminal_panel, make_lagged
from src.models import UnrestrictedGBDT
from sklearn.metrics import mean_absolute_error


def eval_direction(panel: pd.DataFrame, target_col: str, local_cols: list, source_cols: list, lags=(0, 1, 2, 3)):
    y = panel[target_col].shift(-1)
    X_local = make_lagged(panel, local_cols, lags)
    X_src = make_lagged(panel, source_cols, lags)
    dummy_reg = pd.Series(0, index=panel.index)

    valid = y.notna() & X_local.notna().all(axis=1) & X_src.notna().all(axis=1)
    y, X_local, X_src, dummy_reg = y[valid], X_local[valid], X_src[valid], dummy_reg[valid]

    n_train = int(len(y) * 0.75)
    y_tr, y_te = y.iloc[:n_train], y.iloc[n_train:]

    m_loc = UnrestrictedGBDT(max_depth=4, max_iter=150, seed=42)
    m_loc.fit(X_local.iloc[:n_train], None, dummy_reg.iloc[:n_train], y_tr)
    mae_loc = mean_absolute_error(y_te, m_loc.predict(X_local.iloc[n_train:], None, dummy_reg.iloc[n_train:]))

    m_full = UnrestrictedGBDT(max_depth=4, max_iter=150, seed=42)
    m_full.fit(X_local.iloc[:n_train], X_src.iloc[:n_train], dummy_reg.iloc[:n_train], y_tr)
    mae_full = mean_absolute_error(y_te, m_full.predict(X_local.iloc[n_train:], X_src.iloc[n_train:], dummy_reg.iloc[n_train:]))

    return mae_loc, mae_full, mae_loc - mae_full


def main():
    T = 1600
    dfA, dfB, dfC, ops_df = simulate_multiterminal_system(T=T, seed=42)
    panel = pd.concat([
        ops_df,
        build_terminal_panel(dfA, "A", T),
        build_terminal_panel(dfB, "B", T),
        build_terminal_panel(dfC, "C", T),
    ], axis=1)

    print("=== EXPERIMENT 1: ENDOGENOUS DELAY & REVERSE-DIRECTION ILLUSION ===")
    print(f"Mean TTT (min) -> A: {dfA['ttt_min'].mean():.1f} (p95={dfA['ttt_min'].quantile(0.95):.1f}), "
          f"B: {dfB['ttt_min'].mean():.1f} (p95={dfB['ttt_min'].quantile(0.95):.1f}), "
          f"C: {dfC['ttt_min'].mean():.1f}")
    print(f"Oracle  corr(B_t, A_t+2): {np.corrcoef(panel['B_oracle'][:-2], panel['A_oracle'][2:])[0,1]:.3f}")
    print(f"GateOut corr(B_t, A_t+2): {np.corrcoef(panel['B_gout'][:-2], panel['A_gout'][2:])[0,1]:.3f}\n")

    reprs = {
        "1. Oracle (Upper Bound)": {"A": ["A_oracle"], "B": ["B_oracle"], "C": ["C_oracle"]},
        "2. Gate-Out Only": {"A": ["A_gout"], "B": ["B_gout"], "C": ["C_gout"]},
        "3. Proposal (Gate-Out + In-Progress)": {
            "A": ["A_gout", "A_inprog_mean", "A_inprog_p90", "A_inprog_cnt"],
            "B": ["B_gout", "B_inprog_mean", "B_inprog_p90", "B_inprog_cnt"],
            "C": ["C_gout", "C_inprog_mean", "C_inprog_p90", "C_inprog_cnt"],
        },
        "4. Survival-Adjusted Nowcast": {
            "A": ["A_gout", "A_inprog_mean", "A_inprog_p90", "A_inprog_cnt", "A_surv"],
            "B": ["B_gout", "B_inprog_mean", "B_inprog_p90", "B_inprog_cnt", "B_surv"],
            "C": ["C_gout", "C_inprog_mean", "C_inprog_p90", "C_inprog_cnt", "C_surv"],
        },
    }

    rows = []
    for name, cols in reprs.items():
        loc_ab, _, d_ab = eval_direction(panel, "B_oracle", cols["B"] + ["B_regime"], cols["A"])
        _, _, d_ba = eval_direction(panel, "A_oracle", cols["A"], cols["B"])
        _, _, d_cb = eval_direction(panel, "B_oracle", cols["B"] + ["B_regime"], cols["C"])
        rows.append({
            "Metode": name,
            "MAE Lokal B": round(loc_ab, 2),
            "D (A->B) [True]": round(d_ab, 2),
            "D (B->A) [Null]": round(d_ba, 2),
            "D (C->B) [Null]": round(d_cb, 2),
        })

    res_df = pd.DataFrame(rows)
    print(res_df.to_string(index=False))

    os.makedirs("results", exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=130)
    x = np.arange(len(res_df))
    w = 0.25
    ax.bar(x - w, res_df["D (A->B) [True]"], width=w, label="A -> B (True Spillover)", color="#1f77b4")
    ax.bar(x,     res_df["D (B->A) [Null]"], width=w, label="B -> A (Null / Reverse)", color="#d62728")
    ax.bar(x + w, res_df["D (C->B) [Null]"], width=w, label="C -> B (Null Control)", color="#7f7f7f")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(res_df["Metode"], rotation=12, ha="right", fontsize=9)
    ax.set_ylabel("Pengurangan MAE (menit) - D")
    ax.set_title("Eksperimen 1: Pemulihan Spillover pada Data TTT Tertunda Endogen")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("results/exp1_delayed_ttt_recovery.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
