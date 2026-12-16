import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dgp import simulate_multiterminal_system
from src.features import build_terminal_panel, make_lagged
from src.models import UnrestrictedGBDT, TwoStageRegimeGBDT


def evaluate_model_family(
    model_cls,
    model_kwargs: dict,
    X_loc: pd.DataFrame,
    X_base: pd.DataFrame,
    X_src_A: pd.DataFrame,
    X_src_C: pd.DataFrame,
    regime: pd.Series,
    y: pd.Series,
    split_frac: float = 0.75,
):
    n_train = int(len(y) * split_frac)
    y_tr, y_te = y.iloc[:n_train], y.iloc[n_train:]
    reg_tr, reg_te = regime.iloc[:n_train], regime.iloc[n_train:]

    X_src_AC = pd.concat([X_src_A, X_src_C], axis=1)

    # Fit configurations:
    # S = empty (Operational + local congestion only)
    m_empty = model_cls(**model_kwargs).fit(X_base.iloc[:n_train], None, reg_tr, y_tr)
    pred_empty = m_empty.predict(X_base.iloc[n_train:], None, reg_te)

    # S = {C} (for conditional D_{A->B})
    m_C = model_cls(**model_kwargs).fit(X_base.iloc[:n_train], X_src_C.iloc[:n_train], reg_tr, y_tr)
    pred_C = m_C.predict(X_base.iloc[n_train:], X_src_C.iloc[n_train:], reg_te)

    # S = {A} (for conditional D_{C->B} null check)
    m_A = model_cls(**model_kwargs).fit(X_base.iloc[:n_train], X_src_A.iloc[:n_train], reg_tr, y_tr)
    pred_A = m_A.predict(X_base.iloc[n_train:], X_src_A.iloc[n_train:], reg_te)

    # S = {A, C}
    m_AC = model_cls(**model_kwargs).fit(X_base.iloc[:n_train], X_src_AC.iloc[:n_train], reg_tr, y_tr)
    pred_AC = m_AC.predict(X_base.iloc[n_train:], X_src_AC.iloc[n_train:], reg_te)

    def metrics_on_mask(mask):
        yt = y_te[mask]
        mae_empty = mean_absolute_error(yt, pred_empty[mask])
        mae_AC = mean_absolute_error(yt, pred_AC[mask])
        d_ab = mean_absolute_error(yt, pred_C[mask]) - mae_AC
        d_cb = mean_absolute_error(yt, pred_A[mask]) - mae_AC
        return mae_empty, mae_AC, d_ab, d_cb

    all_mask = np.ones(len(y_te), dtype=bool)
    norm_mask = (reg_te.values == 0)
    high_mask = (reg_te.values == 1)

    return {
        "Overall": metrics_on_mask(all_mask),
        "Normal (R=0)": metrics_on_mask(norm_mask),
        "High (R=1)": metrics_on_mask(high_mask),
    }


def main():
    T = 1600
    dfA, dfB, dfC, ops_df = simulate_multiterminal_system(T=T, seed=42)
    panel = pd.concat([
        ops_df,
        build_terminal_panel(dfA, "A", T),
        build_terminal_panel(dfB, "B", T),
        build_terminal_panel(dfC, "C", T),
    ], axis=1)

    lags = (0, 1, 2, 3)
    # Using Survival-Adjusted + In-Progress features + Operational signals
    ops_cols = ["weather", "A_load", "A_yor", "B_load", "B_yor", "B_regime", "C_load", "C_yor"]
    local_cong_cols = ["B_gout", "B_inprog_mean", "B_inprog_p90", "B_inprog_cnt", "B_surv"]
    src_A_cols = ["A_gout", "A_inprog_mean", "A_inprog_p90", "A_inprog_cnt", "A_surv"]
    src_C_cols = ["C_gout", "C_inprog_mean", "C_inprog_p90", "C_inprog_cnt", "C_surv"]

    y = panel["B_oracle"].shift(-1)
    X_loc = make_lagged(panel, ["weather", "B_load", "B_yor", "B_regime"] + local_cong_cols, lags)
    X_base = make_lagged(panel, ops_cols + local_cong_cols, lags)
    X_src_A = make_lagged(panel, src_A_cols, lags)
    X_src_C = make_lagged(panel, src_C_cols, lags)
    regime = panel["B_regime"]

    valid = y.notna() & X_base.notna().all(axis=1) & X_src_A.notna().all(axis=1) & X_src_C.notna().all(axis=1)
    y, X_loc, X_base, X_src_A, X_src_C, regime = (
        y[valid], X_loc[valid], X_base[valid], X_src_A[valid], X_src_C[valid], regime[valid]
    )

    # Local-only baseline
    n_train = int(len(y) * 0.75)
    m_loc = UnrestrictedGBDT(max_depth=4, max_iter=150, seed=42).fit(
        X_loc.iloc[:n_train], None, regime.iloc[:n_train], y.iloc[:n_train]
    )
    pred_loc = m_loc.predict(X_loc.iloc[n_train:], None, regime.iloc[n_train:])
    mae_loc_all = mean_absolute_error(y.iloc[n_train:], pred_loc)

    models_to_test = [
        ("Unrestricted GBDT (End-to-End)", UnrestrictedGBDT, {"max_depth": 4, "max_iter": 150, "seed": 42}),
        ("Two-Stage Regime GBDT (Tuned Stage-1)", TwoStageRegimeGBDT, {"stage1_depth": 4, "stage2_depth": 3, "max_iter": 150, "seed": 42}),
        ("Two-Stage Regime GBDT (Underfit Stage-1 Stress Test)", TwoStageRegimeGBDT, {"stage1_depth": 1, "stage2_depth": 3, "max_iter": 40, "seed": 42}),
    ]

    print("=== EXPERIMENT 3: TWO-STAGE REGIME GBDT VS UNRESTRICTED GBDT ===")
    print(f"Local-Only Model MAE (Overall): {mae_loc_all:.2f} min\n")

    summary_rows = []
    for label, cls, kwargs in models_to_test:
        res = evaluate_model_family(cls, kwargs, X_loc, X_base, X_src_A, X_src_C, regime, y)
        for reg_name, (mae_e, mae_ac, d_ab, d_cb) in res.items():
            summary_rows.append({
                "Model": label,
                "Rezim": reg_name,
                "MAE (S=empty)": round(mae_e, 2),
                "MAE (S={A,C})": round(mae_ac, 2),
                "D (A->B) [True]": round(d_ab, 2),
                "D (C->B) [Null]": round(d_cb, 2),
            })

    df_res = pd.DataFrame(summary_rows)
    print(df_res.to_string(index=False))

    # Plot comparison across regimes for the two main models
    os.makedirs("results", exist_ok=True)
    main_df = df_res[df_res["Model"] != "Two-Stage Regime GBDT (Underfit Stage-1 Stress Test)"]
    regimes = ["Overall", "Normal (R=0)", "High (R=1)"]
    x = np.arange(len(regimes))
    w = 0.28

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=130)

    for idx, m_name in enumerate(["Unrestricted GBDT (End-to-End)", "Two-Stage Regime GBDT (Tuned Stage-1)"]):
        sub = main_df[main_df["Model"] == m_name].set_index("Rezim").loc[regimes]
        ax1.bar(x + (idx - 0.5) * w, sub["D (A->B) [True]"], width=w, label=m_name)
        ax2.bar(x + (idx - 0.5) * w, sub["D (C->B) [Null]"], width=w, label=m_name)

    for ax, title, ylabel in [
        (ax1, "Pemulihan True Spillover D(A->B) per Rezim", "Pengurangan MAE (menit)"),
        (ax2, "Kontrol False Positive D(C->B) [Null] per Rezim", "Pengurangan MAE (menit)"),
    ]:
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, fontsize=9.5)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("results/exp3_twostage_vs_unrestricted.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
