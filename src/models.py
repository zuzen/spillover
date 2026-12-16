import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


class UnrestrictedGBDT:
    """Single-stage end-to-end HistGradientBoostingRegressor with MAE loss."""

    def __init__(self, max_depth: int = 4, max_iter: int = 150, learning_rate: float = 0.05, seed: int = 42):
        self.model = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_depth=max_depth,
            max_iter=max_iter,
            learning_rate=learning_rate,
            random_state=seed,
        )

    def fit(self, X_base: pd.DataFrame, X_src: pd.DataFrame | None, regime: pd.Series, y: pd.Series):
        X = X_base if (X_src is None or X_src.shape[1] == 0) else pd.concat([X_base, X_src], axis=1)
        self.model.fit(X, y)
        return self

    def predict(self, X_base: pd.DataFrame, X_src: pd.DataFrame | None, regime: pd.Series) -> np.ndarray:
        X = X_base if (X_src is None or X_src.shape[1] == 0) else pd.concat([X_base, X_src], axis=1)
        return np.maximum(0.0, self.model.predict(X))


class TwoStageRegimeGBDT:
    """
    Two-stage structured model from Proposal Subbab 3.7:
      Stage 1: b_{j,h}(B_j(t)) predicts baseline TTT from operational signals, local congestion, & context.
      Stage 2: g_{j,h,S}(R_j(t), {H_i^c(t): i in S}) corrects chronological out-of-fold residuals
               conditioned on target operating regime R_j(t).
    """

    def __init__(
        self,
        stage1_depth: int = 4,
        stage2_depth: int = 3,
        max_iter: int = 150,
        learning_rate: float = 0.05,
        n_oof_blocks: int = 5,
        seed: int = 42,
    ):
        self.stage1_depth = stage1_depth
        self.stage2_depth = stage2_depth
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.n_oof_blocks = n_oof_blocks
        self.seed = seed
        self.stage1_model = None
        self.stage2_models = {}  # regime_val -> model

    def _make_stage1(self):
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            max_depth=self.stage1_depth,
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            random_state=self.seed,
        )

    def _make_stage2(self, offset: int = 0):
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            max_depth=self.stage2_depth,
            max_iter=max(80, self.max_iter // 2),
            learning_rate=self.learning_rate,
            random_state=self.seed + offset,
        )

    def fit(self, X_base: pd.DataFrame, X_src: pd.DataFrame | None, regime: pd.Series, y: pd.Series):
        n = len(y)
        # 1. Chronological expanding-window out-of-fold residual generation
        block_size = n // (self.n_oof_blocks + 1)
        oof_pred = np.full(n, np.nan)

        for k in range(1, self.n_oof_blocks + 1):
            tr_end = k * block_size
            val_end = (k + 1) * block_size if k < self.n_oof_blocks else n
            m1 = self._make_stage1()
            m1.fit(X_base.iloc[:tr_end], y.iloc[:tr_end])
            oof_pred[tr_end:val_end] = m1.predict(X_base.iloc[tr_end:val_end])

        valid_oof = ~np.isnan(oof_pred)
        residuals = y.values[valid_oof] - oof_pred[valid_oof]
        reg_oof = regime.values[valid_oof]

        # 2. Refit Stage 1 on full training set
        self.stage1_model = self._make_stage1()
        self.stage1_model.fit(X_base, y)

        # 3. Fit regime-conditioned Stage 2 residual correction on chronological OOF residuals
        self.stage2_models = {}
        if X_src is not None and X_src.shape[1] > 0:
            X_src_oof = X_src.iloc[valid_oof]
            for r_val in [0, 1]:
                mask_r = reg_oof == r_val
                if mask_r.sum() >= 20:
                    m2 = self._make_stage2(offset=r_val + 1)
                    m2.fit(X_src_oof.iloc[mask_r], residuals[mask_r])
                    self.stage2_models[r_val] = m2
                else:
                    self.stage2_models[r_val] = float(np.median(residuals[mask_r])) if mask_r.any() else 0.0
        else:
            # S = empty calibration g_empty(R)
            for r_val in [0, 1]:
                mask_r = reg_oof == r_val
                self.stage2_models[r_val] = float(np.median(residuals[mask_r])) if mask_r.any() else 0.0

        return self

    def predict(self, X_base: pd.DataFrame, X_src: pd.DataFrame | None, regime: pd.Series) -> np.ndarray:
        base_pred = self.stage1_model.predict(X_base)
        corr = np.zeros(len(X_base))
        reg_vals = regime.values

        for r_val in [0, 1]:
            mask_r = reg_vals == r_val
            if not np.any(mask_r):
                continue
            m2 = self.stage2_models.get(r_val, 0.0)
            if isinstance(m2, float):
                corr[mask_r] = m2
            else:
                corr[mask_r] = m2.predict(X_src.iloc[mask_r])

        return np.maximum(0.0, base_pred + corr)
