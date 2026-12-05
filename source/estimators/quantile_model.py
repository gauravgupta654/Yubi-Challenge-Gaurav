import numpy as np
import lightgbm as lgb
from source.dataset.generator import FEATURES


class QuantileSpreadModel:
    """Three LightGBM quantile regressors on spread (bps): lower, median, upper."""

    def __init__(self, miscoverage=0.1, seed=0, n_estimators=300,
                 learning_rate=0.05, num_leaves=15):
        self.miscoverage = miscoverage
        self.seed = seed
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves

    def _make(self, q):
        return lgb.LGBMRegressor(
            objective="quantile", alpha=q,
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            num_leaves=self.num_leaves, min_child_samples=20,
            random_state=self.seed, deterministic=True,
            force_row_wise=True, n_jobs=1, verbose=-1,
        )

    def fit(self, df):
        X, y = df[FEATURES], df["spread_bps"]
        self.lo_ = self._make(self.miscoverage / 2).fit(X, y)
        self.hi_ = self._make(1 - self.miscoverage / 2).fit(X, y)
        self.mid_ = self._make(0.5).fit(X, y)
        return self

    def predict(self, df):
        X = df[FEATURES]
        lo, hi, mid = self.lo_.predict(X), self.hi_.predict(X), self.mid_.predict(X)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)   # fix quantile crossing
        mid = np.clip(mid, lo, hi)
        return lo, mid, hi