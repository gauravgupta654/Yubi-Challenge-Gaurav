import numpy as np
from source.calibrator.conformal import conformal_quantile


class MondrianCQR:
    """CQR with one conformal quantile per group (e.g. rating bucket).
    Groups with fewer than min_n calibration points fall back to the pooled quantile."""

    def __init__(self, miscoverage=0.1, min_n=100):
        self.miscoverage = miscoverage
        self.min_n = min_n

    def fit(self, lo, hi, y, groups):
        scores = np.maximum(lo - y, y - hi)
        groups = np.asarray(groups)
        self.global_q_ = conformal_quantile(scores, self.miscoverage)
        self.q_ = {}
        for g in np.unique(groups):
            s = scores[groups == g]
            self.q_[g] = (conformal_quantile(s, self.miscoverage)
                          if len(s) >= self.min_n else self.global_q_)
        return self

    def predict(self, lo, hi, groups):
        q = np.array([self.q_.get(g, self.global_q_) for g in np.asarray(groups)])
        return lo - q, hi + q