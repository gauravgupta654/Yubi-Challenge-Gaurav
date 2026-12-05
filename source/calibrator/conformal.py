import math
import numpy as np


def conformal_quantile(scores, miscoverage):
    """Finite-sample conformal quantile: the ceil((1-a)(n+1))-th smallest score.
    If that rank exceeds n there are too few points, so return inf (the honest
    answer) rather than silently under-covering."""
    n = len(scores)
    if n == 0:
        raise ValueError("empty calibration set")
    k = math.ceil(round((1 - miscoverage) * (n + 1), 9))   # round() guards float error
    if k > n:
        return math.inf
    return float(np.sort(scores)[k - 1])


class CQR:
    """Conformalized Quantile Regression (Romano et al., 2019)."""

    def __init__(self, miscoverage=0.1):
        self.miscoverage = miscoverage

    def fit(self, lo, hi, y):
        scores = np.maximum(lo - y, y - hi)
        self.q_ = conformal_quantile(scores, self.miscoverage)
        return self

    def predict(self, lo, hi):
        return lo - self.q_, hi + self.q_