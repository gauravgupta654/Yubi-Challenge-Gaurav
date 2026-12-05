import numpy as np
from scipy.stats import binom


class DriftMonitor:
    """Flags regime shift by testing whether recent observed trades fall outside
    the calibrated intervals more often than the miscoverage level allows."""

    def __init__(self, miscoverage=0.1, alpha_test=1e-3):
        self.miscoverage = miscoverage
        self.alpha_test = alpha_test

    def check(self, lo, hi, y):
        y = np.asarray(y)
        m = len(y)
        misses = int(np.sum((y < lo) | (y > hi)))
        p_value = float(binom.sf(misses - 1, m, self.miscoverage))  # P(X >= misses)
        return {"misses": misses, "n": m, "p_value": p_value,
                "drift": p_value < self.alpha_test}