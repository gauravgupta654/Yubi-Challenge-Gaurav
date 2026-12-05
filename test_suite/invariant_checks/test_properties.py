import math
import numpy as np
from source.calibrator.conformal import conformal_quantile, CQR
from source.dataset.generator import generate_bonds
from source.dataset.splitter import split_data
from source.estimators.quantile_model import QuantileSpreadModel
from source.workflow import run_pipeline


def test_conformal_rank_exact():
    s = np.arange(1.0, 11.0)                           # n=10, a=0.1 -> k=ceil(9.9)=10
    assert conformal_quantile(s, 0.1) == 10.0
    assert conformal_quantile(np.arange(1.0, 10.0), 0.1) == 9.0   # n=9 -> k=9 exactly


def test_too_few_points_gives_infinite_interval():
    assert math.isinf(conformal_quantile(np.arange(5.0), 0.1))    # k=6 > n=5


def test_nested_intervals():
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    lo, hi = y - 0.5, y + 0.5
    lo = lo + rng.normal(scale=0.3, size=500)
    q90 = CQR(0.10).fit(lo, hi, y).q_
    q95 = CQR(0.05).fit(lo, hi, y).q_
    assert q95 >= q90                                   # 95% interval contains 90%


def test_empirical_coverage_near_target():
    r = run_pipeline(n=20000, seed=0)
    assert abs(r["test_coverage"] - 0.90) < 0.03
    assert abs(r["oos_coverage"] - 0.90) < 0.03


def test_price_coverage_matches_spread_coverage():
    r = run_pipeline(n=8000, seed=1)
    assert abs(r["test_price_coverage"] - r["test_coverage"]) < 0.002


def test_pipeline_deterministic():
    assert run_pipeline(n=4000, seed=5) == run_pipeline(n=4000, seed=5)


def test_quantile_ordering():
    train, _, test = split_data(generate_bonds(4000, 2), 2)
    lo, mid, hi = QuantileSpreadModel(seed=2).fit(train).predict(test)
    assert (lo <= mid).all() and (mid <= hi).all()

def test_drift_detected_and_recalibration_restores_coverage():
    r = run_pipeline(n=20000, seed=0)
    assert r["drift_detected_shift"] == 1.0       
    assert r["drift_detected_in_dist"] == 0.0      
    assert abs(r["shift_recal_coverage"] - 0.90) < 0.05