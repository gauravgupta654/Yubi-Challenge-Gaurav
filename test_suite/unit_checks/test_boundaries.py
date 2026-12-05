import numpy as np
import pandas as pd
import pytest

from source.calibrator.conformal import conformal_quantile
from source.calibrator.mondrian_cqr import MondrianCQR
from source.dataset.generator import generate_bonds, bond_price
from source.dataset.splitter import split_data
from source.estimators.quantile_model import QuantileSpreadModel


@pytest.fixture(scope="module")
def fitted():
    train, _, test = split_data(generate_bonds(4000, 11), 11)
    return QuantileSpreadModel(seed=11).fit(train), test


def test_empty_calibration_set_raises():
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), 0.1)


def test_tenor_zero_price_is_face_value():
    assert bond_price(0.05, 0.05, 0.0) == pytest.approx(100.0)


def test_tenor_near_zero_price_finite_and_positive():
    p = bond_price(0.05, 0.05, 0.01)
    assert np.isfinite(p) and p > 0


def test_missing_features_still_give_valid_intervals(fitted):
    model, test = fitted
    bad = test.copy()
    bad.loc[bad.index[::10], "stale_days"] = np.nan
    bad.loc[bad.index[::7], "log_size"] = np.nan
    lo, mid, hi = model.predict(bad)
    assert np.isfinite(lo).all() and np.isfinite(mid).all() and np.isfinite(hi).all()
    assert (lo <= mid).all() and (mid <= hi).all()


def test_duplicate_instruments_get_identical_output(fitted):
    model, test = fitted
    dup = pd.concat([test.iloc[:40], test.iloc[:40]], ignore_index=True)
    lo, _, hi = model.predict(dup)
    assert np.array_equal(lo[:40], lo[40:]) and np.array_equal(hi[:40], hi[40:])


def test_extreme_tenor_and_staleness_stay_ordered(fitted):
    model, test = fitted
    ext = test.iloc[:200].copy()
    ext["tenor"] = np.where(np.arange(200) % 2 == 0, 0.01, 100.0)
    ext["stale_days"] = 1e6
    lo, _, hi = model.predict(ext)
    assert np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all()


def test_mondrian_small_group_falls_back_to_pooled_quantile():
    rng = np.random.default_rng(0)
    y = rng.normal(size=203)
    lo = y - 1.0 + rng.normal(scale=0.2, size=203)
    hi = y + 1.0
    groups = np.array([0] * 200 + [1] * 3)
    m = MondrianCQR(0.1, min_n=100).fit(lo, hi, y, groups)
    assert m.q_[1] == m.global_q_                      
    _, hi_new = m.predict(np.zeros(2), np.ones(2), np.array([0, 99]))
    assert hi_new[1] - 1.0 == pytest.approx(m.global_q_)   