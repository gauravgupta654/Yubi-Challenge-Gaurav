import numpy as np
import pandas as pd
from source.dataset.generator import generate_bonds, bond_price, ShiftConfig


def test_deterministic_same_seed():
    pd.testing.assert_frame_equal(generate_bonds(500, 7), generate_bonds(500, 7))


def test_different_seed_differs():
    assert not generate_bonds(500, 1).equals(generate_bonds(500, 2))


def test_prices_positive_and_finite():
    df = generate_bonds(5000, 0)
    assert np.isfinite(df.price).all() and (df.price > 0).all()


def test_zero_coupon_price_closed_form():
    p = bond_price(0.05, 0.0, 10.0)
    assert abs(p - 100 / 1.05 ** 10) < 1e-9


def test_par_bond_prices_near_par():
    assert abs(bond_price(0.05, 0.05, 5.0) - 100.0) < 1e-9


def test_price_decreases_with_yield():
    assert bond_price(0.06, 0.05, 7.5) < bond_price(0.05, 0.05, 7.5)


def test_shift_widens_spreads():
    base = generate_bonds(5000, 3).spread_bps.mean()
    shifted = generate_bonds(5000, 3, ShiftConfig(spread_mult=1.5)).spread_bps.mean()
    assert shifted > base * 1.3