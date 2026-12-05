"""Seeded synthetic generator for illiquid bonds."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

RATINGS = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
BASE_SPREAD_BPS = np.array([30, 50, 80, 130, 250, 420, 800], dtype=float)
SECTOR_ADJ_BPS = np.array([0, 10, -5, 25, 40], dtype=float)
FEATURES = ["rating", "tenor", "coupon", "sector", "log_size", "stale_days"]


@dataclass(frozen=True)
class ShiftConfig:
    """Distribution-shift knobs. Defaults = in-distribution."""
    rating_probs: tuple = (0.05, 0.10, 0.20, 0.30, 0.20, 0.10, 0.05)
    sector_probs: tuple = (0.30, 0.25, 0.20, 0.15, 0.10)
    spread_mult: float = 1.0
    noise_mult: float = 1.0


def curve_yield(tenor):
    """Reference (risk-free) curve, decimal yield."""
    return 0.03 + 0.02 * (1 - np.exp(-np.asarray(tenor) / 3.0))


def bond_price(y, coupon, tenor, face=100.0):
    """Annual-pay bond price. Cash flows at tenor, tenor-1, ... > 0.
    Stub-period accrual is ignored (documented simplification)."""
    y, coupon, tenor = (np.asarray(a, dtype=float) for a in (y, coupon, tenor))
    price = face / (1 + y) ** tenor
    for k in range(int(np.ceil(tenor.max())) + 1):
        t = tenor - k
        mask = t > 1e-9
        price = price + np.where(mask, coupon * face / (1 + y) ** np.maximum(t, 1e-9), 0.0)
    return price


def generate_bonds(n: int, seed: int, shift: ShiftConfig = ShiftConfig()) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rating = rng.choice(len(RATINGS), size=n, p=shift.rating_probs)
    sector = rng.choice(len(SECTOR_ADJ_BPS), size=n, p=shift.sector_probs)
    tenor = np.round(rng.uniform(0.25, 30.0, size=n), 2)
    log_size = rng.normal(0.0, 1.0, size=n)
    stale_days = np.clip(rng.lognormal(3.0, 1.0, size=n), 1, 365)

    base = BASE_SPREAD_BPS[rating]
    mean_spread = (
        base * (1 + 0.02 * tenor)
        + SECTOR_ADJ_BPS[sector]
        - 12.0 * log_size
        + 0.8 * stale_days ** 0.7
    ) * shift.spread_mult

    sigma = (4.0 + 0.10 * base + 0.6 * np.sqrt(stale_days)) * shift.noise_mult
    noise = sigma * rng.standard_t(df=5, size=n) / np.sqrt(5 / 3)
    spread_bps = np.maximum(mean_spread + noise, 5.0)

    curve = curve_yield(tenor)
    coupon = np.round((curve + base / 1e4 + rng.normal(0, 0.002, n)) / 0.0025) * 0.0025
    coupon = np.maximum(coupon, 0.0)
    zero = rng.random(n) < 0.05
    coupon = np.where(zero, 0.0, coupon)

    y = curve + spread_bps / 1e4
    return pd.DataFrame({
        "rating": rating, "tenor": tenor, "coupon": coupon, "sector": sector,
        "log_size": log_size, "stale_days": stale_days,
        "curve_yield": curve, "spread_bps": spread_bps,
        "yield": y, "price": bond_price(y, coupon, tenor),
    })