import numpy as np
from source.dataset.generator import generate_bonds, bond_price, ShiftConfig
from source.dataset.splitter import split_data
from source.estimators.baseline_model import RatingMeanBaseline
from source.estimators.quantile_model import QuantileSpreadModel
from source.calibrator.conformal import CQR
from source.calibrator.drift_monitor import DriftMonitor
from source.calibrator.mondrian_cqr import MondrianCQR


def spread_to_price(df, spread_bps):
    y = df["curve_yield"].to_numpy() + np.asarray(spread_bps) / 1e4
    return bond_price(y, df["coupon"].to_numpy(), df["tenor"].to_numpy())


def _evaluate(df, lo, mid, hi):
    y, p = df["spread_bps"].to_numpy(), df["price"].to_numpy()
    # Price falls as yield rises, so the UPPER spread bound gives the LOWER price.
    p_lo, p_hi = spread_to_price(df, hi), spread_to_price(df, lo)
    return {
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
        "price_coverage": float(np.mean((p >= p_lo) & (p <= p_hi))),
        "mean_width_bps": float(np.mean(hi - lo)),
        "mae_bps": float(np.mean(np.abs(y - mid))),
    }


def run_pipeline(n=20000, seed=42, miscoverage=0.1, mondrian=True):
    df = generate_bonds(n, seed)
    train, cal, test = split_data(df, seed)

    baseline = RatingMeanBaseline().fit(train)
    model = QuantileSpreadModel(miscoverage, seed).fit(train)

    lo_c, _, hi_c = model.predict(cal)
    y_c = cal["spread_bps"].to_numpy()
    cqr = CQR(miscoverage).fit(lo_c, hi_c, y_c)
    mond = MondrianCQR(miscoverage).fit(lo_c, hi_c, y_c, cal["rating"].to_numpy())

    def interval(d):
        lo, mid, hi = model.predict(d)
        if mondrian:
            lo, hi = mond.predict(lo, hi, d["rating"].to_numpy())
        else:
            lo, hi = cqr.predict(lo, hi)
        lo = np.maximum(lo, 0.0)          
        return lo, np.clip(mid, lo, hi), hi

    res = {}
    t = _evaluate(test, *interval(test))
    res["test_coverage"] = t["coverage"]
    res["test_price_coverage"] = t["price_coverage"]
    res["test_mean_width_bps"] = t["mean_width_bps"]
    res["test_mae_bps"] = t["mae_bps"]
    res["baseline_mae_bps"] = float(np.mean(np.abs(test["spread_bps"].to_numpy() - baseline.predict(test))))

    lo_r, _, hi_r = model.predict(test)
    y_t = test["spread_bps"].to_numpy()
    res["raw_coverage_uncalibrated"] = float(np.mean((y_t >= lo_r) & (y_t <= hi_r)))
    res["conformal_q_bps"] = float(cqr.q_)

    oos = generate_bonds(5000, seed + 1)                                   # fresh seed
    res["oos_coverage"] = _evaluate(oos, *interval(oos))["coverage"]

    shifted = generate_bonds(5000, seed + 1000, ShiftConfig(spread_mult=1.5, noise_mult=1.5))
    s = _evaluate(shifted, *interval(shifted))
    res["shift_coverage"] = s["coverage"]
    res["shift_mean_width_bps"] = s["mean_width_bps"]

    # Regime-shift response: monitor the first 300 observed trades, then recalibrate
    recent, rest = shifted.iloc[:300], shifted.iloc[300:]
    lo_m, _, hi_m = interval(recent)
    drift_shift = DriftMonitor(miscoverage).check(lo_m, hi_m, recent["spread_bps"].to_numpy())
    res["drift_detected_shift"] = float(drift_shift["drift"])
    res["drift_p_value_shift"] = drift_shift["p_value"]

    calm = oos.iloc[:300]                                   # false-alarm check
    lo_n, _, hi_n = interval(calm)
    drift_calm = DriftMonitor(miscoverage).check(lo_n, hi_n, calm["spread_bps"].to_numpy())
    res["drift_detected_in_dist"] = float(drift_calm["drift"])

    lo_a, _, hi_a = model.predict(recent)
    cqr_new = CQR(miscoverage).fit(lo_a, hi_a, recent["spread_bps"].to_numpy())
    lo_b, _, hi_b = model.predict(rest)
    lo_b, hi_b = cqr_new.predict(lo_b, hi_b)
    lo_b = np.maximum(lo_b, 0.0)
    y_b = rest["spread_bps"].to_numpy()
    res["shift_recal_coverage"] = float(np.mean((y_b >= lo_b) & (y_b <= hi_b)))
    res["shift_recal_width_bps"] = float(np.mean(hi_b - lo_b))
    return res