import numpy as np
from source.dataset.generator import generate_bonds, RATINGS
from source.dataset.splitter import split_data
from source.estimators.quantile_model import QuantileSpreadModel
from source.calibrator.conformal import CQR
from source.calibrator.mondrian_cqr import MondrianCQR


def per_rating_coverage(n=20000, seed=42, miscoverage=0.1):
    df = generate_bonds(n, seed)
    train, cal, test = split_data(df, seed)
    model = QuantileSpreadModel(miscoverage, seed).fit(train)

    lo_c, _, hi_c = model.predict(cal)
    y_c = cal["spread_bps"].to_numpy()
    glob = CQR(miscoverage).fit(lo_c, hi_c, y_c)
    mond = MondrianCQR(miscoverage).fit(lo_c, hi_c, y_c, cal["rating"].to_numpy())

    lo_t, _, hi_t = model.predict(test)
    y_t = test["spread_bps"].to_numpy()
    r_t = test["rating"].to_numpy()
    g_lo, g_hi = glob.predict(lo_t, hi_t)
    m_lo, m_hi = mond.predict(lo_t, hi_t, r_t)

    out = {}
    for r in sorted(np.unique(r_t)):
        mk = r_t == r
        out[RATINGS[int(r)]] = {
            "n": int(mk.sum()),
            "global": float(np.mean((y_t[mk] >= g_lo[mk]) & (y_t[mk] <= g_hi[mk]))),
            "mondrian": float(np.mean((y_t[mk] >= m_lo[mk]) & (y_t[mk] <= m_hi[mk]))),
        }
    return out


if __name__ == "__main__":
    print(f"{'rating':<8}{'n':>6}{'global':>10}{'mondrian':>10}")
    for k, v in per_rating_coverage().items():
        print(f"{k:<8}{v['n']:>6}{v['global']:>10.3f}{v['mondrian']:>10.3f}")