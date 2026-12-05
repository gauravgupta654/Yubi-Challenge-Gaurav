import numpy as np


def split_data(df, seed, frac_train=0.6, frac_cal=0.2):
    """Disjoint train / calibration / test split. The calibration set is never
    used for model fitting; that is what makes the conformal guarantee valid."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_train = int(len(df) * frac_train)
    n_cal = int(len(df) * frac_cal)
    train = df.iloc[idx[:n_train]].reset_index(drop=True)
    cal = df.iloc[idx[n_train:n_train + n_cal]].reset_index(drop=True)
    test = df.iloc[idx[n_train + n_cal:]].reset_index(drop=True)
    return train, cal, test