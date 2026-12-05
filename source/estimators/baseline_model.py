class RatingMeanBaseline:
    """Predicts the mean spread of the bond's rating bucket."""

    def fit(self, df):
        self.means_ = df.groupby("rating")["spread_bps"].mean()
        self.global_mean_ = float(df["spread_bps"].mean())
        return self

    def predict(self, df):
        return df["rating"].map(self.means_).fillna(self.global_mean_).to_numpy(dtype=float)