"""Baselines the conformal engine must beat on uncertainty quality."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

from .conformal import SECTOR_IDX
from .data import FEATURES


class GaussianBaseline:
    """Point = GBM mean; interval = mean +/- z * homoskedastic residual std (the 'textbook' answer)."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, train, cal):
        self.m = HistGradientBoostingRegressor(max_iter=220, learning_rate=0.06, max_leaf_nodes=15,
                                               min_samples_leaf=30, l2_regularization=1.0,
                                               categorical_features=[SECTOR_IDX], random_state=self.seed)
        self.m.fit(train[FEATURES].to_numpy(), train["spread_bps"].to_numpy())
        self.sigma = float(np.std(cal["spread_bps"].to_numpy() - self.m.predict(cal[FEATURES].to_numpy())))
        return self

    def predict(self, df, alphas=(0.1, 0.2, 0.5)):
        mu = self.m.predict(df[FEATURES].to_numpy())
        return {"point": mu, "alpha": {a: {"lo": mu - norm.ppf(1 - a / 2) * self.sigma,
                                           "hi": mu + norm.ppf(1 - a / 2) * self.sigma} for a in alphas}}


class MatrixBaseline:
    """Desk-style matrix pricing: median spread by (rating, tenor bucket); empirical residual quantiles."""

    BINS = [0, 1.5, 3, 5, 7, 10.1]

    def fit(self, train, cal):
        key = self._key(train)
        self.med = train.groupby(key)["spread_bps"].median()
        self.fallback = float(train["spread_bps"].median())
        res = cal["spread_bps"].to_numpy() - self._point(cal)
        self.res = res
        return self

    def _key(self, df):
        return df["rating_score"].astype(str) + "_" + pd.cut(df["tenor_years"], self.BINS, labels=False).astype(str)

    def _point(self, df):
        return self._key(df).map(self.med).fillna(self.fallback).to_numpy()

    def predict(self, df, alphas=(0.1, 0.2, 0.5)):
        p = self._point(df)
        return {"point": p, "alpha": {a: {"lo": p + np.quantile(self.res, a / 2),
                                          "hi": p + np.quantile(self.res, 1 - a / 2)} for a in alphas}}
