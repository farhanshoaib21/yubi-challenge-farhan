"""Conformalised quantile regression (CQR) for spread prediction, three calibration modes:

split     classic split-conformal            (exchangeability)
mondrian  per-liquidity-bucket calibration   (conditional coverage by bucket)
weighted  covariate-shift weighted conformal (Tibshirani et al. 2019): calibration scores
          re-weighted by the density ratio w(x)=p_target(x)/p_calibration(x) so that
          coverage holds on the *illiquid, never-traded* population, not the liquid one.

``ACI`` (Gibbs & Candes 2021) adds online adaptation of the miscoverage level for drift.
All models operate on spread (bps over the G-sec curve); price intervals are obtained by the
monotone map spread -> yield -> price, which preserves coverage exactly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .data import FEATURES

LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
DR_FEATURES = ["rating_score", "tenor_years", "log_issue_size", "log_days_since_trade",
               "n_trades_90d", "bid_ask_bps"]
SECTOR_IDX = FEATURES.index("sector")


def _hgb(q: float, seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_iter=220, learning_rate=0.06, max_leaf_nodes=15,
        min_samples_leaf=30, l2_regularization=1.0, categorical_features=[SECTOR_IDX],
        random_state=seed)


def alpha_levels(alpha: float) -> tuple[float, float]:
    lo, hi = alpha / 2, 1 - alpha / 2
    if lo not in LEVELS or hi not in LEVELS:
        raise ValueError(f"alpha={alpha} unsupported; use one of 0.1, 0.2, 0.5")
    return lo, hi


def split_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected conformal quantile: ceil((n+1)(1-alpha))-th smallest score."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return float(np.sort(scores)[max(k, 1) - 1])


def weighted_quantiles(scores: np.ndarray, w_cal: np.ndarray, w_test: np.ndarray, alpha: float) -> np.ndarray:
    """Per-test-point weighted conformal quantile; mass w_test/(W+w_test) sits at +inf."""
    order = np.argsort(scores)
    s, cum = scores[order], np.cumsum(w_cal[order])
    target = (1 - alpha) * (cum[-1] + w_test)
    idx = np.searchsorted(cum, target, side="left")
    out = np.full(len(w_test), np.inf)
    ok = idx < len(s)
    out[ok] = s[idx[ok]]
    return out


class ConformalValuer:
    def __init__(self, alphas=(0.1, 0.2, 0.5), mode: str = "weighted", seed: int = 0,
                 w_clip: float = 20.0, n_buckets: int = 3):
        if mode not in ("split", "mondrian", "weighted"):
            raise ValueError(mode)
        self.alphas, self.mode, self.seed, self.w_clip, self.n_buckets = tuple(alphas), mode, seed, w_clip, n_buckets
        self.models: dict[float, HistGradientBoostingRegressor] = {}

    # ---- fit ------------------------------------------------------------
    def fit(self, train: pd.DataFrame, cal: pd.DataFrame, target_x: pd.DataFrame | None = None):
        """train/cal need labels (``spread_bps``); target_x is *unlabelled* features of the
        population to be priced (used only by mode='weighted' to estimate the density ratio)."""
        for q in LEVELS:
            self.models[q] = _hgb(q, self.seed).fit(train[FEATURES].to_numpy(), train["spread_bps"].to_numpy())
        self._cal_raw = self._raw(cal)
        self._y_cal = cal["spread_bps"].to_numpy()
        self.scores = {a: self._score(a) for a in self.alphas}
        if self.mode == "mondrian":
            col = train["log_days_since_trade"].to_numpy()
            self.edges = np.quantile(col, np.linspace(0, 1, self.n_buckets + 1)[1:-1])
            self.cal_bucket = np.searchsorted(self.edges, cal["log_days_since_trade"].to_numpy())
        if self.mode == "weighted":
            if target_x is None:
                raise ValueError("weighted mode needs target_x")
            self._fit_density_ratio(cal, target_x)
        return self

    def _raw(self, df: pd.DataFrame) -> dict[float, np.ndarray]:
        X = df[FEATURES].to_numpy()
        raw = np.column_stack([self.models[q].predict(X) for q in LEVELS])
        return {q: c for q, c in zip(LEVELS, np.sort(raw, axis=1).T)}   # fix quantile crossing

    def _score(self, a: float) -> np.ndarray:
        lo, hi = alpha_levels(a)
        return np.maximum(self._cal_raw[lo] - self._y_cal, self._y_cal - self._cal_raw[hi])

    def _fit_density_ratio(self, cal: pd.DataFrame, target_x: pd.DataFrame):
        Xc, Xt = cal[DR_FEATURES].to_numpy(), target_x[DR_FEATURES].to_numpy()
        self._dr = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                                 StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
        self._dr.fit(np.vstack([Xc, Xt]), np.r_[np.zeros(len(Xc)), np.ones(len(Xt))])
        self._prior = len(Xc) / len(Xt)
        self.w_cal = self._weights(cal)

    def _weights(self, df: pd.DataFrame) -> np.ndarray:
        p = np.clip(self._dr.predict_proba(df[DR_FEATURES].to_numpy())[:, 1], 1e-6, 1 - 1e-6)
        return np.clip(p / (1 - p) * self._prior, 1 / self.w_clip, self.w_clip)

    # ---- predict --------------------------------------------------------
    def predict(self, df: pd.DataFrame) -> dict:
        raw = self._raw(df)
        out = {"point": raw[0.5], "alpha": {}}
        if self.mode == "weighted":
            w_t = self._weights(df)
        if self.mode == "mondrian":
            b = np.searchsorted(self.edges, df["log_days_since_trade"].to_numpy())
        for a in self.alphas:
            lo_q, hi_q = alpha_levels(a)
            if self.mode == "split":
                Q = np.full(len(df), split_quantile(self.scores[a], a))
            elif self.mode == "mondrian":
                qb = np.array([split_quantile(self.scores[a][self.cal_bucket == k], a) for k in range(self.n_buckets)])
                Q = qb[b]
            else:
                Q = weighted_quantiles(self.scores[a], self.w_cal, w_t, a)
            lo, hi = raw[lo_q] - Q, raw[hi_q] + Q
            empty = lo > hi                                  # only if Q < -(half width): never covers
            mid = np.where(empty, 0.5 * (raw[lo_q] + raw[hi_q]), 0.0)
            lo, hi = np.where(empty, mid, lo), np.where(empty, mid, hi)
            out["alpha"][a] = {"lo": lo, "hi": hi, "uninformative": ~np.isfinite(Q)}
        return out


class ACI:
    """Adaptive Conformal Inference on a stream: alpha_{t+1} = alpha_t + gamma*(alpha - err_t).

    window=None  : classic ACI on the frozen calibration scores (can only widen -> may go vacuous).
    window=W     : ACI + rolling recalibration: realised scores enter a buffer of the last W
                   observations, so the interval scale tracks the new regime.
    delay=d      : outcomes become known d steps late (trades are reported with a lag).
    """

    def __init__(self, valuer: ConformalValuer, alpha: float = 0.1, gamma: float = 0.02,
                 window: int | None = None, delay: int = 0):
        self.v, self.alpha, self.gamma, self.window, self.delay = valuer, alpha, gamma, window, delay
        self.init_scores = list(np.sort(valuer.scores[alpha]))

    def run(self, stream: pd.DataFrame):
        import bisect
        from collections import deque
        raw = self.v._raw(stream)
        lo_q, hi_q = alpha_levels(self.alpha)
        y = stream["spread_bps"].to_numpy()
        buf, fifo = list(self.init_scores), deque(self.init_scores) if self.window else None
        a_t, T = self.alpha, len(y)
        cover, widths, alphas, pending = np.zeros(T, bool), np.zeros(T), np.zeros(T), deque()
        for t in range(T):
            n = len(buf)
            k = int(np.ceil((n + 1) * (1 - a_t)))
            Q = np.inf if k > n else (-np.inf if k < 1 else buf[k - 1])
            if Q == -np.inf:                                 # alpha_t >= 1 -> empty set (a miss)
                lo, hi, c = 0.0, -1.0, False
            else:
                lo, hi = raw[lo_q][t] - Q, raw[hi_q][t] + Q
                if lo > hi:
                    lo = hi = 0.5 * (lo + hi)
                c = bool(lo <= y[t] <= hi)
            cover[t], widths[t], alphas[t] = c, (min(hi - lo, 1e4) if Q != -np.inf else 0.0), a_t
            pending.append((t, c, max(raw[lo_q][t] - y[t], y[t] - raw[hi_q][t])))
            while pending and pending[0][0] <= t - self.delay:       # outcome now known
                _, c_old, e_old = pending.popleft()
                a_t += self.gamma * (self.alpha - (0.0 if c_old else 1.0))
                if self.window:
                    bisect.insort(buf, e_old); fifo.append(e_old)
                    while len(fifo) > self.window:
                        buf.pop(bisect.bisect_left(buf, fifo.popleft()))
        return cover, widths, alphas
