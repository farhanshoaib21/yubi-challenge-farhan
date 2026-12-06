"""Synthetic Indian-style corporate bond market with realistic selection bias.

Latent illiquidity L ~ N(0,1) drives (i) days since last trade, trade count, bid-ask,
issue size, (ii) a liquidity premium, (iii) heteroskedastic, heavy-tailed noise.
Bonds trade (and therefore have *labels*) with probability sigmoid(-1.8 L - 0.2), so the
labelled pool is liquid-skewed while the bonds we must price (never traded) are
illiquid-skewed: a covariate shift the uncertainty layer must survive.
The latent L and the oracle realisations are NEVER given to the model.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .bond import Bond, DayCount

VALUATION_DATE = date(2026, 12, 4)
RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-"]
SECTORS = ["NBFC", "Infra", "Power", "Auto", "Housing", "Corp"]
FEATURES = ["rating_score", "sector", "tenor_years", "coupon_pct", "freq", "dc_code",
            "log_issue_size", "log_days_since_trade", "n_trades_90d", "bid_ask_bps"]


def benchmark_yield(tenor: np.ndarray, parallel_shift: float = 0.0) -> np.ndarray:
    """Nelson-Siegel G-sec curve (decimal)."""
    b0, b1, b2, tau = 0.072, -0.012, -0.005, 2.5
    x = np.asarray(tenor, dtype=float) / tau
    load = (1 - np.exp(-x)) / x
    return b0 + b1 * load + b2 * (load - np.exp(-x)) + parallel_shift


def generate_bonds(n: int, seed: int, regime: str = "normal") -> pd.DataFrame:
    """regime='stress': spreads widen (x1.35 + rating-dependent add-on), noise x1.6."""
    rng = np.random.default_rng(seed)
    L = rng.standard_normal(n)
    r = rng.integers(1, len(RATINGS) + 1, n)                    # 1=AAA .. 10=BBB-
    sector = rng.integers(0, len(SECTORS), n)
    tenor = np.round(rng.uniform(0.6, 10.0, n), 2)
    freq = rng.choice([1, 2, 4], n, p=[0.35, 0.5, 0.15])
    dc_code = rng.integers(0, 3, n)

    sec_off = np.array([14, 6, -4, 10, 2, 0.0])[sector]
    mean_spread = (35 + 22 * (r - 1) ** 1.3 + 9 * tenor ** 0.6 + sec_off
                   + 1.4 * (r - 1) * np.sqrt(tenor) + 11 * L + 3 * np.maximum(L, 0) ** 2)
    sigma = 5.0 * (1 + 0.8 * np.exp(0.9 * L)) * (1 + 0.1 * (r - 1))
    if regime == "stress":
        mean_spread = mean_spread * 1.35 + 4.0 * (r - 1) + 10
        sigma = sigma * 1.6
    elif regime != "normal":
        raise ValueError(regime)
    eps = rng.standard_t(5, n) / np.sqrt(5 / 3)                  # unit-variance, heavy tailed
    spread_obs = mean_spread + sigma * eps                       # realised trade spread (bps)

    days_since = np.exp(1.2 + 0.9 * L + 0.35 * rng.standard_normal(n))
    trades = rng.poisson(np.exp(2.2 - 0.8 * L))
    bid_ask = np.exp(2.3 + 0.55 * L + 0.25 * rng.standard_normal(n))
    log_size = 6.0 - 0.45 * L + 0.4 * rng.standard_normal(n)

    bench = benchmark_yield(tenor)
    cpn = np.clip(np.round((bench + (mean_spread / 1e4) + rng.uniform(-0.01, 0.01, n)) * 400) / 400, 0.01, None)
    p_trade = 1 / (1 + np.exp(1.8 * L + 0.2))
    traded = rng.uniform(size=n) < p_trade

    df = pd.DataFrame({
        "bond_id": [f"B{seed}-{i:05d}" for i in range(n)], "rating": [RATINGS[i - 1] for i in r],
        "rating_score": r, "sector": sector, "tenor_years": tenor, "coupon_pct": cpn * 100,
        "freq": freq, "dc_code": dc_code, "log_issue_size": log_size,
        "log_days_since_trade": np.log(days_since), "n_trades_90d": trades,
        "bid_ask_bps": bid_ask, "bench_yield": bench, "traded": traded,
        "spread_bps": spread_obs,                      # label (observed for traded, oracle otherwise)
        "_latent_L": L,                                # diagnostics only, never a feature
    })
    return df


_DC = [DayCount.THIRTY_360, DayCount.ACT_365F, DayCount.ACT_ACT_ICMA]


def to_bond(row) -> Bond:
    mat = VALUATION_DATE + timedelta(days=int(round(row["tenor_years"] * 365)))
    return Bond(maturity=mat, coupon=float(row["coupon_pct"]) / 100, freq=int(row["freq"]),
                dc=_DC[int(row["dc_code"])])
