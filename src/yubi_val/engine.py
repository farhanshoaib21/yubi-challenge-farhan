"""User-facing valuation engine: features -> spread distribution -> yield -> clean price + interval."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bond import PreparedBatch
from .conformal import ConformalValuer
from .data import VALUATION_DATE, to_bond

Y_MIN, Y_MAX = 1e-4, 1.0     # sanity clamp on yields fed to the pricer (interval bounds can be +inf)


class ValuationEngine:
    def __init__(self, alpha: float = 0.1, mode: str = "weighted", seed: int = 0):
        self.alpha = alpha
        self.valuer = ConformalValuer(alphas=(alpha,), mode=mode, seed=seed)

    def fit(self, train: pd.DataFrame, cal: pd.DataFrame, target_x: pd.DataFrame | None = None):
        self.valuer.fit(train, cal, target_x)
        return self

    def value(self, df: pd.DataFrame) -> pd.DataFrame:
        pred = self.valuer.predict(df)
        band = pred["alpha"][self.alpha]
        bench = df["bench_yield"].to_numpy()
        y_pt = np.clip(bench + pred["point"] / 1e4, Y_MIN, Y_MAX)
        y_lo = np.clip(bench + band["lo"] / 1e4, Y_MIN, Y_MAX)
        y_hi = np.clip(bench + band["hi"] / 1e4, Y_MIN, Y_MAX)
        batch = PreparedBatch([to_bond(r).prepare(VALUATION_DATE) for _, r in df.iterrows()])
        # price is strictly decreasing in yield -> interval maps monotonically (coverage preserved)
        return pd.DataFrame({
            "bond_id": df["bond_id"].to_numpy(),
            "price_point": batch.clean(y_pt), "price_lo": batch.clean(y_hi), "price_hi": batch.clean(y_lo),
            "ytm_point": y_pt, "spread_point_bps": pred["point"],
            "spread_lo_bps": band["lo"], "spread_hi_bps": band["hi"],
            "nominal_confidence": 1 - self.alpha, "uninformative": band["uninformative"],
        })
