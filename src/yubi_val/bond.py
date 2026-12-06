"""Deterministic fixed-income math: day counts, cash-flow schedules, price <-> yield.

Conventions (documented because the defence will ask):
* Face value 100. Coupon is an annual rate in decimals; ``freq`` payments per year.
* Coupon dates are generated *backwards from maturity* (no iterative drift); a
  maturity on the last day of a month follows the end-of-month rule.
* Settlement on a coupon date means that coupon was paid to the previous holder:
  accrued = 0 and the next coupon is the following one.
* Price is the street-convention clean price: dirty = sum CF_j / (1+y/f)^(w+j),
  w = 1 - accrued fraction of the current period, clean = dirty - accrued.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from enum import Enum

import numpy as np
from scipy.optimize import brentq


class DayCount(str, Enum):
    THIRTY_360 = "30/360"      # US (Bond Basis)
    ACT_365F = "ACT/365F"
    ACT_ACT_ICMA = "ACT/ACT"   # ICMA (period based)


def _last_dom(y: int, m: int) -> int:
    return calendar.monthrange(y, m)[1]


def add_months(d: date, n: int, eom: bool = False) -> date:
    y, m0 = divmod(d.year * 12 + d.month - 1 + n, 12)
    m = m0 + 1
    last = _last_dom(y, m)
    return date(y, m, last if eom else min(d.day, last))


def is_eom(d: date) -> bool:
    return d.day == _last_dom(d.year, d.month)


def yearfrac(d1: date, d2: date, dc: DayCount, ref: tuple[date, date, int] | None = None) -> float:
    """Year fraction between d1 <= d2. ``ref`` = (prev_coupon, next_coupon, freq) for ACT/ACT."""
    if d2 < d1:
        raise ValueError("d2 must be >= d1")
    if dc == DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if dc == DayCount.THIRTY_360:
        dd1, dd2 = d1.day, d2.day
        if is_eom(d1) and d1.month == 2 and is_eom(d2) and d2.month == 2:
            dd2 = 30
        if is_eom(d1) and d1.month == 2:
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
        if dd1 == 31:
            dd1 = 30
        return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)) / 360.0
    if dc == DayCount.ACT_ACT_ICMA:
        if ref is None:
            raise ValueError("ACT/ACT requires reference period")
        prev, nxt, f = ref
        return (d2 - d1).days / (f * (nxt - prev).days)
    raise ValueError(dc)


@dataclass(frozen=True)
class Bond:
    maturity: date
    coupon: float          # annual, decimal (0.0825 = 8.25%)
    freq: int = 2          # 1, 2, 4, 12
    dc: DayCount = DayCount.THIRTY_360
    face: float = 100.0

    def __post_init__(self):
        if self.freq not in (1, 2, 4, 12):
            raise ValueError("freq must be 1, 2, 4 or 12")
        if self.coupon < 0:
            raise ValueError("coupon must be >= 0")

    # ---- schedule -------------------------------------------------------
    def schedule(self, settle: date) -> tuple[list[date], date]:
        """Remaining coupon dates (ascending) strictly after settle, and previous coupon date."""
        if settle >= self.maturity:
            raise ValueError("settlement must be before maturity")
        step, eom = 12 // self.freq, is_eom(self.maturity)
        dates, k = [], 0
        while True:
            c = add_months(self.maturity, -step * k, eom)
            if c <= settle:
                prev = c
                break
            dates.append(c)
            k += 1
        return dates[::-1], prev

    def prepare(self, settle: date) -> "Prepared":
        dates, prev = self.schedule(settle)
        a = yearfrac(prev, settle, self.dc, (prev, dates[0], self.freq)) * self.freq
        a = min(max(a, 0.0), 1.0)
        n = len(dates)
        cpn = self.coupon / self.freq * self.face
        cf = np.full(n, cpn)
        cf[-1] += self.face
        t = (1.0 - a) + np.arange(n)           # in coupon periods
        return Prepared(cf=cf, t=t, accrued=cpn * a, freq=self.freq, face=self.face)


@dataclass(frozen=True)
class Prepared:
    cf: np.ndarray
    t: np.ndarray
    accrued: float
    freq: int
    face: float

    def dirty(self, y: float) -> float:
        return float(np.sum(self.cf * (1.0 + y / self.freq) ** (-self.t)))

    def clean(self, y: float) -> float:
        return self.dirty(y) - self.accrued

    def ytm(self, clean_price: float) -> float:
        if clean_price <= 0:
            raise ValueError("price must be positive")
        f = lambda y: self.clean(y) - clean_price  # noqa: E731
        lo, hi = -0.5 * self.freq + 1e-9, 5.0
        if f(lo) * f(hi) > 0:
            raise ValueError("yield not bracketed")
        return float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200))

    def modified_duration(self, y: float) -> float:
        d = self.dirty(y)
        dd = -np.sum(self.cf * (self.t / self.freq) * (1.0 + y / self.freq) ** (-self.t - 1.0))
        return float(-dd / d)

    def dv01(self, y: float) -> float:
        return self.modified_duration(y) * self.dirty(y) * 1e-4


class PreparedBatch:
    """Padded matrix form for fast, vectorised pricing of many bonds at many yields."""

    def __init__(self, items: list[Prepared]):
        n, m = len(items), max(len(p.cf) for p in items)
        self.cf = np.zeros((n, m))
        self.t = np.zeros((n, m))
        for i, p in enumerate(items):
            self.cf[i, : len(p.cf)] = p.cf
            self.t[i, : len(p.t)] = p.t
        self.accrued = np.array([p.accrued for p in items])
        self.freq = np.array([p.freq for p in items], dtype=float)

    def clean(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        base = 1.0 + y / self.freq
        return (self.cf * base[:, None] ** (-self.t)).sum(axis=1) - self.accrued
