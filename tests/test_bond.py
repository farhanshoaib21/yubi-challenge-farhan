"""Pricing invariants: exact conventions, closed forms, round-trips, parity of vectorised path."""
from datetime import date

import numpy as np
import pytest

from yubi_val.bond import Bond, DayCount, PreparedBatch, add_months, yearfrac

ALL_DC = list(DayCount)


@pytest.mark.parametrize("freq", [1, 2, 4])
@pytest.mark.parametrize("dc", ALL_DC)
def test_par_bond_prices_at_100_on_coupon_date(freq, dc):
    b = Bond(maturity=date(2031, 12, 4), coupon=0.0825, freq=freq, dc=dc)
    p = b.prepare(date(2026, 12, 4))
    assert p.accrued == 0.0
    assert p.clean(0.0825) == pytest.approx(100.0, abs=1e-9)


def test_zero_coupon_closed_form():
    b = Bond(maturity=date(2031, 12, 4), coupon=0.0, freq=2)
    p = b.prepare(date(2026, 12, 4))
    assert p.clean(0.07) == pytest.approx(100 / (1 + 0.07 / 2) ** 10, rel=1e-12)


def test_price_yield_roundtrip_and_monotonicity():
    rng = np.random.default_rng(1)
    for _ in range(200):
        b = Bond(maturity=date(2027 + int(rng.integers(0, 9)), int(rng.integers(1, 13)), int(rng.integers(1, 29))),
                 coupon=float(rng.uniform(0.0, 0.14)), freq=int(rng.choice([1, 2, 4])), dc=ALL_DC[int(rng.integers(0, 3))])
        p = b.prepare(date(2026, 12, 4))
        ys = np.sort(rng.uniform(0.0, 0.25, 4))
        prices = [p.clean(y) for y in ys]
        assert all(x > z for x, z in zip(prices, prices[1:])), "price must strictly decrease in yield"
        for y in ys:
            assert p.ytm(p.clean(y)) == pytest.approx(y, abs=1e-10)


def test_day_count_known_values():
    assert yearfrac(date(2024, 1, 31), date(2024, 3, 31), DayCount.THIRTY_360) == pytest.approx(60 / 360)
    # US 30/360 Feb rule: both dates last day of February -> D1=D2=30 -> exactly one year
    assert yearfrac(date(2024, 2, 29), date(2025, 2, 28), DayCount.THIRTY_360) == pytest.approx(1.0)
    assert yearfrac(date(2024, 1, 1), date(2025, 1, 1), DayCount.ACT_365F) == pytest.approx(366 / 365)
    ref = (date(2026, 6, 4), date(2026, 12, 4), 2)
    assert yearfrac(ref[0], ref[1], DayCount.ACT_ACT_ICMA, ref) == pytest.approx(0.5)


def test_end_of_month_rule_and_schedule_shape():
    b = Bond(maturity=date(2027, 2, 28), coupon=0.08, freq=2)
    dates, prev = b.schedule(date(2026, 12, 4))
    assert dates == [date(2027, 2, 28)] and prev == date(2026, 8, 31)
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)


def test_accrued_dirty_clean_identity_and_bounds():
    b = Bond(maturity=date(2031, 3, 15), coupon=0.09, freq=2, dc=DayCount.ACT_ACT_ICMA)
    p = b.prepare(date(2026, 12, 4))
    assert 0 <= p.accrued <= 0.09 / 2 * 100
    assert p.clean(0.08) == pytest.approx(p.dirty(0.08) - p.accrued)


def test_settlement_after_maturity_rejected():
    with pytest.raises(ValueError):
        Bond(maturity=date(2026, 1, 1), coupon=0.05).prepare(date(2026, 12, 4))


def test_modified_duration_matches_finite_difference():
    p = Bond(maturity=date(2033, 6, 30), coupon=0.075, freq=2).prepare(date(2026, 12, 4))
    h, y = 1e-6, 0.08
    fd = -(p.dirty(y + h) - p.dirty(y - h)) / (2 * h) / p.dirty(y)
    assert p.modified_duration(y) == pytest.approx(fd, rel=1e-6)


def test_vectorised_batch_matches_scalar_exactly():
    rng = np.random.default_rng(3)
    items = [Bond(maturity=date(2028 + i % 6, 1 + i % 12, 1 + i % 27), coupon=0.04 + 0.002 * i, freq=[1, 2, 4][i % 3]).prepare(date(2026, 12, 4))
             for i in range(60)]
    ys = rng.uniform(0.02, 0.15, 60)
    got = PreparedBatch(items).clean(ys)
    want = np.array([p.clean(y) for p, y in zip(items, ys)])
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)
