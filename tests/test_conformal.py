"""Uncertainty invariants: finite-sample coverage, nesting, determinism, ACI long-run bound, price-space parity."""
import numpy as np
import pytest

from yubi_val.bond import PreparedBatch
from yubi_val.conformal import ACI, ConformalValuer, split_quantile, weighted_quantiles
from yubi_val.data import FEATURES, VALUATION_DATE, generate_bonds, to_bond
from yubi_val.engine import Y_MAX, Y_MIN, ValuationEngine


def world(seed, n=5000):
    df = generate_bonds(n, seed)
    lab, unl = df[df.traded].reset_index(drop=True), df[~df.traded].reset_index(drop=True)
    idx = np.random.default_rng(seed).permutation(len(lab)); k = int(0.65 * len(lab))
    return lab.iloc[idx[:k]].reset_index(drop=True), lab.iloc[idx[k:]].reset_index(drop=True), unl


@pytest.fixture(scope="module")
def W():
    tr, cal, unl = world(7)
    return tr, cal, unl, ConformalValuer(mode="weighted", seed=7).fit(tr, cal, unl)


def test_no_label_or_latent_leakage_in_features():
    assert "spread_bps" not in FEATURES and "_latent_L" not in FEATURES and "traded" not in FEATURES


def test_split_quantile_finite_sample_rule():
    s = np.arange(1.0, 10.0)                       # n=9, alpha=0.1 -> k=ceil(10*0.9)=9
    assert split_quantile(s, 0.1) == 9.0
    assert split_quantile(s[:5], 0.1) == np.inf    # k=ceil(6*.9)=6>5 -> infinite, never invent coverage


def test_weighted_with_equal_weights_reduces_to_split():
    rng = np.random.default_rng(0)
    for n in (20, 57, 200):
        s = rng.normal(size=n)
        for a in (0.1, 0.2, 0.5):
            got = weighted_quantiles(s, np.ones(n), np.ones(3), a)
            assert np.all(got == split_quantile(s, a))


def test_exchangeable_coverage_guarantee_split_mode():
    covs = []
    for seed in (11, 12, 13):
        tr, cal, _ = world(seed, 6000)
        half = len(cal) // 2
        v = ConformalValuer(mode="split", seed=seed, alphas=(0.1,)).fit(tr, cal.iloc[:half])
        te = cal.iloc[half:]
        b = v.predict(te)["alpha"][0.1]
        covs.append(np.mean((te.spread_bps >= b["lo"]) & (te.spread_bps <= b["hi"])))
    assert 0.87 <= np.mean(covs) <= 0.94, covs


def test_intervals_nested_ordered_and_nan_free(W):
    _, _, unl, v = W
    p = v.predict(unl)["alpha"]
    for a in p.values():
        assert not np.isnan(a["lo"]).any() and not np.isnan(a["hi"]).any() and np.all(a["lo"] <= a["hi"])
    assert np.all(p[0.5]["lo"] >= p[0.2]["lo"]) and np.all(p[0.2]["lo"] >= p[0.1]["lo"])
    assert np.all(p[0.5]["hi"] <= p[0.2]["hi"]) and np.all(p[0.2]["hi"] <= p[0.1]["hi"])


def test_weights_bounded_and_positive(W):
    _, _, _, v = W
    assert v.w_cal.min() >= 1 / v.w_clip - 1e-12 and v.w_cal.max() <= v.w_clip + 1e-12


def test_determinism_bitwise(W):
    tr, cal, unl, v = W
    v2 = ConformalValuer(mode="weighted", seed=7).fit(tr, cal, unl)
    a, b = v.predict(unl)["alpha"][0.1], v2.predict(unl)["alpha"][0.1]
    assert np.array_equal(a["lo"], b["lo"]) and np.array_equal(a["hi"], b["hi"])


def test_tiny_calibration_set_returns_uninformative_not_false_confidence():
    tr, cal, unl = world(3)
    v = ConformalValuer(mode="split", seed=3, alphas=(0.1,)).fit(tr, cal.iloc[:5])
    b = v.predict(unl.iloc[:10])["alpha"][0.1]
    assert b["uninformative"].all() and np.all(np.isinf(b["lo"])) and np.all(np.isinf(b["hi"]))


def test_price_space_coverage_equals_spread_space_coverage():
    """Monotone spread->price map must preserve coverage *exactly* (the core engineering claim)."""
    tr, cal, unl = world(5)
    eng = ValuationEngine(alpha=0.1, mode="split", seed=5).fit(tr, cal)
    sub = unl.iloc[:600].reset_index(drop=True)
    out = eng.value(sub)
    y_true = np.clip(sub.bench_yield.to_numpy() + sub.spread_bps.to_numpy() / 1e4, Y_MIN, Y_MAX)
    true_price = PreparedBatch([to_bond(r).prepare(VALUATION_DATE) for _, r in sub.iterrows()]).clean(y_true)
    in_spread = (sub.spread_bps >= out.spread_lo_bps) & (sub.spread_bps <= out.spread_hi_bps)
    in_price = (true_price >= out.price_lo - 1e-9) & (true_price <= out.price_hi + 1e-9)
    assert (in_spread.to_numpy() == in_price.to_numpy()).all()
    assert (out.price_lo <= out.price_hi).all() and (out.price_lo > 0).all() and not out.isna().any().any()


def test_aci_long_run_error_bound_under_regime_shift():
    """Gibbs-Candes: |mean(err) - alpha| <= (max(a1,1-a1)+gamma)/(gamma*T), whatever the shift."""
    tr, cal, _ = world(9)
    v = ConformalValuer(mode="split", seed=9, alphas=(0.1,)).fit(tr, cal)
    st = generate_bonds(5000, 99, regime="stress"); st = st[~st.traded].reset_index(drop=True).iloc[:1500]
    gamma = 0.02
    cover, _, _ = ACI(v, alpha=0.1, gamma=gamma).run(st)
    err_rate = 1 - cover.mean()
    assert abs(err_rate - 0.1) <= (0.9 + gamma) / (gamma * len(st)) + 1e-12
    b = v.predict(st)["alpha"][0.1]                          # static conformal collapses under same shift
    static_cov = np.mean((st.spread_bps >= b["lo"]) & (st.spread_bps <= b["hi"]))
    assert static_cov < 0.5 < cover.mean()
