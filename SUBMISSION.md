# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** [YOUR FULL NAME]
**Institution & Roll Identifier:** [VIT Vellore | YOUR REG NO]
**GitHub Repository Link:** [REPO URL]
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Price bonds that have not traded, returning a point price plus a confidence interval whose stated coverage is *true*. Three things make this hard: labels exist only for liquid bonds (selection bias), noise is heavy-tailed and grows with illiquidity, and regimes drift.

## 2. Solution Approach with Use-Case
1. Desk supplies term sheet (maturity, coupon, frequency, day count) and liquidity features (days since trade, 90d trade count, bid-ask, issue size).
2. Engine returns clean price, YTM, a 90% price interval, and an `uninformative` flag.
3. As trades print, ACI feedback re-tunes interval width.

Trade-offs: (a) model **spread over the G-sec curve**, not price: low-dimensional, stable, and price follows from exact math; (b) **conformal over Gaussian/Bayesian**: distribution-free finite-sample guarantee; (c) when calibration data is too small the engine returns ±∞ and flags it rather than faking confidence.

## 3. User Interface
`ValuationEngine.fit(...).value(df)` returns a DataFrame; `make run` prints benchmarks and writes `results/calibration.png`. No GUI by design.

## 4. System Architecture & Technical Approach
- **Pricing core** (`bond.py`): 30/360 US, ACT/365F, ACT/ACT ICMA; coupon dates generated backwards from maturity with end-of-month rule; dirty = Σ CF/(1+y/f)^(w+j), clean = dirty − accrued; Brent YTM; padded-matrix vectorised pricing.
- **Model**: spread s = y − g(T). Seven gradient-boosted quantile models (5–95%); CQR score E = max(q_lo − s, s − q_hi).
- **Selection shift**: weighted conformal (Tibshirani 2019). A degree-2 logistic domain classifier on liquidity features gives w(x); the quantile of E carries mass w(x)/(Σw+w(x)) per calibration point and the remainder at +∞. Weights clipped to [1/20, 20].
- **Price intervals**: price is strictly decreasing in yield, so [P(y_hi), P(y_lo)] preserves coverage exactly.
- **Drift**: ACI, α_{t+1} = α_t + γ(α − err_t), plus a rolling window of realised scores (W=500, 25-step lag).

## 5. Invariants, Concurrency & Edge Conditions
27 tests: par bond = 100.000000000 on coupon date for every frequency/day-count; zero-coupon closed form; price↔yield round trip to 1e-10; strict monotonicity; vectorised vs scalar parity (1e-10); EOM and Feb 30/360 rules; settlement ≥ maturity rejected; finite-sample quantile rule; weighted ≡ split under equal weights; exchangeable coverage ∈ [0.87, 0.94]; nested 50/80/90% intervals; no NaN, lo ≤ hi; bitwise determinism; price-space coverage ≡ spread-space coverage; **ACI long-run error bound |err − α| ≤ (max(α₁,1−α₁)+γ)/(γT)** under a stress regime; tiny calibration set → ±∞ + flag; no label/latent leakage in features.

## 6. Empirical Benchmarks
Synthetic Indian-style market (12,000 bonds/draw, 5 draws, ~6,300 never-traded targets each), one CPU core, seeds 0–4. Hyper-parameters were tuned on separate seeds 100–103.

| Method (90% nominal) | Coverage | Width bps | Interval score | Worst liquidity-bucket cov. |
|---|---|---|---|---|
| Matrix pricing | 0.734 | 52.8 | 167.9 | 0.51 |
| Gaussian | 0.769 | 42.9 | 132.9 | 0.60 |
| Split CQR | 0.845 | 58.0 | 113.4 | 0.78 |
| Mondrian CQR | 0.859 | 60.2 | 112.0 | 0.80 |
| **Weighted CQR** | **0.882** | 64.9 | **110.2** | **0.82** |

Point MAE: 15.9 bps (GBM) vs 22.0 (matrix). Empirical coverage at nominal 80% / 50%: 0.774 / 0.468.
Stress stream (spreads ×1.35, noise ×1.6): static conformal covers **6%**; ACI + rolling recalibration covers **90.0%** at median width 427 bps (frozen-score ACI also "covers" but only with vacuous, capped ∞ intervals).
Throughput ≈ 10,000 bonds/s batch; single-bond p50/p99 = 13.8/16.9 ms.

## 7. Trade-Off Analysis & Scalability Limits
- **Honest gap:** weighted CQR reaches 0.882, not 0.90. Even *oracle* weights (true liquidity) give 0.881: selection depends on latent liquidity the features only proxy, violating the covariate-shift assumption. ACI closes it online.
- Stress recovery costs 8× width because the calm-regime point model is biased; the fix is online refitting.
- At 10×: Python schedule construction is ~46% of batch time → cache schedules / numba; single-call latency is scikit-learn overhead → LightGBM/ONNX; ACI is sequential per instrument → shard by instrument.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic) for scaffolding, code and tests. Flaws found:
1. AI wrote a 30/360 test expecting 359/360 for Feb-29→Feb-28; the US Feb rule gives exactly 1.0. Code was right, test wrong.
2. First ACI run reported 89.8% coverage, but median width was 10,000 bps (capped ∞). Diagnosis: frozen scores can only widen. Fix: rolling recalibration.
3. AI assumed weighted conformal would reach nominal coverage; the oracle-weight experiment showed the residual gap is selection on unobservables, not weight-estimation error.
