# Yubi Challenge – Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Prices bonds that **have not traded**, returning a clean price, YTM and a **calibrated confidence interval**
(distribution-free, finite-sample), robust to liquidity-selection bias and regime drift.

## Run (one command, ~1-2 min)
```bash
make run          # docker build + invariant tests + full benchmark (writes ./results)
# or, without Docker:
make run-local
```
Dependencies are fully pinned in `requirements.txt`; the Dockerfile uses `python:3.12-slim`.

## Execution flow
```
term sheet + liquidity features
   -> quantile GBMs on spread-over-G-sec (7 levels)           conformal.py
   -> CQR scores on calibration trades, re-weighted by          conformal.py
      density ratio (liquid -> illiquid shift)
   -> interval on spread -> yield -> clean price (monotone)     engine.py / bond.py
   -> (online) ACI + rolling recalibration as trades print      conformal.py::ACI
```
| Path | Purpose |
|---|---|
| `src/yubi_val/bond.py` | Day counts, schedules, price/YTM/duration, vectorised pricing |
| `src/yubi_val/data.py` | Synthetic market with selection bias + stress regime |
| `src/yubi_val/conformal.py` | CQR, Mondrian, weighted conformal, ACI |
| `src/yubi_val/baselines.py` | Gaussian and matrix-pricing baselines |
| `src/yubi_val/engine.py` | `ValuationEngine` (price + interval + flags) |
| `src/yubi_val/run.py` | End-to-end benchmark (experiments A/B/C) |
| `tests/` | 27 unit / edge-case / invariant tests |
| `results/` | Committed benchmark output (`run_log.txt`, `calibration.png`, `metrics.json`) |

## Usage
```python
from yubi_val.engine import ValuationEngine
eng = ValuationEngine(alpha=0.1, mode="weighted").fit(train_df, cal_df, unlabeled_target_df)
eng.value(bonds_df)   # price_point, price_lo, price_hi, ytm_point, spread bounds, uninformative flag
```

## Known limitations (stated up-front)
* Data is **synthetic**; no real Yubi data was available. Generalisation claims are about method behaviour, not market truth.
* Weighted conformal reaches 0.88 vs 0.90 nominal: selection depends on latent liquidity (see SUBMISSION.md §7).
* After a large regime shift, restored coverage comes with much wider intervals until the point model is refit.
