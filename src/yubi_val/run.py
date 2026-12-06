"""End-to-end benchmark (python -m yubi_val.run). Deterministic; ~1-2 minutes on one core.

Experiment A  covariate shift: train/calibrate on bonds that traded (liquid-skewed), evaluate on
              bonds that did NOT trade (illiquid-skewed), 5 independent market draws.
Experiment B  regime stress: model fitted in a calm market, then a sequential stream from a
              stressed market (spreads x1.35, noise x1.6) -> static conformal vs ACI.
Experiment C  pricing latency / throughput.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import GaussianBaseline, MatrixBaseline
from .conformal import ACI, ConformalValuer
from .data import VALUATION_DATE, generate_bonds, to_bond
from .engine import ValuationEngine
from .metrics import bucket_coverage, coverage, interval_score, mean_width, wilson

SEEDS = (0, 1, 2, 3, 4)          # reporting seeds (tuning used 100-103, never reported)
N_BONDS = 12000
ALPHAS = (0.1, 0.2, 0.5)
OUT = Path("results")


def split_world(seed: int, n: int = N_BONDS):
    df = generate_bonds(n, seed)
    lab, unl = df[df.traded].reset_index(drop=True), df[~df.traded].reset_index(drop=True)
    idx = np.random.default_rng(seed).permutation(len(lab))
    k = int(0.65 * len(lab))
    return lab.iloc[idx[:k]].reset_index(drop=True), lab.iloc[idx[k:]].reset_index(drop=True), unl


def experiment_a() -> dict:
    rows, curves = [], {}
    for seed in SEEDS:
        tr, cal, unl = split_world(seed)
        y = unl["spread_bps"].to_numpy()
        preds = {m: ConformalValuer(mode=m, seed=seed).fit(tr, cal, unl).predict(unl)
                 for m in ("split", "mondrian", "weighted")}
        preds["gaussian"] = GaussianBaseline(seed).fit(tr, cal).predict(unl)
        preds["matrix"] = MatrixBaseline().fit(tr, cal).predict(unl)
        for name, p in preds.items():
            b = p["alpha"][0.1]
            bc = bucket_coverage(y, b["lo"], b["hi"], unl["log_days_since_trade"].to_numpy())
            k = int(np.sum((y >= b["lo"]) & (y <= b["hi"])))
            rows.append(dict(seed=seed, method=name, n=len(y), ci_lo=wilson(k, len(y))[0],
                             ci_hi=wilson(k, len(y))[1], width_bps=mean_width(b["lo"], b["hi"]),
                             interval_score=interval_score(y, b["lo"], b["hi"], 0.1),
                             mae_bps=float(np.mean(np.abs(y - p["point"]))), worst_bucket_cov=min(bc),
                             **{f"cov{int((1 - a) * 100)}": coverage(y, p["alpha"][a]["lo"], p["alpha"][a]["hi"])
                                for a in ALPHAS}))
    return pd.DataFrame(rows)


def experiment_b() -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        tr, cal, unl = split_world(seed)
        v = ConformalValuer(mode="split", seed=seed, alphas=(0.1,)).fit(tr, cal)
        stream = generate_bonds(9000, 1000 + seed, regime="stress")
        stream = stream[~stream.traded].reset_index(drop=True).iloc[:3000]
        y = stream["spread_bps"].to_numpy()
        b = v.predict(stream)["alpha"][0.1]
        static_cov = ((y >= b["lo"]) & (y <= b["hi"]))
        runs = [("static-split", static_cov, np.minimum(b["hi"] - b["lo"], 1e4))]
        for name, kw in (("ACI (frozen scores)", {}), ("ACI + rolling recal (W=500, lag=25)", dict(window=500, delay=25))):
            c_, w_, _ = ACI(v, alpha=0.1, gamma=0.02, **kw).run(stream)
            runs.append((name, c_, w_))
        for name, c, w in runs:
            rows.append(dict(seed=seed, method=name, cov_all=c.mean(), cov_last1000=c[-1000:].mean(),
                             worst_rolling500=min(c[i:i + 500].mean() for i in range(0, len(c) - 499, 100)),
                             median_width_bps=float(np.median(w))))
    return pd.DataFrame(rows)


def experiment_c() -> dict:
    tr, cal, unl = split_world(0)
    eng = ValuationEngine(alpha=0.1, mode="weighted", seed=0).fit(tr, cal, unl)
    batch = unl.iloc[:5000]
    t0 = time.perf_counter(); out = eng.value(batch); dt = time.perf_counter() - t0
    lat = []
    for i in range(200):
        t0 = time.perf_counter(); eng.value(unl.iloc[[i]]); lat.append((time.perf_counter() - t0) * 1e3)
    # share of batch time spent building cash-flow schedules (pure Python) -> the 10x bottleneck
    t0 = time.perf_counter(); [to_bond(r).prepare(VALUATION_DATE) for _, r in batch.iterrows()]
    t_sched = time.perf_counter() - t0
    return dict(batch_n=len(batch), batch_seconds=dt, throughput_bonds_per_s=len(batch) / dt,
                single_p50_ms=float(np.percentile(lat, 50)), single_p99_ms=float(np.percentile(lat, 99)),
                schedule_share=t_sched / dt, demo=out.head(5).round(3))


def plot_calibration(a: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nominal = [0.9, 0.8, 0.5]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0.4, 1], [0.4, 1], "k--", lw=1, label="ideal")
    for m in ("matrix", "gaussian", "split", "mondrian", "weighted"):
        g = a[a.method == m]
        ax.plot(nominal, [g[f"cov{int(n * 100)}"].mean() for n in nominal], marker="o", label=m)
    ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage (never-traded bonds)")
    ax.set_title("Calibration under liquidity selection shift"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "calibration.png", dpi=130)


def fmt(df: pd.DataFrame, by: str) -> str:
    return df.groupby(by).agg(["mean", "std"]).round(3).to_string()


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    a, b, c = experiment_a(), experiment_b(), experiment_c()
    print("\n=== A: shift to never-traded bonds, nominal 90% (mean/std over 5 market draws) ===")
    cols = ["cov90", "width_bps", "interval_score", "mae_bps", "worst_bucket_cov", "cov80", "cov50"]
    print(fmt(a[["method"] + cols], "method"))
    print("\n=== B: stressed-regime stream, nominal 90% ===")
    print(fmt(b.drop(columns="seed"), "method"))
    print("\n=== C: pricing throughput / latency (1 core) ===")
    for k, v in c.items():
        if k != "demo":
            print(f"{k:26s} {v:,.3f}")
    print("\nSample valuations (clean price, 90% interval):")
    print(c["demo"][["bond_id", "price_point", "price_lo", "price_hi", "ytm_point", "spread_lo_bps", "spread_hi_bps"]].to_string(index=False))
    plot_calibration(a)
    summary = {"A": a.groupby("method").mean(numeric_only=True).round(4).to_dict("index"),
               "B": b.groupby("method").mean(numeric_only=True).round(4).to_dict("index"),
               "C": {k: v for k, v in c.items() if k != "demo"}}
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
    a.to_csv(OUT / "experiment_a.csv", index=False); b.to_csv(OUT / "experiment_b.csv", index=False)
    print(f"\nwrote results/ (metrics.json, calibration.png) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
