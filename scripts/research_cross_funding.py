"""Strategy family 2: cross-venue perpetual funding spread (perp-perp, both directions).

Position +1: long perp on venue A, short perp on venue B (earn frb - fra).
Position -1: the reverse. Signal = trailing mean of the hourly-gridded funding spread
(annualised) with hysteresis; uses only settlements <= decision time.
Prices: venue-specific perp candles when stored (OKX, Binance); otherwise Binance perp is used
for both legs and the run is flagged `basis_risk_understated`.
Costs: perp taker both venues + half-spread + sqrt impact + latency; 1x / 1.5x / 2x stress.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal import registry  # noqa: E402
from qal.backtest import carry  # noqa: E402
from qal.core import CFG, ROOT  # noqa: E402
from qal.costs import FEES  # noqa: E402
from qal.data import panel, store  # noqa: E402
from qal.validation import stats  # noqa: E402

OUT = ROOT / "results" / "cross_funding"
OUT.mkdir(parents=True, exist_ok=True)
VC = CFG["validation"]
RF = VC["risk_free_annual"]
LEV = CFG["risk"]["perp_leverage"]
UNIVERSE = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "AVAX", "LINK", "LTC",
            "TRX", "DOT", "BCH", "SUI", "NEAR", "APT", "ARB", "OP", "FIL", "ATOM"]
PRICE_SRC = {"binance": "binance_perp", "okx": "okx_perp"}
PAIRS = [("binance", "okx"), ("binance", "hyperliquid"), ("okx", "hyperliquid")]


def spread_signal(df, k, e_in, e_out):
    """Trailing mean of hourly-gridded spread over k*8 hours, annualised. Returns +1/-1/0."""
    spr = (df.frb - df.fra)
    tm = spr.rolling(int(k * 8), min_periods=int(k * 8)).sum() / (k * 8) * 24 * 365
    x = tm.to_numpy()
    pos = np.zeros(len(df))
    cur = 0.0
    for i in range(len(df)):
        v = x[i]
        if np.isnan(v):
            continue
        if cur == 0:
            if v > e_in:
                cur = 1.0
            elif v < -e_in:
                cur = -1.0
        elif cur == 1 and v < e_out:
            cur = 0.0
        elif cur == -1 and v > -e_out:
            cur = 0.0
        pos[i] = cur
    return pos


def one_side_cost(va, vb, sym, mult=1.0):
    hs = 0.5e-4 if sym in ("BTC", "ETH") else 1.5e-4
    impact = 0.3e-4  # $100k vs. >$100M ADV perps: sqrt-law impact ~ sub-bp; conservative floor
    lat = 0.5e-4
    return mult * (FEES[va]["perp_taker"] + FEES[vb]["perp_taker"] + 2 * (hs + impact) + lat)


def build(sym, va, vb):
    pa = panel.price_at(store.load("kline_1h", PRICE_SRC[va], sym)) if va in PRICE_SRC else None
    pb = panel.price_at(store.load("kline_1h", PRICE_SRC[vb], sym)) if vb in PRICE_SRC else None
    pa = pa if pa is not None and len(pa) else None
    pb = pb if pb is not None and len(pb) else None
    df = panel.perp_perp_panel(sym, va, vb, pa, pb)
    flag = pa is None or pb is None
    return df, flag


def main():
    grid = list(itertools.product([3, 9, 21], [0.05, 0.10, 0.20], [0.0, 0.5]))
    n_trials = len(grid) * len(PAIRS)
    registry.clear_family("cross_funding")
    report = {"n_trials": n_trials, "pairs": {}}
    for va, vb in PAIRS:
        panels = {}
        for s in UNIVERSE:
            df, flag = build(s, va, vb)
            if len(df) > 24 * 120:
                panels[s] = (df.dropna(subset=["pa", "pb"]), flag)
        if not panels:
            continue
        idx = pd.DatetimeIndex(sorted(set().union(*[p.index for p, _ in panels.values()])))
        t_tr, t_va = stats.chrono_split(idx, VC["train_frac"], VC["valid_frac"])
        t0, t1 = idx.min(), idx.max() + pd.Timedelta(hours=1)
        raw_spread = {s: float((p.frb - p.fra).sum() / ((p.index[-1] - p.index[0]).days / 365)) for s, (p, _) in panels.items()}

        def run(k, e_in, eo, mult=1.0):
            res = {}
            for s, (p, _) in panels.items():
                res[s] = carry.run(p, spread_signal(p, k, e_in, e_in * eo), one_side_cost(va, vb, s, mult),
                                   lev=LEV, kind="perp_perp")
            return res

        def ev(res, a, b):
            d = pd.concat([carry.daily(r["pnl"][(r["pnl"].index >= a) & (r["pnl"].index < b)]).rename(s)
                           for s, r in res.items()], axis=1).fillna(0)
            port = d.mean(axis=1)
            dep = pd.concat([r["exposure"][(r["exposure"].index >= a) & (r["exposure"].index < b)].gt(0)
                             .astype(float).resample("1D").mean().rename(s) for s, r in res.items()], axis=1)
            dep = dep.reindex(port.index).fillna(0).mean(axis=1)  # rf charged only on deployed capital
            out = stats.summarize(port, 365, RF, n_boot=500, deployed=dep)
            out["funding_pnl"] = np.mean([r["funding"][(r["funding"].index >= a) & (r["funding"].index < b)].sum() for r in res.values()])
            out["basis_pnl"] = np.mean([r["basis"][(r["basis"].index >= a) & (r["basis"].index < b)].sum() for r in res.values()])
            out["cost"] = np.mean([r["cost"][(r["cost"].index >= a) & (r["cost"].index < b)].sum() for r in res.values()])
            out["trades"] = int(sum(((r["cost"] > 0) & (r["cost"].index >= a) & (r["cost"].index < b)).sum() for r in res.values()))
            return out, port

        rows = []
        for k, e_in, eo in grid:
            res = run(k, e_in, eo)
            tr, _ = ev(res, t0, t_tr)
            registry.log_experiment(f"xfund_{va}_{vb}", "cross_funding", "hysteresis",
                                    dict(k=k, e_in=e_in, eo=eo), "train", tr, n_trials)
            rows.append(dict(k=k, e_in=e_in, eo=eo, sharpe=tr["excess_ann"] / tr["ann_vol"] if tr["ann_vol"] > 0 else np.nan,
                             ann=tr["ann_return"], cost=tr["cost"],
                             trades=tr["trades"], res=res))
        tab = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
        b = tab.iloc[0]
        rep = {"n_assets": len(panels), "basis_risk_understated": any(f for _, f in panels.values()),
               "period": [str(t0), str(t1)], "best": dict(k=int(b.k), e_in=float(b.e_in), eo=float(b.eo)),
               "mean_abs_raw_spread_apr": float(np.mean(np.abs(list(raw_spread.values())))),
               "train_grid_top": tab.drop(columns="res").head(5).to_dict("records")}
        for sp, (a, z) in {"train": (t0, t_tr), "valid": (t_tr, t_va), "holdout": (t_va, t1)}.items():
            rep[sp], port = ev(b.res, a, z)
            registry.log_experiment(f"xfund_{va}_{vb}", "cross_funding", "hysteresis", rep["best"], sp, rep[sp], n_trials)
            port.to_csv(OUT / f"{va}_{vb}_daily_{sp}.csv")
        rep["stress_holdout"] = {}
        for m in CFG["costs"]["stress_multipliers"]:
            rr = run(int(b.k), float(b.e_in), float(b.eo), mult=m)
            s, _ = ev(rr, t_va, t1)
            rep["stress_holdout"][str(m)] = {"ann_return": s["ann_return"], "excess_ann": s["excess_ann"],
                                             "sharpe": s["sharpe"]}
        report["pairs"][f"{va}_{vb}"] = rep
        print(f"\n### {va} vs {vb}: assets={len(panels)} period {t0.date()}..{t1.date()} best={rep['best']} "
              f"flag_basis_understated={rep['basis_risk_understated']}")
        for sp in ["train", "valid", "holdout"]:
            r = rep[sp]
            print(f"  {sp:8s} ann={r['ann_return']:.2%} excess={r['excess_ann']:+.2%} dep={r['deployed_mean']:.0%} mdd={r['max_dd']:.2%} "
                  f"fund={r['funding_pnl']:.4f} basis={r['basis_pnl']:.4f} cost={r['cost']:.4f} trades={r['trades']} "
                  f"p_ex={r['p_excess']:.3f}")
        print("  stress:", json.dumps(rep["stress_holdout"]))
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=float))
    return report


if __name__ == "__main__":
    main()
