"""Strategy family 4: volatility risk premium (short 30-day variance, BTC/ETH, Deribit).

APPROXIMATION (clearly labelled): no free historical option-chain data is accessible, so the
short-vol P&L is modelled as a 30-day variance swap struck at Deribit DVOL (a 30d model-free
implied vol index), vega-notional convention:
    pnl = (K^2 - RV^2) / (2K)       [vol points -> fraction of vega notional / 100]
RV = realised close-to-close vol of Binance spot over the next 30 days (strictly after entry).
Costs: replicating with options + daily delta hedging: entry spread 1.0 vol pt (ATM straddle
half-spread x2 legs, conservative) + hedging 0.5 vol pt. Non-overlapping monthly entries for
inference; capital = vega notional / 100 * margin multiple (Deribit SPAN ~ 3x worst-case month).
Classification: derivative. Tail risk dominates: report ES and worst months.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal import registry  # noqa: E402
from qal.core import ROOT  # noqa: E402
from qal.data import http, panel, store  # noqa: E402
from qal.validation import stats  # noqa: E402

OUT = ROOT / "results" / "vol_premium"
OUT.mkdir(parents=True, exist_ok=True)


def dvol(cur):
    if store.exists("dvol_1d", "deribit", cur):
        return store.load("dvol_1d", "deribit", cur)
    rows, end = [], 1795900000000
    while True:
        r = http.get("https://www.deribit.com/api/v2/public/get_volatility_index_data",
                     params={"currency": cur, "start_timestamp": 1701388800000, "end_timestamp": end, "resolution": "1D"})["result"]
        rows += r["data"]
        if not r.get("continuation") or r["continuation"] <= 1701388800000:
            break
        end = r["continuation"]
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"])
    df["ts"] = pd.to_datetime(df.ts, unit="ms")
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    store.save(df, "dvol_1d", "deribit", cur)
    return df


def main():
    report = {}
    registry.clear_family("vol_premium")
    for cur in ["BTC", "ETH"]:
        dv = dvol(cur).set_index("ts")["close"]
        dv.index = dv.index + pd.Timedelta(days=1)  # audit fix G3: day-D close is only known at end of day D
        sp = panel.price_at(store.load("kline_1h", "binance_spot", cur))
        daily_px = sp[sp.index.hour == 0]
        lr = np.log(daily_px).diff()
        rv_fwd = lr[::-1].rolling(30).apply(lambda x: np.sqrt((x ** 2).mean() * 365) * 100, raw=True)[::-1].shift(-1)
        df = pd.DataFrame({"iv": dv.reindex(daily_px.index).ffill(), "rv_fwd": rv_fwd}).dropna()
        df["vrp"] = df.iv - df.rv_fwd
        cost_vol = 1.5
        df["pnl_vega"] = (df.iv ** 2 - df.rv_fwd ** 2) / (2 * df.iv) - cost_vol
        # non-overlapping monthly entries; return on capital: vega notional V per 1% vol.
        # capital = 3 x worst historical single-month loss per unit vega (rough SPAN-like buffer) -> computed ex-ante
        # using only the TRAIN half to avoid look-ahead.
        m = df.iloc[::30].copy()
        half = m.index[len(m) // 2]
        # causal capital buffer: at each entry, 3x the worst loss among PRIOR months whose 30-day outcome
        # was already realised (entries are 30 days apart, so month i-1 is known at entry i); floor 10 pts.
        prior_worst = (-m.pnl_vega).cummax().shift(1).fillna(0.0)
        m["cap_per_vega"] = 3 * prior_worst.clip(lower=10.0)
        m["ret"] = m.pnl_vega / m.cap_per_vega
        cap_per_vega = float(m.cap_per_vega.iloc[-1])
        lo, hi, p = stats.bootstrap_ci(m.ret, lambda x: x.mean(), block=3, n_boot=3000)
        s = stats.summarize(m.ret, 12, 0.04, block=3, n_boot=2000)
        tr = m[m.index < half].ret; ho = m[m.index >= half].ret
        rep = {"n_months": len(m), "mean_vrp_vol_pts": float(df.vrp.mean()), "share_vrp_pos": float((df.vrp > 0).mean()),
               "mean_pnl_vega_after_cost": float(m.pnl_vega.mean()), "capital_per_vega_latest": cap_per_vega, "capital_rule": "causal expanding 3x prior worst month",
               "summary": s, "first_half": stats.summarize(tr, 12, 0.04, block=3, n_boot=1000),
               "second_half": stats.summarize(ho, 12, 0.04, block=3, n_boot=1000),
               "worst_months": m.nsmallest(3, "ret")[["iv", "rv_fwd", "ret"]].reset_index().astype(str).to_dict("records"),
               "approximation": "variance-swap on DVOL; not an executable option backtest"}
        registry.log_experiment(f"short_var_{cur}", "vol_premium", "monthly_varswap_dvol", {"cost_vol": cost_vol},
                                "full", s, 2, "derivative", "historical_approximation")
        report[cur] = rep
        m.to_csv(OUT / f"{cur}_monthly.csv")
        print(f"### {cur}: months={len(m)} mean IV-RV={rep['mean_vrp_vol_pts']:.2f} vol pts, VRP>0 {rep['share_vrp_pos']:.0%} of days")
        for k in ["summary", "first_half", "second_half"]:
            r = rep[k]
            print(f"  {k:12s} ann={r['ann_return']:.2%} sharpe(rf)={r['sharpe']:.2f} mdd={r['max_dd']:.2%} "
                  f"ES95(month)={r['es95']:.2%} p(mean<=0)={r['p_mean_le_0']:.3f} n={r['n']}")
        print("  worst months:", rep["worst_months"])
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
