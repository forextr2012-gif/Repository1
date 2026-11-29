"""Audit B: independent recomputation of always-on BTC/ETH carry funding income from raw parquet."""
import sys, math
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
PQ = ROOT / "data" / "parquet"
T_TR, T_VA = pd.Timestamp("2025-05-30 12:30"), pd.Timestamp("2026-02-27 18:15")
T0, T1 = pd.Timestamp("2023-12-01 01:00"), pd.Timestamp("2026-11-28 01:00")
SPLITS = {"train": (T0, T_TR), "valid": (T_TR, T_VA), "holdout": (T_VA, T1)}
L = 2.0; NOTIONAL = 1 / (1 + 1 / L)

def mine(sym):
    f = pd.read_parquet(PQ / f"funding/binance/{sym}.parquet")
    sp = pd.read_parquet(PQ / f"kline_1h/binance_spot/{sym}.parquet")
    pp = pd.read_parquet(PQ / f"kline_1h/binance_perp/{sym}.parquet")
    # last trade price at instant T = close of the bar with close_time just before T  => bar open = T-1h
    px_p = pd.Series(pp.close.values, pd.to_datetime(pp.ts) + pd.Timedelta(hours=1))
    px_s = pd.Series(sp.close.values, pd.to_datetime(sp.ts) + pd.Timedelta(hours=1))
    start = max(px_p.index.min(), px_s.index.min())
    p0 = px_p[start]
    q = NOTIONAL / p0  # fixed base qty, as in kernel (no re-sizing)
    f = f.copy(); f["ts"] = pd.to_datetime(f.ts)
    f = f[(f.ts > start) & (f.ts <= min(px_p.index.max(), px_s.index.max()))]
    pT = px_p.reindex(f.ts.dt.round("h")).values
    f["inc_fixed_q"] = q * pT * f.rate.values          # kernel convention (q fixed at entry)
    f["inc_const_notional"] = NOTIONAL * f.rate.values  # if notional re-sized to constant
    out = {}
    for k, (a, b) in SPLITS.items():
        m = (f.ts >= a) & (f.ts < b)
        out[k] = dict(n_settle=int(m.sum()), sum_rate=f.rate[m].sum(), fund_fixed_q=f.inc_fixed_q[m].sum(),
                      fund_const_notional=f.inc_const_notional[m].sum(), n_recon=int(f.reconstructed[m].sum()),
                      fund_recon=f.inc_fixed_q[m & f.reconstructed].sum())
        # basis: spot - perp price change over split
        ia, ib = px_s.index.asof(a) if a > start else start, px_s.index.asof(b - pd.Timedelta(hours=1))
        out[k]["basis_mine"] = q * ((px_s[ib] - px_s[max(ia,start)]) - (px_p[ib] - px_p[max(ia,start)]))
        out[k]["px_ratio_end_vs_entry"] = px_p[ib] / p0
    return out

def kernel(sym):
    import research_funding_carry as R
    from qal.backtest import carry
    from qal.data import panel
    p = panel.carry_panel(sym)
    cs = R.cost_series(p, sym, R.SIZE_PER_ASSET)
    r = carry.run(p, np.ones(len(p)), cs, lev=L)
    out = {}
    for k, (a, b) in SPLITS.items():
        m = (p.index >= a) & (p.index < b)
        out[k] = dict(fund=r["funding"][m].sum(), basis=r["basis"][m].sum(), cost=r["cost"][m].sum(),
                      net=r["pnl"][m].sum(), n_reb=None)
    out["_meta"] = dict(n_trades=r["n_trades"], n_reb=r["n_rebalance"], liq=r["liq_flags"],
                        entry_cost=float(r["cost"].iloc[0]), cs_median=float(np.median(cs)))
    return out

if __name__ == "__main__":
    rows = []
    for sym in ["BTC", "ETH"]:
        a, b = mine(sym), kernel(sym)
        print(sym, "kernel meta:", b["_meta"])
        for k in SPLITS:
            rows.append(dict(sym=sym, split=k, **{f"mine_{x}": y for x, y in a[k].items()},
                             **{f"kern_{x}": y for x, y in b[k].items() if y is not None}))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df.round(5).T.to_string())
    df.to_csv(ROOT / "validation_audit" / "b_accounting.csv", index=False)
