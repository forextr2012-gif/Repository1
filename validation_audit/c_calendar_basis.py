"""Audit: calendar-basis (Deribit dated futures) -- stale-price entries and threshold sensitivity.
Re-implements the project's simulate() (scripts/research_calendar_basis.py) with an optional
filter that refuses entries on bars with zero traded volume (stale last price)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import research_calendar_basis as RC
from qal.backtest import carry
from qal.data import panel, store
from qal.validation import stats

def setup(c):
    futs = {}
    for d in RC.last_fridays():
        nm = RC.name(c, d)
        if store.exists("kline_1h", "deribit_fut", nm):
            df = store.load("kline_1h", "deribit_fut", nm)
            if len(df): futs[nm] = (pd.Timestamp(d) + pd.Timedelta(hours=8), df)
    spot = panel.price_at(store.load("kline_1h", "binance_spot", c))
    gi = pd.date_range("2024-01-01", spot.index.max().floor("h"), freq="h")
    S = spot.reindex(gi).ffill()
    fp = {nm: panel.price_at(df).reindex(gi) for nm, (e, df) in futs.items()}
    fv = {nm: df.set_index(df.ts + pd.Timedelta(hours=1)).volume.reindex(gi).fillna(0) for nm, (e, df) in futs.items()}
    ex = {nm: e for nm, (e, _) in futs.items()}
    return gi, S, fp, fv, ex

def simulate(gi, S, fp, fv, ex, thr, dr, stale_filter):
    pa = S.to_numpy().copy(); pb = np.full(len(gi), np.nan); tgt = np.zeros(len(gi))
    i, trades = 0, []; hours = gi.hour
    while i < len(gi):
        if hours[i] == 8:
            best = None
            for nm, F in fp.items():
                dte = (ex[nm] - gi[i]).total_seconds() / 86400
                f = F.iloc[i]
                if stale_filter and (fv[nm].iloc[i] <= 0 or f <= 0):
                    continue
                if dr[0] <= dte <= dr[1] and not np.isnan(f) and not np.isnan(S.iloc[i]):
                    ab = (f / S.iloc[i] - 1) * 365 / dte
                    if ab > thr and (best is None or ab > best[1]): best = (nm, ab, dte)
            if best:
                nm, ab, dte = best
                j = min(gi.searchsorted(ex[nm]), len(gi) - 1)
                Fp = fp[nm].to_numpy().copy(); Fp[j] = S.iloc[j]
                pb[i:j + 1] = pd.Series(Fp[i:j + 1]).ffill().to_numpy(); tgt[i:j] = 1
                trades.append(dict(c=nm, entry=str(gi[i]), ab=ab, stale=bool(fv[nm].iloc[i] <= 0)))
                i = j + 1; continue
        i += 1
    pb = np.where(np.isnan(pb), pa, pb)
    df = pd.DataFrame({"pa": pa, "pb": pb, "fra": 0.0, "frb": 0.0}, index=gi)
    one_side = (0.0010 + 0.5e-4 + 0.3e-4) + (0.0005 + 1.0e-4 + 0.5e-4) + 0.5 * 0.00025
    r = carry.run(df, tgt, one_side, lev=5.0, reb_thr=10.0)
    pnl = r["pnl"].copy()
    for t in trades: pnl.loc[pd.Timestamp(t["entry"])] -= 2 * 15 / 100_000
    return carry.daily(pnl), trades

if __name__ == "__main__":
    out = {}
    for c in ["BTC", "ETH"]:
        gi, S, fp, fv, ex = setup(c)
        t_tr, t_va = stats.chrono_split(gi, 0.5, 0.25)
        for thr in [0.04, 0.06, 0.08, 0.12]:
            for sf in [False, True]:
                d, tr = simulate(gi, S, fp, fv, ex, thr, (20, 120), sf)
                row = {}
                for sp, (a, b) in {"train": (gi.min(), t_tr), "valid": (t_tr, t_va), "holdout": (t_va, gi.max())}.items():
                    x = d[(d.index >= a) & (d.index < b)]
                    row[sp] = dict(ann=stats.annualized(x, 365), tim=None)
                row["n_trades"] = len(tr); row["n_stale_entries"] = sum(t["stale"] for t in tr)
                row["stale_entries"] = [(t["c"], t["entry"], round(t["ab"], 3)) for t in tr if t["stale"]]
                out[f"{c}_thr{thr}_stalefilter{sf}"] = row
                print(c, thr, "filter" if sf else "orig  ", {k: round(v["ann"] * 100, 2) for k, v in row.items() if isinstance(v, dict)},
                      "trades", len(tr), "stale", row["n_stale_entries"])
    (ROOT / "validation_audit" / "c_calendar_basis.json").write_text(json.dumps(out, indent=1, default=str))
