"""Assemble aligned hourly panels from stored parquet.

Price convention: price[t] = close of the 1h bar that OPENED at t-1h, i.e. the last trade at t.
Funding convention: fr[t] = rate settled at t (paid to positions held at t).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qal.data import store


def price_at(kl: pd.DataFrame) -> pd.Series:
    if kl.empty:
        return pd.Series(dtype=float)
    s = kl.set_index("ts")["close"].astype(float)
    s.index = s.index + pd.Timedelta(hours=1)
    return s


def funding_on_grid(f: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.Series:
    if f.empty:
        return pd.Series(0.0, grid)
    s = f.copy()
    s["ts"] = pd.to_datetime(s.ts).dt.round("h")
    s = s.groupby("ts").rate.sum()
    return s.reindex(grid).fillna(0.0)


def carry_panel(sym: str, spot_venue="binance_spot", perp_venue="binance_perp", funding_venue="binance") -> pd.DataFrame:
    sp = price_at(store.load("kline_1h", spot_venue, sym))
    pp = price_at(store.load("kline_1h", perp_venue, sym))
    if sp.empty or pp.empty:
        return pd.DataFrame()
    grid = pd.date_range(max(sp.index.min(), pp.index.min()), min(sp.index.max(), pp.index.max()), freq="h")
    f = store.load("funding", funding_venue, sym)
    df = pd.DataFrame({"pa": sp.reindex(grid).ffill(limit=3), "pb": pp.reindex(grid).ffill(limit=3)}, index=grid)
    df["fra"] = 0.0
    df["frb"] = funding_on_grid(f, grid)
    df["reconstructed"] = False
    if "reconstructed" in f:
        rec = f[f.reconstructed.astype(bool)]
        if len(rec):
            df.loc[df.index >= pd.to_datetime(rec.ts).min().round("h"), "reconstructed"] = True
    kls = store.load("kline_1h", spot_venue, sym)
    klp = store.load("kline_1h", perp_venue, sym)
    df["qv_spot"] = kls.set_index(kls.ts + pd.Timedelta(hours=1)).quote_volume.reindex(grid).fillna(0.0)
    df["qv_perp"] = klp.set_index(klp.ts + pd.Timedelta(hours=1)).quote_volume.reindex(grid).fillna(0.0)
    return df


def perp_perp_panel(sym: str, venue_a: str, venue_b: str, price_a=None, price_b=None) -> pd.DataFrame:
    """Funding-only panel for cross-venue funding spread (prices from Binance perp as proxy
    for both legs if venue-specific candles are unavailable -> basis risk understated; flagged)."""
    fa = store.load("funding", venue_a, sym)
    fb = store.load("funding", venue_b, sym)
    pp = price_at(store.load("kline_1h", "binance_perp", sym))
    if fa.empty or fb.empty or pp.empty:
        return pd.DataFrame()
    lo = max(pd.to_datetime(fa.ts).min(), pd.to_datetime(fb.ts).min(), pp.index.min()).ceil("h")
    hi = min(pd.to_datetime(fa.ts).max(), pd.to_datetime(fb.ts).max(), pp.index.max()).floor("h")
    grid = pd.date_range(lo, hi, freq="h")
    pa = price_a.reindex(grid).ffill() if price_a is not None else pp.reindex(grid).ffill()
    pb = price_b.reindex(grid).ffill() if price_b is not None else pp.reindex(grid).ffill()
    return pd.DataFrame({"pa": pa, "pb": pb, "fra": funding_on_grid(fa, grid), "frb": funding_on_grid(fb, grid)},
                        index=grid)
