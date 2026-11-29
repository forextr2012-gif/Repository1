"""Parquet storage + DuckDB query helper + data-quality validation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from qal.core import ROOT

PQ = ROOT / "data" / "parquet"
MANIFEST = ROOT / "data" / "manifest.json"


def path(dataset: str, venue: str, symbol: str) -> Path:
    return PQ / dataset / venue / f"{symbol}.parquet"


def save(df: pd.DataFrame, dataset: str, venue: str, symbol: str, meta: dict | None = None):
    p = path(dataset, venue, symbol)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    m = load_manifest()
    key = f"{dataset}/{venue}/{symbol}"
    q = quality_report(df, dataset)
    m[key] = {"rows": int(len(df)), "start": str(df.ts.min()) if len(df) else None,
              "end": str(df.ts.max()) if len(df) else None, "quality": q, **(meta or {})}
    MANIFEST.write_text(json.dumps(m, indent=1, sort_keys=True))


def load(dataset: str, venue: str, symbol: str) -> pd.DataFrame:
    p = path(dataset, venue, symbol)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p)


def exists(dataset, venue, symbol) -> bool:
    return path(dataset, venue, symbol).exists()


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def duck(sql: str) -> pd.DataFrame:
    """Query parquet with DuckDB, e.g. duck("select * from 'data/parquet/funding/binance/*.parquet'")."""
    import duckdb
    con = duckdb.connect()
    con.execute(f"SET file_search_path='{ROOT}'")
    return con.execute(sql).df()


def quality_report(df: pd.DataFrame, dataset: str) -> dict:
    """Duplicates, monotonicity, gaps vs. modal spacing, NaNs, outliers."""
    if df.empty:
        return {"ok": False, "reason": "empty"}
    ts = pd.to_datetime(df.ts)
    d = ts.diff().dropna()
    modal = d.mode().iloc[0] if len(d) else pd.Timedelta(0)
    gaps = int((d > modal * 1.5).sum()) if modal > pd.Timedelta(0) else 0
    rep = {"dups": int(ts.duplicated().sum()), "monotonic": bool(ts.is_monotonic_increasing),
           "modal_step": str(modal), "gaps": gaps,
           "max_gap": str(d.max()) if len(d) else "0", "nans": int(df.isna().sum().sum())}
    if "rate" in df:
        r = df.rate.astype(float)
        rep["abs_rate_gt_1pct"] = int((r.abs() > 0.01).sum())
    # audit G11: premium-index "prices" are signed basis values -> no positivity or log-return checks
    is_price = "close" in df and not dataset.startswith("premium")
    if is_price:
        c = df.close.astype(float)
        rep["nonpos_px"] = int((c <= 0).sum())
        lr = np.log(c.where(c > 0)).diff().abs()
        rep["abs_ret_gt_25pct"] = int((lr > 0.25).sum())
    elif "close" in df:
        rep["abs_premium_gt_1pct"] = int((df.close.astype(float).abs() > 0.01).sum())
    rep["ok"] = rep["dups"] == 0 and rep["monotonic"] and rep.get("nonpos_px", 0) == 0
    return rep


def refresh_quality() -> dict:
    """Recompute quality reports for every stored dataset (no network)."""
    m = load_manifest()
    for key in list(m):
        dataset, venue, symbol = key.split("/", 2)
        df = load(dataset, venue, symbol)
        if not df.empty:
            m[key]["quality"] = quality_report(df, dataset)
    MANIFEST.write_text(json.dumps(m, indent=1, sort_keys=True))
    return m
