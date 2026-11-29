"""Binance public data archive (data.binance.vision) loader.

Binance REST is geo-blocked (HTTP 451) from the research container, but the S3 bulk
archive is not. Files are cached as raw zips (data/raw) and normalised to parquet.
"""
from __future__ import annotations

import io
import zipfile
from datetime import date, timedelta

import numpy as np
import pandas as pd

from qal.core import ROOT, get_logger
from qal.data import http

log = get_logger("binance_vision")
BASE = "https://data.binance.vision/data"
RAW = ROOT / "data" / "raw" / "binance"

KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
              "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


def _months(start: str, end: str):
    s = pd.Timestamp(start).to_period("M")
    e = pd.Timestamp(end).to_period("M")
    p = s
    while p <= e:
        yield p
        p += 1


def _fetch_zip(rel: str) -> bytes | None:
    path = RAW / rel
    if path.exists():
        return path.read_bytes() if path.stat().st_size > 0 else None
    content = http.get(f"{BASE}/{rel}", raw=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content or b"")  # empty marker = known-missing (avoid refetch)
    return content


def _read_csv_zip(content: bytes, names=None) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        raw = z.read(z.namelist()[0])
    first = raw[:200].decode(errors="ignore").split("\n")[0]
    has_header = any(c.isalpha() for c in first.split(",")[0])
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)
    if names is not None and not has_header:
        df.columns = names[: df.shape[1]]
    return df


def _to_ms(s: pd.Series) -> pd.Series:
    s = s.astype("int64")
    # spot archive switched to microseconds in 2025
    return s.where(s < 10**14, s // 1000)


def _is_current_month(p) -> bool:
    return p == pd.Timestamp.utcnow().tz_localize(None).to_period("M")


def funding_rates(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Historical USD-M perp funding settlements. Columns: ts (UTC), rate, interval_h."""
    out = []
    for p in _months(start, end):
        if _is_current_month(p):
            log.info(f"{symbol} funding {p}: monthly file not yet published (month in progress)")
            continue
        c = _fetch_zip(f"futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{p}.zip")
        if c is None:
            continue
        df = _read_csv_zip(c)
        out.append(pd.DataFrame({
            "ts": pd.to_datetime(df["calc_time"].astype("int64") // 1000 * 1000, unit="ms"),
            "rate": df["last_funding_rate"].astype(float),
            "interval_h": df["funding_interval_hours"].astype(int),
        }))
    if not out:
        return pd.DataFrame(columns=["ts", "rate", "interval_h"])
    df = pd.concat(out).drop_duplicates("ts").sort_values("ts")
    # settlements timestamped a few ms after the hour -> floor to the second
    df["ts"] = df["ts"].dt.floor("s")
    return df[(df.ts >= pd.Timestamp(start)) & (df.ts < pd.Timestamp(end) + pd.Timedelta(days=1))].reset_index(drop=True)


def klines(symbol: str, interval: str, start: str, end: str, market: str = "um",
           kind: str = "klines") -> pd.DataFrame:
    """OHLCV klines. market: 'um' (USD-M futures) or 'spot'. kind: klines|premiumIndexKlines|markPriceKlines.
    Completed months via monthly files; the in-progress month via daily files."""
    prefix = "spot" if market == "spot" else "futures/um"
    out = []
    for p in _months(start, end):
        if _is_current_month(p):
            d = p.start_time.date()
            last = min(pd.Timestamp(end).date(), (pd.Timestamp.utcnow() - pd.Timedelta(days=1)).date())
            while d <= last:
                c = _fetch_zip(f"{prefix}/daily/{kind}/{symbol}/{interval}/{symbol}-{interval}-{d}.zip")
                if c is not None:
                    out.append(_read_csv_zip(c, KLINE_COLS))
                d += timedelta(days=1)
            continue
        c = _fetch_zip(f"{prefix}/monthly/{kind}/{symbol}/{interval}/{symbol}-{interval}-{p}.zip")
        if c is not None:
            out.append(_read_csv_zip(c, KLINE_COLS))
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, ignore_index=True)
    df.columns = KLINE_COLS[: df.shape[1]]
    df["ts"] = pd.to_datetime(_to_ms(df["open_time"]), unit="ms")
    for col in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_quote_volume"]:
        df[col] = df[col].astype(float)
    df = df[["ts", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_quote_volume"]]
    df = df.drop_duplicates("ts").sort_values("ts")
    return df[(df.ts >= pd.Timestamp(start)) & (df.ts < pd.Timestamp(end) + pd.Timedelta(days=1))].reset_index(drop=True)


def reconstruct_funding_from_premium(premium_1h: pd.DataFrame, interval_h: int = 8,
                                     interest: float = 0.0001, clamp: float = 0.0005,
                                     cap: float = 0.0075) -> pd.DataFrame:
    """Approximate Binance funding: F = P + clamp(I - P, -0.05%, 0.05%), P = time-avg premium
    over the interval. Uses only data up to each settlement (no look-ahead).
    Binance averages 1-min premiums with linearly increasing weights; with 1h closes this is an
    approximation, validated against true settlements in tests/scripts."""
    s = premium_1h.set_index("ts")["close"].astype(float)
    # premium bar [t, t+1h) is fully known at t+1h
    s.index = s.index + pd.Timedelta(hours=1)
    w = s.rolling(interval_h).apply(lambda x: (x * range(1, len(x) + 1)).sum() / sum(range(1, len(x) + 1)), raw=True)
    w = w[(w.index.hour % interval_h) == 0].dropna()
    f = w + (interest - w).clip(-clamp, clamp)
    f = f.clip(-cap, cap)
    return pd.DataFrame({"ts": w.index, "rate": f.values, "interval_h": interval_h, "reconstructed": True})


def calibrate_reconstruction(true_f: pd.DataFrame, rec_all: pd.DataFrame, t_start: pd.Timestamp,
                             fit_days: int = 90) -> tuple[pd.DataFrame, dict]:
    """Audit fix G7: causal per-symbol INTERCEPT-ONLY bias correction of reconstructed funding.

    rec_all : reconstruction covering BOTH the fit window and the target period.
    t_start : first settlement with no published true value.
    bias = mean(true - rec) over the `fit_days` of true settlements strictly before t_start (all public at
    that time); applied as rec + bias for ts >= t_start. Chosen over a full linear fit and a significance-
    gated shift by out-of-sample testing on Jun-Oct 2026 (scripts/check_reconstruction.py): total monthly-
    sum error 1227 bps raw -> 909 intercept-only (linear fit: 1328, gated: 1026); BNB 326 -> 49 bps."""
    hist = true_f[(true_f.ts < t_start) & (true_f.ts >= t_start - pd.Timedelta(days=fit_days))]
    m = hist.merge(rec_all[["ts", "rate"]], on="ts", suffixes=("", "_rec"))
    out = rec_all[rec_all.ts >= t_start].copy()
    out["rate_raw"] = out["rate"]
    if len(m) < 30:
        return out, {"applied": False, "reason": "insufficient calibration history", "n_fit": int(len(m))}
    resid = m["rate"] - m["rate_rec"]
    bias = float(resid.mean())
    out["rate"] = out["rate"] + bias
    return out, {"applied": True, "bias_per_settlement": bias, "bias_se": float(resid.std() / np.sqrt(len(m))),
                 "n_fit": int(len(m)), "corr_fit": float(np.corrcoef(m["rate"], m["rate_rec"])[0, 1])}
