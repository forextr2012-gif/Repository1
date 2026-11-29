"""Public REST fetchers for accessible venues: funding history, order books, candles, futures.

All return normalised pandas frames. Funding: columns ts (settlement UTC), rate (per-settlement
fraction), interval_h. Order book: dict(bids=[(px,qty)], asks=[(px,qty)], ts).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from qal.core import get_logger
from qal.data import http

log = get_logger("venues")
MS = 1000


def _ms(t) -> int:
    return int(pd.Timestamp(t).timestamp() * MS)


def _norm(rows, ts_key, rate_key, interval_h, ts_unit="ms"):
    if not rows:
        return pd.DataFrame(columns=["ts", "rate", "interval_h"])
    df = pd.DataFrame(rows)
    out = pd.DataFrame({"ts": pd.to_datetime(df[ts_key].astype("int64"), unit=ts_unit).dt.floor("min"),
                        "rate": df[rate_key].astype(float)})
    out["interval_h"] = interval_h
    return out.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


# ---------------------------------------------------------------- OKX
def okx_funding(inst: str, start: str, end: str) -> pd.DataFrame:
    """inst e.g. BTC-USDT-SWAP. OKX REST serves ~3 months of funding history."""
    rows, after = [], _ms(end) + 1
    s = _ms(start)
    while True:
        j = http.get("https://www.okx.com/api/v5/public/funding-rate-history",
                     params={"instId": inst, "after": after, "limit": 100})
        d = j.get("data", [])
        if not d:
            break
        rows += d
        after = int(d[-1]["fundingTime"])
        if after <= s:
            break
    df = _norm(rows, "fundingTime", "realizedRate" if rows and rows[0].get("realizedRate") else "fundingRate", 8)
    return df[df.ts >= pd.Timestamp(start)].reset_index(drop=True)


def okx_funding_archive(inst: str, start: str, end: str) -> pd.DataFrame:
    """Full monthly funding history from OKX's static archive (REST only keeps ~3 months)."""
    import io, zipfile
    from qal.core import ROOT
    out = []
    for p in pd.period_range(pd.Timestamp(start).to_period("M"), pd.Timestamp(end).to_period("M"), freq="M"):
        tag = f"{p.year}{p.month:02d}"
        rel = ROOT / "data" / "raw" / "okx" / f"{inst}-fundingrates-{p}.zip"
        if rel.exists():
            content = rel.read_bytes() or None
        else:
            content = http.get(f"https://static.okx.com/cdn/okex/traderecords/swaprates/monthly/{tag}/"
                               f"{inst}-fundingrates-{p}.zip", raw=True)
            rel.parent.mkdir(parents=True, exist_ok=True)
            rel.write_bytes(content or b"")
        if not content:
            continue
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
        except zipfile.BadZipFile:
            continue
        out.append(pd.DataFrame({"ts": pd.to_datetime(df["funding_time"].astype("int64"), unit="ms").dt.floor("min"),
                                 "rate": df["funding_rate"].astype(float)}))
    if not out:
        return pd.DataFrame(columns=["ts", "rate", "interval_h"])
    df = pd.concat(out).drop_duplicates("ts").sort_values("ts")
    df["interval_h"] = df.ts.diff().dt.total_seconds().div(3600).round().fillna(8).astype(int)
    return df[(df.ts >= pd.Timestamp(start)) & (df.ts <= pd.Timestamp(end) + pd.Timedelta(days=1))].reset_index(drop=True)


def okx_book(inst: str, depth: int = 400) -> dict:
    d = http.get("https://www.okx.com/api/v5/market/books", params={"instId": inst, "sz": depth})["data"][0]
    return {"bids": [(float(x[0]), float(x[1])) for x in d["bids"]],
            "asks": [(float(x[0]), float(x[1])) for x in d["asks"]], "ts": int(d["ts"])}


def okx_instruments(inst_type: str) -> list[dict]:
    return http.get("https://www.okx.com/api/v5/public/instruments", params={"instType": inst_type})["data"]


# ---------------------------------------------------------------- Hyperliquid
HL = "https://api.hyperliquid.xyz/info"


def hyperliquid_funding(coin: str, start: str, end: str) -> pd.DataFrame:
    """Hourly funding. Hyperliquid quotes the hourly rate directly."""
    rows, s, e = [], _ms(start), _ms(end)
    while s < e:
        d = http.post(HL, json={"type": "fundingHistory", "coin": coin, "startTime": s, "endTime": e})
        if not d:
            break
        rows += d
        nxt = int(d[-1]["time"]) + 1
        if nxt <= s or len(d) < 2:
            break
        s = nxt
    return _norm(rows, "time", "fundingRate", 1)


def hyperliquid_book(coin: str) -> dict:
    d = http.post(HL, json={"type": "l2Book", "coin": coin})
    lv = d["levels"]
    return {"bids": [(float(x["px"]), float(x["sz"])) for x in lv[0]],
            "asks": [(float(x["px"]), float(x["sz"])) for x in lv[1]], "ts": int(d["time"])}


def hyperliquid_meta() -> list[dict]:
    meta, ctxs = http.post(HL, json={"type": "metaAndAssetCtxs"})
    return [dict(name=u["name"], **c) for u, c in zip(meta["universe"], ctxs)]


# ---------------------------------------------------------------- Deribit
DB = "https://www.deribit.com/api/v2/public"


def deribit_funding(inst: str, start: str, end: str) -> pd.DataFrame:
    """Deribit perps accrue funding continuously; history gives hourly interest_1h."""
    rows, s, e = [], _ms(start), _ms(end)
    step = 30 * 24 * 3600 * MS
    while s < e:
        r = http.get(f"{DB}/get_funding_rate_history",
                     params={"instrument_name": inst, "start_timestamp": s, "end_timestamp": min(s + step, e)})["result"]
        rows += r
        s += step
    return _norm(rows, "timestamp", "interest_1h", 1)


def deribit_instruments(currency: str, kind: str = "future", expired: bool = False) -> list[dict]:
    return http.get(f"{DB}/get_instruments",
                    params={"currency": currency, "kind": kind, "expired": str(expired).lower()})["result"]


def deribit_candles(inst: str, start: str, end: str, resolution: str = "60") -> pd.DataFrame:
    s, e, out = _ms(start), _ms(end), []
    step = 5000 * int(resolution) * 60 * MS if resolution.isdigit() else 5000 * 86400 * MS
    while s < e:
        r = http.get(f"{DB}/get_tradingview_chart_data",
                     params={"instrument_name": inst, "start_timestamp": s, "end_timestamp": min(s + step, e),
                             "resolution": resolution})["result"]
        if r.get("status") == "ok" and r.get("ticks"):
            out.append(pd.DataFrame({"ts": pd.to_datetime(r["ticks"], unit="ms"), "open": r["open"],
                                     "high": r["high"], "low": r["low"], "close": r["close"],
                                     "volume": r["volume"]}))
        s += step
    if not out:
        return pd.DataFrame()
    df = pd.concat(out).drop_duplicates("ts").sort_values("ts")
    # audit G11: newly listed contracts emit zero-price placeholder bars -> drop at ingestion
    return df[(df.close > 0) & (df.open > 0)].reset_index(drop=True)


def deribit_book(inst: str, depth: int = 100) -> dict:
    r = http.get(f"{DB}/get_order_book", params={"instrument_name": inst, "depth": depth})["result"]
    # Deribit inverse contracts (BTC-PERPETUAL, dated futures) quote size in USD -> convert to base units
    inverse = not ("_USDC" in inst or "_USDT" in inst)
    cv = (lambda p, q: q / p) if inverse else (lambda p, q: q)
    return {"bids": [(float(p), cv(float(p), float(q))) for p, q in r["bids"]],
            "asks": [(float(p), cv(float(p), float(q))) for p, q in r["asks"]],
            "ts": int(r["timestamp"])}


# ---------------------------------------------------------------- Bitget
def bitget_funding(symbol: str, start: str, end: str, max_pages: int = 60) -> pd.DataFrame:
    rows = []
    for page in range(1, max_pages + 1):
        d = http.get("https://api.bitget.com/api/v2/mix/market/history-fund-rate",
                     params={"symbol": symbol, "productType": "usdt-futures", "pageSize": 100, "pageNo": page})["data"]
        if not d:
            break
        rows += d
        if int(d[-1]["fundingTime"]) < _ms(start):
            break
    df = _norm(rows, "fundingTime", "fundingRate", 8)
    return df[(df.ts >= pd.Timestamp(start)) & (df.ts <= pd.Timestamp(end))].reset_index(drop=True)


def bitget_book(symbol: str, spot: bool = False) -> dict:
    url = ("https://api.bitget.com/api/v2/spot/market/orderbook" if spot
           else "https://api.bitget.com/api/v2/mix/market/merge-depth")
    params = {"symbol": symbol, "limit": 150} if spot else {"symbol": symbol, "productType": "usdt-futures", "limit": "max"}
    d = http.get(url, params=params)["data"]
    return {"bids": [(float(p), float(q)) for p, q in d["bids"]], "asks": [(float(p), float(q)) for p, q in d["asks"]],
            "ts": int(d.get("ts", time.time() * 1000))}


# ---------------------------------------------------------------- Gate
def gate_funding(contract: str, start: str, end: str) -> pd.DataFrame:
    e = _ms(end) // MS
    s = max(_ms(start) // MS, int(time.time()) - 179 * 86400)  # Gate serves only 180 days
    rows = []
    while s < e:
        to = min(s + 30 * 86400, e)
        d = http.get("https://api.gateio.ws/api/v4/futures/usdt/funding_rate",
                     params={"contract": contract, "from": s, "to": to, "limit": 1000})
        rows += d
        s = to
    return _norm(rows, "t", "r", 8, ts_unit="s")


def gate_book(pair: str, spot: bool = True) -> dict:
    if spot:
        d = http.get("https://api.gateio.ws/api/v4/spot/order_book", params={"currency_pair": pair, "limit": 100})
        bids, asks = d["bids"], d["asks"]
        return {"bids": [(float(p), float(q)) for p, q in bids], "asks": [(float(p), float(q)) for p, q in asks],
                "ts": int(d.get("current", time.time() * 1000))}
    d = http.get("https://api.gateio.ws/api/v4/futures/usdt/order_book", params={"contract": pair, "limit": 100})
    return {"bids": [(float(x["p"]), float(x["s"])) for x in d["bids"]],
            "asks": [(float(x["p"]), float(x["s"])) for x in d["asks"]], "ts": int(d.get("current", 0) * 1000)}


# ---------------------------------------------------------------- KuCoin
def kucoin_funding(symbol: str, start: str, end: str) -> pd.DataFrame:
    rows, s, e = [], _ms(start), _ms(end)
    while s < e:
        to = min(s + 30 * 86400 * MS, e)
        d = http.get("https://api-futures.kucoin.com/api/v1/contract/funding-rates",
                     params={"symbol": symbol, "from": s, "to": to})["data"]
        rows += d
        s = to
    return _norm(rows, "timepoint", "fundingRate", 8)


# ---------------------------------------------------------------- MEXC
def mexc_funding(symbol: str, start: str, end: str, max_pages: int = 40) -> pd.DataFrame:
    rows = []
    for page in range(1, max_pages + 1):
        d = http.get("https://contract.mexc.com/api/v1/contract/funding_rate/history",
                     params={"symbol": symbol, "page_num": page, "page_size": 100})["data"]["resultList"]
        if not d:
            break
        rows += d
        if int(d[-1]["settleTime"]) < _ms(start):
            break
    df = _norm(rows, "settleTime", "fundingRate", 8)
    return df[(df.ts >= pd.Timestamp(start)) & (df.ts <= pd.Timestamp(end))].reset_index(drop=True)


# ---------------------------------------------------------------- Spot books (Kraken, Coinbase, KuCoin, MEXC)
def kraken_book(pair: str) -> dict:
    r = http.get("https://api.kraken.com/0/public/Depth", params={"pair": pair, "count": 500})["result"]
    d = next(iter(r.values()))
    return {"bids": [(float(x[0]), float(x[1])) for x in d["bids"]],
            "asks": [(float(x[0]), float(x[1])) for x in d["asks"]], "ts": int(time.time() * 1000)}


def coinbase_book(product: str) -> dict:
    d = http.get(f"https://api.exchange.coinbase.com/products/{product}/book", params={"level": 2})
    return {"bids": [(float(x[0]), float(x[1])) for x in d["bids"]],
            "asks": [(float(x[0]), float(x[1])) for x in d["asks"]], "ts": int(time.time() * 1000)}


def kucoin_book(symbol: str) -> dict:
    d = http.get("https://api.kucoin.com/api/v1/market/orderbook/level2_100", params={"symbol": symbol})["data"]
    return {"bids": [(float(p), float(q)) for p, q in d["bids"]], "asks": [(float(p), float(q)) for p, q in d["asks"]],
            "ts": int(d["time"])}


def mexc_book(symbol: str) -> dict:
    d = http.get("https://api.mexc.com/api/v3/depth", params={"symbol": symbol, "limit": 500})
    return {"bids": [(float(p), float(q)) for p, q in d["bids"]], "asks": [(float(p), float(q)) for p, q in d["asks"]],
            "ts": int(time.time() * 1000)}


def book_cost(book: dict, notional_usd: float, side: str, contract_mult: float = 1.0) -> dict:
    """Walk the book: average fill vs mid for a market order of `notional_usd`.
    Returns slippage (fraction, incl. half-spread), filled fraction."""
    bids, asks = book["bids"], book["asks"]
    if not bids or not asks:
        return {"slip": np.nan, "filled": 0.0, "spread": np.nan}
    mid = (bids[0][0] + asks[0][0]) / 2
    levels = asks if side == "buy" else bids
    rem, cost, qty = notional_usd, 0.0, 0.0
    for px, q in levels:
        lvl_usd = px * q * contract_mult
        take = min(rem, lvl_usd)
        cost += take
        qty += take / px
        rem -= take
        if rem <= 1e-9:
            break
    filled = (notional_usd - rem) / notional_usd
    if qty == 0:
        return {"slip": np.nan, "filled": 0.0, "spread": (asks[0][0] - bids[0][0]) / mid}
    avg = cost / qty
    slip = (avg - mid) / mid if side == "buy" else (mid - avg) / mid
    return {"slip": slip, "filled": filled, "spread": (asks[0][0] - bids[0][0]) / mid, "mid": mid}


def okx_candles(inst: str, start: str, end: str, bar: str = "1H") -> pd.DataFrame:
    """OKX history-candles (paginates backwards, 100/call). Columns like Binance klines; ts = open time."""
    rows, after, s = [], _ms(end), _ms(start)
    while True:
        d = http.get("https://www.okx.com/api/v5/market/history-candles",
                     params={"instId": inst, "bar": bar, "after": after, "limit": 100})["data"]
        if not d:
            break
        rows += d
        after = int(d[-1][0])
        if after <= s:
            break
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "vol", "volCcy", "quote_volume", "confirm"])
    df["ts"] = pd.to_datetime(df.ts.astype("int64"), unit="ms")
    for c in ["open", "high", "low", "close", "quote_volume"]:
        df[c] = df[c].astype(float)
    df = df[df.confirm == "1"][["ts", "open", "high", "low", "close", "quote_volume"]]
    return df[df.ts >= pd.Timestamp(start)].drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def hyperliquid_candles(coin: str, start: str, end: str, interval: str = "1h") -> pd.DataFrame:
    """Hyperliquid serves only the most recent 5000 candles per interval."""
    d = http.post(HL, json={"type": "candleSnapshot", "req": {"coin": coin, "interval": interval,
                                                               "startTime": _ms(start), "endTime": _ms(end)}})
    if not d:
        return pd.DataFrame()
    df = pd.DataFrame(d)
    out = pd.DataFrame({"ts": pd.to_datetime(df.t.astype("int64"), unit="ms"), "open": df.o.astype(float),
                        "high": df.h.astype(float), "low": df.l.astype(float), "close": df.c.astype(float)})
    out["quote_volume"] = df.v.astype(float) * out.close
    return out.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
