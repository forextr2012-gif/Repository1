"""LIVE MARKET OBSERVATION scanner (actual market data, no orders).

1. Cross-exchange spot arbitrage: buy on venue A at ask (walking the book for $N), sell on venue B
   at bid; edge = (bid_B_vwap - ask_A_vwap)/mid - taker_A - taker_B. Inventory pre-positioned
   on both venues is assumed (no transfer per trade); rebalancing transfer cost reported separately.
2. Triangular arbitrage on OKX and KuCoin: USDT->X->BTC->USDT and the reverse, walking books.
3. Deribit options: put-call parity / conversion edge with executable bid/ask vs. the future.
Writes results/live_scan/*.parquet. Classification: spot-only (1,2), derivative (3).
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal.core import ROOT, get_logger  # noqa: E402
from qal.costs import FEES  # noqa: E402
from qal.data import http, venues as v  # noqa: E402

log = get_logger("live_scan")
OUT = ROOT / "results" / "live_scan"
OUT.mkdir(parents=True, exist_ok=True)
SIZE = 10_000  # USD per trade

SPOT_BOOKS = {
    "okx": lambda a: v.okx_book(f"{a}-USDT", 400),
    "bitget": lambda a: v.bitget_book(f"{a}USDT", spot=True),
    "gate": lambda a: v.gate_book(f"{a}_USDT"),
    "kucoin": lambda a: v.kucoin_book(f"{a}-USDT"),
    "mexc": lambda a: v.mexc_book(f"{a}USDT"),
    "kraken": lambda a: v.kraken_book(f"{'XBT' if a == 'BTC' else a}USDT"),
    "coinbase": lambda a: v.coinbase_book(f"{a}-USDT"),
}
ASSETS = ["BTC", "ETH", "SOL", "XRP", "DOGE"]


def vwap(levels, usd):
    rem, cost, qty = usd, 0.0, 0.0
    for px, q in levels:
        take = min(rem, px * q)
        cost += take; qty += take / px; rem -= take
        if rem <= 1e-9:
            break
    return (cost / qty if qty else np.nan), rem <= 1e-9


def cross_exchange_round():
    rows = []
    jobs = [(vn, a) for vn in SPOT_BOOKS for a in ASSETS]
    with ThreadPoolExecutor(12) as ex:
        books = dict(zip(jobs, ex.map(lambda j: _safe(SPOT_BOOKS[j[0]], j[1]), jobs)))
    ts = pd.Timestamp.now("UTC")
    for a in ASSETS:
        for va in SPOT_BOOKS:
            for vb in SPOT_BOOKS:
                ba, bb = books[(va, a)], books[(vb, a)]
                if va == vb or not ba or not bb:
                    continue
                buy, okb = vwap(ba["asks"], SIZE)
                sell, oks = vwap(bb["bids"], SIZE)
                if not (okb and oks):
                    continue
                mid = (ba["asks"][0][0] + bb["bids"][0][0]) / 2
                gross = (sell - buy) / mid
                fees = FEES[va]["spot_taker"] + FEES[vb]["spot_taker"]
                rows.append({"ts": ts, "asset": a, "buy": va, "sell": vb, "gross": gross, "fees": fees,
                             "net": gross - fees, "top_gross": (bb["bids"][0][0] - ba["asks"][0][0]) / mid})
    return pd.DataFrame(rows)


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:
        log.warning(f"book fail {getattr(fn, '__name__', fn)} {a}: {str(e)[:100]}")
        return None


def triangular_round():
    rows = []
    ts = pd.Timestamp.now("UTC")
    for venue, fetch, fmt in [("okx", lambda s: v.okx_book(s, 400), lambda b, q: f"{b}-{q}"),
                              ("kucoin", v.kucoin_book, lambda b, q: f"{b}-{q}")]:
        for x in ["ETH", "SOL", "XRP", "DOGE", "LTC", "ADA"]:
            b1, b2, b3 = _safe(fetch, fmt(x, "USDT")), _safe(fetch, fmt(x, "BTC")), _safe(fetch, fmt("BTC", "USDT"))
            if not (b1 and b2 and b3) or not all(b["bids"] and b["asks"] for b in (b1, b2, b3)):
                continue
            f = FEES[venue]["spot_taker"]
            # path 1: USDT -> X (buy X/USDT at ask) -> BTC (sell X/BTC at bid) -> USDT (sell BTC/USDT at bid)
            px1, _ = vwap(b1["asks"], SIZE)
            qx = SIZE / px1 * (1 - f)
            btc = qx * b2["bids"][0][0] * (1 - f)
            usd = btc * b3["bids"][0][0] * (1 - f)
            # path 2: USDT -> BTC (ask) -> X (buy X/BTC at ask) -> USDT (sell X/USDT at bid)
            btc2 = SIZE / vwap(b3["asks"], SIZE)[0] * (1 - f)
            qx2 = btc2 / b2["asks"][0][0] * (1 - f)
            usd2 = qx2 * b1["bids"][0][0] * (1 - f)
            rows.append({"ts": ts, "venue": venue, "asset": x, "net_path1": usd / SIZE - 1, "net_path2": usd2 / SIZE - 1,
                         "fee_drag": 3 * f})
    return pd.DataFrame(rows)


def options_parity_round(cur="BTC"):
    """Conversion: long call + short put + short future ~ riskless at K. Executable edge using asks/bids."""
    rows = []
    ts = pd.Timestamp.now("UTC")
    summ = http.get("https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
                    params={"currency": cur, "kind": "option"})["result"]
    futs = {r["instrument_name"]: r for r in http.get("https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
                                                       params={"currency": cur, "kind": "future"})["result"]}
    df = pd.DataFrame(summ)
    if df.empty:
        return df
    parts = df.instrument_name.str.split("-", expand=True)
    df["exp"], df["K"], df["cp"] = parts[1], parts[2].astype(float), parts[3]
    for (exp, K), g in df.groupby(["exp", "K"]):
        if set(g.cp) != {"C", "P"}:
            continue
        c, p = g[g.cp == "C"].iloc[0], g[g.cp == "P"].iloc[0]
        fut = futs.get(f"{cur}-{exp}")
        if fut is None or not all(pd.notna([c.ask_price, c.bid_price, p.ask_price, p.bid_price])) or not fut.get("bid_price"):
            continue
        F_bid, F_ask, S = fut["bid_price"], fut["ask_price"], c.underlying_price
        # prices in coin units (x underlying). Conversion: buy C (ask), sell P (bid), sell F (bid): payoff F_bid - K at expiry
        conv = (F_bid - K) / S - (c.ask_price - p.bid_price)
        rev = (c.bid_price - p.ask_price) - (F_ask - K) / S
        fee = 4 * 0.0003 + 0.0005  # option taker 3bp of underlying per leg (capped at 12.5% of premium), future 5bp
        rows.append({"ts": ts, "exp": exp, "K": K, "conversion_edge": conv - fee, "reversal_edge": rev - fee,
                     "c_spread": c.ask_price - c.bid_price, "p_spread": p.ask_price - p.bid_price})
    return pd.DataFrame(rows)


def main(rounds: int, sleep: float):
    xs, tri, opt = [], [], []
    for i in range(rounds):
        t = time.time()
        xs.append(cross_exchange_round())
        tri.append(triangular_round())
        if i % 5 == 0:
            for cur in ["BTC", "ETH"]:
                try:
                    opt.append(options_parity_round(cur).assign(cur=cur))
                except Exception as e:
                    log.warning(f"options {cur}: {e}")
        log.info(f"round {i} done in {time.time() - t:.1f}s")
        time.sleep(max(0, sleep - (time.time() - t)))
    stamp = time.strftime("%Y%m%dT%H%M%S")
    X, T, O = pd.concat(xs), pd.concat(tri), (pd.concat(opt) if opt else pd.DataFrame())
    X.to_parquet(OUT / f"cross_{stamp}.parquet"); T.to_parquet(OUT / f"tri_{stamp}.parquet")
    if len(O):
        O.to_parquet(OUT / f"options_{stamp}.parquet")
    print(f"\nCROSS-EXCHANGE (size ${SIZE:,}, {X.ts.nunique()} snapshots, {len(X)} pair-obs)")
    print(f"  obs with net>0: {(X.net > 0).sum()}  ({(X.net > 0).mean():.3%}); max net {X.net.max()*1e4:.1f} bps")
    top = X.sort_values("net", ascending=False).head(8)[["ts", "asset", "buy", "sell", "gross", "fees", "net"]]
    print((top.assign(gross=top.gross * 1e4, fees=top.fees * 1e4, net=top.net * 1e4)).to_string(index=False))
    pos = X[X.net > 0].groupby(["asset", "buy", "sell"]).net.agg(["count", "mean", "max"])
    print("  persistent positive routes:\n", (pos * [1, 1e4, 1e4]).sort_values("count", ascending=False).head(10))
    print(f"\nTRIANGULAR ({len(T)} obs): net>0 count path1={(T.net_path1 > 0).sum()} path2={(T.net_path2 > 0).sum()}; "
          f"best {max(T.net_path1.max(), T.net_path2.max())*1e4:.1f} bps; median {T[['net_path1','net_path2']].median().mean()*1e4:.1f} bps")
    if len(O):
        print(f"\nOPTIONS PARITY ({len(O)} obs): conversion>0: {(O.conversion_edge > 0).sum()}  reversal>0: {(O.reversal_edge > 0).sum()}; "
              f"max {max(O.conversion_edge.max(), O.reversal_edge.max()):.5f} (coin units)")
        print(O.sort_values("conversion_edge", ascending=False).head(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--sleep", type=float, default=20)
    a = ap.parse_args()
    main(a.rounds, a.sleep)
