"""PAPER_TRADING engine: forward-tests the funding-carry candidate on live OKX data.

Strategy under test (pre-registered, unchanged from research): spot-long / perp-short on OKX for
assets whose trailing-21-settlement mean funding > 10% APR; exit when < 0% APR. $10k per leg.
Fills: simulated by walking the LIVE order book at decision time, then re-walking a second
snapshot fetched after a latency delay for the second leg; partial fills if depth is insufficient;
taker fees from config. Funding credited from OKX realised funding history after each settlement.
State persists in results/paper/state.json; every event appended to results/paper/ledger.jsonl.
NO ORDERS ARE EVER SENT. Mode is asserted PAPER_TRADING.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from qal.core import ROOT, Mode, assert_mode, get_logger
from qal.costs import FEES
from qal.data import venues as v
from qal.risk import manager as rm

log = get_logger("paper")
DIR = ROOT / "results" / "paper"
DIR.mkdir(parents=True, exist_ok=True)
STATE = DIR / "state.json"
LEDGER = DIR / "ledger.jsonl"
ASSETS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "LINK", "AVAX", "LTC", "SUI"]
K, E_IN, E_OUT, SIZE, LEV = 21, 0.10, 0.0, 10_000.0, 2.0
START_EQUITY = 100_000.0


def _ledger(ev: dict):
    ev["ts"] = pd.Timestamp.now("UTC").isoformat()
    ev["data_kind"] = "live_paper_trading"
    with open(LEDGER, "a") as f:
        f.write(json.dumps(ev, default=float) + "\n")


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"cash": START_EQUITY, "positions": {}, "last_funding_ts": {}, "equity_peak": START_EQUITY,
            "halted": False, "started": pd.Timestamp.now("UTC").isoformat(), "realized": {"funding": 0.0, "fees": 0.0,
                                                                                         "slippage": 0.0}}


def save_state(s: dict):
    STATE.write_text(json.dumps(s, indent=1, default=float))


_INST: dict = {}


def _contract(a: str) -> tuple[float, float]:
    """(contract value in base units, lot size in base units) for the OKX USDT swap."""
    if not _INST:
        for i in v.okx_instruments("SWAP"):
            _INST[i["instId"]] = (float(i["ctVal"]), float(i["lotSz"]) * float(i["ctVal"]))
    return _INST[f"{a}-USDT-SWAP"]


def _perp_book_base(a: str) -> dict:
    """OKX swap book with sizes converted from contracts to base units."""
    ct, _ = _contract(a)
    b = v.okx_book(f"{a}-USDT-SWAP", 400)
    return {"bids": [(p, q * ct) for p, q in b["bids"]], "asks": [(p, q * ct) for p, q in b["asks"]], "ts": b["ts"]}


def _fill(book: dict, side: str, usd: float) -> tuple[float, float, float]:
    """Walk book -> (avg_px, filled_qty, filled_usd)."""
    levels = book["asks"] if side == "buy" else book["bids"]
    rem, cost, qty = usd, 0.0, 0.0
    for px, q in levels:
        take = min(rem, px * q)
        cost += take; qty += take / px; rem -= take
        if rem <= 1e-9:
            break
    return (cost / qty if qty else float("nan")), qty, cost


def trailing_apr(asset: str) -> float:
    end = pd.Timestamp.now("UTC").tz_localize(None)
    f = v.okx_funding(f"{asset}-USDT-SWAP", str((end - pd.Timedelta(days=10)).date()), str(end.date() + pd.Timedelta(days=1)))
    if len(f) < K:
        return float("nan")
    return float(f.rate.tail(K).mean() * 3 * 365)


def accrue_funding(s: dict):
    for a, pos in s["positions"].items():
        f = v.okx_funding(f"{a}-USDT-SWAP", str((pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=2)).date()),
                          str((pd.Timestamp.now("UTC").tz_localize(None) + pd.Timedelta(days=1)).date()))
        last = pd.Timestamp(s["last_funding_ts"].get(a, pos["opened"])).tz_localize(None)
        new = f[f.ts > last]
        for _, r in new.iterrows():
            px = v.okx_book(f"{a}-USDT-SWAP", 5)
            mark = (px["bids"][0][0] + px["asks"][0][0]) / 2
            amt = pos["perp_qty"] * mark * r.rate  # short perp receives when rate>0
            s["cash"] += amt
            s["realized"]["funding"] += amt
            _ledger({"event": "funding", "asset": a, "rate": r.rate, "settle_ts": str(r.ts), "amount": amt})
            s["last_funding_ts"][a] = str(r.ts)


def open_pair(s: dict, a: str, latency_s: float = 0.25):
    spot_b = v.okx_book(f"{a}-USDT", 400)
    px_s, q_s, usd_s = _fill(spot_b, "buy", SIZE)
    time.sleep(latency_s)
    perp_b = _perp_book_base(a)
    ct, lot = _contract(a)
    q_perp = (q_s // lot) * lot  # contract-size rounding -> small residual delta
    px_p, q_p, usd_p = _fill(perp_b, "sell", q_perp * perp_b["bids"][0][0])
    mid_s = (spot_b["bids"][0][0] + spot_b["asks"][0][0]) / 2
    mid_p = (perp_b["bids"][0][0] + perp_b["asks"][0][0]) / 2
    fee = usd_s * FEES["okx"]["spot_taker"] + usd_p * FEES["okx"]["perp_taker"]
    slip = (px_s - mid_s) * q_s + (mid_p - px_p) * q_p
    s["cash"] -= usd_s + fee + usd_p / LEV  # spot purchase + perp margin
    s["positions"][a] = {"spot_qty": q_s, "spot_px": px_s, "perp_qty": q_p, "perp_px": px_p, "margin": usd_p / LEV,
                         "opened": pd.Timestamp.now("UTC").tz_localize(None).isoformat(), "residual_delta_qty": q_s - q_p}
    s["realized"]["fees"] += fee
    s["realized"]["slippage"] += slip
    _ledger({"event": "open", "asset": a, "spot_px": px_s, "perp_px": px_p, "spot_qty": q_s, "perp_qty": q_p,
             "fee": fee, "slippage_usd": slip, "fill_ratio_spot": usd_s / SIZE})


def close_pair(s: dict, a: str):
    pos = s["positions"].pop(a)
    spot_b = v.okx_book(f"{a}-USDT", 400)
    px_s, q_s, usd_s = _fill(spot_b, "sell", pos["spot_qty"] * spot_b["bids"][0][0])
    perp_b = _perp_book_base(a)
    px_p, q_p, usd_p = _fill(perp_b, "buy", pos["perp_qty"] * perp_b["asks"][0][0])
    perp_pnl = (pos["perp_px"] - px_p) * pos["perp_qty"]
    fee = usd_s * FEES["okx"]["spot_taker"] + usd_p * FEES["okx"]["perp_taker"]
    s["cash"] += usd_s + pos["margin"] + perp_pnl - fee
    s["realized"]["fees"] += fee
    _ledger({"event": "close", "asset": a, "spot_px": px_s, "perp_px": px_p, "perp_pnl": perp_pnl, "fee": fee})


def mark_to_market(s: dict) -> float:
    eq = s["cash"]
    for a, pos in s["positions"].items():
        sb = v.okx_book(f"{a}-USDT", 5)
        pb = _perp_book_base(a)
        eq += pos["spot_qty"] * sb["bids"][0][0] + pos["margin"] + (pos["perp_px"] - pb["asks"][0][0]) * pos["perp_qty"]
    return eq


def tick():
    assert_mode(Mode.PAPER_TRADING)
    s = load_state()
    accrue_funding(s)
    st = rm.RiskState(equity_peak=s["equity_peak"], equity=mark_to_market(s), halted=s["halted"])
    signals = {}
    for a in ASSETS:
        try:
            signals[a] = trailing_apr(a)
        except Exception as e:
            log.warning(f"signal {a}: {e}")
    for a, apr in signals.items():
        if a in s["positions"] and (apr < E_OUT or st.halted):
            close_pair(s, a)
        elif a not in s["positions"] and apr > E_IN:
            ok, why = rm.pre_trade_check(st, "okx", 2 * SIZE, LEV, {})
            if ok:
                open_pair(s, a)
            else:
                _ledger({"event": "risk_reject", "asset": a, "reason": why})
    eq = mark_to_market(s)
    st = rm.update_drawdown(st, eq)
    s["equity_peak"], s["halted"] = st.equity_peak, st.halted
    snap = {"event": "mark", "equity": eq, "n_positions": len(s["positions"]), "signals_apr": signals,
            "return_on_capital": eq / START_EQUITY - 1, **{f"realized_{k}": x for k, x in s["realized"].items()}}
    _ledger(snap)
    save_state(s)
    log.info(f"paper tick equity={eq:,.2f} positions={list(s['positions'])}")
    return snap
