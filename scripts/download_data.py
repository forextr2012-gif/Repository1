"""Checkpointed bulk downloader. Re-running skips datasets already stored.

usage: python scripts/download_data.py [--refresh-recent]
"""
from __future__ import annotations

import argparse
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal.core import CFG, ROOT, get_logger  # noqa: E402
from qal.data import binance_vision as bv, store, venues as v  # noqa: E402

log = get_logger("download")
START, END = CFG["data"]["history_start"], CFG["data"]["history_end"]
UNIVERSE = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "AVAX", "LINK", "LTC",
            "TRX", "DOT", "BCH", "SUI", "NEAR", "APT", "ARB", "OP", "FIL", "ATOM"]


def job(name, fn, dataset, venue, sym, refresh=False):
    if store.exists(dataset, venue, sym) and not refresh:
        return f"skip {dataset}/{venue}/{sym}"
    try:
        df = fn()
        if df is None or len(df) == 0:
            return f"EMPTY {dataset}/{venue}/{sym}"
        store.save(df, dataset, venue, sym)
        return f"ok {dataset}/{venue}/{sym} rows={len(df)}"
    except Exception as e:  # keep going; failures are logged & retried next run
        log.error(f"{name} {sym}: {e}\n{traceback.format_exc(limit=2)}")
        return f"FAIL {dataset}/{venue}/{sym}: {str(e)[:120]}"


def binance_funding_full(sym):
    """True settlements from the monthly archive; the in-progress month is reconstructed from the premium
    index, then bias-corrected causally (audit G7) and flagged reconstructed=True / recon_reliable."""
    import json
    f = bv.funding_rates(f"{sym}USDT", START, END)
    last = f.ts.max() if len(f) else pd.Timestamp(START)
    prem = bv.klines(f"{sym}USDT", "1h", str((last - pd.Timedelta(days=95)).date()), END, kind="premiumIndexKlines")
    if len(prem):
        ih = int(f.interval_h.iloc[-1]) if len(f) else 8
        rec_all = bv.reconstruct_funding_from_premium(prem, interval_h=ih)
        rec, diag = bv.calibrate_reconstruction(f, rec_all, last + pd.Timedelta(hours=1))
        relp = ROOT / "results" / "reconstruction_reliability.json"
        rel = json.loads(relp.read_text()).get(sym, {}).get("reliable", True) if relp.exists() else True
        rec["recon_reliable"] = rel
        log.info(f"{sym} reconstruction calibration: {diag}, reliable={rel}")
        f = pd.concat([f.assign(reconstructed=False, recon_reliable=True), rec], ignore_index=True)
    return f


def okx_funding_full(sym):
    inst = f"{sym}-USDT-SWAP"
    a = v.okx_funding_archive(inst, START, END)
    r = v.okx_funding(inst, str((pd.Timestamp(END) - pd.Timedelta(days=88)).date()), END)
    return pd.concat([a, r]).drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)


def main(refresh_recent=False):
    jobs = []
    for s in UNIVERSE:
        jobs += [
            ("bn_funding", lambda s=s: binance_funding_full(s), "funding", "binance", s),
            ("bn_perp_1h", lambda s=s: bv.klines(f"{s}USDT", "1h", START, END, "um"), "kline_1h", "binance_perp", s),
            ("bn_spot_1h", lambda s=s: bv.klines(f"{s}USDT", "1h", START, END, "spot"), "kline_1h", "binance_spot", s),
            ("bn_prem_1h", lambda s=s: bv.klines(f"{s}USDT", "1h", START, END, "um", "premiumIndexKlines"),
             "premium_1h", "binance", s),
            ("okx_funding", lambda s=s: okx_funding_full(s), "funding", "okx", s),
            ("okx_perp_1h", lambda s=s: v.okx_candles(f"{s}-USDT-SWAP", START, END), "kline_1h", "okx_perp", s),
            ("hl_funding", lambda s=s: v.hyperliquid_funding(s, START, END), "funding", "hyperliquid", s),
            ("bitget_funding", lambda s=s: v.bitget_funding(f"{s}USDT", START, END), "funding", "bitget", s),
            ("gate_funding", lambda s=s: v.gate_funding(f"{s}_USDT", START, END), "funding", "gate", s),
            ("mexc_funding", lambda s=s: v.mexc_funding(f"{s}_USDT", START, END), "funding", "mexc", s),
            ("kucoin_funding", lambda s=s: v.kucoin_funding("XBTUSDTM" if s == "BTC" else f"{s}USDTM",
                                                             str((pd.Timestamp(END) - pd.Timedelta(days=180)).date()), END),
             "funding", "kucoin", s),
        ]
    for c in ["BTC", "ETH"]:
        jobs.append(("deribit_funding", lambda c=c: v.deribit_funding(f"{c}-PERPETUAL", START, END), "funding", "deribit", c))
        jobs.append(("deribit_perp_1h", lambda c=c: v.deribit_candles(f"{c}-PERPETUAL", START, END, "60"),
                     "kline_1h", "deribit_perp", c))
    with ThreadPoolExecutor(8) as ex:
        futs = [ex.submit(job, *j, refresh=refresh_recent and j[2] == "funding") for j in jobs]
        for f in futs:
            print(f.result(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-recent", action="store_true")
    main(ap.parse_args().refresh_recent)
