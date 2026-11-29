"""Microstructure: order-book imbalance (OBI) on OKX perps [OBS: live recorded L2].

Records top-5 levels at ~1 Hz, then tests: does OBI_t predict mid(t+h) - mid(t)?
Economic test: taker strategy needs |predicted move| > half-spread*2 + 2*taker fee (~10 bps RT);
maker strategy needs fill + adverse selection < spread capture (reported as conditional move after
imbalance -> direction of adverse selection for a passive quote on the thin side).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal.core import ROOT  # noqa: E402
from qal.data import http  # noqa: E402

OUT = ROOT / "results" / "obi"
OUT.mkdir(parents=True, exist_ok=True)


def record(inst: str, seconds: int) -> pd.DataFrame:
    rows, t_end = [], time.time() + seconds
    while time.time() < t_end:
        t = time.time()
        try:
            d = http.get("https://www.okx.com/api/v5/market/books", params={"instId": inst, "sz": 5})["data"][0]
            b = [(float(p), float(q)) for p, q, *_ in d["bids"]]
            a = [(float(p), float(q)) for p, q, *_ in d["asks"]]
            rows.append({"ts": int(d["ts"]), "bid": b[0][0], "ask": a[0][0], "bq1": b[0][1], "aq1": a[0][1],
                         "bq5": sum(q for _, q in b), "aq5": sum(q for _, q in a)})
        except Exception:
            pass
        time.sleep(max(0, 1.0 - (time.time() - t)))
    df = pd.DataFrame(rows).drop_duplicates("ts")
    df["ts"] = pd.to_datetime(df.ts, unit="ms")
    return df


def analyse(df: pd.DataFrame, inst: str) -> dict:
    df = df.set_index("ts").sort_index()
    df["mid"] = (df.bid + df.ask) / 2
    df["spread_bps"] = (df.ask - df.bid) / df.mid * 1e4
    df["obi1"] = (df.bq1 - df.aq1) / (df.bq1 + df.aq1)
    df["obi5"] = (df.bq5 - df.aq5) / (df.bq5 + df.aq5)
    res = {"inst": inst, "n": int(len(df)), "window": [str(df.index.min()), str(df.index.max())],
           "median_spread_bps": float(df.spread_bps.median())}
    for h in [1, 5, 10, 30]:
        fwd = (df.mid.shift(-h) / df.mid - 1) * 1e4
        for k in ["obi1", "obi5"]:
            x = df[k]; ok = fwd.notna() & x.notna()
            ic = float(np.corrcoef(x[ok], fwd[ok])[0, 1]) if ok.sum() > 30 else np.nan
            top = fwd[ok & (x > 0.6)].mean(); bot = fwd[ok & (x < -0.6)].mean()
            res[f"{k}_h{h}s"] = {"ic": ic, "fwd_bps_when_obi>0.6": float(top) if top == top else None,
                                 "fwd_bps_when_obi<-0.6": float(bot) if bot == bot else None,
                                 "abs_fwd_move_p90_bps": float(fwd[ok].abs().quantile(0.9))}
    rt_taker = 2 * 5.0 + res["median_spread_bps"]
    best = max(abs(v["fwd_bps_when_obi>0.6"] or 0) for k, v in res.items() if isinstance(v, dict))
    res["taker_rt_cost_bps"] = rt_taker
    res["verdict"] = ("REJECTED: conditional moves after extreme imbalance ({:.2f} bps) << taker round-trip cost "
                      "({:.1f} bps)".format(best, rt_taker)) if best < rt_taker else "CANDIDATE"
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=1200)
    ap.add_argument("--inst", default="BTC-USDT-SWAP")
    a = ap.parse_args()
    df = record(a.inst, a.seconds)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    df.to_parquet(OUT / f"{a.inst}_{stamp}.parquet")
    r = analyse(df, a.inst)
    (OUT / f"report_{a.inst}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
