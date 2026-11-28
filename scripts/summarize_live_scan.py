"""Aggregate all live-scan parquet files -> results/live_scan/summary.json (actual market observations)."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal.core import ROOT  # noqa: E402

D = ROOT / "results" / "live_scan"


def load(prefix):
    fs = sorted(D.glob(f"{prefix}_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs]) if fs else pd.DataFrame()


X, T, O = load("cross"), load("tri"), load("options")
out = {}
if len(X):
    out["cross_exchange_spot_arb"] = {
        "classification": "spot-only", "size_usd": 10000, "snapshots": int(X.ts.nunique()), "obs": int(len(X)),
        "window": [str(X.ts.min()), str(X.ts.max())], "n_positive": int((X.net > 0).sum()),
        "max_net_bps": float(X.net.max() * 1e4), "median_best_route_net_bps": float(X.groupby("ts").net.max().median() * 1e4),
        "max_gross_bps": float(X.gross.max() * 1e4), "ann_return": None,
        "finding": f"{int((X.net > 0).sum())}/{len(X)} route-snapshots positive after taker fees; best {X.net.max()*1e4:.1f} bps "
                   f"(gross max {X.gross.max()*1e4:.1f} bps vs 10-60 bps round-trip taker fees)"}
if len(T):
    best = max(T.net_path1.max(), T.net_path2.max())
    out["triangular_arb_okx_kucoin"] = {
        "classification": "spot-only", "size_usd": 10000, "obs": int(len(T)), "window": [str(T.ts.min()), str(T.ts.max())],
        "n_positive": int((T.net_path1 > 0).sum() + (T.net_path2 > 0).sum()), "max_net_bps": float(best * 1e4),
        "ann_return": None,
        "finding": f"0 of {2*len(T)} cycles positive; best {best*1e4:.1f} bps; 3 taker fees = 24-30 bps drag" if best <= 0 else
                   f"{int((T.net_path1 > 0).sum() + (T.net_path2 > 0).sum())} positive cycles, best {best*1e4:.1f} bps (top-of-book only for legs 2-3)"}
if len(O):
    best = max(O.conversion_edge.max(), O.reversal_edge.max())
    out["options_put_call_parity_deribit"] = {
        "classification": "derivative", "size_usd": 0, "obs": int(len(O)), "window": [str(O.ts.min()), str(O.ts.max())],
        "n_positive": int((O.conversion_edge > 0).sum() + (O.reversal_edge > 0).sum()), "max_edge_coin": float(best),
        "ann_return": None,
        "finding": f"{int((O.conversion_edge > 0).sum() + (O.reversal_edge > 0).sum())} of {2*len(O)} conversion/reversal checks "
                   f"positive after fees; best {best:.5f} coin units"}
(D / "summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
