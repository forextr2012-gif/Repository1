"""Out-of-sample test of funding reconstruction, raw vs causally calibrated (audit G7).
For each test month M in Jun..Oct 2026, pretend M is unpublished: calibrate on the 90 days before M,
reconstruct M, compare the monthly SUM with the true settlements. Writes results/reconstruction_check.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal.core import ROOT  # noqa: E402
from qal.data import binance_vision as bv, store  # noqa: E402

UNI = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "AVAX", "LINK", "LTC",
       "TRX", "DOT", "BCH", "SUI", "NEAR", "APT", "ARB", "OP", "FIL", "ATOM"]
rows = []
for s in UNI:
    f = store.load("funding", "binance", s)
    true = f[~f.reconstructed.astype(bool)][["ts", "rate"]]
    prem = store.load("premium_1h", "binance", s)
    rec_all = bv.reconstruct_funding_from_premium(prem[prem.ts >= "2026-01-01"])
    for mth in pd.period_range("2026-06", "2026-10", freq="M"):
        t0, t1 = mth.start_time, (mth + 1).start_time
        cal, diag = bv.calibrate_reconstruction(true, rec_all[rec_all.ts < t1], t0)
        tm = true[(true.ts >= t0) & (true.ts < t1)]
        mm = tm.merge(cal, on="ts", suffixes=("", "_c"))
        rows.append({"sym": s, "month": str(mth), "true_sum": mm.rate.sum(), "raw_sum": mm.rate_raw.sum(),
                     "cal_sum": mm.rate_c.sum(), "corr_fit": diag.get("corr_fit"), "applied": diag["applied"]})
df = pd.DataFrame(rows)
df["raw_err"] = (df.raw_sum - df.true_sum).abs()
df["cal_err"] = (df.cal_sum - df.true_sum).abs()
df.to_csv(ROOT / "results" / "reconstruction_check.csv", index=False)
g = df.groupby("sym")[["true_sum", "raw_err", "cal_err"]].sum()
g["raw_rel"] = g.raw_err / g.true_sum.abs()
g["cal_rel"] = g.cal_err / g.true_sum.abs()
print((g * [1e4, 1e4, 1e4, 1, 1]).round(2).rename(columns={"true_sum": "true_bps", "raw_err": "raw_abs_err_bps",
                                                         "cal_err": "cal_abs_err_bps"}).to_string())
print(f"\nTOTAL abs monthly-sum error (bps): raw {df.raw_err.sum()*1e4:.1f}  calibrated {df.cal_err.sum()*1e4:.1f}; "
      f"calibrated better in {(df.cal_err < df.raw_err).mean():.0%} of symbol-months")
# per-symbol reliability for LATER use: past OOS relative error of the calibrated monthly sum
rel = (g.cal_err / g.true_sum.abs().clip(lower=50e-4))  # floor denominator at 50 bps/5 months
out = {sym: {"oos_rel_err": float(r), "reliable": bool(r <= 0.5)} for sym, r in rel.items()}
import json  # noqa: E402
(ROOT / "results" / "reconstruction_reliability.json").write_text(json.dumps(out, indent=1))
print("unreliable (past OOS rel err > 50%):", [k for k, v in out.items() if not v["reliable"]])
