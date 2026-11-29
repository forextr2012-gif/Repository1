"""Audit E: data quality scan + validation of reconstruct_funding_from_premium vs true settlements."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qal.data.binance_vision import reconstruct_funding_from_premium
PQ = ROOT / "data" / "parquet"
UNI = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "AVAX", "LINK", "LTC",
       "TRX", "DOT", "BCH", "SUI", "NEAR", "APT", "ARB", "OP", "FIL", "ATOM"]
out = {}
# 1. manifest quality fields
m = json.loads((ROOT / "data" / "manifest.json").read_text())
bad = {k: v["quality"] for k, v in m.items() if not v.get("quality", {}).get("ok", True)}
gaps = {k: (v["quality"].get("gaps"), v["quality"].get("max_gap")) for k, v in m.items() if v.get("quality", {}).get("gaps", 0) > 0}
out["manifest_entries"] = len(m); out["manifest_not_ok"] = list(bad)[:50]; out["manifest_with_gaps"] = gaps
big = {k: v["quality"].get("abs_ret_gt_25pct") for k, v in m.items() if v.get("quality", {}).get("abs_ret_gt_25pct", 0)}
out["manifest_abs_ret_gt_25pct"] = big
# 2. independent re-scan of every parquet used by the carry / stat-alpha backtests
scan = []
for ds in ["kline_1h/binance_spot", "kline_1h/binance_perp", "funding/binance", "premium_1h/binance"]:
    for s in UNI:
        p = PQ / ds / f"{s}.parquet"
        if not p.exists():
            scan.append(dict(ds=ds, sym=s, missing=True)); continue
        df = pd.read_parquet(p); ts = pd.to_datetime(df.ts)
        step = pd.Timedelta(hours=8) if ds.startswith("funding") else pd.Timedelta(hours=1)
        full = pd.date_range(ts.min(), ts.max(), freq=step)
        r = dict(ds=ds, sym=s, rows=len(df), dups=int(ts.duplicated().sum()), monotonic=bool(ts.is_monotonic_increasing),
                 missing_steps=int(len(full.difference(ts))), start=str(ts.min()), end=str(ts.max()))
        if "close" in df and ds.startswith("kline"):
            r["zero_vol_bars"] = int((df.volume == 0).sum())
            lr = np.log(df.close).diff().abs(); r["max_abs_logret"] = float(lr.max())
        if "rate" in df:
            r["max_abs_rate"] = float(df.rate.abs().max()); r["intervals"] = sorted(df.interval_h.unique().tolist())
            r["n_recon"] = int(df.get("reconstructed", pd.Series(False)).sum())
        scan.append(r)
sc = pd.DataFrame(scan)
out["scan_summary"] = {"total_dups": int(sc.dups.sum()), "total_missing_steps": int(sc.missing_steps.sum()),
                       "non_monotonic": int((~sc.monotonic.astype(bool)).sum())}
out["scan_missing_steps_nonzero"] = sc[sc.missing_steps > 0][["ds", "sym", "missing_steps"]].to_dict("records")
sc.to_csv(ROOT / "validation_audit" / "e_scan.csv", index=False)
# spot vs perp price sanity (basis outliers)
dev = {}
for s in UNI:
    a = pd.read_parquet(PQ / f"kline_1h/binance_spot/{s}.parquet").set_index("ts").close
    b = pd.read_parquet(PQ / f"kline_1h/binance_perp/{s}.parquet").set_index("ts").close
    x = (b / a - 1).dropna()
    dev[s] = dict(max_abs_basis=float(x.abs().max()), p99=float(x.abs().quantile(0.99)))
out["spot_perp_basis"] = dev
# 3. TRX negative funding
f = pd.read_parquet(PQ / "funding/binance/TRX.parquet")
T_VA = pd.Timestamp("2026-02-27 18:15")
h = f[f.ts >= T_VA]
out["TRX"] = dict(holdout_sum=float(h.rate.sum()), holdout_apr=float(h.rate.sum() / ((pd.Timestamp("2026-11-28") - T_VA).days / 365)),
                  holdout_neg_frac=float((h.rate < 0).mean()), full_neg_frac=float((f.rate < 0).mean()),
                  monthly_apr=(f.set_index("ts").rate.resample("ME").sum() * 12).round(4).iloc[-12:].astype(float).to_dict())
out["TRX"]["monthly_apr"] = {str(k.date()): v for k, v in out["TRX"]["monthly_apr"].items()}
# 4. reconstruction accuracy on months where TRUE settlements exist (Aug-Oct 2026)
acc = []
for s in UNI:
    prem = pd.read_parquet(PQ / f"premium_1h/binance/{s}.parquet")
    rec = reconstruct_funding_from_premium(prem)
    tru = pd.read_parquet(PQ / f"funding/binance/{s}.parquet")
    tru = tru[~tru.reconstructed.astype(bool)]
    j = rec.merge(tru, on="ts", suffixes=("_rec", "_true"))
    j = j[(j.ts >= "2025-11-01") & (j.ts < "2026-11-01")]
    e = j.rate_rec - j.rate_true
    acc.append(dict(sym=s, n=len(j), corr=float(np.corrcoef(j.rate_rec, j.rate_true)[0, 1]), mae_bp=float(e.abs().mean() * 1e4),
                    bias_bp=float(e.mean() * 1e4), sum_true=float(j.rate_true.sum()), sum_rec=float(j.rate_rec.sum()),
                    sign_agree=float((np.sign(j.rate_rec) == np.sign(j.rate_true)).mean())))
    # are stored reconstructed rows identical to what the function produces?
    stored = pd.read_parquet(PQ / f"funding/binance/{s}.parquet"); stored = stored[stored.reconstructed.astype(bool)]
    jj = stored.merge(rec, on="ts", suffixes=("_st", "_fn"))
    acc[-1]["stored_vs_fn_maxdiff"] = float((jj.rate_st - jj.rate_fn).abs().max()) if len(jj) else None
    acc[-1]["recon_sum_nov26"] = float(stored.rate.sum())
A = pd.DataFrame(acc)
out["recon_accuracy_12m"] = A.round(4).to_dict("records")
out["recon_accuracy_median"] = A[["corr", "mae_bp", "bias_bp", "sign_agree"]].median().to_dict()
(ROOT / "validation_audit" / "e_data_quality.json").write_text(json.dumps(out, indent=1, default=str))
pd.set_option("display.width", 250)
print(json.dumps({k: out[k] for k in ["manifest_entries", "scan_summary", "TRX", "recon_accuracy_median"]}, indent=1, default=str))
print("manifest not ok:", out["manifest_not_ok"][:20]); print("manifest gaps:", list(gaps.items())[:20])
print("abs_ret>25%:", big)
print(sc[sc.missing_steps > 0][["ds", "sym", "missing_steps"]].to_string())
print(pd.DataFrame(dev).T.sort_values("max_abs_basis").tail(5))
print(A.round(4).to_string())
