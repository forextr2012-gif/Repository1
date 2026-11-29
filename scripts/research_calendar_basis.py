"""Strategy family 3: dated-futures cash-and-carry (long spot, short Deribit dated future, hold to expiry)
and its variant: perp/future calendar spread (long perp, short future; pays perp funding).

Entry rule (daily at 08:00 UTC, causal): annualised basis = (F/S - 1) * 365/days_to_expiry > threshold,
no position currently open; contract choice = nearest monthly/quarterly expiry with 20..120 days left.
Hold to expiry (future converges to index; Binance spot used as index proxy -> small tracking error).
Inverse futures collateralised by the spot coin are liquidation-free in coin terms, so we use lev=5
(notional 0.833 of committed capital) as a conservative buffer.
Costs: spot taker + slippage, future taker 5bp + slippage, delivery fee 2.5bp, transfer $15/$5.
"""
from __future__ import annotations

import calendar
import itertools
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal import registry  # noqa: E402
from qal.backtest import carry  # noqa: E402
from qal.core import CFG, ROOT  # noqa: E402
from qal.data import panel, store, venues as v  # noqa: E402
from qal.validation import stats  # noqa: E402

OUT = ROOT / "results" / "calendar_basis"
OUT.mkdir(parents=True, exist_ok=True)
RF = CFG["validation"]["risk_free_annual"]
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def last_fridays(start="2023-12", end="2027-09"):
    for p in pd.period_range(start, end, freq="M"):
        y, m = p.year, p.month
        d = max(w[calendar.FRIDAY] for w in calendar.monthcalendar(y, m))
        yield date(y, m, d)


def name(c, d):
    return f"{c}-{d.day}{MON[d.month - 1]}{str(d.year)[2:]}"


def download(c):
    got = {}
    for d in last_fridays():
        nm = name(c, d)
        expiry = pd.Timestamp(d) + pd.Timedelta(hours=8)
        if store.exists("kline_1h", "deribit_fut", nm):
            df = store.load("kline_1h", "deribit_fut", nm)
            df = df[(df.close > 0) & (df.open > 0)].reset_index(drop=True)  # audit G11: zero-price listing bars
        else:
            start = str((expiry - pd.Timedelta(days=200)).date())
            end = str(min(expiry, pd.Timestamp("2026-11-28")).date())
            if pd.Timestamp(start) > pd.Timestamp("2026-11-28"):
                continue
            try:
                df = v.deribit_candles(nm, start, end, "60")
            except Exception as e:
                print("fail", nm, e)
                continue
            if len(df):
                store.save(df, "kline_1h", "deribit_fut", nm, {"expiry": str(expiry)})
        if len(df):
            got[nm] = (expiry, df)
    return got


def main():
    grid = list(itertools.product([0.04, 0.06, 0.08, 0.10, 0.12], [(20, 120), (40, 200)]))
    n_trials = len(grid) * 2
    registry.clear_family("calendar_basis")
    report = {"n_trials": n_trials}
    for c in ["BTC", "ETH"]:
        futs = download(c)
        spot = panel.price_at(store.load("kline_1h", "binance_spot", c))
        grid_idx = pd.date_range("2024-01-01", spot.index.max().floor("h"), freq="h")
        S = spot.reindex(grid_idx).ffill()
        fut_px = {nm: panel.price_at(df).reindex(grid_idx) for nm, (exp, df) in futs.items()}
        # audit fix G2: only enter on a bar that actually traded (stale zero-volume closes excluded)
        fut_vol = {nm: df.set_index(df.ts + pd.Timedelta(hours=1)).volume.reindex(grid_idx).fillna(0.0).to_numpy()
                   for nm, (exp, df) in futs.items()}
        exps = {nm: exp for nm, (exp, _) in futs.items()}
        print(c, "contracts:", len(futs), "first", min(exps.values()).date() if exps else None)
        # observed annualised basis panel (for research record)
        basis_obs = []
        for nm, F in fut_px.items():
            dte = (exps[nm] - grid_idx).total_seconds() / 86400
            b = (F / S - 1) * 365 / dte
            m = (dte > 7) & F.notna()
            basis_obs.append(pd.Series(b[m], grid_idx[m]).resample("1D").last().rename(nm))
        bo = pd.concat(basis_obs, axis=1)
        bo.to_csv(OUT / f"{c}_annualised_basis.csv")

        def simulate(thr, dte_rng, mult=1.0):
            """Sequential: one contract at a time, entry 08:00 UTC daily. Returns hourly pnl frame."""
            pa = np.full(len(grid_idx), np.nan); pb = np.full(len(grid_idx), np.nan)
            tgt = np.zeros(len(grid_idx))
            pa[:] = S.to_numpy()
            i, trades = 0, []
            hours = grid_idx.hour
            while i < len(grid_idx):
                t = grid_idx[i]
                if hours[i] == 8:
                    best = None
                    for nm, F in fut_px.items():
                        dte = (exps[nm] - t).total_seconds() / 86400
                        f = F.iloc[i]
                        if (dte_rng[0] <= dte <= dte_rng[1] and not np.isnan(f) and not np.isnan(S.iloc[i])
                                and fut_vol[nm][i] > 0 and f > 0):
                            ab = (f / S.iloc[i] - 1) * 365 / dte
                            if ab > thr and (best is None or ab > best[1]):
                                best = (nm, ab, dte)
                    if best:
                        nm, ab, dte = best
                        j = grid_idx.searchsorted(exps[nm])
                        if j >= len(grid_idx):  # contract not yet expired at data end -> MTM to end
                            j = len(grid_idx) - 1
                        Fp = fut_px[nm].to_numpy().copy()
                        Fp[j] = S.iloc[j]  # convergence to index at expiry
                        seg = slice(i, j + 1)
                        pb[seg] = pd.Series(Fp[seg]).ffill().to_numpy()
                        tgt[i:j] = 1
                        trades.append({"contract": nm, "entry": str(t), "exit": str(grid_idx[j]), "ann_basis": ab,
                                       "dte": dte})
                        i = j + 1
                        continue
                i += 1
            pb = np.where(np.isnan(pb), pa, pb)
            df = pd.DataFrame({"pa": pa, "pb": pb, "fra": 0.0, "frb": 0.0}, index=grid_idx)
            one_side = mult * ((0.0010 + 0.5e-4 + 0.3e-4) + (0.0005 + 1.0e-4 + 0.5e-4)) + mult * 0.5 * 0.00025
            r = carry.run(df, tgt, one_side, lev=5.0, reb_thr=10.0)
            r["pnl"] = r["pnl"] - 0  # transfer fees added below
            for tr in trades:
                r["pnl"].loc[pd.Timestamp(tr["entry"])] -= mult * 2 * 15 / 100_000  # $15 each way on $100k
            return r, trades

        rows = []
        idx = grid_idx
        t_tr, t_va = stats.chrono_split(idx, 0.5, 0.25)
        end = idx.max() + pd.Timedelta(days=1)  # include the final day (terminal exit / MTM)
        SPLITS = {"train": (idx.min(), t_tr), "valid": (t_tr, t_va), "holdout": (t_va, end)}

        def window(r, a, z, n_boot=500):
            """Single window definition for every split and every stress run (fixes 1x/1.5x mismatch)."""
            d_ = carry.daily(r["pnl"])
            dep_ = r["exposure"].gt(0).astype(float).resample("1D").mean().reindex(d_.index).fillna(0)
            m_ = (d_.index >= a) & (d_.index < z)
            return stats.summarize(d_[m_], 365, RF, n_boot=n_boot, deployed=dep_[m_])

        for thr, dr in grid:
            r, trades = simulate(thr, dr)
            tr = window(r, *SPLITS["train"])
            registry.log_experiment(f"cal_basis_{c}", "calendar_basis", "hold_to_expiry", dict(thr=thr, dte=dr),
                                    "train", tr, n_trials, classification="derivative")
            sel = tr["excess_ann"] / tr["ann_vol"] if tr.get("ann_vol", 0) > 0 else np.nan
            rows.append(dict(thr=thr, dte=dr, sharpe=sel, ann=tr.get("ann_return"), n_trades=len(trades),
                             r=r, trades=trades))
        tab = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
        b = tab.iloc[0]
        d = carry.daily(b.r["pnl"])
        rep = {"best": {"thr": b.thr, "dte": b.dte}, "trades": b.trades,
               "grid": tab.drop(columns=["r", "trades"]).to_dict("records"),
               "basis_obs_mean_by_month": {str(k.date()): float(x) for k, x in bo.mean(axis=1).resample("ME").mean().dropna().items()}}
        for sp, (a, z) in SPLITS.items():
            rep[sp] = window(b.r, a, z)
            registry.log_experiment(f"cal_basis_{c}", "calendar_basis", "hold_to_expiry", rep["best"], sp, rep[sp], n_trials)
        rep["stress_holdout"] = {}
        for m in CFG["costs"]["stress_multipliers"]:
            r, _ = simulate(b.thr, b.dte, m)
            s = window(r, *SPLITS["holdout"], n_boot=300)
            rep["stress_holdout"][str(m)] = {"ann_return": s["ann_return"], "excess_ann": s["excess_ann"],
                                             "sharpe": s["sharpe"]}
        d.to_csv(OUT / f"{c}_best_daily.csv")
        report[c] = rep
        print(f"### {c} best thr={b.thr} dte={b.dte} trades={len(b.trades)}")
        for sp in ["train", "valid", "holdout"]:
            r = rep[sp]
            print(f"  {sp:8s} ann={r['ann_return']:.2%} excess={r['excess_ann']:+.2%} dep={r['deployed_mean']:.0%} "
                  f"raw_sr={r['sharpe_raw']:.2f} mdd={r['max_dd']:.2%} p_ex={r['p_excess']:.3f}")
        print("  stress", rep["stress_holdout"])
        print("  observed mean annualised basis (last 6 months):",
              {k: round(x, 4) for k, x in list(rep["basis_obs_mean_by_month"].items())[-8:]})
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=str))
    return report


if __name__ == "__main__":
    main()
