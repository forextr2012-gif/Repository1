"""Strategy family 1: spot-long / perp-short funding carry (cash-and-carry on perpetuals).

Pipeline:
 0. Reproduce the preliminary Oct-30..Nov-28 2026 funding screen.
 1. Build hourly panels (Binance spot vs Binance USD-M perp, true settled funding;
    in-progress month reconstructed from premium index and flagged).
 2. Pre-registered parameter grid; signal uses only settlements strictly before decision time.
 3. Chronological split: train 50% / validation 25% / untouched holdout 25%.
    Params chosen on TRAIN only (portfolio net Sharpe), reported on VALID, then HOLDOUT once.
 4. Cost stress 1x/1.5x/2x, capacity at several sizes, bootstrap CI, DSR with n_trials.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal import registry  # noqa: E402
from qal.backtest import carry  # noqa: E402
from qal.core import CFG, ROOT, get_logger  # noqa: E402
from qal.costs import leg_cost  # noqa: E402
from qal.data import panel, store  # noqa: E402
from qal.validation import stats  # noqa: E402

log = get_logger("funding_carry")
OUT = ROOT / "results" / "funding_carry"
OUT.mkdir(parents=True, exist_ok=True)
VC = CFG["validation"]
RF = VC["risk_free_annual"]
LEV = CFG["risk"]["perp_leverage"]
UNIVERSE = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "AVAX", "LINK", "LTC",
            "TRX", "DOT", "BCH", "SUI", "NEAR", "APT", "ARB", "OP", "FIL", "ATOM"]
MAJORS = {"BTC", "ETH"}
SIZE_PER_ASSET = 100_000  # USD one-leg notional per asset for the base case


def reproduce_screen():
    rows = []
    for s in ["BTC", "XRP", "DOGE", "SOL", "BNB", "ETH"]:
        f = store.load("funding", "binance", s)
        w = f[(f.ts >= "2026-10-30") & (f.ts < "2026-11-29")]  # 90 settlements: Oct-30 00:00 .. Nov-28 16:00 UTC
        brief = {"BTC": 0.471712, "XRP": 0.411073, "DOGE": 0.279220, "SOL": 0.222443, "BNB": 0.216361, "ETH": 0.185602}
        rows.append({"asset": s, "settlements": len(w), "gross_funding_pct": w.rate.sum() * 100,
                     "brief_pct": brief[s], "diff_bp": (w.rate.sum() * 100 - brief[s]) * 100,
                     "n_reconstructed": int(w.get("reconstructed", pd.Series(False)).astype(bool).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "screen_reproduction.csv", index=False)
    return df


def cost_series(df: pd.DataFrame, sym: str, notional_usd: float, mult: float = 1.0, maker=False) -> np.ndarray:
    """Time-varying one-side cost (both legs) using trailing-30d ADV & vol -- strictly causal.
    Audit fix G9: no backward fill. Until 24h of history exist, vol defaults to a conservative 5%/day and
    ADV is unknown -> leg_cost charges its 1% impact fallback (i.e. entry is effectively penalised)."""
    hs = 0.5e-4 if sym in MAJORS else 1.5e-4  # half-spread assumption (conservative vs live snapshots)
    lr = np.log(df.pb).diff()
    sig_d = (lr.rolling(24 * 30, min_periods=24).std() * math.sqrt(24)).fillna(0.05).to_numpy()
    n_h = df.qv_spot.rolling(24 * 30, min_periods=24).count() / 24  # days of history actually in window
    adv_s = (df.qv_spot.rolling(24 * 30, min_periods=24).sum() / n_h).to_numpy()
    adv_p = (df.qv_perp.rolling(24 * 30, min_periods=24).sum() / n_h).to_numpy()
    out = np.empty(len(df))
    for i in range(len(df)):
        a = leg_cost("binance", "spot", notional_usd, adv_s[i], sig_d[i], hs, maker, mult=mult).total
        b = leg_cost("binance", "perp", notional_usd, adv_p[i], sig_d[i], hs * 0.6, maker, mult=mult).total
        out[i] = a + b
    return out


def signal(df: pd.DataFrame, k: int, e_in: float, e_out: float, min_hold_h: int = 0) -> np.ndarray:
    """Hysteresis on trailing mean of last k settlements (annualised). Decision at hour t uses
    settlements with ts <= t (rate settled at t is public at t; position for (t, t+1] decided at t)."""
    settle = df.frb != 0
    ih = df.index.to_series().diff().dt.total_seconds().div(3600).median()
    rates = df.frb[settle]
    per_year = 365 * 24 / max(rates.index.to_series().diff().dt.total_seconds().div(3600).median(), 1)
    tm = rates.rolling(k, min_periods=k).mean() * per_year
    tm = tm.reindex(df.index).ffill().to_numpy()
    pos = np.zeros(len(df))
    cur, held = 0.0, 0
    for i in range(len(df)):
        x = tm[i]
        if np.isnan(x):
            pos[i] = 0
            continue
        if cur == 0 and x > e_in:
            cur, held = 1.0, 0
        elif cur == 1 and x < e_out and held >= min_hold_h:
            cur = 0.0
        held += 1
        pos[i] = cur
    return pos


def evaluate(results: dict, lo, hi, sr_trials_std=None, n_trials=1):
    """Equal-weight portfolio across assets (capital split 1/N incl. idle), daily.
    Deployed fraction per day = average over assets of the share of the day each pair was open; rf is
    charged only on that fraction (idle capital earns rf) -- audit fix G5."""
    daily, dep = [], []
    gross_f, gross_b, cst, expo = 0, 0, 0, []
    for sym, r in results.items():
        m = (r["pnl"].index >= lo) & (r["pnl"].index < hi)
        daily.append(carry.daily(r["pnl"][m]).rename(sym))
        dep.append(r["exposure"][m].gt(0).astype(float).resample("1D").mean().rename(sym))
        gross_f += r["funding"][m].sum()
        gross_b += r["basis"][m].sum()
        cst += r["cost"][m].sum()
        expo.append(r["exposure"][m].gt(0).mean())
    d = pd.concat(daily, axis=1).fillna(0)
    port = d.mean(axis=1)
    deployed = pd.concat(dep, axis=1).reindex(port.index).fillna(0).mean(axis=1)
    n = len(results)
    s = stats.summarize(port, 365, RF, n_boot=1000, deployed=deployed, n_trials=n_trials, sr_trials_std=sr_trials_std)
    s.update({"funding_pnl": gross_f / n, "basis_pnl": gross_b / n, "cost": cst / n,
              "gross_pnl": (gross_f + gross_b) / n, "net_pnl": (gross_f + gross_b - cst) / n,
              "time_in_market": float(np.mean(expo)), "days": len(port)})
    s["_deployed"] = deployed
    return s, port, d


def excess_sharpe_daily(port: pd.Series, deployed: pd.Series) -> float:
    """Per-day Sharpe of excess over rf-on-deployed (selection objective; no vol guard)."""
    ex = port - RF / 365 * deployed.reindex(port.index).fillna(0)
    sd = ex.std()
    return float(ex.mean() / sd) if sd > 1e-15 else np.nan


def main():
    print("== 0. screen reproduction ==")
    print(reproduce_screen().to_string(index=False))

    panels = {}
    for s in UNIVERSE:
        p = panel.carry_panel(s)
        if len(p) > 24 * 200:
            panels[s] = p
    print("assets with panels:", list(panels))
    idx = pd.DatetimeIndex(sorted(set().union(*[p.index for p in panels.values()])))
    t_tr, t_va = stats.chrono_split(idx, VC["train_frac"], VC["valid_frac"])
    t0, t1 = idx.min(), idx.max() + pd.Timedelta(hours=1)
    print(f"train {t0}..{t_tr}  valid ..{t_va}  holdout ..{t1}")
    costs = {s: cost_series(p, s, SIZE_PER_ASSET) for s, p in panels.items()}

    grid = [("always_on", dict())]
    for k, e_in, eo_frac, mh in itertools.product([3, 9, 21, 42], [0.05, 0.10, 0.15, 0.20], [0.0, 0.5], [0, 72]):
        grid.append(("hysteresis", dict(k=k, e_in=e_in, e_out=e_in * eo_frac, min_hold_h=mh)))
    n_trials = len(grid)
    registry.clear_family("funding_carry")

    def run_variant(name, prm, mult=1.0, size=SIZE_PER_ASSET, assets=None):
        res = {}
        for s, p in panels.items():
            if assets and s not in assets:
                continue
            tgt = np.ones(len(p)) if name == "always_on" else signal(p, **prm)
            cs = costs[s] if (mult == 1.0 and size == SIZE_PER_ASSET) else cost_series(p, s, size, mult)
            res[s] = carry.run(p, tgt, cs, lev=LEV)
            res[s]["target"] = tgt
        return res

    print("\n== 2. grid on TRAIN ==")
    rows = []
    for name, prm in grid:
        res = run_variant(name, prm)
        tr, port_tr, _ = evaluate(res, t0, t_tr)
        tr_sr = excess_sharpe_daily(port_tr, tr.pop("_deployed"))
        registry.log_experiment("spot_perp_carry", "funding_carry", name, prm, "train", tr, n_trials)
        rows.append({"variant": name, **prm, "train_sharpe": tr_sr, "train_ann": tr["ann_return"],
                     "train_net": tr["net_pnl"], "train_cost": tr["cost"], "tim": tr["time_in_market"],
                     "_res": res})
    tab = pd.DataFrame(rows).sort_values("train_sharpe", ascending=False)
    tab.drop(columns="_res").to_csv(OUT / "train_grid.csv", index=False)
    print(tab.drop(columns="_res").head(10).to_string(index=False))

    best = tab.iloc[0]
    bprm = {k: best[k] for k in ["k", "e_in", "e_out", "min_hold_h"] if k in best and not pd.isna(best[k])}
    if best.variant == "hysteresis":
        bprm = {"k": int(bprm["k"]), "e_in": float(bprm["e_in"]), "e_out": float(bprm["e_out"]),
                "min_hold_h": int(bprm["min_hold_h"])}
    res = best["_res"]
    sr_std = float(tab.train_sharpe.std())  # empirical dispersion of per-day trial Sharpes (audit: DSR input)
    report = {"n_trials": n_trials, "best_variant": best.variant, "best_params": bprm,
              "splits": {"train": [str(t0), str(t_tr)], "valid": [str(t_tr), str(t_va)], "holdout": [str(t_va), str(t1)]}}
    for split, (a, b) in {"train": (t0, t_tr), "valid": (t_tr, t_va), "holdout": (t_va, t1)}.items():
        s, port, per_asset = evaluate(res, a, b, sr_trials_std=sr_std, n_trials=n_trials)
        dep = s.pop("_deployed")
        ex = port - RF / 365 * dep
        s["dsr"] = stats.deflated_sharpe(ex, n_trials, sr_std) if split == "train" else stats.psr(ex)
        s["dsr_trial_sr_std"] = sr_std
        report[split] = s
        port.to_csv(OUT / f"best_daily_{split}.csv")
        registry.log_experiment("spot_perp_carry", "funding_carry", best.variant, bprm, split, s, n_trials)
    # always-on reference on all splits
    ao = run_variant("always_on", {})
    report["always_on"] = {}
    for sp, (a, b) in {"train": (t0, t_tr), "valid": (t_tr, t_va), "holdout": (t_va, t1)}.items():
        s_ = evaluate(ao, a, b)[0]
        s_.pop("_deployed")
        report["always_on"][sp] = s_

    print("\n== 3. cost stress (holdout) ==")
    stress = {}
    for mult in CFG["costs"]["stress_multipliers"]:
        r = run_variant(best.variant, bprm, mult=mult)
        s, _, _ = evaluate(r, t_va, t1)
        stress[str(mult)] = {"ann_return": s["ann_return"], "excess_ann": s["excess_ann"], "sharpe": s["sharpe"],
                             "net_pnl": s["net_pnl"], "max_dd": s["max_dd"]}
    report["stress_holdout"] = stress
    print(json.dumps(stress, indent=1))

    print("\n== 4. capacity (full period, per-asset size) ==")
    cap = {}
    for size in [10_000, 100_000, 1_000_000, 5_000_000]:
        r = run_variant(best.variant, bprm, size=size)
        s, _, _ = evaluate(r, t0, t1)
        cap[str(size)] = {"ann_return": s["ann_return"], "excess_ann": s["excess_ann"], "sharpe_raw": s["sharpe_raw"],
                          "cost": s["cost"]}
    report["capacity_full_period"] = cap
    print(json.dumps(cap, indent=1))

    # per-asset holdout contribution
    _, _, per_asset = evaluate(res, t_va, t1)
    report["holdout_per_asset_total"] = per_asset.sum().sort_values().to_dict()
    # full-period daily for dashboard
    _, full, _ = evaluate(res, t0, t1)
    full.to_csv(OUT / "best_daily_full.csv")
    # ---- 5. walk-forward variant selection (every 30d choose best trailing-180d EXCESS Sharpe) ----
    # Audit fix G10: the WF result is NOT a concatenation of per-variant P&L. Each asset's hourly target is
    # stitched from the chosen variant per window and re-run through the kernel, so switching between
    # variants pays real entry/exit costs, and an open position at the end pays its exit.
    port_by_var, dep_by_var, keys = {}, {}, []
    for i_, row in tab.iterrows():
        e_, pd_, _ = evaluate(row["_res"], t0, t1)
        key = (row.variant, row.get("k"), row.get("e_in"), row.get("e_out"), row.get("min_hold_h"))
        port_by_var[key], dep_by_var[key] = pd_, e_.pop("_deployed")
        keys.append((key, row["_res"]))
    PV, DV = pd.DataFrame(port_by_var), pd.DataFrame(dep_by_var)
    EX = PV - RF / 365 * DV
    stitched = {s_: np.zeros(len(p_)) for s_, p_ in panels.items()}
    choices = []
    wf_start = None
    for (a, b, c) in stats.walk_forward(PV.index, 180, 30):
        tr = EX[(EX.index >= a) & (EX.index < b)]
        sr = tr.mean() / tr.std().replace(0, np.nan)
        pick = sr.idxmax()
        pres = dict(keys)[pick]
        wf_start = b if wf_start is None else wf_start
        for s_, p_ in panels.items():
            m = (p_.index >= b) & (p_.index < c)
            stitched[s_][m] = pres[s_]["target"][m]
        choices.append({"from": str(b.date()), "pick": str(pick), "trailing_excess_sr_daily": float(sr.max())})
    wf_res = {s_: carry.run(p_, stitched[s_], costs[s_], lev=LEV) for s_, p_ in panels.items()}
    _, wf, _ = evaluate(wf_res, wf_start, t1)
    wf_dep = evaluate(wf_res, wf_start, t1)[0]["_deployed"]
    wf.to_csv(OUT / "walk_forward_daily.csv")

    def _wf(a, b, **kw):
        m = (wf.index >= a) & (wf.index < b)
        return stats.summarize(wf[m], 365, RF, deployed=wf_dep[m], **kw)
    report["walk_forward"] = {"oos_all": _wf(wf_start, t1, n_trials=n_trials),
                              "oos_valid": _wf(t_tr, t_va), "oos_holdout": _wf(t_va, t1),
                              "oos_last_90d": _wf(wf.index.max() - pd.Timedelta(days=90), t1),
                              "n_switches": int(sum(1 for i in range(1, len(choices)) if choices[i]["pick"] != choices[i - 1]["pick"])),
                              "switching_costs_included": True, "choices": choices}
    # WF cost stress (1.5x / 2x) with the same stitched targets
    report["walk_forward"]["stress_holdout"] = {}
    for mult in CFG["costs"]["stress_multipliers"]:
        rr = {s_: carry.run(p_, stitched[s_], cost_series(p_, s_, SIZE_PER_ASSET, mult) if mult != 1.0 else costs[s_],
                            lev=LEV) for s_, p_ in panels.items()}
        e_ = evaluate(rr, t_va, t1)[0]
        report["walk_forward"]["stress_holdout"][str(mult)] = {"ann_return": e_["ann_return"], "excess_ann": e_["excess_ann"]}
    # sensitivity: every variant's valid & holdout (reported, NOT used for selection)
    sens = []
    for key, s_ in PV.items():
        sens.append({"variant": str(key), "train_sr": stats.sharpe(s_[s_.index < t_tr], 365),
                     "valid_sr": stats.sharpe(s_[(s_.index >= t_tr) & (s_.index < t_va)], 365),
                     "holdout_sr": stats.sharpe(s_[s_.index >= t_va], 365),
                     "holdout_ann": stats.annualized(s_[s_.index >= t_va], 365)})
    pd.DataFrame(sens).to_csv(OUT / "sensitivity_all_variants.csv", index=False)
    for k_, v_ in report["walk_forward"].items():
        if k_ != "choices":
            if not isinstance(v_, dict) or "ann_return" not in v_:
                continue
            print(f"WF {k_:12s} ann={v_['ann_return']:.2%} excess={v_['excess_ann']:+.2%} deployed={v_['deployed_mean']:.0%} "
                  f"raw_sr={v_['sharpe_raw']:.2f} mdd={v_['max_dd']:.2%} p_excess={v_['p_excess']:.3f}")
    sdf = pd.DataFrame(sens)
    print("variants with holdout raw SR>0:", int((sdf.holdout_sr > 0).sum()), "/", len(sdf),
          " median holdout ann:", f"{sdf.holdout_ann.median():.2%}", " best holdout ann:", f"{sdf.holdout_ann.max():.2%}")
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print("\n== summary ==")
    for sp in ["train", "valid", "holdout"]:
        r = report[sp]
        print(f"{sp:8s} ann={r['ann_return']:.2%} excess={r['excess_ann']:+.2%} p_ex={r['p_excess']:.3f} raw={r['sharpe_raw']:.2f} "
              f"mdd={r['max_dd']:.2%} funding={r['funding_pnl']:.4f} basis={r['basis_pnl']:.4f} "
              f"cost={r['cost']:.4f} tim={r['time_in_market']:.2f} p(mean<=0)={r['p_mean_le_0']:.3f}")
    for sp in ["train", "valid", "holdout"]:
        r = report["always_on"][sp]
        print(f"always_on {sp:8s} ann={r['ann_return']:.2%} excess={r['excess_ann']:+.2%} mdd={r['max_dd']:.2%}")
    return report


if __name__ == "__main__":
    main()
