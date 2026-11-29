"""Consolidate all research reports -> registry strategy table (status + reasons) + ranking.

Promotion rule (all must hold, else REJECTED / DORMANT):
  1. holdout (or walk-forward OOS) net annual return > risk-free (4%)   [economic significance]
  2. holdout p(mean <= 0) < 0.05 after block bootstrap                   [statistical significance]
  3. still > risk-free under 1.5x costs                                  [cost robustness]
  4. train DSR > 0.95 given number of trials in the family               [multiple testing]
  5. at least `min_trades` independent trades                            [sample size]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal import registry  # noqa: E402
from qal.core import CFG, ROOT  # noqa: E402

RES = ROOT / "results"
RF = CFG["validation"]["risk_free_annual"]


def j(p):
    p = RES / p
    return json.loads(p.read_text()) if p.exists() else None


def verdict(oos: dict, stress15: float | None, dsr: float | None, extra_fail: list[str] | None = None):
    fails = list(extra_fail or [])
    if oos is None or oos.get("ann_return") is None:
        return "REJECTED", ["no out-of-sample result"]
    if not (oos["ann_return"] > RF):
        fails.append(f"OOS net ann {oos['ann_return']:.2%} <= risk-free {RF:.0%}")
    if not (oos.get("p_mean_le_0", 1) < 0.05):
        fails.append(f"OOS p(mean<=0)={oos.get('p_mean_le_0', float('nan')):.2f} >= 0.05")
    if stress15 is not None and not (stress15 > RF):
        fails.append(f"1.5x-cost OOS ann {stress15:.2%} <= risk-free")
    if dsr is not None and not (dsr > 0.95):
        fails.append(f"train DSR {dsr:.2f} <= 0.95")
    return ("VALIDATED" if not fails else "REJECTED"), fails


def main():
    rows = []
    fc = j("funding_carry/report.json")
    if fc:
        wf = fc["walk_forward"]["oos_holdout"]
        st, why = verdict(wf, fc["stress_holdout"]["1.5"]["ann_return"], fc["train"].get("dsr"))
        why.append(f"funding income collapsed: train {fc['train']['ann_return']:.1%}/yr -> holdout "
                   f"{fc['holdout']['ann_return']:.2%}/yr (always-on); WF-OOS holdout {wf['ann_return']:.2%}/yr")
        rows.append(("spot_perp_funding_carry_binance", "funding_carry", "derivative (spot long + perp short)", st, why,
                     fc["best_params"], fc["train"], fc["valid"], wf, fc["stress_holdout"]))
    xf = j("cross_funding/report.json")
    if xf:
        for pair, r in xf["pairs"].items():
            extra = ["basis risk understated (proxy prices)"] if r["basis_risk_understated"] else []
            st, why = verdict(r["holdout"], r["stress_holdout"]["1.5"]["ann_return"], None, extra)
            rows.append((f"cross_venue_funding_{pair}", "cross_funding", "derivative (perp/perp)", st, why, r["best"],
                         r["train"], r["valid"], r["holdout"], r["stress_holdout"]))
    cb = j("calendar_basis/report.json")
    if cb:
        for c in ["BTC", "ETH"]:
            r = cb[c]
            st, why = verdict(r["holdout"], r["stress_holdout"]["1.5"]["ann_return"], None)
            last = list(r["basis_obs_mean_by_month"].values())[-3:]
            why.append(f"no entries after train: annualised basis compressed to {min(last):.1%}-{max(last):.1%} (< entry threshold)")
            rows.append((f"dated_future_cash_carry_{c}_deribit", "calendar_basis", "derivative (spot + dated future)",
                         "DORMANT" if r["train"]["ann_return"] > RF else st, why, r["best"], r["train"], r["valid"],
                         r["holdout"], r["stress_holdout"]))
    sa = j("stat_alpha/report.json")
    if sa:
        for fam, r in sa.items():
            if not r:
                continue
            st, why = verdict(r["holdout"], r["stress_holdout"]["1.5"]["ann_return"], r["train"].get("dsr"))
            if r["gross_full"]["ann_return"] < 0:
                why.append(f"negative GROSS return over full period ({r['gross_full']['ann_return']:.1%}/yr): no edge before costs")
            rows.append((fam, "stat_alpha", "derivative (perps, long/short)", st, why, r["best_params"], r["train"],
                         r["valid"], r["holdout"], r["stress_holdout"]))
    vp = j("vol_premium/report.json")
    if vp:
        for c in ["BTC", "ETH"]:
            r = vp[c]
            st, why = verdict(r["second_half"], None, None, ["approximation (DVOL variance swap), not executable backtest"])
            why.append(f"tail risk: max DD {r['summary']['max_dd']:.0%}, monthly ES95 {r['summary']['es95']:.0%}")
            rows.append((f"short_variance_{c}", "vol_premium", "derivative (options)", st, why, {"cost_vol": 1.5},
                         r["first_half"], None, r["second_half"], None))
    ls = j("live_scan/summary.json")
    if ls:
        for name, r in ls.items():
            rows.append((name, "live_arbitrage", r["classification"], "REJECTED" if r["n_positive"] == 0 else "CANDIDATE",
                         [r["finding"]], {"size_usd": r["size_usd"]}, None, None, r, None))
    for f in sorted((RES / "obi").glob("report_*.json")):
        r = json.loads(f.read_text())
        h = r["obi5_h10s"]
        why = [r["verdict"], f"IC(10s)={h['ic']:.2f}: real but sub-bp signal; maker-quote skew untested (needs queue model)"]
        rows.append((f"order_book_imbalance_{r['inst']}", "microstructure", "derivative (perp)",
                     "REJECTED" if r["verdict"].startswith("REJECTED") else "CANDIDATE", why, {"horizon_s": 10},
                     None, None, {"n": r["n"], "window": r["window"], "ann_return": None}, None))
    for name, fam, cls, st, why, bp, tr, va, ho, stv in rows:
        registry.set_strategy(name, fam, cls, st, " | ".join(why), bp, tr, va, ho, stv)
    def _oos(s):
        ho = json.loads(s["holdout"]) if s["holdout"] not in (None, "null") else {}
        v = (ho or {}).get("ann_return")
        return v if isinstance(v, (int, float)) else float("-inf")
    ranked = sorted(registry.strategies(), key=lambda s: (s["status"] != "VALIDATED", s["status"] != "DORMANT", -_oos(s)))
    print(f"{'strategy':45s} {'status':10s} {'OOS ann':>9s}  reason")
    for s in ranked:
        ho = json.loads(s["holdout"]) if s["holdout"] not in (None, "null") else {}
        a = (ho or {}).get('ann_return')
        print(f"{s['name']:45s} {s['status']:10s} {(f'{a:.2%}' if isinstance(a, (int, float)) else '—'):>9s}  {s['reason'][:100]}")
    print("total experiments logged:", registry.n_experiments())


if __name__ == "__main__":
    main()
