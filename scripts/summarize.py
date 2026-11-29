"""Consolidate all research reports -> registry strategy table (status + reasons) + ranking.

Promotion rule (all must hold, else REJECTED / DORMANT):
  1. OOS (holdout or walk-forward) mean EXCESS return over rf > 0, with rf charged only on deployed
     capital (idle capital assumed to earn rf)                                 [economic significance]
  2. OOS batch-means p(excess <= 0) < 0.05 (size-validated, audit G4)          [statistical significance]
  3. the same p-value survives an EXPERIMENT-WIDE Holm correction across every
     strategy with an OOS test (audit G6); BH-FDR q-values reported alongside  [multiple testing]
  4. OOS excess still > 0 under 1.5x costs                                      [cost robustness]
  5. train DSR > 0.95 given the number of trials in the family                  [selection within family]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal import registry  # noqa: E402
from qal.core import CFG, ROOT  # noqa: E402
from qal.validation import stats  # noqa: E402

RES = ROOT / "results"
RF = CFG["validation"]["risk_free_annual"]


def j(p):
    p = RES / p
    return json.loads(p.read_text()) if p.exists() else None


def _excess(oos: dict) -> float | None:
    """Annual excess over rf on deployed capital; falls back to ann_return - rf for old-format reports."""
    if oos is None:
        return None
    if isinstance(oos.get("excess_ann"), (int, float)):
        return oos["excess_ann"]
    a = oos.get("ann_return")
    return a - RF * oos.get("deployed_mean", 1.0) if isinstance(a, (int, float)) else None


def verdict(oos: dict, stress15: float | None, dsr: float | None, extra_fail: list[str] | None = None):
    """Per-strategy checks 1, 2, 4, 5. Check 3 (experiment-wide Holm) is applied afterwards in main()."""
    fails = list(extra_fail or [])
    ex = _excess(oos)
    if ex is None:
        return "REJECTED", ["no out-of-sample result"]
    dep = oos.get("deployed_mean", 1.0)
    if not (ex > 0):
        fails.append(f"OOS excess over rf {ex:+.2%}/yr (net {oos['ann_return']:.2%}, deployed {dep:.0%}) <= 0")
    p = oos.get("p_excess", oos.get("p_mean_le_0"))
    if not (isinstance(p, (int, float)) and p < 0.05):
        fails.append(f"OOS p(excess<=0)={p if p is None else round(p, 3)} >= 0.05")
    if oos.get("ruined"):
        fails.append("RUIN: cumulative OOS loss exceeded committed capital")
    if stress15 is not None and not (stress15 - RF * dep > 0):
        fails.append(f"1.5x-cost OOS excess {stress15 - RF * dep:+.2%} <= 0")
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
    # ---- experiment-wide multiple-testing control (audit G6) ----
    pvals = {r[0]: r[8].get("p_excess", r[8].get("p_mean_le_0")) for r in rows
             if isinstance(r[8], dict) and isinstance(r[8].get("p_excess", r[8].get("p_mean_le_0")), (int, float))}
    holm_p = stats.holm_adjusted(pvals)
    bh_q = stats.bh_adjusted(pvals)
    n_exp = registry.n_experiments()
    out = []
    for name, fam, cls, st, why, bp, tr, va, ho, stv in rows:
        if name in holm_p:
            ho = dict(ho, p_holm=holm_p[name], q_bh=bh_q[name], n_strategies_tested=len(pvals),
                      n_experiments_total=n_exp)
            if holm_p[name] >= 0.05:
                why = why + [f"experiment-wide Holm p={holm_p[name]:.3f} (BH q={bh_q[name]:.3f}, {len(pvals)} strategies)"]
                if st == "VALIDATED":
                    st = "REJECTED"
        out.append((name, fam, cls, st, why, bp, tr, va, ho, stv))
    rows = out
    for name, fam, cls, st, why, bp, tr, va, ho, stv in rows:
        registry.set_strategy(name, fam, cls, st, " | ".join(why), bp, tr, va, ho, stv)
    (RES / "multiple_testing.json").write_text(json.dumps(
        {"n_strategies_with_oos_test": len(pvals), "n_experiments_logged": n_exp,
         "unlogged_looks": ["preliminary Oct30-Nov28 funding screen (from brief)",
                            "second look at funding-carry holdout (protocol change, see RESEARCH_LOG)"],
         "raw_p": pvals, "holm_p": holm_p, "bh_q": bh_q}, indent=1))
    def _oos(s):
        ho = json.loads(s["holdout"]) if s["holdout"] not in (None, "null") else {}
        v = (ho or {}).get("ann_return")
        return v if isinstance(v, (int, float)) else float("-inf")
    ranked = sorted(registry.strategies(), key=lambda s: (s["status"] != "VALIDATED", s["status"] != "DORMANT", -_oos(s)))
    print(f"{'strategy':42s} {'status':9s} {'OOS ann':>8s} {'excess':>8s} {'p':>6s} {'Holm':>6s}  reason")
    for s in ranked:
        ho = json.loads(s["holdout"]) if s["holdout"] not in (None, "null") else {}
        ho = ho or {}
        f = lambda v, fmt: (format(v, fmt) if isinstance(v, (int, float)) else "—")
        print(f"{s['name']:42s} {s['status']:9s} {f(ho.get('ann_return'), '.2%'):>8s} {f(_excess(ho) if ho.get('ann_return') is not None else None, '+.2%'):>8s} "
              f"{f(ho.get('p_excess', ho.get('p_mean_le_0')), '.3f'):>6s} {f(ho.get('p_holm'), '.3f'):>6s}  {s['reason'][:70]}")
    print("total experiments logged:", registry.n_experiments())


if __name__ == "__main__":
    main()
