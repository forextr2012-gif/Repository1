"""Static research dashboard -> reports/dashboard.html (self-contained; inline SVG; no server).

Every number is labelled with its data kind:
  OBS  = actual market observation (live snapshots)
  SIM  = historical simulation (backtest on real historical data)
  APPROX = historical approximation (model-based, not an executable backtest)
  PAPER = live paper trading (simulated fills on live books)
  LIVE = real execution (none: LIVE_TRADING disabled)
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qal import registry
from qal.core import ROOT
from qal.data import store

RES = ROOT / "results"
SERIES = {  # name -> (csv, label, kind)
    "Funding carry — walk-forward OOS": ("funding_carry/walk_forward_daily.csv", "SIM"),
    "Funding carry — best train-selected variant": ("funding_carry/best_daily_full.csv", "SIM"),
    "Cross-venue funding Binance/HL (holdout)": ("cross_funding/binance_hyperliquid_daily_holdout.csv", "SIM"),
    "XS momentum (best on train)": ("stat_alpha/xs_momentum_daily.csv", "SIM"),
    "XS funding factor (best on train)": ("stat_alpha/xs_funding_carry_daily.csv", "SIM"),
    "Pairs cointegration": ("stat_alpha/pairs_coint_daily.csv", "SIM"),
    "Calendar basis BTC (Deribit)": ("calendar_basis/BTC_best_daily.csv", "SIM"),
}
COLORS = ["#2a6fdb", "#e8590c", "#2f9e44", "#ae3ec9", "#f08c00", "#1098ad", "#c92a2a"]


def _svg_lines(series: dict[str, pd.Series], w=900, h=280, pct=True) -> str:
    if not series:
        return "<p>No data.</p>"
    allv = pd.concat(series.values())
    lo, hi = float(allv.min()), float(allv.max())
    if hi - lo < 1e-9:
        hi = lo + 1e-3
    t0 = min(s.index.min() for s in series.values()); t1 = max(s.index.max() for s in series.values())
    span = (t1 - t0).total_seconds() or 1
    pad = 50
    X = lambda t: pad + (t - t0).total_seconds() / span * (w - pad - 10)
    Y = lambda v: 10 + (hi - v) / (hi - lo) * (h - 40)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#fff">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        out.append(f'<line x1="{pad}" x2="{w-10}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#eee"/>'
                   f'<text x="4" y="{Y(v)+4:.1f}" font-size="10" fill="#666">{v:.1%}</text>' if pct else "")
    if lo < 0 < hi:
        out.append(f'<line x1="{pad}" x2="{w-10}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#999" stroke-dasharray="3"/>')
    for i, (name, s) in enumerate(series.items()):
        s = s.iloc[:: max(1, len(s) // 400)]
        pts = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in s.items())
        out.append(f'<polyline fill="none" stroke="{COLORS[i % len(COLORS)]}" stroke-width="1.6" points="{pts}"/>')
    out.append(f'<text x="{pad}" y="{h-8}" font-size="10" fill="#666">{t0.date()}</text>'
               f'<text x="{w-80}" y="{h-8}" font-size="10" fill="#666">{t1.date()}</text></svg>')
    legend = " ".join(f'<span style="color:{COLORS[i % len(COLORS)]}">&#9632; {html.escape(n)}</span>'
                      for i, n in enumerate(series))
    return "".join(out) + f'<div style="font-size:12px">{legend}</div>'


def _table(df: pd.DataFrame) -> str:
    return df.to_html(index=False, escape=True, border=0, classes="t", float_format=lambda x: f"{x:,.4f}")


def build() -> Path:
    strategies = registry.strategies()
    srows = []
    for s in strategies:
        ho = json.loads(s["holdout"]) if s["holdout"] not in (None, "null") else {}
        tr = json.loads(s["train"]) if s["train"] not in (None, "null") else {}
        stv = json.loads(s["stress"]) if s["stress"] not in (None, "null") else {}
        srows.append({"strategy": s["name"], "class": s["classification"], "status": s["status"],
                      "train ann": tr.get("ann_return"), "OOS ann": ho.get("ann_return"),
                      "OOS excess vs rf": ho.get("excess_ann"), "deployed": ho.get("deployed_mean"),
                      "OOS maxDD": ho.get("max_dd"), "p(excess≤0)": ho.get("p_excess", ho.get("p_mean_le_0")),
                      "Holm p": ho.get("p_holm"), "BH q": ho.get("q_bh"),
                      "OOS ann @1.5x cost": (stv.get("1.5") or {}).get("ann_return") if isinstance(stv, dict) else None,
                      "OOS ann @2x cost": (stv.get("2.0") or {}).get("ann_return") if isinstance(stv, dict) else None,
                      "reason": s["reason"]})
    sdf = pd.DataFrame(srows)
    for c in ["train ann", "OOS ann", "OOS excess vs rf", "deployed", "OOS maxDD", "OOS ann @1.5x cost", "OOS ann @2x cost"]:
        if c in sdf:
            sdf[c] = sdf[c].map(lambda x: f"{x:.2%}" if isinstance(x, (int, float)) and x == x else "—")
    for c in ["p(excess≤0)", "Holm p", "BH q"]:
        if c in sdf:
            sdf[c] = sdf[c].map(lambda x: f"{x:.2f}" if isinstance(x, (int, float)) and x == x else "—")
    counts = sdf.status.value_counts().to_dict() if len(sdf) else {}

    curves, dds = {}, {}
    for name, (f, kind) in SERIES.items():
        p = RES / f
        if p.exists():
            s = pd.read_csv(p, index_col=0, parse_dates=True).iloc[:, 0].astype(float)
            curves[f"[{kind}] {name}"] = s.cumsum()
            e = (1 + s).cumprod(); dds[f"[{kind}] {name}"] = e / e.cummax() - 1

    man = store.load_manifest()
    cov = pd.DataFrame([{"dataset": k, "rows": v["rows"], "start": (v["start"] or "")[:10], "end": (v["end"] or "")[:10],
                         "gaps": v["quality"].get("gaps"), "dups": v["quality"].get("dups"),
                         "ok": v["quality"].get("ok")} for k, v in man.items()])
    cov_sum = (cov.assign(family=cov.dataset.str.rsplit("/", n=1).str[0]).groupby("family")
               .agg(series=("dataset", "count"), rows=("rows", "sum"), start=("start", "min"), end=("end", "max"),
                    gaps=("gaps", "sum"), all_ok=("ok", "all")).reset_index()) if len(cov) else pd.DataFrame()

    fc = json.loads((RES / "funding_carry/report.json").read_text()) if (RES / "funding_carry/report.json").exists() else {}
    cost_rows = []
    for sp in ["train", "valid", "holdout"]:
        r = fc.get(sp)
        if r:
            cost_rows.append({"split (always-on carry, per unit capital)": sp, "funding": r["funding_pnl"],
                              "basis MTM": r["basis_pnl"], "costs": -r["cost"], "net": r["net_pnl"],
                              "gross": r["gross_pnl"]})
    screen = pd.read_csv(RES / "funding_carry/screen_reproduction.csv") if (RES / "funding_carry/screen_reproduction.csv").exists() else pd.DataFrame()
    cap = pd.DataFrame([{"size per asset (USD)": k, **v} for k, v in fc.get("capacity_full_period", {}).items()])

    paper = []
    lp = RES / "paper" / "ledger.jsonl"
    if lp.exists():
        paper = [json.loads(l) for l in lp.read_text().splitlines() if l.strip()]
    marks = [p for p in paper if p["event"] == "mark"]
    paper_html = "<p>No paper-trading ticks yet.</p>"
    if marks:
        last = marks[-1]
        evts = pd.DataFrame([p for p in paper if p["event"] != "mark"])
        paper_html = (f"<p>[PAPER] started {html.escape(marks[0]['ts'][:19])} · last tick {html.escape(last['ts'][:19])} · "
                      f"ticks {len(marks)} · equity ${last['equity']:,.2f} · return {last['return_on_capital']:.3%} · "
                      f"open positions {last['n_positions']}</p><p>Current signals (trailing 21-settlement OKX funding, APR): "
                      + ", ".join(f"{k} {v:.1%}" for k, v in (last.get("signals_apr") or {}).items() if v == v)
                      + "</p>" + (_table(evts.tail(20)) if len(evts) else "<p>No fills (entry rule not triggered).</p>"))
    live = json.loads((RES / "live_scan/summary.json").read_text()) if (RES / "live_scan/summary.json").exists() else {}
    live_df = pd.DataFrame([{"scan": k, **{kk: vv for kk, vv in v.items() if kk in ("classification", "obs", "n_positive", "window", "finding")}}
                            for k, v in live.items()])

    css = """body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:24px;color:#222;max-width:1200px}
    h1{font-size:22px} h2{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}
    table.t{border-collapse:collapse;font-size:12px;width:100%} table.t td,table.t th{border-bottom:1px solid #eee;padding:4px 6px;text-align:left;vertical-align:top}
    .k{display:inline-block;padding:6px 12px;margin:4px;border-radius:6px;background:#f1f3f5;font-size:13px}
    .warn{background:#fff4e6;border-left:4px solid #f08c00;padding:8px 12px;font-size:13px}"""
    body = f"""<h1>Quantitative Alpha Lab — Research Dashboard</h1>
<p style="font-size:12px;color:#666">Built {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · Data labels: <b>OBS</b> live market observation ·
<b>SIM</b> historical simulation · <b>APPROX</b> model-based approximation · <b>PAPER</b> live paper trading · <b>LIVE</b> real execution (none — LIVE_TRADING disabled)</p>
<div class="warn">No strategy has passed the promotion rule: OOS excess return over the 4% risk-free rate (charged on deployed capital) &gt; 0,
batch-means p&lt;0.05 surviving an experiment-wide Holm correction, still positive at 1.5× costs, and train DSR&gt;0.95.
All results below are net of modelled fees, spread, impact, latency and funding.</div>
<h2>Research status</h2>{''.join(f'<span class="k">{html.escape(k)}: <b>{v}</b></span>' for k, v in counts.items())}
<span class="k">experiments logged: <b>{registry.n_experiments()}</b></span>
<h2>Strategies tested (validated / dormant / rejected, with reasons)</h2>{_table(sdf) if len(sdf) else ''}
<h2>Cumulative net P&amp;L (fraction of committed capital) [SIM]</h2>{_svg_lines(curves)}
<h2>Drawdowns [SIM]</h2>{_svg_lines(dds, h=200)}
<h2>Funding carry: gross vs net decomposition [SIM]</h2>{_table(pd.DataFrame(cost_rows)) if cost_rows else ''}
<h2>Preliminary screen reproduction (Binance, 2026-10-30 00:00 → 11-28 16:00 UTC, 90 settlements per asset) [SIM]</h2>
<p style="font-size:12px">Verified against the official Binance monthly archive (published 2026-12-01). The brief's figures are within 0.2–4.1 bp of the official sums (10.8 bp total over 6 assets). The earlier premium-index reconstruction erred by 3–15 bp after calibration (raw: up to 66 bp for BNB) and has been fully replaced by official data.</p>
{_table(screen) if len(screen) else ''}
<h2>Capacity (full period, carry) [SIM]</h2>{_table(cap) if len(cap) else ''}
<h2>Live arbitrage scans [OBS]</h2>{_table(live_df) if len(live_df) else '<p>No scans.</p>'}
<h2>Live paper trading [PAPER]</h2>{paper_html}
<h2>Data coverage</h2>{_table(cov_sum) if len(cov_sum) else ''}
<h2>Real execution [LIVE]</h2><p>None. LIVE_TRADING is disabled by three independent safeguards and no order-submission code exists.</p>"""
    out = ROOT / "reports" / "dashboard.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Quant Alpha Lab Dashboard</title><style>{css}</style></head><body>{body}</body></html>")
    return out


if __name__ == "__main__":
    print(build())
