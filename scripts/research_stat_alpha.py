"""Statistical alpha families on Binance USD-M perps (derivative strategies; funding charged).

Families (all signals causal; parameters chosen on TRAIN only; DSR over all trials of the family):
 A. xs_momentum      : long winners / short losers by trailing L-day return, rebalance H days.
 B. xs_reversal      : opposite of A on short lookbacks.
 C. xs_funding_carry : short high trailing-funding perps / long low-funding perps.
 D. ts_meanrev_1h    : per-asset hourly z-score of price vs EMA, fade |z|>z0.
 E. pairs_coint      : walk-forward Engle-Granger pairs on log prices (60d formation, 30d trading).
 F. lead_lag_btc     : BTC hourly return -> alt next-hour return (walk-forward OLS sign rule).
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal import registry  # noqa: E402
from qal.backtest import portfolio as pf  # noqa: E402
from qal.core import CFG, ROOT  # noqa: E402
from qal.data import panel, store  # noqa: E402
from qal.validation import stats  # noqa: E402

OUT = ROOT / "results" / "stat_alpha"
OUT.mkdir(parents=True, exist_ok=True)
RF = CFG["validation"]["risk_free_annual"]
UNIVERSE = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "AVAX", "LINK", "LTC",
            "TRX", "DOT", "BCH", "SUI", "NEAR", "APT", "ARB", "OP", "FIL", "ATOM"]


def load_panel():
    px, fr, qv = {}, {}, {}
    for s in UNIVERSE:
        k = store.load("kline_1h", "binance_perp", s)
        if k.empty:
            continue
        p = panel.price_at(k)
        px[s] = p
        qv[s] = k.set_index(k.ts + pd.Timedelta(hours=1)).quote_volume
        f = store.load("funding", "binance", s)
        fr[s] = panel.funding_on_grid(f, p.index)
    P = pd.DataFrame(px).sort_index()
    P = P.reindex(pd.date_range(P.index.min(), P.index.max(), freq="h")).ffill(limit=3)
    FR = pd.DataFrame(fr).reindex(P.index).fillna(0.0)
    QV = pd.DataFrame(qv).reindex(P.index).fillna(0.0)
    return P, FR, QV


def costs(QV, mult=1.0) -> pd.DataFrame:
    """Hourly, CAUSAL one-way cost per asset (audit fix G8: was full-sample last-90d ADV = look-ahead).
    ADV = trailing 90 days of quote volume up to t (scaled by days actually observed). Before 24h of
    history the impact term falls back to 1% (no trading can look cheap without data)."""
    win = QV.rolling(24 * 90, min_periods=24)
    adv = win.sum() / (win.count() / 24)
    hs = pd.Series({s: 0.3e-4 if s in ("BTC", "ETH") else 1.0e-4 for s in QV.columns})
    impact = (0.7 * 0.03 * np.sqrt(50_000 / adv.clip(lower=1))).fillna(0.01).clip(upper=0.01)  # $50k per name
    return mult * (impact.add(hs, axis=1) + 0.0005 + 0.3e-4)


SPLIT_END_PAD = pd.Timedelta(days=1)


def split_eval(net: pd.Series, t_tr, t_va, ppy, deployed: pd.Series | None = None):
    out = {}
    for sp, (a, b) in {"train": (net.index.min(), t_tr), "valid": (t_tr, t_va), "holdout": (t_va, net.index.max() + SPLIT_END_PAD)}.items():
        m = (net.index >= a) & (net.index < b)
        out[sp] = stats.summarize(net[m], ppy, RF, n_boot=500, deployed=None if deployed is None else deployed[m])
    return out


def family(name, variants, make_weights, R, FR, c, t_tr, t_va, freq="1D", classification="derivative"):
    """Run all variants, choose best on TRAIN excess Sharpe (rf on deployed capital), report
    valid/holdout + stress on the SAME holdout window."""
    registry.clear_family(name)
    rows = []
    to_daily = (lambda x: x.resample("1D").sum())
    dep_daily = (lambda g: g.resample("1D").mean())
    for prm in variants:
        W = make_weights(**prm)
        res = pf.run(W, R, FR, c)
        net, dep = to_daily(res["net"]), dep_daily(res["gross"])
        m = net.index < t_tr
        ex = net[m] - RF / 365 * dep[m]
        sr = float(ex.mean() / ex.std()) if ex.std() > 1e-15 else np.nan
        tr = stats.summarize(net[m], 365, RF, n_boot=300, deployed=dep[m])
        registry.log_experiment(name, name, "grid", prm, "train", tr, len(variants), classification)
        rows.append((sr, prm, res))
    srs = np.array([r[0] for r in rows], dtype=float)
    sr_std = float(np.nanstd(srs, ddof=1)) if np.isfinite(srs).sum() > 1 else None
    rows.sort(key=lambda x: -np.nan_to_num(x[0], nan=-99))
    best_sr, bprm, res = rows[0]
    net, dep = to_daily(res["net"]), dep_daily(res["gross"])
    ev = split_eval(net, t_tr, t_va, 365, dep)
    mtr = net.index < t_tr
    ev["train"]["dsr"] = stats.deflated_sharpe(net[mtr] - RF / 365 * dep[mtr], len(variants), sr_std)
    ev["train"]["dsr_trial_sr_std"] = sr_std
    for sp in ["valid", "holdout"]:
        registry.log_experiment(name, name, "best", bprm, sp, ev[sp], len(variants), classification)
    gross = to_daily(res["price"] + res["funding"])
    ev["gross_full"] = stats.summarize(gross, 365, RF, n_boot=200, deployed=dep)
    mho = (gross.index >= t_va)
    ev["gross_holdout"] = stats.summarize(gross[mho], 365, RF, n_boot=200, deployed=dep[mho])
    ev["components_full"] = {"price": float(res["price"].sum()), "funding": float(res["funding"].sum()),
                             "cost": float(res["cost"].sum()), "turnover_per_day": float(res["turnover"].resample("1D").sum().mean())}
    ev["stress_holdout"] = {}
    for mlt in CFG["costs"]["stress_multipliers"]:
        r2 = pf.run(make_weights(**bprm), R, FR, c * mlt)
        n2, d2 = to_daily(r2["net"]), dep_daily(r2["gross"])
        s = split_eval(n2, t_tr, t_va, 365, d2)["holdout"]   # identical window to ev["holdout"]
        ev["stress_holdout"][str(mlt)] = {"ann_return": s.get("ann_return"), "excess_ann": s.get("excess_ann"),
                                          "sharpe": s.get("sharpe")}
    ev["best_params"] = bprm
    ev["n_trials"] = len(variants)
    net.to_csv(OUT / f"{name}_daily.csv")
    print(f"\n### {name} best={bprm} trials={len(variants)} comps={ev['components_full']}")
    for sp in ["train", "valid", "holdout"]:
        r = ev[sp]
        print(f"  {sp:8s} ann={r.get('ann_return', np.nan):.2%} excess={r.get('excess_ann', np.nan):+.2%} "
              f"deployed={r.get('deployed_mean', np.nan):.0%} mdd={r.get('max_dd', np.nan):.2%} p_ex={r.get('p_excess', np.nan):.3f}")
    print(f"  gross_holdout ann={ev['gross_holdout'].get('ann_return'):.2%}  DSR(train)={ev['train']['dsr']:.3f}  "
          f"stress={ {k: round(v['ann_return'], 4) for k, v in ev['stress_holdout'].items()} }")
    return ev


def pairs_walk_forward(P, FR, c, form_days=60, trade_days=30, z_in=2.0, z_out=0.5, top=5, pmax=0.05):
    """Walk-forward cointegration pairs on hourly log prices; hedge ratio from formation window only."""
    LP = np.log(P)
    W = pd.DataFrame(0.0, index=P.index, columns=P.columns)
    starts = pd.date_range(P.index.min() + pd.Timedelta(days=form_days), P.index.max(), freq=f"{trade_days}D")
    for s in starts:
        f0, f1, t1 = s - pd.Timedelta(days=form_days), s, s + pd.Timedelta(days=trade_days)
        form = LP[(LP.index >= f0) & (LP.index < f1)].dropna(axis=1, thresh=int(form_days * 24 * 0.95)).ffill().dropna()
        if form.shape[1] < 4:
            continue
        daily = form.resample("1D").last()
        cands = []
        for a, b in itertools.combinations(form.columns, 2):
            try:
                p = coint(daily[a], daily[b])[1]
            except Exception:
                continue
            if p < pmax:
                cands.append((p, a, b))
        cands.sort()
        for p, a, b in cands[:top]:
            beta = np.polyfit(form[b], form[a], 1)[0]
            spr_f = form[a] - beta * form[b]
            mu, sd = spr_f.mean(), spr_f.std()
            tr = LP[(LP.index >= f1) & (LP.index < t1)]
            z = ((tr[a] - beta * tr[b]) - mu) / sd
            pos, cur, broken = np.zeros(len(z)), 0.0, False
            for i, x in enumerate(z.to_numpy()):
                if np.isnan(x):
                    pos[i] = cur; continue
                if abs(x) > 4.0:          # stop-out: relationship broke -> flat for rest of window
                    cur, broken = 0.0, True
                elif broken:
                    cur = 0.0
                elif cur == 0 and x > z_in: cur = -1.0
                elif cur == 0 and x < -z_in: cur = 1.0
                elif cur == -1 and x < z_out: cur = 0.0
                elif cur == 1 and x > -z_out: cur = 0.0
                pos[i] = cur
            pos[-1] = 0.0
            scale = 1.0 / (top * (1 + abs(beta)))
            W.loc[z.index, a] += pos * scale
            W.loc[z.index, b] += -pos * beta * scale
    return W


def main():
    P, FR, QV = load_panel()
    R = P.pct_change()
    idx = P.index
    t_tr, t_va = stats.chrono_split(idx, 0.5, 0.25)
    c = costs(QV)
    print("panel", P.shape, idx.min(), idx.max(), "split", t_tr, t_va)
    print("one-way cost bps (latest, causal):", (c.iloc[-1] * 1e4).round(1).to_dict())
    only = set(sys.argv[1:])
    rp = OUT / "report.json"
    report = json.loads(rp.read_text()) if (only and rp.exists()) else {}

    def fam(name, *a, **k):  # run only the selected families when names are given on the CLI
        if only and name not in only:
            return report.get(name)
        return family(name, *a, **k)
    # daily-sampled signals evaluated on hourly grid (weights held through the day)
    Pd = P.resample("1D").last()
    FRd = FR.resample("1D").sum()
    Rd = Pd.pct_change()

    def mom(L, H, frac):
        sig = Pd.pct_change(L)
        return pf.xs_rank_weights(sig, frac, H)

    def rev(L, H, frac):
        return -mom(L, H, frac)

    def fcarry(L, H, frac):
        sig = -FRd.rolling(L).sum()  # long low funding / short high funding
        return pf.xs_rank_weights(sig, frac, H)

    grid_m = [dict(L=L, H=H, frac=f) for L, H, f in itertools.product([7, 14, 30, 60], [1, 7], [0.2, 0.33])]
    grid_r = [dict(L=L, H=H, frac=f) for L, H, f in itertools.product([1, 2, 3, 5], [1, 2], [0.2, 0.33])]
    grid_f = [dict(L=L, H=H, frac=f) for L, H, f in itertools.product([3, 7, 14, 30], [1, 7], [0.2, 0.33])]
    cd = c.resample("1D").first()  # value at 00:00 of day D: trailing ADV up to start of D (causal)
    report["xs_momentum"] = fam("xs_momentum", grid_m, mom, Rd, FRd, cd, t_tr, t_va)
    report["xs_reversal"] = fam("xs_reversal", grid_r, rev, Rd, FRd, cd, t_tr, t_va)
    report["xs_funding_carry"] = fam("xs_funding_carry", grid_f, fcarry, Rd, FRd, cd, t_tr, t_va)

    # D. hourly TS mean reversion
    def tsmr(span, z0):
        dev = np.log(P / P.ewm(span=span).mean())
        z = dev / dev.rolling(span * 10, min_periods=span * 5).std()  # causal normalisation
        W = (-np.sign(z) * (z.abs() > z0)).fillna(0.0).astype(float)
        return W.div(W.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    grid_t = [dict(span=s, z0=z) for s, z in itertools.product([6, 24, 72], [1.5, 2.0, 3.0])]
    report["ts_meanrev_1h"] = fam("ts_meanrev_1h", grid_t, tsmr, R, FR, c, t_tr, t_va)

    # E. pairs
    grid_p = [dict(form_days=fd, z_in=zi) for fd, zi in itertools.product([30, 60, 90], [1.5, 2.0, 2.5])]
    report["pairs_coint"] = fam("pairs_coint", grid_p, lambda form_days, z_in: pairs_walk_forward(P, FR, c, form_days, 30, z_in),
                                   R, FR, c, t_tr, t_va)

    # F. lead-lag: does BTC's last-hour return predict alts' next hour? (sign of rolling beta)
    def leadlag(win, thr):
        rb = R["BTC"]
        alts = [x for x in R.columns if x != "BTC"]
        W = pd.DataFrame(0.0, index=R.index, columns=R.columns)
        for a in alts:
            cov = (R[a].shift(-0) * rb.shift(1)).rolling(win).mean()  # uses r_a[t], r_btc[t-1]: known at t
            beta = cov / (rb.shift(1) ** 2).rolling(win).mean()
            sig = beta * rb  # predicted next-hour alt return
            W[a] = np.sign(sig) * (sig.abs() > thr)
        return W.div(W.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    grid_l = [dict(win=w, thr=t) for w, t in itertools.product([24 * 7, 24 * 30], [0.0005, 0.001, 0.002])]
    report["lead_lag_btc"] = fam("lead_lag_btc", grid_l, leadlag, R, FR, c, t_tr, t_va)

    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
