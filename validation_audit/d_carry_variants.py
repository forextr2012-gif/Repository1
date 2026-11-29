"""Audit B(ii)/C/D: carry portfolio with (a) the project kernel, (b) a corrected constant-notional
accounting, (c) concentrated causal variants vs 4% rf. Independent implementation (numpy loops)."""
import sys, math, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import research_funding_carry as R
from qal.backtest import carry
from qal.data import panel
from qal.validation import stats

T_TR, T_VA = pd.Timestamp("2025-05-30 12:30"), pd.Timestamp("2026-02-27 18:15")
T0, T1 = pd.Timestamp("2023-12-01 01:00"), pd.Timestamp("2026-11-28 01:00")
SPL = {"train": (T0, T_TR), "valid": (T_TR, T_VA), "holdout": (T_VA, T1)}
N = 1 / (1 + 1 / 2.0)
RF = 0.04

def unit_series(p, cs, reb_thr=0.25, reb_fixed=1e-5):
    """Per-asset hourly pnl (per unit of capital fully allocated to the asset, position ON),
    constant notional N re-sized whenever |perp move since last resize| > reb_thr."""
    pa, pb, fr = p.pa.to_numpy(), p.pb.to_numpy(), p.frb.to_numpy()
    n = len(p); fund = np.zeros(n); bas = np.zeros(n); rc = np.zeros(n)
    q = N / pb[0]; ref = pb[0]
    for t in range(n - 1):
        if np.isnan(pa[t + 1]) or np.isnan(pb[t + 1]) or np.isnan(pa[t]) or np.isnan(pb[t]):
            continue
        fund[t + 1] = q * pb[t + 1] * fr[t + 1]
        bas[t + 1] = q * ((pa[t + 1] - pa[t]) - (pb[t + 1] - pb[t]))
        move = pb[t + 1] / ref - 1
        if abs(move) > reb_thr:
            newq = N / pb[t + 1]
            rc[t + 1] = abs(newq - q) * pb[t + 1] * cs[t + 1] + reb_fixed  # resize both legs
            q, ref = newq, pb[t + 1]
    return fund, bas, rc

def portfolio(W, U, cs_df, name):
    """W: hourly weights (capital share per asset, decided at t, applied to (t,t+1]).
    U: dict asset->(fund,bas,rc) unit series. Trading cost = |dW|*N*cs (one-side both legs)."""
    cols = W.columns
    Wv = W.to_numpy(); pnl = np.zeros(len(W)); cost = np.zeros(len(W)); fsum = np.zeros(len(W))
    for j, s in enumerate(cols):
        f, b, rc = U[s]
        w_prev = np.concatenate([[0.0], Wv[:-1, j]])  # weight applying to (t-1,t]
        pnl += w_prev * (f + b); fsum += w_prev * f
        cost += w_prev * rc
        dw = np.abs(np.diff(np.concatenate([[0.0], Wv[:, j]])))
        cost += dw * N * cs_df[s]
    net = pd.Series(pnl - cost, W.index)
    out = {}
    for k, (a, b) in SPL.items():
        m = (W.index >= a) & (W.index < b)
        d = net[m].resample("1D").sum()
        tim = float((W[m].sum(axis=1) > 0).mean()); gross_w = float(W[m].sum(axis=1).mean())
        yrs = m.sum() / (24 * 365)
        out[k] = dict(ann_simple=float(net[m].sum() / yrs), funding_ann=float(fsum[m].sum() / yrs),
                      cost_ann=float(cost[m].sum() / yrs), ann_geo=stats.annualized(d, 365),
                      sharpe_raw=stats.sharpe(d, 365), avg_capital_deployed=gross_w,
                      # fair benchmark: idle capital earns rf
                      ann_with_idle_rf=float(net[m].sum() / yrs + RF * (1 - gross_w)))
    return out

if __name__ == "__main__":
    panels = {s: panel.carry_panel(s) for s in R.UNIVERSE}
    idx = panels["BTC"].index
    assert all(p.index.equals(idx) for p in panels.values())
    costs = {s: R.cost_series(p, s, R.SIZE_PER_ASSET) for s, p in panels.items()}
    res = {}
    # 1. kernel reproduction (always-on)
    ker = {s: carry.run(p, np.ones(len(p)), costs[s], lev=2.0) for s, p in panels.items()}
    rep_ker = {}
    for k, (a, b) in SPL.items():
        m = (idx >= a) & (idx < b); yrs = m.sum() / (24 * 365)
        tot = np.mean([r["pnl"][m].sum() for r in ker.values()])
        port = pd.concat([carry.daily(r["pnl"][m]) for r in ker.values()], axis=1).fillna(0).mean(axis=1)
        rep_ker[k] = dict(ann_geo=stats.annualized(port, 365), ann_simple=tot / yrs,
                          funding_ann=np.mean([r["funding"][m].sum() for r in ker.values()]) / yrs)
    res["kernel_always_on"] = rep_ker
    # 2. corrected constant-notional
    U = {s: unit_series(p, costs[s]) for s, p in panels.items()}
    cs_df = pd.DataFrame(costs, index=idx)
    def W_const(assets):
        W = pd.DataFrame(0.0, idx, R.UNIVERSE); W[assets] = 1.0 / len(assets); return W
    res["corrected_always_on_20"] = portfolio(W_const(R.UNIVERSE), U, cs_df, "ao20")
    # 3. causal concentrated variants (each counted as a trial)
    trials = {}
    trials["V1_btc_eth_always_on"] = W_const(["BTC", "ETH"])
    # trailing 30d (90 settlements) mean funding APR, known at t (settlements <= t)
    apr = pd.DataFrame({s: p.frb.where(p.frb != 0).dropna().rolling(90, min_periods=90).mean().mul(3 * 365)
                        .reindex(idx).ffill() for s, p in panels.items()})
    sel = (apr > 0.10)
    trials["V2_thr10_equal_1overN_idle"] = sel.astype(float) / len(R.UNIVERSE)
    cnt = sel.sum(axis=1).replace(0, np.nan)
    trials["V3_thr10_concentrated"] = sel.astype(float).div(cnt, axis=0).fillna(0)
    sel_be = sel[["BTC", "ETH"]]
    W = pd.DataFrame(0.0, idx, R.UNIVERSE); W[["BTC", "ETH"]] = sel_be.astype(float).div(sel_be.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    trials["V4_btc_eth_thr10_concentrated"] = W
    # top-3 by trailing APR, re-ranked weekly (Mon 00:00), only if APR>0
    rk = apr.rank(axis=1, ascending=False)
    top = ((rk <= 3) & (apr > 0)).astype(float)
    keep = pd.Series((idx.dayofweek == 0) & (idx.hour == 0), idx)
    top = top.where(keep, np.nan).ffill().fillna(0)
    trials["V5_top3_weekly"] = top.div(top.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    sel5 = (apr > 0.05)
    trials["V6_thr5_concentrated"] = sel5.astype(float).div(sel5.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    for k, W in trials.items():
        res[k] = portfolio(W, U, cs_df, k)
    # 4. cost sensitivity: zero cost upper bound for always-on and V3
    zero = {s: np.zeros(len(idx)) for s in R.UNIVERSE}
    U0 = {s: unit_series(p, zero[s], reb_fixed=0) for s, p in panels.items()}
    res["ZEROCOST_always_on_20"] = portfolio(W_const(R.UNIVERSE), U0, pd.DataFrame(zero, index=idx), "z")
    res["ZEROCOST_V3_thr10_concentrated"] = portfolio(trials["V3_thr10_concentrated"], U0, pd.DataFrame(zero, index=idx), "z")
    res["n_variants_tried_D"] = len(trials)
    # reconstructed-funding effect (holdout): drop reconstructed period (>= 2026-11-01)
    rec_mask = idx >= pd.Timestamp("2026-11-01 00:00")
    contrib = {s: float(U[s][0][rec_mask].sum()) for s in R.UNIVERSE}
    res["recon_period_funding_per_asset_unit_capital"] = contrib
    res["recon_period_funding_equalweight"] = float(np.mean(list(contrib.values())))
    (ROOT / "validation_audit" / "d_carry_variants.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in res.items():
        if isinstance(v, dict) and "holdout" in v:
            print(f"{k:34s}", " | ".join(f"{sp}: ann={v[sp]['ann_simple']*100:6.2f}% fund={v[sp].get('funding_ann',0)*100:6.2f}%"
                  + (f" cost={v[sp]['cost_ann']*100:5.2f}% w={v[sp]['avg_capital_deployed']:.2f} idle_rf={v[sp]['ann_with_idle_rf']*100:5.2f}%" if 'cost_ann' in v[sp] else f" geo={v[sp]['ann_geo']*100:6.2f}%")
                  for sp in SPL))
    print("recon equal-weight funding (unit capital):", res["recon_period_funding_equalweight"])
