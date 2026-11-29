"""Delta-neutral carry backtest kernel (hourly).

Long `q` base units of leg A (spot or perp on venue A), short `q` units of leg B (perp).
Funding: short perp receives +rate*notional when rate>0. For a perp-perp pair the long perp pays
its own funding. PnL in units of committed capital (=1, non-compounding).

Committed capital per unit of one-leg notional:
  spot-perp : 1 (spot) + 1/L (perp margin)          -> notional = 1/(1+1/L)
  perp-perp : 1/L + 1/L                               -> notional = L/2
A margin top-up / rebalance is charged whenever price moves `reb_thr` from the last rebalance:
cost = reb_frac * |move| * one_side_cost + fixed transfer fee.
Liquidation check: short-perp margin equity (1/L - move + funding accrued) < maintenance -> liquidation flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def _kernel(pa, pb, fra, frb, target, cost_side, notional, reb_thr, reb_fixed, mm, lev):
    n = pa.shape[0]
    pnl = np.zeros(n)
    fund = np.zeros(n)
    basis = np.zeros(n)
    cost = np.zeros(n)
    expo = np.zeros(n)
    pos = 0.0
    q = 0.0
    ref = 0.0
    n_trades = 0
    n_reb = 0
    liq = 0
    for t in range(n - 1):
        tgt = target[t]
        if tgt != pos and not np.isnan(pa[t]) and not np.isnan(pb[t]):
            c = abs(tgt - pos) * notional * cost_side[t]
            cost[t] += c
            pos = tgt
            q = notional / pb[t] if pos != 0 else 0.0
            ref = pb[t]
            n_trades += 1
        if pos != 0.0 and not np.isnan(pa[t + 1]) and not np.isnan(pb[t + 1]):
            b = pos * q * ((pa[t + 1] - pa[t]) - (pb[t + 1] - pb[t]))
            f = pos * q * pb[t + 1] * (frb[t + 1] - fra[t + 1])
            basis[t + 1] = b
            fund[t + 1] = f
            expo[t + 1] = q * pb[t + 1]
            move = pb[t + 1] / ref - 1.0
            # short-perp margin: initial 1/lev of notional; loses `move` on rally
            if (1.0 / lev - pos * move) < mm:
                liq += 1
            # constant-notional accounting (audit fix G1): once notional drifts more than reb_thr
            # from target, resize BOTH legs back to target notional and pay for the traded quantity.
            if abs(move) > reb_thr:
                q_new = notional / pb[t + 1]
                cost[t + 1] += abs(q_new - q) * pb[t + 1] * cost_side[t + 1] + reb_fixed
                q = q_new
                ref = pb[t + 1]
                n_reb += 1
        pnl[t + 1] += basis[t + 1] + fund[t + 1]
    # audit fix G10: a position still open at the end of the data pays its exit cost (conservative)
    if pos != 0.0 and not np.isnan(pb[n - 1]):
        cost[n - 1] += q * pb[n - 1] * cost_side[n - 1]
    pnl -= cost
    return pnl, fund, basis, cost, expo, n_trades, n_reb, liq


def run(df: pd.DataFrame, target: np.ndarray, cost_side, lev: float = 2.0, kind: str = "spot_perp",
        reb_thr: float = 0.10, reb_fixed: float = 1e-5, mm: float = 0.005) -> dict:
    """df: hourly frame with columns pa, pb (prices at t), fra, frb (funding paid at t, per settlement).
    target: desired position in {0, +1, -1} decided with info up to t (caller guarantees causality).
    +1 = long A / short B. cost_side: scalar or array, one-way cost fraction for BOTH legs."""
    notional = 1.0 / (1.0 + 1.0 / lev) if kind == "spot_perp" else lev / 2.0
    cs = np.broadcast_to(np.asarray(cost_side, dtype=float), (len(df),)).copy()
    out = _kernel(df.pa.to_numpy(float), df.pb.to_numpy(float), df.fra.to_numpy(float), df.frb.to_numpy(float),
                  np.asarray(target, dtype=float), cs, notional, reb_thr, reb_fixed, mm, lev)
    pnl, fund, basis, cost, expo, n_trades, n_reb, liq = out
    idx = df.index
    return {"pnl": pd.Series(pnl, idx), "funding": pd.Series(fund, idx), "basis": pd.Series(basis, idx),
            "cost": pd.Series(cost, idx), "exposure": pd.Series(expo, idx), "n_trades": int(n_trades),
            "n_rebalance": int(n_reb), "liq_flags": int(liq), "notional": notional}


def daily(s: pd.Series) -> pd.Series:
    return s.resample("1D").sum()
