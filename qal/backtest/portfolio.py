"""Weights-based multi-asset perp backtester.

W[t]: target weights decided with information up to and including t (gross <= 1 of committed capital).
Return over (t, t+1]: sum_i W[t,i] * (R[t+1,i] - FR[t+1,i])   (long pays positive funding)
Cost at t: sum_i |W[t,i] - Wdrift[t,i]| * c_i     (c = one-way cost fraction per asset)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def run(W: pd.DataFrame, R: pd.DataFrame, FR: pd.DataFrame | None, cost: pd.Series | float) -> dict:
    W = W.reindex_like(R).fillna(0.0)
    FR = (FR.reindex_like(R).fillna(0.0) if FR is not None else R * 0)
    c = cost if isinstance(cost, pd.Series) else pd.Series(cost, R.columns)
    w = W.to_numpy()
    r = R.fillna(0.0).to_numpy()
    fr = FR.to_numpy()
    n, m = w.shape
    pnl_px = np.zeros(n); pnl_f = np.zeros(n); tc = np.zeros(n); turn = np.zeros(n)
    prev = np.zeros(m)
    cv = c.reindex(R.columns).to_numpy()
    for t in range(n):
        dw = np.abs(w[t] - prev)
        tc[t] = (dw * cv).sum()
        turn[t] = dw.sum()
        if t + 1 < n:
            pnl_px[t + 1] = (w[t] * r[t + 1]).sum()
            pnl_f[t + 1] = -(w[t] * fr[t + 1]).sum()
            g = 1 + (w[t] * r[t + 1]).sum()
            prev = w[t] * (1 + r[t + 1]) / g if g != 0 else w[t]
    idx = R.index
    net = pnl_px + pnl_f - tc
    return {"net": pd.Series(net, idx), "price": pd.Series(pnl_px, idx), "funding": pd.Series(pnl_f, idx),
            "cost": pd.Series(tc, idx), "turnover": pd.Series(turn, idx)}


def xs_rank_weights(signal: pd.DataFrame, frac: float = 0.2, rebalance_every: int = 1) -> pd.DataFrame:
    """Dollar-neutral long top-`frac` / short bottom-`frac` by signal; gross = 1."""
    rk = signal.rank(axis=1, pct=True)
    n_valid = signal.notna().sum(axis=1)
    long = (rk > 1 - frac).astype(float)
    short = (rk <= frac).astype(float)
    W = long.div(long.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 0.5 \
        - short.div(short.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 0.5
    W[n_valid < 5] = 0.0
    if rebalance_every > 1:
        keep = np.arange(len(W)) % rebalance_every == 0
        W = W.where(pd.Series(keep, W.index), np.nan).ffill().fillna(0)
    return W
