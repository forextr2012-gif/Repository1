"""Execution cost model.

one-side cost of a leg = fee + half_spread + impact + latency_drift (+ maker adverse selection)
impact = k * sigma_daily * sqrt(notional / ADV)          (square-root law, Almgren / Toth et al.)
latency drift = sigma_per_sec * sqrt(latency_s) * z      (second leg legged against first)
Maker legs: fee = maker fee, but only a fraction `maker_fill_prob` fills; the remainder is
completed as taker after the miss, plus an adverse-selection charge on maker fills.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qal.core import CFG

FEES = CFG["fees"]
CC = CFG["costs"]


@dataclass
class LegCost:
    fee: float
    half_spread: float
    impact: float
    latency: float
    adverse: float = 0.0

    @property
    def total(self) -> float:
        return self.fee + self.half_spread + self.impact + self.latency + self.adverse

    def as_dict(self):
        return {"fee": self.fee, "half_spread": self.half_spread, "impact": self.impact,
                "latency": self.latency, "adverse": self.adverse, "total": self.total}


def adv_and_vol(kl: pd.DataFrame, at: pd.Timestamp | None = None, lookback_days: int = 30) -> tuple[float, float]:
    """Trailing ADV (quote ccy) and daily vol from hourly klines, using only data before `at`."""
    k = kl if at is None else kl[kl.ts < at]
    k = k.tail(lookback_days * 24)
    if len(k) < 48:
        return np.nan, np.nan
    adv = k.quote_volume.sum() / (len(k) / 24)
    sig = np.log(k.close).diff().std() * math.sqrt(24)
    return float(adv), float(sig)


def leg_cost(venue: str, market: str, notional: float, adv: float, sigma_d: float, half_spread: float = 0.5e-4,
             maker: bool = False, latency_ms: float | None = None, mult: float = 1.0) -> LegCost:
    """market in {'spot','perp','future'}. `mult` scales all non-fee components and fees (stress test)."""
    f = FEES[venue]
    lat = (CC["default_latency_ms"] if latency_ms is None else latency_ms) / 1000
    sig_s = sigma_d / math.sqrt(86400)
    impact = CC["impact_k"] * sigma_d * math.sqrt(max(notional, 0) / adv) if adv and adv > 0 else 0.01
    latency = sig_s * math.sqrt(lat) * 0.8  # E|z| ~ 0.8 for the unhedged interval
    if maker:
        p = CC["maker_fill_prob"]
        fee = p * f[f"{market}_maker"] + (1 - p) * (f[f"{market}_taker"] + half_spread)
        hs = 0.0 if p == 1 else (1 - p) * half_spread
        adverse = p * CC["maker_adverse_selection_bps"] * 1e-4
        return LegCost(fee * mult, hs * mult, impact * (1 - p) * mult, latency * mult, adverse * mult)
    return LegCost(f[f"{market}_taker"] * mult, half_spread * mult, impact * mult, latency * mult)


def carry_one_side_cost(venue_spot: str, venue_perp: str, notional: float, adv_spot: float, adv_perp: float,
                        sigma_d: float, hs_spot=0.5e-4, hs_perp=0.5e-4, maker=False, mult=1.0) -> dict:
    """Cost (fraction of per-leg notional) to open OR close a spot-long / perp-short pair."""
    a = leg_cost(venue_spot, "spot", notional, adv_spot, sigma_d, hs_spot, maker, mult=mult)
    b = leg_cost(venue_perp, "perp", notional, adv_perp, sigma_d, hs_perp, maker, mult=mult)
    return {"spot": a.as_dict(), "perp": b.as_dict(), "total": a.total + b.total}
