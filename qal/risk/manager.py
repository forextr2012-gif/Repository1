"""Portfolio & risk management: pre-trade limits, liquidation distance, drawdown halt, VaR."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qal.core import CFG

R = CFG["risk"]


@dataclass
class Position:
    venue: str
    symbol: str
    leg: str          # 'spot' | 'perp'
    qty: float        # base units, signed
    entry_px: float
    margin: float = 0.0  # USD margin posted (perp)


@dataclass
class RiskState:
    equity_peak: float
    equity: float
    positions: list[Position] = field(default_factory=list)
    halted: bool = False
    reasons: list[str] = field(default_factory=list)


def liquidation_distance(side: int, leverage: float, mm: float = 0.005) -> float:
    """Approx. fractional adverse move to liquidation for an isolated perp at `leverage`."""
    return max(1.0 / leverage - mm, 0.0) if side != 0 else np.inf


def pre_trade_check(state: RiskState, venue: str, notional: float, leverage: float, marks: dict) -> tuple[bool, str]:
    if state.halted:
        return False, "trading halted: " + "; ".join(state.reasons)
    if leverage > R["perp_leverage"] + 1e-9:
        return False, f"leverage {leverage} > limit {R['perp_leverage']}"
    if liquidation_distance(-1, leverage) < R["min_liq_distance"]:
        return False, "liquidation distance below minimum"
    gross = sum(abs(p.qty) * marks.get((p.venue, p.symbol, p.leg), p.entry_px) for p in state.positions) + notional
    if gross > R["max_gross_leverage"] * state.equity:
        return False, f"gross exposure {gross:.0f} > {R['max_gross_leverage']}x equity"
    v_exp = sum(abs(p.qty) * marks.get((p.venue, p.symbol, p.leg), p.entry_px) for p in state.positions
                if p.venue == venue) + notional
    if v_exp > R["max_venue_exposure"] * state.equity * R["max_gross_leverage"]:
        return False, f"venue {venue} exposure limit"
    return True, "ok"


def update_drawdown(state: RiskState, equity: float) -> RiskState:
    state.equity = equity
    state.equity_peak = max(state.equity_peak, equity)
    dd = equity / state.equity_peak - 1
    if dd < -R["max_drawdown_halt"] and not state.halted:
        state.halted = True
        state.reasons.append(f"drawdown {dd:.2%} breached {R['max_drawdown_halt']:.0%} halt")
    return state


def historical_var(returns: np.ndarray, q: float = 0.01) -> float:
    return float(-np.quantile(returns, q)) if len(returns) else np.nan
