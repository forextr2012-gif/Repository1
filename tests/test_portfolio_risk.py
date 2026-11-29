import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal.backtest import portfolio as pf
from qal.risk import manager as rm


def _R(n=50, m=4, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.DataFrame(rng.normal(0, 0.02, (n, m)), idx, list("ABCD"))


def test_weights_earn_next_period_return_only():
    R = _R()
    W = pd.DataFrame(0.0, R.index, R.columns); W.iloc[10, 0] = 1.0
    res = pf.run(W, R, None, 0.0)
    assert res["price"].iloc[11] == pytest.approx(R.iloc[11, 0])
    assert res["price"].drop(R.index[11]).abs().sum() == 0


def test_long_pays_positive_funding():
    R = _R() * 0
    FR = R + 0.001
    W = pd.DataFrame(0.0, R.index, R.columns); W["A"] = 1.0
    res = pf.run(W, R, FR, 0.0)
    assert res["funding"].iloc[1:].sum() == pytest.approx(-0.001 * (len(R) - 1))


def test_turnover_cost():
    R = _R() * 0
    W = pd.DataFrame(0.0, R.index, R.columns); W.iloc[5:, 0] = 0.5; W.iloc[5:, 1] = -0.5
    res = pf.run(W, R, None, 0.001)
    assert res["cost"].sum() == pytest.approx(0.001)


def test_xs_rank_dollar_neutral():
    sig = _R(m=4).cumsum()
    sig["E"] = sig.A * 2; sig["F"] = -sig.B
    W = pf.xs_rank_weights(sig, 0.33)
    assert W.sum(axis=1).abs().max() < 1e-12
    assert W.abs().sum(axis=1).max() == pytest.approx(1.0)


def test_risk_limits_and_halt():
    st = rm.RiskState(equity_peak=100_000, equity=100_000)
    ok, _ = rm.pre_trade_check(st, "okx", 20_000, 2.0, {})
    assert ok
    ok, why = rm.pre_trade_check(st, "okx", 20_000, 10.0, {})
    assert not ok and "leverage" in why
    ok, why = rm.pre_trade_check(st, "okx", 1_000_000, 2.0, {})
    assert not ok
    st = rm.update_drawdown(st, 85_000)
    assert st.halted
    assert not rm.pre_trade_check(st, "okx", 1_000, 2.0, {})[0]
