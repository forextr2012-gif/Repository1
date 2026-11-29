import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from qal.backtest import carry
from qal.core import LiveTradingDisabled, Mode, assert_mode
from qal.costs import leg_cost
from qal.data.venues import book_cost
from qal.validation import stats


def _panel(n=200, drift=0.0, rate=0.0001):
    idx = pd.date_range("2025-01-01", periods=n, freq="h")
    px = 100 * np.exp(np.cumsum(np.r_[0, np.full(n - 1, drift)]))
    fr = np.where(idx.hour % 8 == 0, rate, 0.0)
    return pd.DataFrame({"pa": px, "pb": px, "fra": 0.0, "frb": fr}, index=idx)


def test_live_trading_guard():
    assert assert_mode("RESEARCH") is Mode.RESEARCH
    assert assert_mode("PAPER_TRADING") is Mode.PAPER_TRADING
    with pytest.raises(LiveTradingDisabled):
        assert_mode("LIVE_TRADING")
    os.environ["QAL_LIVE_AUTHORIZED"] = "I_ACCEPT_REAL_LOSSES"
    with pytest.raises(LiveTradingDisabled):
        assert_mode("LIVE_TRADING")
    del os.environ["QAL_LIVE_AUTHORIZED"]


def test_carry_funding_accounting_no_cost():
    p = _panel()
    r = carry.run(p, np.ones(len(p)), 0.0, lev=2.0)
    notional = 1 / 1.5
    n_settle = int((p.frb[1:] != 0).sum())
    assert r["pnl"].sum() == pytest.approx(notional * 0.0001 * n_settle, rel=1e-9)
    assert r["basis"].abs().sum() == pytest.approx(0, abs=1e-12)


def test_carry_costs_charged_on_entry_exit():
    p = _panel(rate=0.0)
    tgt = np.zeros(len(p)); tgt[10:50] = 1
    r = carry.run(p, tgt, 0.001, lev=2.0)
    assert r["n_trades"] == 2
    assert r["cost"].sum() == pytest.approx(2 * 0.001 / 1.5)


def test_carry_delta_neutral_under_trend():
    p = _panel(drift=0.001, rate=0.0)
    r = carry.run(p, np.ones(len(p)), 0.0, lev=2.0, reb_thr=10)
    assert abs(r["basis"].sum()) < 1e-10


def test_basis_pnl_sign():
    p = _panel(rate=0.0)
    p.loc[p.index[100:], "pb"] *= 0.99  # perp cheapens vs spot -> short perp gains
    r = carry.run(p, np.ones(len(p)), 0.0, lev=2.0)
    assert r["basis"].sum() > 0


def test_signal_is_causal():
    from research_funding_carry import signal
    p = _panel(n=500)
    p["frb"] = np.where(p.index.hour % 8 == 0, 0.0001, 0.0)
    base = signal(p, k=3, e_in=0.05, e_out=0.0)
    q = p.copy()
    q.loc[q.index[400:], "frb"] = np.where(q.index[400:].hour % 8 == 0, -0.01, 0.0)  # future shock
    alt = signal(q, k=3, e_in=0.05, e_out=0.0)
    assert np.array_equal(base[:400], alt[:400])


def test_leg_cost_monotone_in_size_and_stress():
    a = leg_cost("binance", "spot", 1e4, 1e8, 0.03).total
    b = leg_cost("binance", "spot", 1e7, 1e8, 0.03).total
    c = leg_cost("binance", "spot", 1e4, 1e8, 0.03, mult=2).total
    assert b > a and c == pytest.approx(2 * a)
    assert leg_cost("binance", "perp", 1e4, 1e9, 0.03).fee == 0.0005


def test_book_walk():
    book = {"bids": [(99.0, 10)], "asks": [(101.0, 5), (102.0, 100)], "ts": 0}
    c = book_cost(book, 101 * 5 + 102 * 5, "buy")
    assert c["filled"] == 1.0
    assert c["slip"] > 0.01  # above half-spread


def test_stats_basics():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 1000), index=pd.date_range("2020", periods=1000))
    s = stats.summarize(r, 365, n_boot=200)
    assert 0 < s["sharpe_raw"] < 4
    assert s["max_dd"] < 0
    assert s["mean_ci_lo"] < s["mean_ci_hi"]
    assert 0 <= s["p_mean_le_0"] <= 1
    assert stats.deflated_sharpe(r, 100) < stats.psr(r)


def test_multiple_testing():
    p = {"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.5}
    h = stats.holm(p, 0.05)
    assert h["a"] and not h["d"]
    bh = stats.benjamini_hochberg(p, 0.05)
    assert bh["a"] and bh["b"] and not bh["d"]


def test_chrono_split_order():
    idx = pd.date_range("2024-01-01", "2026-01-01", freq="D")
    a, b = stats.chrono_split(idx, 0.5, 0.25)
    assert idx.min() < a < b < idx.max()


def test_constant_notional_resize_audit_g1():
    """Price doubles: funding must be earned on ~target notional, not on 2x (audit bug G1)."""
    p = _panel(n=400, drift=np.log(2) / 399, rate=0.0001)
    r = carry.run(p, np.ones(len(p)), 0.0, lev=2.0, reb_thr=0.10)
    notional = 1 / 1.5
    assert r["exposure"][r["exposure"] > 0].max() <= notional * 1.11  # one hourly step past the 10% band before resize
    assert r["n_rebalance"] >= 6
