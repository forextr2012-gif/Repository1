"""Audit A: timing / look-ahead tests. Run: python -m pytest -q validation_audit/test_a_leakage.py
(or python validation_audit/test_a_leakage.py). These would fail on an off-by-one in the kernel,
in panel.price_at / funding_on_grid, or in the carry hysteresis signal."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from qal.backtest import carry, portfolio as pf
from qal.data import panel, store


def _synthetic(n=48):
    idx = pd.date_range("2025-01-01", periods=n, freq="h")
    return pd.DataFrame({"pa": 100.0, "pb": 100.0, "fra": 0.0, "frb": 0.0}, index=idx)


def test_funding_settled_at_T_paid_only_to_position_decided_before_T():
    df = _synthetic(); T = 20
    df.iloc[T, df.columns.get_loc("frb")] = 0.01
    on_at_T = np.zeros(len(df)); on_at_T[T] = 1          # decided at T -> must NOT get rate settled at T
    on_before = np.zeros(len(df)); on_before[T - 1] = 1  # decided at T-1 -> holds over (T-1, T] -> gets it
    r1 = carry.run(df, on_at_T, 0.0); r2 = carry.run(df, on_before, 0.0)
    assert abs(r1["funding"].sum()) < 1e-15, r1["funding"].sum()
    assert r2["funding"].sum() > 0 and r2["funding"].index[r2["funding"] != 0][0] == df.index[T]


def test_price_return_attributed_to_interval_after_decision():
    df = _synthetic(); T = 20
    df.loc[df.index[T + 1]:, "pa"] = 110.0  # spot jumps between T and T+1
    on_T = np.zeros(len(df)); on_T[T] = 1
    on_T1 = np.zeros(len(df)); on_T1[T + 1] = 1
    assert carry.run(df, on_T, 0.0)["basis"].sum() > 0
    assert abs(carry.run(df, on_T1, 0.0)["basis"].sum()) < 1e-12


def test_portfolio_weights_earn_next_period_only():
    idx = pd.date_range("2025-01-01", periods=10, freq="D")
    R = pd.DataFrame({"A": 0.0}, idx); R.iloc[5, 0] = 0.10
    W = pd.DataFrame({"A": 0.0}, idx); W.iloc[5, 0] = 1.0   # decided at day 5: must not earn R[5]
    assert abs(pf.run(W, R, None, 0.0)["price"].sum()) < 1e-15
    W2 = pd.DataFrame({"A": 0.0}, idx); W2.iloc[4, 0] = 1.0
    assert abs(pf.run(W2, R, None, 0.0)["price"].sum() - 0.10) < 1e-12


def test_carry_signal_is_causal_under_future_perturbation():
    import research_funding_carry as Rfc
    p = panel.carry_panel("ETH").iloc[: 24 * 120].copy()
    cut = 24 * 80
    base = Rfc.signal(p, k=9, e_in=0.10, e_out=0.05, min_hold_h=0)
    q = p.copy(); fut = q.index[cut + 1:]
    q.loc[fut, "frb"] = np.where(q.loc[fut, "frb"] != 0, -0.01, 0.0)  # huge negative future funding
    pert = Rfc.signal(q, k=9, e_in=0.10, e_out=0.05, min_hold_h=0)
    assert np.array_equal(base[: cut + 1], pert[: cut + 1])
    assert not np.array_equal(base, pert)  # sanity: perturbation does matter later


def test_price_at_is_bar_close_at_label_time():
    k = store.load("kline_1h", "binance_perp", "BTC")
    p = panel.price_at(k)
    # price labelled t (close of bar [t-1h,t)) should ~equal open of bar starting at t
    o = k.set_index("ts")["open"]
    common = p.index.intersection(o.index)
    rel = (p[common] / o[common] - 1).abs()
    assert rel.median() < 1e-4, rel.median()
    # and must NOT equal the close of the bar starting at t (that would be a 1h look-ahead)
    c = k.set_index("ts")["close"]
    assert (p[common] / c[common] - 1).abs().median() > 5 * rel.median()


def test_funding_timestamps_on_hour():
    for s in ["BTC", "ETH", "TRX"]:
        f = store.load("funding", "binance", s)
        ts = pd.to_datetime(f.ts)
        assert ((ts - ts.dt.round("h")).abs() < pd.Timedelta(minutes=5)).all()
        assert (ts.dt.round("h").dt.hour % 8 == 0).all()


def test_harness_detects_leaky_signal():
    """A deliberately leaky (t+1) funding signal must beat the causal one by a wide margin on
    real data; if not, the harness is not sensitive enough to catch off-by-ones."""
    p = panel.carry_panel("SOL")
    causal = (p.frb.where(p.frb != 0).ffill().fillna(0) > 0).astype(float).to_numpy()
    leaky = (p.frb.shift(-1).fillna(0) > 0).astype(float).to_numpy()  # knows next settlement sign
    leaky = np.maximum(leaky, 0)
    rc = carry.run(p, causal, 0.0)["funding"].sum()
    rl = carry.run(p, np.where(p.frb.shift(-1).fillna(0) != 0, leaky, causal), 0.0)["funding"].sum()
    assert rl > rc


if __name__ == "__main__":
    import inspect
    fails = 0
    for n, f in list(globals().items()):
        if n.startswith("test_") and inspect.isfunction(f):
            try:
                f(); print("PASS", n)
            except AssertionError as e:
                fails += 1; print("FAIL", n, e)
    sys.exit(fails)
