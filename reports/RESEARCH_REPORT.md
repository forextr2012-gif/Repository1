# Research Report: Quantitative Alpha Lab, Phase 1
*Period studied: Dec 2023 → Nov 2026 (36 months). Report date: 2026-11-29. All figures are net of modelled costs unless marked gross.*

## Bottom line
**No strategy is validated for trading.** Twenty strategies across 7 families were tested: 243 logged backtest
experiments plus about 44,000 live arbitrage observations. None earns more than the 4% risk-free rate out of sample
after realistic costs, and none passes the promotion rule. An independent audit agent reproduced the results and
confirmed every out-of-sample rejection. The bugs it found (now fixed) only lowered the in-sample numbers.

The most important finding is about **regime decay**. Funding and basis carry was a real edge in 2024 (≈4–11%/yr
net, depending on venue and instrument). It collapsed to roughly 0–1%/yr from mid-2025 onward, as perp funding and
dated-future basis compressed to about the risk-free rate. Even at zero cost, the 2026 holdout carry earns about 0.3%/yr.

## Your preliminary funding screen
| Asset | Brief (gross, Oct 30 → Nov 28) | Reproduced | Note |
|---|---:|---:|---|
| BTC | 0.472% | 0.458% | consistent |
| XRP | 0.411% | 0.310% | |
| SOL | 0.222% | 0.129% | |
| DOGE | 0.279% | 0.128% | |
| ETH | 0.186% | 0.097% | |
| BNB | 0.216% | 0.858% | reconstruction biased about 4× for BNB |

82 of the 88 settlements are reconstructed from the premium index, because Binance REST is geo-blocked here and the
November archive isn't published yet. Re-verify in early December. Whichever numbers are right, one month of gross
funding (0.1–0.5%) is about the same as the **measured 0.31% round trip** (live OKX book-walk paper fill). A one-month
hold is roughly breakeven, and holding longer only helps if funding stays high, which it did not in 2026.

## Strategy ranking (out-of-sample = 2026-02-27 → 2026-11-28 holdout)
| # | Strategy | Class | Train | OOS | Status |
|---|---|---|---:|---:|---|
| 1 | Deribit dated-future cash & carry, ETH | derivative | 10.8% | 1.2% | DORMANT |
| 2 | Deribit dated-future cash & carry, BTC | derivative | 6.8% | 0.0% (no entries) | DORMANT |
| 3 | Funding spread OKX vs Hyperliquid | derivative | 7.3% | 0.7% | REJECTED |
| 4 | Funding spread Binance vs Hyperliquid | derivative | 6.8% | 0.2% | REJECTED |
| 5 | Spot-perp funding carry, Binance (walk-forward) | derivative | 4.1% | 0.05% | REJECTED |
| 6 | Funding spread Binance vs OKX | derivative | −1.1% | −0.9% | REJECTED |
| 7 | Cointegration pairs | derivative | 4.9% | −12.6% | REJECTED |
| 8 | Cross-sectional momentum | derivative | 25.9% | −14.8% | REJECTED |
| 9 | Cross-sectional funding factor | derivative | 44.7% | −18.5% | REJECTED (regime overfit) |
| 10 | Cross-sectional reversal | derivative | −17% | −25% | REJECTED |
| 11 | BTC→alt lead-lag (1h) | derivative | −65% | −41% | REJECTED |
| 12 | Hourly mean reversion | derivative | −83% | −68% | REJECTED |
| 13 | Short variance (DVOL approximation) BTC/ETH | derivative | — | −48% / −34% | REJECTED (tail risk) |
| — | Cross-exchange spot arbitrage (7 venues, live) | **spot-only** | — | 0 / 12,780 positive | REJECTED |
| — | Triangular arbitrage OKX/KuCoin (live) | **spot-only** | — | 0 / 854 positive | REJECTED |
| — | Deribit put-call parity (live) | derivative | — | 0 / 20,958 positive | REJECTED |
| — | Order-book imbalance BTC/SOL (live L2) | derivative | — | IC 0.29, but 0.5 bp moves vs 10 bp cost | REJECTED (taker) |

Cost stress at 1.5× and 2× pushes every strategy further negative. For the same holdout window, every stat-alpha
family is also negative at **zero** cost, so they have no gross edge at all.

## What would change these conclusions
* **Funding regime returns.** When trailing funding is above ~10% APR (as in 2024), carry is worth ~4–7%/yr net on
  committed capital. The paper engine enters automatically in that case.
* **Dated-future basis above ~8% annualised.** The cash-and-carry return is locked in at entry, with no funding risk.
* **A maker-side market-making study with a real queue model.** The imbalance signal is genuine. Exploiting it
  needs passive execution, which needs weeks of tick-level L2 data. That is not done yet.

## Methodology and limitations
Chronological 50/25/25 train/validation/holdout; walk-forward variant selection; stationary block bootstrap;
deflated Sharpe with per-family trial counts; cost model with fees, spread, square-root impact, latency, maker fill
probability and adverse selection. Limitations:
- Hyperliquid legs use Binance prices, so basis risk is understated.
- Half-spreads are assumptions validated by live snapshots, not historical quotes.
- Short volatility is a DVOL variance-swap approximation, not a real options backtest.
- The bootstrap p-value is anti-conservative (per the audit). This only matters for strategies near the threshold, and none are.
- Binance and Bybit history comes from public archives, because their REST APIs are geo-blocked from the research host.
- The legacy `~/ai-arb-agent` project was not reachable from the cloud container.

See `RESEARCH_LOG.md`, `reports/VALIDATION_AUDIT.md` and `reports/dashboard.html`.
