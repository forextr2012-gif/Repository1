# Research Report: Quantitative Alpha Lab, Phase 1
*Period studied: Dec 2023 → Nov 2026 (36 months). Report date: 2026-11-29. All figures are net of modelled costs unless marked gross.*

## Bottom line
**No strategy is validated for trading.** Twenty strategies across 7 families were tested: 243 logged backtest
experiments plus about 44,000 live arbitrage observations. None earns more than the 4% risk-free rate out of sample
after realistic costs, and none passes the promotion rule. An independent audit agent reproduced the results and
confirmed every out-of-sample rejection. All eleven issues it found are fixed with regression tests; none changed an OOS verdict.

The most important finding is about **regime decay**. Funding and basis carry was a real edge in 2024 (≈4–11%/yr
net, depending on venue and instrument). It collapsed to roughly 0–1%/yr from mid-2025 onward, as perp funding and
dated-future basis compressed to about the risk-free rate. Even at zero cost, the 2026 holdout carry earns about 0.3%/yr.

## Your preliminary funding screen: confirmed against the official archive
| Asset | Brief (gross, Oct 30 → Nov 28) | Official Binance archive | Difference |
|---|---:|---:|---:|
| BTC | 0.472% | 0.513% | 4.1 bp |
| XRP | 0.411% | 0.437% | 2.6 bp |
| DOGE | 0.279% | 0.294% | 1.4 bp |
| SOL | 0.222% | 0.221% | −0.2 bp |
| BNB | 0.216% | 0.222% | 0.6 bp |
| ETH | 0.186% | 0.204% | 1.8 bp |

All 540 settlements are now the official ones (Binance published November's archive on 2026-12-01). Your figures match to within
4.1 bp per asset; my earlier premium-index reconstruction was the less accurate number. One month of gross funding (0.20–0.51%) is
about the same as the **measured 0.31% round trip** (a live OKX book-walk paper fill), so a one-month hold roughly breaks even.
Holding longer only helps if funding stays high, and in 2026 it did not.

## Strategy ranking (out-of-sample = 2026-02-27 → 2026-11-28 holdout)
*Excess = return over the 4% risk-free rate, charged only on deployed capital. p = size-validated batch-means test.
Holm = experiment-wide correction across all 14 strategies with an OOS test.*

| # | Strategy | Class | Train net | OOS net | OOS excess | p | Holm | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | Deribit dated-future cash & carry, ETH | derivative | 10.3% | 2.0% | −0.08% | 0.52 | 1.0 | DORMANT |
| 2 | Deribit dated-future cash & carry, BTC | derivative | 6.7% | 0.0% (no entries) | 0.00% | — | 1.0 | DORMANT |
| 3 | Funding spread OKX vs Hyperliquid | derivative | 6.3% | 0.4% | +0.07% | 0.33 | 1.0 | REJECTED |
| 4 | Funding spread Binance vs Hyperliquid | derivative | 5.9% | 0.2% | −0.03% | 0.65 | 1.0 | REJECTED |
| 5 | Spot-perp funding carry, Binance (walk-forward, switching costs incl.) | derivative | 3.5% | −0.01% | −0.09% | 0.97 | 1.0 | REJECTED |
| 6 | Funding spread Binance vs OKX | derivative | −0.04% | −0.01% | −0.03% | 0.85 | 1.0 | REJECTED |
| 7 | Cointegration pairs | derivative | 5.8% | −13.2% | −14.6% | 0.89 | 1.0 | REJECTED |
| 8 | Short variance BTC (DVOL approximation) | derivative | 35.8%* | −13.7% | −17.7% | 0.64 | 1.0 | REJECTED (tail risk) |
| 9 | Cross-sectional momentum | derivative | 26.7% | −14.7% | −18.7% | 0.74 | 1.0 | REJECTED |
| 10 | Short variance ETH (DVOL approximation) | derivative | −82%* | −20.0% | −24.0% | 0.71 | 1.0 | REJECTED |
| 11 | Cross-sectional funding factor | derivative | 39.9% | −21.0% | −25.0% | 0.86 | 1.0 | REJECTED (regime overfit) |
| 12 | Cross-sectional reversal | derivative | −14.3% | −27.7% | −31.7% | 0.96 | 1.0 | REJECTED |
| 13 | BTC→alt lead-lag (1h) | derivative | −88% | −52% | −53% | 0.99 | 1.0 | REJECTED |
| 14 | Hourly mean reversion | derivative | −144% (ruin) | −105% | −105% | 0.90 | 1.0 | REJECTED |
| — | Cross-exchange spot arbitrage (7 venues, live) | **spot-only** | — | 0 / 12,780 positive | | | | REJECTED |
| — | Triangular arbitrage OKX/KuCoin (live) | **spot-only** | — | 0 / 854 positive | | | | REJECTED |
| — | Deribit put-call parity (live) | derivative | — | 0 / 20,958 positive | | | | REJECTED |
| — | Order-book imbalance BTC/SOL (live L2) | derivative | — | IC 0.29, but 0.5 bp moves vs 10 bp cost | | | | REJECTED (taker) |

\* first half of the sample. Returns are arithmetic on fixed committed capital; values beyond −100% mean losses exceeded capital.

Cost stress at 1.5× and 2× pushes every strategy further negative. For the same holdout window, every stat-alpha
family is also negative at **zero** cost, so they have no gross edge at all.

## What would change these conclusions
* **Funding regime returns.** When trailing funding is above ~10% APR (as in 2024), carry is worth ~4–7%/yr net on
  committed capital. The paper engine enters automatically in that case.
* **Dated-future basis above ~8% annualised.** The cash-and-carry return is locked in at entry, with no funding risk.
* **A maker-side market-making study with a real queue model.** The imbalance signal is genuine. Exploiting it
  needs passive execution, which needs weeks of tick-level L2 data. That is not done yet.

## Methodology and limitations
Chronological 50/25/25 train/validation/holdout; walk-forward variant selection with switching costs; size-validated
batch-means test of excess return over rf on deployed capital; experiment-wide Holm/BH; deflated Sharpe with
empirical trial dispersion; cost model with fees, spread, square-root impact, latency, maker fill
probability and adverse selection. Limitations:
- Hyperliquid legs use Binance prices, so basis risk is understated.
- Half-spreads are assumptions validated by live snapshots, not historical quotes.
- Short volatility is a DVOL variance-swap approximation, not a real options backtest.
- Binance and Bybit history comes from public archives, because their REST APIs are geo-blocked from the research host. All Binance funding used is official (no reconstruction remains).
- The legacy `~/ai-arb-agent` project was not reachable from the cloud container.

See `RESEARCH_LOG.md`, `reports/VALIDATION_AUDIT.md` and `reports/dashboard.html`.
