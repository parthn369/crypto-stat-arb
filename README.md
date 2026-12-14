# Crypto Statistical Arbitrage: PCA Eigenportfolios and S-Score Mean Reversion

An hourly market-neutral statistical arbitrage strategy on a 40-token crypto universe, following the Avellaneda–Lee (2010) framework: PCA eigenportfolios as risk factors, Ornstein–Uhlenbeck residuals and s-score trading signals.

![Strategy cumulative return](output/cumulative_return.png)

## What it does

1. **Factor extraction.** Every hour, run PCA on the correlation matrix of the last 240 hours of returns. Build two eigenportfolios (weights = eigenvector / volatility). The first behaves like the crypto "market", the second like a rotation factor.
2. **Residual modelling.** Regress each token's returns on the two factor returns. Fit an AR(1) to the cumulative residual, map it to an OU process (κ, m, σ_eq) and compute the s-score.
3. **Signals.** Open long when s < −1.25, open short when s > 1.25, close long at s > −0.5 and close short at s < 0.75.
4. **Backtest.** Hourly loop over Sep 2021 – Sep 2022 (8,760 hours), then cumulative return, Sharpe and max drawdown.

## Results (out-of-sample, Sep 2021 – Sep 2022)

| | Return |
|---|---|
| BTC buy-and-hold | −56.0% |
| ETH buy-and-hold | −56.0% |
| Eigenportfolio 1 | −47.0% |
| **Strategy** | **−44.5%** (Sharpe −0.36, max DD 60.4%) |

The test year covered the LUNA and FTX-era crash. The strategy lost less than holding BTC or ETH, but it did not make money. The write-up below explains why: correlations break down in crashes, so residuals stop mean-reverting. Over 9,700 position changes, turnover is the main cost.

| Eigenportfolio returns | BTC s-score with thresholds |
|---|---|
| ![](output/task1b_cumulative_returns.png) | ![](output/task3_sscore_BTC.png) |

## How this is used in practice

- **Equity stat-arb desks** (the setting Avellaneda–Lee wrote about) run this same pipeline on thousands of stocks: PCA or sector-ETF factors, residual OU signals and a market-neutral book.
- **Crypto market makers and prop shops** use residual z-scores to hedge inventory and to spot tokens dislocated from the market factor.
- **Risk teams** use the rolling eigenvectors as a regime signal. When the first eigenvalue's share of variance spikes, everything moves together and diversification is gone.
- What it would take to go live: add transaction costs and funding rates to the backtest, use a regime filter that stops trading when the first eigenvalue dominates, and size positions by OU half-life.

## Run it

```bash
pip install -r requirements.txt
python main.py <data_folder> <output_folder>   # ~30 s
python -m unittest -v                          # 14 tests
```

The input is hourly prices (`coin_all_prices_full.csv`) and the universe membership file (`coin_universe_150K_40.csv`). The data is not included in this repo.

## Code

| File | Role |
|---|---|
| `statarb/data.py` | Loads prices, treats zero prices as missing, computes hourly returns |
| `statarb/factors.py` | Rolling PCA and eigenportfolios |
| `statarb/sscore.py` | Factor regression, AR(1) → OU parameters, s-score |
| `statarb/strategy.py` | Entry/exit rules and the hourly backtest |
| `statarb/performance.py` | Return, Sharpe, max drawdown |
| `tests/test_statarb.py` | Unit tests |
