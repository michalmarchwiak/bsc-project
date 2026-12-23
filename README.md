# Dependence-aware portfolio allocation

[![ci](https://github.com/michalmarchwiak/bsc-project/actions/workflows/ci.yml/badge.svg)](https://github.com/michalmarchwiak/bsc-project/actions/workflows/ci.yml)

**Problem.** Assets tend to fall together in a crisis, and simple correlation understates it. This BSc project tests
whether modelling that dependence explicitly (vine and elliptical copulas with GARCH margins) leads to better
portfolios. The fund holds about 80 Polish and US instruments plus Polish savings bonds, is rebalanced monthly from
2008 to 2026, and is measured in PLN after costs for five investor risk profiles.

![Growth of 1 PLN: R-vine strategy, equal weights and S&P 500](figures/backtest/readme_growth.png)

*Main strategy (R-vine copula, balanced profile P3) against two benchmarks. The hold-out period starts in January 2021.*

## Findings

1. **The strategy's edge is not statistically significant.** It ended ahead of equal weights in this chart, but over the
   69 hold-out months the Ledoit–Wolf test does not reject equal Sharpe ratios in any of the five profiles
   (p = 0.27–0.90). The S&P 500 did better than both.
2. **A better statistical fit did not mean a better portfolio.** The R-vine has the best BIC and out-of-sample log-score,
   yet the worse-fitting C-vine produced better-performing portfolios on average. In the hold-out even the independence
   copula, which ignores dependence, ranked second.
3. **How risk is simulated matters.** Forecasting from blocks of historical shocks cut breaches of the 97.5% VaR in the
   hold-out from 8.9% to 3.6% of portfolio-months (target: 2.5%). A volatility-regime variant reached 2.9%, but it was chosen
   after seeing the hold-out, so that figure is optimistic.

## App

The Streamlit app ([`app.py`](app.py), in Polish) builds an example portfolio from a short survey and shows the backtest
results. Run it locally:

```bash
pip install -r requirements-streamlit.txt
streamlit run app.py
```

## More

[Full documentation (Polish)](docs/README.pl.md) · [Backtest method](docs/backtest.md) ·
[Hold-out ranking](artifacts/reports/ranking_holdout.md)

Educational project, not investment advice.
