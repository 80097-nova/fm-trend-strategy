# Trend-filtered 80/20 portfolio: interactive backtest

- **Live app:** https://fm-trend-strategy.streamlit.app/
- **Source code:** https://github.com/80097-nova/fm-trend-strategy
- **Course:** 2270 Financial Modeling (Nova SBE), group assignment.

This app lets you change the main assumptions of our portfolio strategy and see the effect on
performance and on the comparison with the benchmarks. It uses the same data, rules and
calculations as the notebook submitted with our prospectus, `FM_Group_Project_Final.ipynb`.

## The strategy in one paragraph

A global portfolio of five ETFs with base weights SPY 50%, EFA 20%, EEM 10%, IEF 10% and GLD 10%
(80% equities, 20% bonds and gold), rebalanced monthly. Each month every ETF gets a trend score
from its past returns over several horizons; it keeps that share of its base weight and the rest
is held in 3-month US T-bills. Benchmarks: the same five ETFs at fixed weights (static 80/20) and SPY.

## What you can change

| Control | Effect |
| --- | --- |
| Trend filter | The full strategy (several horizons), a 12-month filter only, or no filter (static 80/20) |
| Horizons in the trend score | Any mix of 1, 3, 6 and 12 months |
| Transaction cost | 0 to 100 bps per 100% turnover, paid by the strategy and the static 80/20 |
| Start of the evaluation window | Any month from Jan 2006 that leaves at least 3 years of results |
| Benchmark for alpha, beta and IR | The static 80/20 (as in the notebook) or SPY |

The app shows the growth of 1 invested against both benchmarks (all series start at 1), the
performance measures gross and net of costs (annualized average return, CAGR, volatility, Sharpe
ratio, alpha, beta, information ratio, beta against SPY, maximum drawdown, turnover), drawdowns over
time, turnover, cost sensitivity, breakeven costs and the crisis years 2008, 2020 and 2022, and what
the strategy holds in each ETF and in T-bills month by month.

## Same numbers as the notebook

`core.py` holds the functions of `FM_Group_Project_Final.ipynb` (data download and checks,
`backtest`, `make_score`, `make_weights`, `sharpe`, `max_drawdown`, `performance`, and the code behind
the tables of sections 6.1 to 6.4 and 7.1), copied without changes; each block says which notebook
section it comes from. `app.py` only reads the user's choices, calls those functions and draws the
results. The backtest always runs on the full sample (Jan 2006 to Dec 2025); the start-date control
only changes the window shown and measured.

With the default settings (all four horizons, 10 bps, window from Jan 2006, alpha and beta against
the static 80/20) the app shows the same numbers as the notebook's main table (section 7.1) and its
sections 6.1 to 6.4. Choosing "12-month filter only" gives the notebook's Layer 1. The app also runs
the notebook's engine test (2.1), the "all scores = 1" test (5.1) and the `quantstats` cross-check (7.3)
on every change; see "Method and data" in the app.

## Data

- Monthly prices of SPY, EFA, EEM, IEF and GLD from Yahoo Finance through `yfinance`, adjusted for
  dividends and splits. Dec 2004 to Dec 2025; 2005 only starts the 12-month signal.
- The 3-month T-bill rate (TB3MS) from FRED's public CSV, converted to a monthly return with
  `rf = (1 + TB3MS/100)**(1/12) - 1`.
- Data note: in the downloaded monthly data, SPY has a return of exactly 0% in November 2010
  (identical adjusted closes for October and November). This is most likely a yfinance monthly-data
  artifact; the actual return was about −0.2%. The effect on the results is negligible, so, as in the
  notebook, the data are kept as downloaded.
- The download is cached for a day. If Yahoo Finance or FRED cannot be reached (Yahoo sometimes
  blocks cloud servers), the app uses `data/prices.csv` and `data/rf.csv`, which are exports of the
  same data from the notebook, and says so on the page.

## Run it on your own computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tested with Python 3.13 and 3.14 and the package versions pinned in `requirements.txt`, the same
`yfinance`, `statsmodels` and `quantstats` versions as the notebook (pandas 3 needs Python 3.11 or later).
The live app runs on Streamlit Community Cloud with Python 3.14.

## Files

| File | What it is |
| --- | --- |
| `app.py` | The Streamlit page: controls, charts, tables |
| `core.py` | The notebook's calculations |
| `requirements.txt` | Packages and versions |
| `data/` | Backup copy of the notebook's data, used only if the live download fails |

## Use of AI

Built with AI coding assistance (Claude). We checked the output by comparing the app's default
results with the notebook, and by running the notebook's own engine tests inside the app
(see "Method and data" in the app).

For education only. Past performance does not predict future returns. This is not investment advice.
