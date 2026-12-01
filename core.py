"""Calculations used by the Streamlit app.

Everything here comes from the group's submitted notebook, FM_Group_Project_Final.ipynb,
so the app and the notebook give the same numbers. Each block says where it comes from:

  NOTEBOOK  copied word for word from the notebook. Do not edit it here:
            change the notebook, then copy the new version into this file.
  WRAPPED   the notebook's own lines, only put inside a function, or with the
            notebook's global variables (returns, rf, spy) passed as arguments,
            so the app can call them. The app passes the evaluation window as
            `months`; with the default window (Jan 2006 to Dec 2025) these give
            exactly the notebook's tables.
  APP ONLY  small helpers the notebook does not need (no finance maths).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


# ---------------------------------------------------------------------------
# NOTEBOOK, section 0: constants (decisions fixed in the group plan)
# ---------------------------------------------------------------------------
START = "2004-12-01"     # download start (Dec 2004 = first full month of GLD)
END   = "2026-01-01"     # download end (exclusive -> last month = Dec 2025)

TICKERS = ["SPY", "EFA", "EEM", "IEF", "GLD"]
BASE_WEIGHTS = pd.Series({"SPY": 0.50, "EFA": 0.20, "EEM": 0.10, "IEF": 0.10, "GLD": 0.10})

BT_START = "2006-01-01"  # first backtest month (2005 is only used for the 12-month signal)
BT_END   = "2025-12-01"  # last backtest month
COST_BASE = 0.0010       # 10 bps per 100% turnover (base case)
LOOKBACKS = [1, 3, 6, 12]  # signal horizons of the final strategy, in months

assert abs(BASE_WEIGHTS.sum() - 1) < 1e-12
assert list(BASE_WEIGHTS.index) == TICKERS

# NOTEBOOK, section 1.2
FRED_URL = ("https://fred.stlouisfed.org/graph/fredgraph.csv"
            "?id=TB3MS&cosd=2004-12-01&coed=2025-12-01")

# NOTEBOOK, sections 6.2 and 6.4
COST_GRID_BPS = [0, 10, 25, 50, 100]
CRISIS_YEARS = [2008, 2020, 2022]


# ---------------------------------------------------------------------------
# WRAPPED, sections 1.1, 1.2 and 1.4: download prices and T-bill rates
# ---------------------------------------------------------------------------
def download_data():
    """Prices from Yahoo Finance and the monthly T-bill return from FRED.

    Same lines as notebook sections 1.1, 1.2, the TB3MS part of check 3 (1.3)
    and the rf formula of 1.4. Returns (prices, rf_all), with rf_all on FRED's dates.
    """
    import yfinance as yf

    raw = yf.download(
        TICKERS,
        start=START,
        end=END,
        interval="1mo",
        auto_adjust=True,
        progress=False,
    )

    prices = raw["Close"][TICKERS].copy()          # Close column only (already adjusted), fixed column order
    prices.index = pd.to_datetime(prices.index).tz_localize(None)  # remove time zone
    prices.index.name = "date"

    tb3ms = pd.read_csv(FRED_URL, index_col=0, parse_dates=True)["TB3MS"]
    tb3ms.index.name = "date"
    tb3ms = pd.to_numeric(tb3ms, errors="coerce")   # FRED marks missing values with "."
    assert tb3ms.isna().sum() == 0, "Missing values in TB3MS"

    rf_all = (1 + tb3ms / 100) ** (1 / 12) - 1
    return prices, rf_all


def load_snapshot(folder):
    """APP ONLY: backup data, used only if the live download fails.

    The files are the notebook's own exports from section 1.6 (prices.csv, rf.csv).
    """
    folder = Path(folder)
    prices = pd.read_csv(folder / "prices.csv", index_col=0, parse_dates=True)[TICKERS]
    prices.index.name = "date"
    rf_all = pd.read_csv(folder / "rf.csv", index_col=0, parse_dates=True)["rf"]
    rf_all.index.name = "date"
    return prices, rf_all


def prepare(prices, rf_all):
    """WRAPPED, sections 1.3 and 1.4: the data checks, returns and rf on the same dates."""
    # Check 1 - shape
    assert prices.shape == (253, 5), f"Expected (253, 5), got {prices.shape}"

    # Check 2 - dates
    assert prices.index[0] == pd.Timestamp("2004-12-01")
    assert prices.index[-1] == pd.Timestamp("2025-12-01")
    # every month in between, in order (the signal uses .shift, which counts rows)
    assert (prices.index == pd.date_range("2004-12-01", "2025-12-01", freq="MS")).all()

    # Check 3 - missing values
    assert prices.isna().sum().sum() == 0, "Missing values found: check where they are before continuing"

    returns = prices.pct_change().dropna()   # only drops the first row (Dec 2004), which has no return

    rf = rf_all.reindex(returns.index)       # same dates as returns
    rf.name = "rf"

    # Checks
    assert returns.shape == (252, 5), f"Expected (252, 5), got {returns.shape}"
    assert returns.index[0] == pd.Timestamp("2005-01-01")
    assert rf.isna().sum() == 0, "rf has dates with no value after alignment"
    assert (rf.index == returns.index).all()
    return returns, rf


# ---------------------------------------------------------------------------
# NOTEBOOK, section 2: backtest engine
# ---------------------------------------------------------------------------
def backtest(weights, returns, rf, cost=COST_BASE):
    """Backtest a monthly-rebalanced long-only portfolio with a cash sleeve.

    weights : DataFrame (months x ETFs). Row t = weights held during month t
              (already lagged; this function does not shift). 1 - row sum = cash.
    returns : DataFrame of simple monthly ETF returns (must cover weights.index).
    rf      : Series of monthly T-bill returns in decimal (same dates as returns).
    cost    : transaction cost per 100% turnover (0.001 = 10 bps).

    Returns a DataFrame indexed by month with columns:
    gross, net, cash_w, turnover.
    """
    w = weights.astype(float)

    # Input checks
    assert w.notna().all().all(), "weights contain missing values"
    assert set(w.columns) <= set(returns.columns), "weights have tickers not in returns"
    assert w.index.isin(returns.index).all(), "weights have dates not in returns"
    assert (w >= -1e-12).all().all(), "negative weights (no short selling allowed)"
    assert (w.sum(axis=1) <= 1 + 1e-9).all(), "weights sum above 100% (no leverage allowed)"

    r = returns.loc[w.index, w.columns]
    f = rf.loc[w.index]
    # pandas sums skip missing values, so a gap here would pass silently
    assert r.notna().all().all() and f.notna().all(), "missing returns or rf in the weight dates"

    cash_w = 1 - w.sum(axis=1)
    gross = (w * r).sum(axis=1) + cash_w * f

    # Weights at the end of each month, after drifting with prices
    drifted = (w * (1 + r)).div(1 + gross, axis=0)

    # Turnover when rebalancing into month t: target weights vs drifted weights of month t-1
    turnover = (w - drifted.shift(1)).abs().sum(axis=1)
    turnover.iloc[0] = 0.0          # initial purchase not counted

    net = gross - cost * turnover

    return pd.DataFrame({"gross": gross, "net": net, "cash_w": cash_w, "turnover": turnover})


def engine_self_test():
    """WRAPPED, section 2.1: the hand-calculated examples. Raises if the engine is wrong."""
    _idx = pd.to_datetime(["2000-01-01", "2000-02-01"])
    _w   = pd.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5]}, index=_idx)
    _r   = pd.DataFrame({"A": [0.10, 0.00], "B": [0.00, 0.00]}, index=_idx)
    _rf  = pd.Series([0.0, 0.0], index=_idx)

    _bt = backtest(_w, _r, _rf, cost=0.001)

    assert np.isclose(_bt["gross"].iloc[0], 0.05)
    assert np.isclose(_bt["turnover"].iloc[0], 0.0)
    assert np.isclose(_bt["turnover"].iloc[1], 2 * (0.55 / 1.05 - 0.5))
    assert np.isclose(_bt["net"].iloc[1], 0.0 - 0.001 * 2 * (0.55 / 1.05 - 0.5))

    # Cash sleeve: 40% in A, 60% cash earning 1%
    _bt2 = backtest(pd.DataFrame({"A": [0.4]}, index=_idx[:1]), _r[["A"]].iloc[:1], pd.Series([0.01], index=_idx[:1]))
    assert np.isclose(_bt2["gross"].iloc[0], 0.4 * 0.10 + 0.6 * 0.01)
    assert np.isclose(_bt2["cash_w"].iloc[0], 0.6)
    return True


# ---------------------------------------------------------------------------
# WRAPPED, section 3: benchmarks
# ---------------------------------------------------------------------------
def static_weights(bt_index):
    """Static 80/20: the base weights in every month (notebook section 3, w_static)."""
    return pd.DataFrame([BASE_WEIGHTS] * len(bt_index), index=bt_index)


# ---------------------------------------------------------------------------
# NOTEBOOK, section 4: signal and weights
# ---------------------------------------------------------------------------
def make_score(prices, lookbacks):
    """Score per ETF and backtest month: share of the horizons with a positive past return.
    Already lagged: row t only uses prices up to the close of month t-1."""
    p = prices[TICKERS]
    positive = 0
    for L in lookbacks:
        past_return = p / p.shift(L) - 1
        # stays missing (not 0) while there is not enough history
        positive = positive + (past_return > 0).astype(float).where(past_return.notna())
    score = (positive / len(lookbacks)).shift(1).loc[BT_START:BT_END]
    assert score.notna().all().all(), "not enough price history for the first backtest month"
    return score


def make_weights(prices, lookbacks):
    """Weights held during each backtest month: base weight x lagged score. 1 - row sum = cash."""
    return make_score(prices, lookbacks) * BASE_WEIGHTS


# ---------------------------------------------------------------------------
# NOTEBOOK, section 5: Sharpe ratio
# ---------------------------------------------------------------------------
def sharpe(r, rf):
    """Annualized Sharpe ratio from monthly simple returns."""
    ex = r - rf.loc[r.index]
    return ex.mean() / ex.std() * np.sqrt(12)


# ---------------------------------------------------------------------------
# NOTEBOOK, section 6.4: maximum drawdown
# ---------------------------------------------------------------------------
def max_drawdown(r):
    """Largest peak-to-trough fall of the value path built from returns r, starting at 1."""
    wealth = pd.concat([pd.Series([1.0]), (1 + r).cumprod().reset_index(drop=True)])
    return (wealth / wealth.cummax() - 1).min()


# ---------------------------------------------------------------------------
# WRAPPED, section 6.1: annual turnover
# ---------------------------------------------------------------------------
def turnover_table(bt_results, cost=COST_BASE):
    """Annual turnover, months with trading and annual cost drag of each backtest result."""
    return pd.DataFrame({
        "Annual turnover": {n: bt["turnover"].mean() * 12 for n, bt in bt_results.items()},
        "Months with trading": {n: int((bt["turnover"] > 1e-10).sum()) for n, bt in bt_results.items()},
        "Annual cost drag": {n: bt["turnover"].mean() * 12 * cost for n, bt in bt_results.items()},
    })


# ---------------------------------------------------------------------------
# WRAPPED, section 6.2: sensitivity to transaction costs
# ---------------------------------------------------------------------------
def cost_sensitivity(weights_sets, returns, rf, spy, cost_grid_bps=COST_GRID_BPS, months=None):
    """Net annualized return and Sharpe ratio of each portfolio for each cost level."""
    months = spy.index if months is None else months
    rows = []
    for bps in cost_grid_bps:
        row = {"Cost (bps)": bps}
        for name, w in weights_sets.items():
            net = backtest(w, returns, rf, cost=bps / 10_000)["net"].loc[months]
            row[(name, "Return")] = net.mean() * 12
            row[(name, "Sharpe")] = sharpe(net, rf)
        row[("SPY (no costs)", "Return")] = spy.loc[months].mean() * 12
        row[("SPY (no costs)", "Sharpe")] = sharpe(spy.loc[months], rf)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("Cost (bps)")
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


# ---------------------------------------------------------------------------
# WRAPPED, section 6.3: breakeven transaction cost
# ---------------------------------------------------------------------------
def breakeven_costs(w_strat, w_bench, returns, rf, max_bps=1000, months=None):
    """Return- and Sharpe-based breakeven costs (in bps) of w_strat against w_bench."""
    months = w_strat.index if months is None else months
    s0 = backtest(w_strat, returns, rf, cost=0.0).loc[months]
    b0 = backtest(w_bench, returns, rf, cost=0.0).loc[months]

    # Return breakeven (closed form)
    d_ret = s0["gross"].mean() - b0["gross"].mean()
    d_to = s0["turnover"].mean() - b0["turnover"].mean()
    if d_ret <= 0:
        ret_be = "none: strategy behind at zero cost"
    elif d_to <= 0:
        ret_be = "none: strategy trades less, so it is never overtaken"
    else:
        ret_be = d_ret / d_to * 10_000

    # Sharpe breakeven (bisection)
    def gap(bps):
        c = bps / 10_000
        return sharpe(s0["gross"] - c * s0["turnover"], rf) - sharpe(b0["gross"] - c * b0["turnover"], rf)
    lo, hi = 0.0, float(max_bps)
    if gap(lo) <= 0:
        sr_be = "none: strategy behind at zero cost"
    elif gap(hi) > 0:
        sr_be = f"above {max_bps} bps"
    else:
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
        sr_be = (lo + hi) / 2
    return {"Return breakeven (bps)": ret_be, "Sharpe breakeven (bps)": sr_be}


# ---------------------------------------------------------------------------
# WRAPPED, section 6.4: crisis table
# ---------------------------------------------------------------------------
def crisis_table(crisis_series, years=CRISIS_YEARS):
    """Calendar-year return and maximum drawdown within the year, for each year and portfolio.
    APP ONLY: years that are not fully inside the series are skipped (the notebook always has all three)."""
    rows = {}
    for year in years:
        for name, r in crisis_series.items():
            r_y = r[r.index.year == year]          # the notebook: r.loc[str(year)]
            if len(r_y) != 12:
                continue
            rows[(year, name)] = {"Calendar-year return": (1 + r_y).prod() - 1,
                                  "Max drawdown in year": max_drawdown(r_y)}
    table = pd.DataFrame(rows).T
    if len(table):
        table.index.names = ["Year", "Portfolio"]
    return table


# ---------------------------------------------------------------------------
# NOTEBOOK, section 7: performance metrics
# ---------------------------------------------------------------------------
def performance(r, rf, bench):
    """Metrics of the monthly simple returns r. Alpha, beta and information ratio come from the
    OLS regression of (r - rf) on (bench - rf). Beta is not annualized."""
    rf_r = rf.loc[r.index]
    y = r - rf_r
    x = (bench.loc[r.index] - rf_r).rename("benchmark")
    fit = sm.OLS(y, sm.add_constant(x), missing="raise").fit()
    alpha = fit.params["const"] * 12
    beta = fit.params["benchmark"]
    residual_vol = fit.resid.std() * np.sqrt(12)
    no_residuals = residual_vol < 1e-10           # r is the benchmark itself

    return {
        "Annualized average return": r.mean() * 12,
        "CAGR": (1 + r).prod() ** (12 / len(r)) - 1,
        "Volatility": r.std() * np.sqrt(12),
        "Sharpe": sharpe(r, rf),
        "Alpha": 0.0 if abs(alpha) < 1e-12 else alpha,
        "Beta": beta,
        "Information ratio": np.nan if no_residuals else alpha / residual_vol,
        "Max drawdown": max_drawdown(r),
    }


def summary_row(r, rf, bench, spy, turnover):
    """WRAPPED, section 7: performance() against bench, plus beta against SPY and annual turnover.
    In the notebook bench is always the static 80/20; the app can also pass SPY."""
    m = performance(r, rf, bench)
    return {
        "Annualized average return": m["Annualized average return"],
        "CAGR": m["CAGR"],
        "Volatility": m["Volatility"],
        "Sharpe": m["Sharpe"],
        "Alpha vs 80/20": m["Alpha"],
        "Beta vs 80/20": m["Beta"],
        "IR vs 80/20": m["Information ratio"],
        "Beta vs SPY": performance(r, rf, spy)["Beta"],
        "Max drawdown": m["Max drawdown"],
        "Annual turnover": turnover.mean() * 12,
    }


# ---------------------------------------------------------------------------
# APP ONLY: chart helpers (no finance maths beyond compounding)
# ---------------------------------------------------------------------------
def growth_of_one(r):
    """Value of 1 invested, set to 1 in the month before r starts (as in the notebook's section 9)."""
    value = (1 + r).cumprod()
    start = r.index[0] - pd.DateOffset(months=1)
    return pd.concat([pd.Series([1.0], index=[start]), value])


def drawdown_path(r):
    """Fall from the running peak each month, starting from a value of 1."""
    value = growth_of_one(r)
    return value / value.cummax() - 1
