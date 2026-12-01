"""Streamlit app for the 2270 Financial Modeling group assignment.

All calculations come from core.py, which mirrors the group's submitted notebook
(FM_Group_Project_Final.ipynb). This file only reads the user's choices, calls those
functions and draws the results.
Run locally with:  streamlit run app.py
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import core

# ---------------------------------------------------------------------------
# Settings to fill in before submission
# ---------------------------------------------------------------------------
REPO_URL = "https://github.com/80097-nova/fm-trend-strategy"
APP_URL = "https://fm-trend-strategy.streamlit.app/"
GROUP_NAME = ""     # the group's Moodle name; shown on the "Method and data" tab once filled in
NOTEBOOK = "FM_Group_Project_Final.ipynb"   # the notebook submitted with the prospectus

DATA_DIR = Path(__file__).parent / "data"

st.set_page_config(page_title="Trend-filtered 80/20 portfolio", layout="wide")


# ---------------------------------------------------------------------------
# Data: live download, cached for a day, with the notebook's export as backup
# ---------------------------------------------------------------------------
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance and T-bill rates from FRED...")
def get_data():
    try:
        prices, rf_all = core.download_data()
        returns, rf = core.prepare(prices, rf_all)
        source = "live"
    except Exception as err:  # Yahoo or FRED unavailable, or the download failed a data check
        prices, rf_all = core.load_snapshot(DATA_DIR)
        returns, rf = core.prepare(prices, rf_all)
        source = f"backup ({type(err).__name__})"
    return prices, returns, rf, source


@st.cache_data
def engine_ok():
    return core.engine_self_test()


prices, returns, rf, source = get_data()
bt_index = returns.loc[core.BT_START:core.BT_END].index
assert len(bt_index) == 240


# ---------------------------------------------------------------------------
# Colours: one per portfolio, the same in every chart
# ---------------------------------------------------------------------------
try:
    dark = st.context.theme.type == "dark"
except Exception:
    dark = False
SERIES_COLORS = (
    {"Trend strategy": "#338ced", "Static 80/20": "#e76624", "SPY": "#00a888"} if dark
    else {"Trend strategy": "#257de0", "Static 80/20": "#f47230", "SPY": "#00b894"}
)
# notebook section 4.1: one colour per ETF, grey for T-bills
EXPOSURE_COLORS = ["#08306b", "#2879b9", "#8fc3de", "#2e8b57", "#e6ab02", "#d9d9d9"]


# ---------------------------------------------------------------------------
# Sidebar: the assumptions a user can change
# ---------------------------------------------------------------------------
LAYERS = {
    "Trend score, several horizons (the strategy)": "multi",
    "12-month filter only": "filter12",
    "Off: static 80/20": "static",
}

st.sidebar.header("Assumptions")
layer_label = st.sidebar.radio("Trend filter", list(LAYERS), index=0)
layer = LAYERS[layer_label]

horizons = st.sidebar.multiselect(
    "Horizons in the trend score (months)",
    options=[1, 3, 6, 12],
    default=core.LOOKBACKS,
    disabled=layer != "multi",
    help="Each ETF keeps the share of its base weight equal to the share of these horizons "
         "with a positive past return. The rest goes to T-bills.",
)
if layer == "multi" and not horizons:
    st.sidebar.warning("Pick at least one horizon. Using all four.")
    horizons = core.LOOKBACKS

cost_bps = st.sidebar.slider(
    "Transaction cost (bps per 100% turnover)", min_value=0, max_value=100,
    value=int(round(core.COST_BASE * 10_000)), step=5,
    help="Charged on every trade of the strategy and of the static 80/20. SPY is buy-and-hold and pays none.",
)

starts = list(bt_index[: len(bt_index) - 35])     # keep at least 3 years in the window
start = st.sidebar.select_slider(
    "Start of the evaluation window", options=starts, value=starts[0],
    format_func=lambda d: d.strftime("%b %Y"),
    help="The backtest always runs on the full sample; this only changes the window shown and measured. "
         "Growth is set to 1 in the month before the start.",
)

bench_label = st.sidebar.radio(
    "Benchmark for alpha, beta and information ratio", ["Static 80/20", "SPY"], index=0,
    help="The notebook uses the static 80/20, the client's real alternative, and adds beta against SPY.",
)


# ---------------------------------------------------------------------------
# Calculations: all through core.py, on the full 240 months, then cut to the window
# ---------------------------------------------------------------------------
cost = cost_bps / 10_000
w_static = core.static_weights(bt_index)
bt_static = core.backtest(w_static, returns, rf, cost=cost)

if layer == "static":
    w_strat = w_static
elif layer == "filter12":
    w_strat = core.make_weights(prices, [12])
else:
    w_strat = core.make_weights(prices, sorted(horizons))
bt_strat = core.backtest(w_strat, returns, rf, cost=cost)

spy = returns.loc[bt_index, "SPY"]
spy_bt = pd.DataFrame({"gross": spy, "net": spy, "turnover": 0.0})      # buy-and-hold: no trades, no costs

window = slice(start, bt_index[-1])
months = bt_index[bt_index >= start]

# Portfolios that go through the engine (they pay transaction costs), then SPY
engine_weights = {}
if layer != "static":
    engine_weights["Trend strategy"] = w_strat
engine_weights["Static 80/20"] = w_static
results = {name: (bt_strat if name == "Trend strategy" else bt_static).loc[window] for name in engine_weights}
results["SPY"] = spy_bt.loc[window]
series = {name: bt["net"] for name, bt in results.items()}      # what the charts show: net of costs

# Notebook section 7.1: gross against the gross benchmark, net against the net benchmark
bench_bt = results[bench_label]
main_table = pd.DataFrame({
    (name, col.capitalize()): core.summary_row(bt[col], rf, bench_bt[col], spy.loc[window], bt["turnover"])
    for name, bt in results.items()
    for col in ["gross", "net"]
})
if bench_label == "SPY":
    main_table = main_table.drop(index="Beta vs SPY").rename(index=lambda m: m.replace("vs 80/20", "vs SPY"))

METRIC_FORMATS = {      # notebook section 7
    "Annualized average return": "{:.2%}", "CAGR": "{:.2%}", "Volatility": "{:.2%}", "Sharpe": "{:.2f}",
    "Alpha vs 80/20": "{:.2%}", "Beta vs 80/20": "{:.2f}", "IR vs 80/20": "{:.2f}",
    "Alpha vs SPY": "{:.2%}", "Beta vs SPY": "{:.2f}", "IR vs SPY": "{:.2f}",
    "Max drawdown": "{:.1%}", "Annual turnover": "{:.1%}",
}


def style_by_row(table):
    """Notebook section 7: format a table whose rows are metrics."""
    styled = table.style
    for metric in table.index:
        styled = styled.format(METRIC_FORMATS[metric], subset=pd.IndexSlice[metric, :], na_rep="–")
    return styled


def fmt(x, pattern):
    """Format a number, showing missing values as – and never -0.00%."""
    if isinstance(x, str):
        return x
    if pd.isna(x):
        return "–"
    text = pattern.format(x)
    return text[1:] if text.startswith("-") and not any(c in "123456789" for c in text) else text


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
period = f"{start.strftime('%b %Y')} to {bt_index[-1].strftime('%b %Y')}"
st.title("Trend-filtered 80/20 portfolio")
st.markdown(
    "A global portfolio of five ETFs (SPY 50%, EFA 20%, EEM 10%, IEF 10%, GLD 10%) that moves part of an "
    "ETF's weight into US T-bills when its price trend turns negative. Change the assumptions on the left "
    f"to see how the result and the comparison with the benchmarks change. Monthly data, {period}."
)

if source != "live":
    st.warning(
        "The live download from Yahoo Finance or FRED failed, so the app is using the notebook's saved "
        f"data (same dates, Dec 2004 to Dec 2025). Reason: {source}."
    )


def pp(x):
    return f"{x * 100:+.2f} pp"


# Headline numbers: the strategy (or the 80/20 when the filter is off), net of costs, against the 80/20
lead = "Trend strategy" if layer != "static" else "Static 80/20"
m, ref = main_table[(lead, "Net")], main_table[("Static 80/20", "Net")]
c1, c2, c3, c4 = st.columns(4)
show_delta = layer != "static"
c1.metric("Annualized average return", fmt(m["Annualized average return"], "{:.2%}"),
          pp(m["Annualized average return"] - ref["Annualized average return"]) + " vs 80/20" if show_delta else None)
c2.metric("Volatility", fmt(m["Volatility"], "{:.2%}"),
          pp(m["Volatility"] - ref["Volatility"]) + " vs 80/20" if show_delta else None, delta_color="inverse")
c3.metric("Sharpe ratio", fmt(m["Sharpe"], "{:.2f}"),
          f"{m['Sharpe'] - ref['Sharpe']:+.2f} vs 80/20" if show_delta else None)
c4.metric("Max drawdown", fmt(m["Max drawdown"], "{:.1%}"),
          f"{(m['Max drawdown'] - ref['Max drawdown']) * 100:+.1f} pp vs 80/20" if show_delta else None)


def line_chart(df, y_title, y_format, log=False, height=380):
    """Lines with a hover crosshair that lists every portfolio for the month under the pointer."""
    order = list(df.columns)
    long = df.rename_axis("Date").reset_index().melt("Date", var_name="Portfolio", value_name="Value")
    color = alt.Color(
        "Portfolio:N",
        scale=alt.Scale(domain=order, range=[SERIES_COLORS[c] for c in order]),
        legend=alt.Legend(orient="top", title=None),
    )
    y_scale = alt.Scale(type="log") if log else alt.Scale(zero=False)
    base = alt.Chart(long).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year", grid=False)),
        y=alt.Y("Value:Q", title=y_title, scale=y_scale, axis=alt.Axis(format=y_format)),
        color=color,
    )
    lines = base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round")
    hover = alt.selection_point(nearest=True, on="pointerover", fields=["Date"], empty=False, clear="pointerout")
    tooltip = [alt.Tooltip("Date:T", title="Month", format="%b %Y")] + [
        alt.Tooltip(field=c, type="quantitative", title=c, format=y_format) for c in order
    ]
    rule = (
        alt.Chart(long)
        .transform_pivot("Portfolio", value="Value", groupby=["Date"])
        .mark_rule(color="#888888", strokeWidth=1)
        .encode(x="Date:T", opacity=alt.condition(hover, alt.value(0.6), alt.value(0)), tooltip=tooltip)
        .add_params(hover)
    )
    points = base.mark_point(filled=True, size=70).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0))
    ).transform_filter(hover)
    return alt.layer(lines, rule, points).properties(height=height)


def flat(columns):
    """Two-level column names as one line each, e.g. 'Trend strategy · Net'."""
    return [" · ".join(map(str, c)) for c in columns]


tab_perf, tab_dd, tab_costs, tab_hold, tab_about = st.tabs(
    ["Performance", "Drawdowns", "Costs and crises", "What the strategy holds", "Method and data"]
)

with tab_perf:
    growth = pd.DataFrame({name: core.growth_of_one(r) for name, r in series.items()})
    log = st.toggle("Log scale", value=False)
    st.subheader(f"Growth of 1 invested, {period}")
    st.altair_chart(line_chart(growth, "Value of 1 invested", ".1f", log=log), width="stretch")
    st.caption(f"Trend strategy and static 80/20 net of {cost_bps} bps; SPY is buy-and-hold.")

    st.subheader("Performance measures, gross and net of costs")
    shown = main_table.set_axis(flat(main_table.columns), axis=1)
    st.dataframe(style_by_row(shown), width="stretch", height=(len(shown) + 1) * 35 + 3, placeholder="–")
    st.caption(
        f"Net deducts {cost_bps} bps per 100% turnover. Alpha, beta and information ratio are measured against "
        f"{'the static 80/20' if bench_label == 'Static 80/20' else 'SPY'}: gross figures against its gross returns, "
        "net figures against its net returns. SPY is buy-and-hold, so its gross and net returns are the same. "
        "Annualized average return = monthly mean × 12; volatility = monthly standard deviation × √12; "
        "Sharpe ratio uses the 3-month T-bill rate; alpha and beta come from the regression of the excess return "
        "on the benchmark's excess return (alpha × 12, beta not annualized); information ratio = annualized alpha ÷ "
        "annualized standard deviation of the regression residuals. Against itself a benchmark has no residuals, "
        "so its information ratio is shown as –. Same table as section 7.1 of the notebook."
    )
    with st.expander("Show the monthly values behind the chart"):
        st.dataframe(growth.style.format("{:.3f}"), width="stretch")

with tab_dd:
    dd = pd.DataFrame({name: core.drawdown_path(r) for name, r in series.items()})
    st.subheader("Fall from the previous peak")
    st.altair_chart(line_chart(dd, "Drawdown", ".0%"), width="stretch")
    lows = pd.DataFrame({"Max drawdown": dd.min().map(lambda x: fmt(x, "{:.1%}")),
                         "Month of the low": dd.idxmin().dt.strftime("%b %Y")})
    st.dataframe(lows, width="content")
    st.caption("How far each portfolio was below its highest earlier value, month by month (net of costs).")

with tab_costs:
    # Notebook section 6.1
    st.subheader("Annual turnover")
    tt = core.turnover_table({n: results[n] for n in engine_weights}, cost=cost)
    tt = tt.rename(columns={"Annual cost drag": f"Annual cost drag at {cost_bps} bps"})
    st.dataframe(tt.style.format({"Annual turnover": "{:.1%}", "Months with trading": "{:d}",
                                  tt.columns[2]: "{:.2%}"}), width="content")
    st.caption("Annual turnover = average monthly turnover × 12: the sum over the 5 ETFs of |target weight − "
               "weight after price drift|. Moving in and out of T-bills is free; the first purchase is not counted.")

    # Notebook section 6.2
    st.subheader("Sensitivity to transaction costs")
    ct = core.cost_sensitivity(engine_weights, returns, rf, spy, months=months)
    st.dataframe(
        ct.set_axis(flat(ct.columns), axis=1).style.format(
            {" · ".join(c): ("{:.2%}" if c[1] == "Return" else "{:.2f}") for c in ct.columns}),
        width="stretch",
    )
    st.caption("Net annualized average return and net Sharpe ratio for each cost level, per 100% turnover. "
               "SPY is buy-and-hold, so it pays no costs.")

    # Notebook section 6.3
    st.subheader("Breakeven transaction cost against the static 80/20")
    if layer == "static":
        st.write("With the trend filter off there is nothing to compare: the portfolio is the static 80/20.")
    else:
        be = core.breakeven_costs(w_strat, w_static, returns, rf, months=months)
        st.dataframe(
            pd.Series(be, name="Trend strategy vs static 80/20")
            .map(lambda v: v if isinstance(v, str) else f"{v:.1f}").to_frame(),
            width="content",
        )
        st.caption("The cost per 100% turnover, paid by both portfolios, at which the strategy stops beating the "
                   "80/20: on average return (exact, since net return is linear in the cost) and on the Sharpe "
                   "ratio (found numerically between 0 and 1,000 bps).")

    # Notebook section 6.4
    st.subheader("Crisis years")
    crises = core.crisis_table(series)
    if crises.empty:
        st.write("None of the crisis years (2008, 2020, 2022) is fully inside the evaluation window.")
    else:
        crises.index = [f"{y} · {p}" for y, p in crises.index]
        st.dataframe(crises.style.format("{:.1%}"), width="content")
        st.caption("For each calendar year: the total return and the largest fall from a peak within the year "
                   f"(value set to 1 at the start of the year). Net of {cost_bps} bps; SPY is buy-and-hold.")
    st.caption("The notebook's tables in sections 6.1 to 6.4 also show the 12-month filter: choose "
               "“12-month filter only” on the left to see its numbers.")

with tab_hold:
    if layer == "static":
        st.write("With the trend filter off, the portfolio holds the base weights every month and never holds T-bills.")
    else:
        # Notebook section 4.1: invested in each ETF vs T-bills, month by month
        exposure = w_strat.loc[window].assign(**{"T-bills": 1 - w_strat.loc[window].sum(axis=1)})
        avg_cash = exposure["T-bills"].mean()
        st.subheader("What the strategy holds each month")
        st.metric("Average share in T-bills", fmt(avg_cash, "{:.0%}"))
        exposure.loc[exposure.index[-1] + pd.DateOffset(months=1)] = exposure.iloc[-1]   # so the last month is drawn
        order = list(exposure.columns)
        top = exposure.cumsum(axis=1)                 # stacked by hand: SPY at the bottom, T-bills on top
        long = pd.concat(
            [pd.DataFrame({"Date": exposure.index, "Holding": h, "Weight": exposure[h],
                           "Bottom": top[h] - exposure[h], "Top": top[h]}) for h in order],
            ignore_index=True,
        )
        area = alt.Chart(long).mark_area(interpolate="step-after").encode(
            x=alt.X("Date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year", grid=False)),
            y=alt.Y("Top:Q", title="Share of the portfolio", axis=alt.Axis(format=".0%"),
                    scale=alt.Scale(domain=[0, 1])),
            y2="Bottom:Q",
            color=alt.Color("Holding:N", sort=order, scale=alt.Scale(domain=order, range=EXPOSURE_COLORS),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("Date:T", title="Month", format="%b %Y"), "Holding:N",
                     alt.Tooltip("Weight:Q", format=".1%")],
        )
        st.altair_chart(area.properties(height=340), width="stretch")
        st.caption("Each ETF holds its base weight × its trend score; the grey area on top is held in T-bills. "
                   "A large grey area means most ETFs were in a downtrend.")

        st.subheader("Weights in the last month of the window")
        last = w_strat.loc[window].iloc[-1]
        held = pd.concat([last, pd.Series({"T-bills": 1 - last.sum()})])
        base_w = pd.concat([core.BASE_WEIGHTS, pd.Series({"T-bills": 0.0})])
        st.dataframe(
            pd.DataFrame({"Base weight": base_w, "Held": held}).style.format("{:.1%}"),
            width="content",
        )


@st.cache_data
def quantstats_check(nets, bench, rf):
    """Notebook section 7.3: quantstats gives the same CAGR, volatility, Sharpe, max drawdown, alpha and beta."""
    import quantstats

    rf_w = rf.loc[bench.index]
    for name, r in nets.items():
        ours = core.performance(r, rf, bench)
        excess_greeks = quantstats.stats.greeks(r - rf_w, bench - rf_w, periods=12)
        theirs = {
            "CAGR": quantstats.stats.cagr(r, periods=12),
            "Volatility": quantstats.stats.volatility(r, periods=12),
            "Sharpe": quantstats.stats.sharpe(r - rf_w, periods=12),
            "Max drawdown": quantstats.stats.max_drawdown(r),
            "Alpha": excess_greeks["alpha"],
            "Beta": excess_greeks["beta"],
        }
        for metric, value in theirs.items():
            if not np.isclose(ours[metric], value, rtol=0, atol=1e-10):
                return False
    return True


with tab_about:
    st.markdown(
        f"""
**Data.** Monthly prices of SPY, EFA, EEM, IEF and GLD from Yahoo Finance (via `yfinance`), adjusted for
dividends and splits, and the 3-month US T-bill rate (TB3MS) from FRED, converted to a monthly return with
rf = (1 + TB3MS/100)^(1/12) − 1. Sample Dec 2004 to Dec 2025; 2005 is used only to start the 12-month signal,
so results run from Jan 2006. Data source for this session: **{source}**.

*Data note:* in the downloaded monthly data, SPY has a return of exactly 0% in November 2010 (identical adjusted
closes for October and November). This is most likely a yfinance monthly-data artifact; the actual return was
about −0.2%. The effect on the results is negligible, so, as in the notebook, the data are kept as downloaded.

**Rule.** At the close of each month every ETF gets a trend score: the share of the chosen look-back horizons
over which its return was positive. During the next month it holds that share of its base weight; the rest is
held in T-bills. The score uses prices up to the close of the previous month only (no look-ahead), and the trade
is assumed to happen at that same closing price, which is slightly optimistic. No short selling, no leverage.

**Costs.** Trading costs are charged on turnover (the sum of absolute weight changes after prices drift), at
the rate set on the left, for both the strategy and the static 80/20. Moving into or out of T-bills is free.

**Same numbers as the notebook.** Every calculation comes from `core.py`, which copies the functions of our
submitted notebook, `{NOTEBOOK}` (`make_score`, `make_weights`, `backtest`, `sharpe`, `max_drawdown`,
`performance` and the code behind its tables). With the default settings (all four horizons, 10 bps, window from
Jan 2006, alpha and beta against the static 80/20) the Performance tab reproduces the notebook's main table
(section 7.1) and the Costs and crises tab its sections 6.1 to 6.4.

**Links:** [live app]({APP_URL}) · [source code on GitHub]({REPO_URL}){" · Group: " + GROUP_NAME if GROUP_NAME else ""}

For education only; past performance does not predict future returns. This is not investment advice.
"""
    )
    checks = {
        "Backtest engine passes the notebook's hand-calculated examples (section 2.1)": engine_ok(),
        "Weights plus T-bills add up to 100% every month": bool(np.allclose(w_strat.sum(axis=1) + bt_strat["cash_w"], 1)),
        "No ETF ever holds more than its base weight": bool((w_strat <= core.BASE_WEIGHTS + 1e-12).all().all()),
        "A trend score of 1 everywhere gives exactly the static 80/20 (section 5.1)": bool(
            core.backtest(core.make_weights(pd.DataFrame({t: np.arange(1.0, len(prices) + 1) for t in core.TICKERS},
                                                         index=prices.index), core.LOOKBACKS),
                          returns, rf, cost=cost).equals(bt_static)),
    }
    try:
        checks["quantstats gives the same CAGR, volatility, Sharpe, max drawdown, alpha and beta (section 7.3)"] = (
            quantstats_check(series, series[bench_label], rf))
    except Exception as err:  # the app still works without the cross-check
        checks[f"quantstats cross-check could not run ({type(err).__name__})"] = None
    st.markdown("**Checks run on every change**")
    for name, ok in checks.items():
        st.markdown(f"{'✅' if ok else ('⚠️' if ok is None else '❌')} {name}")
