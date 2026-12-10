import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from portfolio_engine import (
    load_stock_data,
    calculate_stock_metrics,
    calculate_portfolio_metrics,
    simulate_portfolios,
    optimize_minimum_volatility,
    optimize_maximum_sharpe,
    calculate_efficient_frontier
)


# PAGE CONFIGURATION


st.set_page_config(
    page_title="PortfolioLab",
    layout="wide",
    initial_sidebar_state="expanded"
)

BACKGROUND_COLOR = "#0B1120"
TEXT_COLOR = "#E2E8F0"

STOCK_COLORS = {
    "HDFCBANK": "#5B8FF9",
    "ICICIBANK": "#5AD8A6",
    "INFY": "#9270CA",
    "ITC": "#D6A35D",
    "LT": "#5D9CA4",
    "RELIANCE": "#CC7E85",
    "SUNPHARMA": "#A5B4C8",
    "TCS": "#7885B5"
}



# CACHED FUNCTIONS


@st.cache_data(ttl=3600, show_spinner="Loading historical market data...")
def get_stock_data():
    return load_stock_data()


@st.cache_data(ttl=3600, show_spinner="Running portfolio optimization...")
def get_portfolio_analysis(
    annual_returns, covariance_matrix, risk_free_rate
):
    # Generate consistent random portfolios
    np.random.seed(42)

    results_df = simulate_portfolios(
        annual_returns,
        covariance_matrix,
        risk_free_rate=risk_free_rate
    )

    min_volatility_portfolio = optimize_minimum_volatility(
        annual_returns,
        covariance_matrix,
        risk_free_rate=risk_free_rate
    )

    max_sharpe_portfolio = optimize_maximum_sharpe(
        annual_returns,
        covariance_matrix,
        risk_free_rate=risk_free_rate
    )

    efficient_frontier = calculate_efficient_frontier(
        annual_returns,
        covariance_matrix,
        min_volatility_portfolio,
    )

    return (
        results_df,
        min_volatility_portfolio,
        max_sharpe_portfolio,
        efficient_frontier
    )


# SIDEBAR 


with st.sidebar:

    st.title("PortfolioLab")
    st.caption("Quantitative Research Suite")
    st.divider()

    st.subheader("Portfolio Configuration")

    selected_portfolio = st.selectbox(
        "Portfolio Strategy",
        [
            "Equal Weight",
            "Minimum Volatility",
            "Maximum Sharpe",
            "Selected Graph Point"
        ]
    )

    risk_free_rate = st.slider(
        "Risk-Free Rate (%)",
        min_value=0.0,
        max_value=15.0,
        value=6.0,
        step=0.5
    ) / 100

    st.divider()
    st.subheader("Market Universe")

    st.markdown("""
    :gray[Market:] NSE India \n
    :gray[Assets:] 8 Equities \n
    :gray[Historical Period:] 5 Years \n
    :gray[Monte Carlo Simulation:] 10,000
    """)

    st.divider()
    st.caption("PortfolioLab V1.0")



# MAIN HEADER


st.title("PortfolioLab")
st.caption(
    "Quantitative Portfolio Analytics | Efficient Frontier | NSE Equities"
)
st.divider()



# DATA LOADING AND PORTFOLIO ANALYSIS

try:
    prices, returns = get_stock_data()
except ValueError as error:
    st.error(str(error))
    st.stop()


# Annual stock metrics
annual_returns, annual_volatility, correlation_matrix, covariance_matrix = (
    calculate_stock_metrics(returns)
)

# Equal-weight portfolio
num_stocks = len(annual_returns)
weights = np.ones(num_stocks) / num_stocks

equal_return, equal_volatility, equal_sharpe = (
    calculate_portfolio_metrics(
        weights,
        annual_returns,
        covariance_matrix,
        risk_free_rate
    )
)

equal_weight_portfolio = {
    "Return": equal_return,
    "Volatility": equal_volatility,
    "Sharpe Ratio": equal_sharpe,
    "Weights": weights
}

# Simulated and optimized portfolios
try:
    results_df, min_volatility_portfolio, max_sharpe_portfolio, efficient_frontier = (
    get_portfolio_analysis(
        annual_returns,
        covariance_matrix,
        risk_free_rate
    )
)

except ValueError as error:
    st.error(str(error))
    st.stop()

if len(efficient_frontier) < 50:
    st.warning(
        f"Only {len(efficient_frontier)} of 50 "
        "efficient frontier points converged."
    )

#PORTFOLIO STRATEGY SELECTION


# Default portfolio
selected_data = equal_weight_portfolio

if selected_portfolio == "Minimum Volatility":
    selected_data = min_volatility_portfolio

elif selected_portfolio == "Maximum Sharpe":
    selected_data = max_sharpe_portfolio

elif selected_portfolio == "Selected Graph Point":

    if "selected_portfolio_index" in st.session_state:
        selected_index = st.session_state["selected_portfolio_index"]
        selected_data = results_df.iloc[selected_index]

    else:
        st.info("Select a point on the graph to view its portfolio metrics.")

# Extract selected portfolio metrics
portfolio_return = selected_data["Return"]
portfolio_volatility = selected_data["Volatility"]
sharpe_ratio = selected_data["Sharpe Ratio"]
portfolio_weights = selected_data["Weights"]



# PORTFOLIO PERFORMANCE METRICS 


# Individual metric colours
st.markdown("""
<style>
[data-testid="stColumn"]:nth-child(1) [data-testid="stMetricValue"] {color: #2DD4BF;}
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetricValue"] {color: #FBBF24;}
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetricValue"] {color: #60A5FA;}
[data-testid="stColumn"]:nth-child(4) [data-testid="stMetricValue"] {color: #94A3B8;}
</style>
""", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4, border=True)

col1.metric("Expected Annual Return", f"{portfolio_return:.2%}")
col2.metric("Annual Volatility", f"{portfolio_volatility:.2%}")
col3.metric("Sharpe Ratio", f"{sharpe_ratio:.3f}")
col4.metric("Risk-Free Rate", f"{risk_free_rate:.2%}")



# EFFICIENT FRONTIER VISUALIZATION 


st.subheader("Efficient Frontier")
st.caption("Portfolio Risk vs Expected Return")

# Simulated portfolios
fig = px.scatter(
    results_df,
    x="Volatility",
    y="Return",
    color="Sharpe Ratio",
    labels={
        "Volatility": "Annual Risk (Volatility)",
        "Return": "Expected Annual Return",
        "Sharpe Ratio": "Sharpe Ratio"
    },
    hover_data=["Sharpe Ratio"],
    color_continuous_scale="Viridis"
)

# Minimum-volatility portfolio
fig.add_scatter(
    x=[min_volatility_portfolio["Volatility"]],
    y=[min_volatility_portfolio["Return"]],
    mode="markers",
    name="Minimum Volatility",
    marker=dict(
        size=16,
        symbol="diamond",
        color="#2DD4BF",
        line=dict(color="white", width=1)
    )
)

# Maximum-Sharpe portfolio
fig.add_scatter(
    x=[max_sharpe_portfolio["Volatility"]],
    y=[max_sharpe_portfolio["Return"]],
    mode="markers",
    name="Maximum Sharpe",
    marker=dict(
        size=18,
        symbol="star",
        color="#FBBF24",
        line=dict(color="white", width=1)
    )
)

# Efficient frontier
fig.add_scatter(
    x=efficient_frontier["Volatility"],
    y=efficient_frontier["Return"],
    mode="lines",
    name="Efficient Frontier",
    line=dict(color=TEXT_COLOR, width=3)
)

# Chart appearance
fig.update_layout(
    template="plotly_dark",
    paper_bgcolor=BACKGROUND_COLOR,
    plot_bgcolor=BACKGROUND_COLOR,
    font=dict(color=TEXT_COLOR),
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=500,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0
    ),
    margin=dict(l=40, r=40, t=65, b=40)
)



# INTERACTIVE GRAPH SELECTION 


if selected_portfolio == "Selected Graph Point":

    chart_event = st.plotly_chart(
        fig,
        use_container_width=True,
        on_select="rerun",
        selection_mode="points",
        key="portfolio_chart"
    )

    # Accept only simulated portfolio points
    simulated_points = [
        point for point in chart_event.selection.points
        if point["curve_number"] == 0
    ]

    # Store the first selected portfolio
    if simulated_points:
        point_index = simulated_points[0]["point_number"]

        previous_index = st.session_state.get("selected_portfolio_index")

        if previous_index != point_index:
            st.session_state["selected_portfolio_index"] = point_index
            st.rerun()

else:
    st.plotly_chart(fig, use_container_width=True)



# PORTFOLIO ALLOCATION 


st.subheader("Portfolio Allocation")
st.caption(f"{selected_portfolio} Stock Distribution")

# Prepare allocation data
allocation_df = pd.DataFrame({
    "Stock": annual_returns.index,
    "Weight": portfolio_weights
})

# Remove negligible allocations and ticker suffixes
allocation_df = allocation_df[
    allocation_df["Weight"] > 0.0001
].copy()

allocation_df["Stock"] = allocation_df["Stock"].str.replace(
    ".NS", "", regex=False
)

# Assign permanent colours to stocks
allocation_df["Color"] = allocation_df["Stock"].map(STOCK_COLORS)

# Allocation donut chart
allocation_fig = px.pie(
    allocation_df,
    names="Stock",
    values="Weight",
    hole=0.55
)

allocation_fig.update_traces(
    textinfo="percent",
    textposition="inside",
    insidetextfont=dict(color=BACKGROUND_COLOR, size=13),
    sort=False,
    marker=dict(colors=allocation_df["Color"].tolist()),
    hovertemplate="<b>%{label}</b><br>%{percent}<extra></extra>"
)

allocation_fig.update_layout(
    template="plotly_dark",
    paper_bgcolor=BACKGROUND_COLOR,
    plot_bgcolor=BACKGROUND_COLOR,
    height=350,
    margin=dict(l=10, r=10, t=10, b=10),
    showlegend=False
)

# Allocation layout
left, right, space = st.columns(
    [3, 2, 0.5],
    gap="small",
    vertical_alignment="center"
)

with left:
    st.plotly_chart(allocation_fig, use_container_width=True)

with right:

    order = st.radio(
        "Sort by Weight",
        ["Ascending", "Descending"],
        index=1,
        horizontal=True,
        label_visibility="collapsed"
    )

    sorted_df = allocation_df.sort_values(
        "Weight",
        ascending=(order == "Ascending"),
        kind="stable"
    )

    asset_col, weight_col = st.columns([0.5, 1.5])

    asset_col.markdown("**Asset**")
    weight_col.markdown("**Weight**")

    for row in sorted_df.itertuples():

        asset_col.markdown(
            f'<span style="color:{row.Color}">■</span> {row.Stock}',
            unsafe_allow_html=True
        )

        weight_col.markdown(f"{row.Weight:.2%}")