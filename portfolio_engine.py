import yfinance as yf
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import time

TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "ITC.NS",
    "LT.NS",
    "SUNPHARMA.NS"
]

RISK_FREE_RATE = 0.06
TRADING_DAYS = 252

def load_stock_data():

    for attempt in range(3):
        try:
            data = yf.download(
                TICKERS,
                period="5y",
                interval="1d",
                auto_adjust=True,
                progress=False
            )

            prices = data["Close"]

            if not all(ticker in prices.columns for ticker in TICKERS):
                raise ValueError("Missing stocks.")

            if (prices <= 0).any().any():
                raise ValueError("Invalid prices.")

            returns = prices.pct_change(fill_method=None).dropna()

            if len(returns) < 1000 or len(returns) < 0.95 * (len(prices) - 1):
                raise ValueError("Insufficient historical data.")

            if not np.isfinite(returns.values).all():
                raise ValueError("Invalid returns.")

            return prices, returns

        except Exception as error:
            if attempt == 2:
                raise ValueError(f"Data download failed: {error}") from error

            time.sleep(2)


def calculate_stock_metrics(returns):

    daily_mean_returns = returns.mean()
    annual_returns = daily_mean_returns * TRADING_DAYS

    annual_volatility = returns.std() * np.sqrt(TRADING_DAYS)

    correlation_matrix = returns.corr()

    covariance_matrix = returns.cov() * TRADING_DAYS

    return (
        annual_returns,
        annual_volatility,
        correlation_matrix,
        covariance_matrix
    )


def calculate_portfolio_metrics(
    weights,
    annual_returns,
    covariance_matrix,
    risk_free_rate=RISK_FREE_RATE
):
    portfolio_return = np.dot(weights, annual_returns)

    portfolio_variance = np.dot(weights,np.dot(covariance_matrix.values, weights))

    portfolio_volatility = np.sqrt(portfolio_variance)

    sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility

    return portfolio_return, portfolio_volatility, sharpe_ratio


def simulate_portfolios(
    annual_returns,
    covariance_matrix,
    num_portfolios=10000,
    risk_free_rate=RISK_FREE_RATE
):
    portfolio_results = []

    num_stocks = len(annual_returns)

    # Generate random portfolios
    for i in range(num_portfolios):

        # Generate random stock weights
        weights = np.random.random(num_stocks)

        # Normalize weights so they total 100%
        weights = weights / np.sum(weights)

        # Calculate portfolio metrics
        portfolio_return, portfolio_volatility, sharpe_ratio = (
            calculate_portfolio_metrics(
                weights,
                annual_returns,
                covariance_matrix,
                risk_free_rate
            )
        )

        portfolio_results.append([
            portfolio_return,
            portfolio_volatility,
            sharpe_ratio,
            weights.copy()
        ])

    # Results into a DataFrame
    results_df = pd.DataFrame(
        portfolio_results,
        columns=[
            "Return",
            "Volatility",
            "Sharpe Ratio",
            "Weights"
        ]
    )

    return results_df

def calculate_efficient_frontier(
    annual_returns,
    covariance_matrix,
    min_volatility_portfolio,
    num_points=50
):
    #Generate target returns starting from the optimized minimum
    target_returns = np.linspace(
        min_volatility_portfolio["Return"],
        annual_returns.max(),
        num_points
    )

    efficient_frontier_results = []

    num_stocks = len(annual_returns)

    initial_weights = min_volatility_portfolio["Weights"].copy()

    for target_return in target_returns:

        # Portfolio constraints
        constraints = [
            {
                "type": "eq",
                "fun": lambda w: np.sum(w) - 1
            },
            {
                "type": "eq",
                "fun": lambda w, target=target_return:
                    np.dot(w, annual_returns.values) - target
            }
        ]

        #Minimize portfolio variance
        result = minimize(
            fun=lambda w: np.dot(
                w,
                np.dot(covariance_matrix.values, w)
            ),
            x0=initial_weights,
            method="SLSQP",
            bounds=[(0, 1)] * num_stocks,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 1000}
        )

        if result.success:
            efficient_frontier_results.append([
                target_return,
                np.sqrt(result.fun),
                result.x.copy()
            ])

            #Successful weights for the next optimization
            initial_weights = result.x.copy()

    efficient_frontier = pd.DataFrame(
        efficient_frontier_results,
        columns=["Return", "Volatility", "Weights"]
    )

    return efficient_frontier


def optimize_minimum_volatility(
    annual_returns,
    covariance_matrix,
    risk_free_rate=RISK_FREE_RATE
):
    num_stocks = len(annual_returns)

    #Start with equal weights
    initial_weights = np.ones(num_stocks) / num_stocks

    # Weights must add up to 100%
    constraints = [
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1
        }
    ]

    #Minimize portfolio variance
    result = minimize(
        fun=lambda w: np.dot(
            w,
            np.dot(covariance_matrix.values, w)
        ),
        x0=initial_weights,
        method="SLSQP",
        bounds=[(0, 1)] * num_stocks,
        constraints=constraints
    )

    if not result.success:
        raise ValueError(
            f"Minimum-volatility optimization failed: {result.message}"
        )

    #Extract optimized weights
    optimal_weights = result.x

    portfolio_return, portfolio_volatility, sharpe_ratio = (
        calculate_portfolio_metrics(
            optimal_weights,
            annual_returns,
            covariance_matrix,
            risk_free_rate
        )
    )

    return {
        "Weights": optimal_weights,
        "Return": portfolio_return,
        "Volatility": portfolio_volatility,
        "Sharpe Ratio": sharpe_ratio
    }


def optimize_maximum_sharpe(
    annual_returns,
    covariance_matrix,
    risk_free_rate=RISK_FREE_RATE
):
    num_stocks = len(annual_returns)

    #Start with equal weights
    initial_weights = np.ones(num_stocks) / num_stocks

    #Weights must add up to 100%
    constraints = [
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1
        }
    ]

    # Minimize the negative Sharpe ratio
    def negative_sharpe(weights):
        portfolio_return, portfolio_volatility, sharpe_ratio = (
            calculate_portfolio_metrics(
                weights,
                annual_returns,
                covariance_matrix,
                risk_free_rate
            )
        )

        return -sharpe_ratio

    result = minimize(
        fun=negative_sharpe,
        x0=initial_weights,
        method="SLSQP",
        bounds=[(0, 1)] * num_stocks,
        constraints=constraints
    )

    if not result.success:
        raise ValueError(
            f"Maximum-Sharpe optimization failed: {result.message}"
        )

    #Extract optimized weights
    optimal_weights = result.x

    portfolio_return, portfolio_volatility, sharpe_ratio = (
        calculate_portfolio_metrics(
            optimal_weights,
            annual_returns,
            covariance_matrix,
            risk_free_rate
        )
    )

    return {
        "Weights": optimal_weights,
        "Return": portfolio_return,
        "Volatility": portfolio_volatility,
        "Sharpe Ratio": sharpe_ratio
    }
