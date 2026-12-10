import numpy as np
import pandas as pd

from portfolio_engine import (
    calculate_portfolio_metrics,
    optimize_minimum_volatility,
    optimize_maximum_sharpe,
    calculate_efficient_frontier
)

print("\nPortfolioLab Mathematical Tests")
print("-" * 40)

weights = np.array([0.5, 0.5])

annual_returns = pd.Series([0.10, 0.20])

covariance_matrix = pd.DataFrame([
    [0.01, 0.00],
    [0.00, 0.04]
])

portfolio_return, volatility, sharpe = calculate_portfolio_metrics(
    weights,
    annual_returns,
    covariance_matrix,
    risk_free_rate=0.06
)

print(f"Expected Return: {portfolio_return:.2%}")
print(f"Volatility: {volatility:.2%}")
print(f"Sharpe Ratio: {sharpe:.4f}")
print("-" * 40)

assert np.isclose(portfolio_return, 0.15)
assert np.isclose(volatility, np.sqrt(0.0125))
assert np.isclose(sharpe, 0.09 / np.sqrt(0.0125))

print("Portfolio Metrics Test Passed")

min_portfolio = optimize_minimum_volatility(
    annual_returns,
    covariance_matrix
)


assert np.allclose(
    min_portfolio["Weights"],
    [0.8, 0.2],
    atol=0.001
)

print("Minimum Volatility Test Passed")

max_portfolio = optimize_maximum_sharpe(
    annual_returns,
    covariance_matrix,
    risk_free_rate=0.06
)


assert np.allclose(
    max_portfolio["Weights"],
    [0.533333, 0.466667],
    atol=0.001
)

print("Maximum Sharpe Test Passed")

frontier = calculate_efficient_frontier(
    annual_returns,
    covariance_matrix,
    min_portfolio
)

assert len(frontier) == 50

for _, row in frontier.iterrows():
    weights = row["Weights"]

    assert np.isclose(np.sum(weights), 1)
    assert np.all(weights >= -1e-8)
    assert np.all(weights <= 1 + 1e-8)

    expected_return = np.dot(
        weights, annual_returns.values
    )

    expected_volatility = np.sqrt(
        weights @ covariance_matrix.values @ weights
    )

    assert np.isclose(row["Return"], expected_return)
    assert np.isclose(row["Volatility"], expected_volatility)

assert np.all(np.diff(frontier["Volatility"]) >= -1e-6)

print("Efficient Frontier Test Passed")

assert np.isclose(
    frontier.iloc[0]["Volatility"],
    min_portfolio["Volatility"]
)

assert np.isclose(
    frontier.iloc[0]["Return"],
    min_portfolio["Return"]
)

print("Frontier Starting Point Test Passed")
print("-" * 40)
print("All 5 mathematical tests passed.")