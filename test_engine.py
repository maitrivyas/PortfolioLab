
from portfolio_engine import (
    load_stock_data,
    calculate_stock_metrics,
    simulate_portfolios,
    optimize_minimum_volatility,
    optimize_maximum_sharpe,
    calculate_efficient_frontier
)

#Load historical stock data
prices, returns = load_stock_data()

# Calculate stock statistics
annual_returns, annual_volatility, correlation_matrix, covariance_matrix = (
    calculate_stock_metrics(returns)
)

#Simulate random portfolios
results_df = simulate_portfolios(
    annual_returns,
    covariance_matrix
)

#Optimize minimum-volatility portfolio
min_volatility_portfolio = optimize_minimum_volatility(
    annual_returns,
    covariance_matrix
)

# Optimize maximum-Sharpe portfolio
max_sharpe_portfolio = optimize_maximum_sharpe(
    annual_returns,
    covariance_matrix
)

# Calculate efficient frontier
efficient_frontier = calculate_efficient_frontier(
    annual_returns,
    covariance_matrix,
    min_volatility_portfolio
)

assert prices.shape[1] == 8
assert len(results_df) == 10000
assert len(efficient_frontier) == 50


print("\nPortfolioLab Engine Test")
print("-" * 40)

print("Stock price data:", prices.shape)
print("Random portfolios:", len(results_df))
print("Efficient frontier points:", len(efficient_frontier))
print("-" * 40)

print("\nMinimum Volatility Portfolio")
print(f"Return: {min_volatility_portfolio['Return']:.2%}")
print(f"Volatility: {min_volatility_portfolio['Volatility']:.2%}")
print(f"Sharpe Ratio: {min_volatility_portfolio['Sharpe Ratio']:.4f}")

print("\nStock Allocation:")
for stock, weight in zip(annual_returns.index, min_volatility_portfolio["Weights"]):
    print(f"{stock}: {weight:.2%}")
print("-" * 40)   


print("\nMaximum Sharpe Portfolio")
print(f"Return: {max_sharpe_portfolio['Return']:.2%}")
print(f"Volatility: {max_sharpe_portfolio['Volatility']:.2%}")
print(f"Sharpe Ratio: {max_sharpe_portfolio['Sharpe Ratio']:.4f}")

print("\nStock Allocation:")
for stock, weight in zip(annual_returns.index, max_sharpe_portfolio["Weights"]):
    print(f"{stock}: {weight:.2%}")

print("-" * 40)
print("Engine Test Passed")