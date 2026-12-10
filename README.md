# PortfolioLab

An interactive dashboard for portfolio optimization on eight Indian stocks, built with Python and Streamlit. It uses Modern Portfolio Theory (mean-variance optimization) to show how risk, return and asset allocation trade off against each other.

Originally developed as an academic project, PortfolioLab was later refined with improved code structure, mathematical validation, error handling and documentation.

**Live Demo:** [Explore PortfolioLab](https://portfoliolab-quant.streamlit.app)

## What it does

- Downloads five years of adjusted closing prices for eight NSE stocks.
- Estimates annualized returns, volatility and the covariance matrix.
- Simulates 10,000 random portfolios.
- Finds the minimum-volatility portfolio and the maximum-Sharpe portfolio with SciPy's SLSQP optimizer.
- Builds the efficient frontier from 50 target return levels.
- Compares everything against an equal-weight portfolio.
- Supports an adjustable risk-free rate and interactive selection of simulated portfolios.

## Screenshots

The screenshots show estimated annualized returns, volatility, Sharpe ratios and asset allocations for each portfolio strategy using a 6% risk-free rate.

**Equal-weight portfolio**

![Equal-weight portfolio](screenshots/equal_weight.png)

**Minimum-volatility portfolio**

![Minimum-volatility portfolio](screenshots/min_volatility.png)

**Maximum-Sharpe portfolio**

![Maximum-Sharpe portfolio](screenshots/max_sharpe.png)

**Selecting a portfolio on the efficient frontier**

![Interactive portfolio selection](screenshots/interactive_selection.png)

## Stocks used

| Company | Ticker |
| --- | --- |
| Reliance Industries | RELIANCE.NS |
| Tata Consultancy Services | TCS.NS |
| Infosys | INFY.NS |
| HDFC Bank | HDFCBANK.NS |
| ICICI Bank | ICICIBANK.NS |
| ITC | ITC.NS |
| Larsen & Toubro | LT.NS |
| Sun Pharmaceutical Industries | SUNPHARMA.NS |

## How it works

### 1. Data

Adjusted closing prices come from Yahoo Finance through `yfinance`. Daily returns are simple percentage changes between consecutive days. Rows with missing returns are dropped, and missing prices are never forward-filled. The download is retried if it fails, and the app checks that enough clean data came back before going on.

### 2. Annualized statistics

Mean daily returns and the daily covariance matrix are multiplied by 252 (roughly the number of trading days in a year).

### 3. Portfolio formulas

For a weight vector $w$, expected returns $\mu$ and annualized covariance matrix $\Sigma$:

$$\mu_p = w^\top \mu$$

$$\sigma_p^2 = w^\top \Sigma w$$

$$\text{Sharpe ratio} = \frac{\mu_p - r_f}{\sigma_p}$$

where $r_f$ is the risk-free rate.

### 4. Random portfolios

10,000 portfolios are generated from random weights that are normalized to sum to 1. The random seed is fixed at 42 in the dashboard, so the same inputs give the same cloud of portfolios.

### 5. Optimization

SLSQP from SciPy solves each problem under two constraints: the weights sum to 1, and every weight is between 0 and 1 (long-only, no leverage).

- **Minimum volatility:** minimize $w^\top \Sigma w$.
- **Maximum Sharpe:** maximize the Sharpe ratio above.

### 6. Efficient frontier

For 50 target returns, from the minimum-volatility portfolio's return up to the highest single-stock return, the optimizer minimizes variance while the portfolio return equals the target. Each solution is used as the starting guess for the next target, which keeps the optimizer on a smooth path.

## Design decisions

- **Simple returns.** With simple returns, a portfolio's return is just the weighted sum of its stocks' returns, which keeps the formulas direct.
- **252 trading days.** It is the usual approximation for one year of trading days.
- **Covariance for risk.** Looking at volatilities alone ignores how stocks move together. The covariance matrix is what captures the benefit of diversification.
- **Numerical optimization.** Picking the best portfolio out of 10,000 random ones is only approximate. SLSQP gives a proper solution under the constraints.
- **Weights between 0 and 1.** This rules out short selling and leverage, so every portfolio is one you could actually hold with your own money.
- **Arithmetic mean returns.** This is standard for mean-variance optimization, but it overstates compounded growth for volatile stocks.

## Sample run

The screenshots and results above were produced on 10 December 2026.

| Setting | Value |
| --- | --- |
| Data source | Yahoo Finance |
| First daily return | 13 December 2021 |
| Last daily return | 10 December 2026 |
| Daily return observations | 1,235 |
| Number of stocks | 8 |
| Simulated portfolios | 10,000 |
| Frontier points | 50 |
| Annualization factor | 252 |
| Risk-free rate | 6% |
| Random seed | 42 |

The app always downloads the latest five years, so if you run it later the numbers and optimal weights will be different.

## Tech stack

| Tool | Used for |
| --- | --- |
| Python | Core code |
| NumPy | Matrix and numerical operations |
| Pandas | Data cleaning and returns |
| SciPy | Constrained optimization |
| yfinance | Downloading price data |
| Plotly | Interactive charts |
| Streamlit | The dashboard |

## Project structure

- `portfolio_engine.py`: Portfolio analytics and optimization.
- `dashboard.py`: Interactive Streamlit dashboard.
- `test_math.py`: Mathematical validation.
- `test_engine.py`: End-to-end engine testing.
- `requirements.txt`: Python dependencies.
- `screenshots/`: Dashboard previews.

## Installation and usage

Tested with Python 3.15.0. I have not tested other versions.

Install the dependencies:

```
pip install -r requirements.txt
```

Run the dashboard:

```
streamlit run dashboard.py
```

You need an internet connection to download the price data.

## Tests

```
python test_math.py
python test_engine.py
```

`test_math.py` checks portfolio calculations, optimized weights, frontier properties and the constraints on a synthetic problem where the correct answer is known.

`test_engine.py` runs the whole workflow on real data: download, simulation, optimization and frontier construction.

## Limitations

- Past returns and covariances may not describe the future.
- Maximum-Sharpe results are very sensitive to the estimated expected returns. They often put zero weight in several stocks and concentrate the money in a few. That is a known weakness of mean-variance optimization on historical data, not a bug.
- The eight stocks were picked by hand from companies that exist today. That means selection bias and survivorship bias, and the universe is small (two banks and two IT companies, for example).
- Normalizing random weights does not sample all possible portfolios evenly.
- Transaction costs, slippage and market impact are ignored.
- The data comes from Yahoo Finance, so results depend on its availability and accuracy.
- Everything here is in-sample. The portfolios are optimized and evaluated on the same data, so none of this says how they would perform on future data.

## Future work

Out-of-sample evaluation, walk-forward backtesting,
transaction costs and covariance shrinkage.

## Reference

- Markowitz, H. (1952). Portfolio Selection.
- The Journal of Finance, 7(1), 77–91.

## Status

Version 1.0

## License and author

Released under the MIT License. See `LICENSE`.

Author: Maitri Vyas

This is a student project for learning purposes and is not financial advice.
