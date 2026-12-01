import yfinance as yf
import numpy as np
import mean
import variance
import optimization_functions as opt
np.set_printoptions(precision = 4, suppress = True)

# Data collection for backtesting
target_return = 0.15 # Minimum return for portfolio
target_variance = None # Maximum variance for portfolio
stocks = ["AAPL", "KO", "JPM", "JNJ", "XOM"] # Stocks
start_date = "2022-01-01"
end_date = "2025-01-01"
start_test_date = "2025-01-01"
end_test_date = "2026-01-01"
optimization_period = 252 # Number of days for giving results

# Collection of data
number_of_stocks = len(stocks)
initial_weights = np.array([1/number_of_stocks for _ in range(number_of_stocks)])
stocks.sort()
data = yf.download(stocks, start = start_date, end = end_date, interval = "1d", auto_adjust = True)["Close"]
returns = data.pct_change().dropna()

# Calculating historical returns and covariance matrix
historical_returns = mean.shrunken_mean(returns)*optimization_period
covariance_matrix = variance.covariance_matrix(returns)*optimization_period

def backtest(): 
    # Performing target return optimization
    if target_return is not None:
        result = opt.minimum_variance_portfolio(initial_weights, historical_returns, covariance_matrix, target_return, number_of_stocks)
        if not result.success:
            print("Unable to find optimal weights for the given target return. Please try a different target return.")
        else:
            print("Backtesting for minimum variance portfolio:")
            check(result.x)

    # Performing target variance optimization
    if target_variance is not None:
        result = opt.maximum_return_portfolio(initial_weights, historical_returns, covariance_matrix, target_variance, number_of_stocks)
        if not result.success:
            print("Unable to find optimal weights for the given target variance. Please try a different target variance.")
        else:
            print("Backtesting for maximum returns portfolio:")
            check(result.x)

def check(optimal_weights):
    # Estimated values
    expected_portfolio_returns = np.dot(optimal_weights, historical_returns)

    # Real values
    real_data = yf.download(stocks, start = start_test_date, end = end_test_date, auto_adjust = True)["Close"]
    real_data = real_data.reindex(columns=stocks)
    real_returns = real_data.pct_change().dropna()

    real_returns = real_returns.mean()*optimization_period
    real_portfolio_returns = np.dot(optimal_weights, real_returns)
    error = abs(expected_portfolio_returns - real_portfolio_returns)
    
    # Printing Values
    print(f"Expected Returns: {expected_portfolio_returns:.4f}")
    print(f"Real Returns: {real_portfolio_returns:.4f}")
    print(f"Error: {error:.4f}")

if __name__ == "__main__":
    backtest()