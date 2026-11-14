import yfinance as yf
import numpy as np
import mean
import variance
import optimization_functions as opt
np.set_printoptions(precision=4, suppress = True)

# Input from user
target_return = 0.15 # Minimum return for portfolio
target_variance = 0.05 # Maximum variance for portfolio
stocks = ["NVDA","JPM","KO","AMZN","DIS","WMT","XOM","NFLX","COST","INTC"] # Stocks
time_period = "3y" # Stock history
optimization_period = 252 # Number of days for giving results

# Getting data
number_of_stocks = len(stocks)
initial_weights = np.array([1/number_of_stocks for i in range(number_of_stocks)])
stocks.sort()
data = yf.download(stocks, period = time_period, interval = "1d", auto_adjust = True)["Close"]
returns = data.pct_change().dropna()

# Calculating historical returns and covariance matrix
historical_returns = mean.historical_mean(returns)*optimization_period
covariance_matrix = variance.covariance_matrix(returns)*optimization_period

# Performing target return optimization
if target_return is not None:
    result = opt.minimum_variance_portfolio(initial_weights, historical_returns, covariance_matrix, target_return, number_of_stocks)
    if not result.success:
        print("Unable to find optimal weights for the given target return. Please try a different target return.")
    else:
        print("Optimal weights for the given target return:")
        opt.show_results(historical_returns, covariance_matrix, result, stocks)

# Performing target variance optimization
if target_variance is not None:
    result = opt.maximum_return_portfolio(initial_weights, historical_returns, covariance_matrix, target_variance, number_of_stocks)
    if not result.success:
        print("Unable to find optimal weights for the given target variance. Please try a different target variance.")
    else:
        print("Optimal weights for the given target variance:")
        opt.show_results(historical_returns, covariance_matrix, result, stocks)



