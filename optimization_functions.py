import numpy as np
import pandas as pd
import scipy
import variance

# Using scipy to optimize the portfolio weights
def minimum_variance_portfolio(initial_weights, historical_returns, covariance_matrix, target_return, number_of_stocks):
    result = scipy.optimize.minimize(fun=variance.portfolio_variance, x0=initial_weights, 
                                    args=(covariance_matrix,), method='SLSQP', 
                                    constraints=[{'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
                                                {'type': 'ineq','fun': lambda x: np.dot(x, historical_returns) - target_return}], 
                                                bounds=[(0, 1)] * number_of_stocks,)
    return result

def maximum_return_portfolio(initial_weights, historical_returns, covariance_matrix, target_variance, number_of_stocks):
    result = scipy.optimize.minimize(
        fun=lambda x: -np.dot(x, historical_returns),
        x0=initial_weights,
        method='SLSQP',
        constraints=[{'type': 'eq','fun': lambda x: np.sum(x) - 1},
            {'type': 'ineq','fun': lambda x: target_variance - variance.portfolio_variance(x, covariance_matrix)}],
        bounds=[(0, 1)] * number_of_stocks
    )
    return result

# Showing results of collected and predicted data
def show_results(historical_returns, covariance_matrix, result, stocks):
    # Organizing the results into a table
    portfolio_table = pd.DataFrame({
        "Expected Return (%)": historical_returns * 100,
        "Optimal Weight (%)": result.x * 100
    }, index=stocks)

    # Calculating expected returns and covariance matrix
    expected_portfolio_returns = np.dot(result.x, historical_returns)
    expected_portfolio_variance = variance.portfolio_variance(result.x, covariance_matrix)

    # Printing all necessary information
    print(portfolio_table.round(4))
    print("Expected Portfolio Returns:", f"{expected_portfolio_returns:0.4f}")
    print("Portfolio Variance:", f"{expected_portfolio_variance:0.4f}")