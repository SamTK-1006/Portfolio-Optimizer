import numpy as np
import pandas as pd
import mean

# Variance Function
def variance(data):
    mean_value = mean.exponential_weighted_mean(data)
    sum_squared = 0
    for i in range(len(data)):
        sum_squared += (data.iloc[i] - mean_value) ** 2
    return sum_squared / (len(data) - 1)

# Covariance Function
def covariance(data1, data2):
    mean1 = mean.exponential_weighted_mean(data1)
    mean2 = mean.exponential_weighted_mean(data2)
    sum_product = 0
    for i in range(len(data1)):
        sum_product += (data1.iloc[i] - mean1) * (data2.iloc[i] - mean2)
    return sum_product / (len(data1) - 1)

# Covariance Matrix Function
def covariance_matrix(data):
    num_assets = data.shape[1]
    cov_matrix = np.zeros((num_assets, num_assets))
    
    for i in range(num_assets):
        for j in range(num_assets):
            cov_matrix[i][j] = covariance(data.iloc[:, i], data.iloc[:, j])
    
    return pd.DataFrame(cov_matrix, index=data.columns, columns=data.columns)

# Portfolio Variance Function
def portfolio_variance(weights, cov_matrix):
    portfolio_var = np.dot(weights.T, np.dot(cov_matrix, weights))
    return portfolio_var