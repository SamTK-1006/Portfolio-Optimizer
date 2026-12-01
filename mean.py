
# Simple Mean Function  
def historical_mean(data):
    total = 0
    for i in range (len(data)):
        total = total + data.iloc[i]
    return total / len(data)

# Exponential Weighted Mean Function
def exponential_weighted_mean(data, exponential_decay_factor = 0.99):
    sum_weighted_values = 0
    sum_weights = 0

    # Calculating the exponential weighted mean
    for i in range(len(data)):
        weight = exponential_decay_factor**i
        sum_weighted_values += data.iloc[-(i+1)] * weight
        sum_weights += weight
    return sum_weighted_values / sum_weights

def shrunken_mean(data, alpha = 0.5):
    # Getting data
    historical_returns = historical_mean(data)

    # Finding the mean of returns
    target_mean = historical_returns.mean()

    # Shrinking the mean towards the target mean
    shrunk_mean = (alpha * historical_returns) + ((1 - alpha) * target_mean)
    return shrunk_mean