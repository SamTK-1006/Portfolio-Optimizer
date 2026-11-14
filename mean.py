
# Simple Mean Function  
def historical_mean(data):
    total = 0
    for i in range (len(data)):
        total = total + data.iloc[i]
    return total / len(data)