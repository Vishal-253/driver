import pandas as pd
import numpy as np

# Create dataset
data = {
    'Hours': [1, 2, 3, 4, 5],
    'Marks': [2, 4, 5, 4, 5]
}

df = pd.DataFrame(data)

# Extract X and Y
X = df['Hours'].values
Y = df['Marks'].values

# Calculate slope
m = np.sum((X - np.mean(X)) * (Y - np.mean(Y))) / np.sum((X - np.mean(X)) ** 2)

# Calculate intercept
c = np.mean(Y) - m * np.mean(X)

# Prediction
prediction = m * 6 + c

print("Slope:", m)
print("Intercept:", c)
print("Predicted Marks:", prediction)