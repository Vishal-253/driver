import pandas as pd
import numpy as np

# Dataset
data = {
    'Hours': [1, 2, 3, 6, 7, 8],
    'Attendance': [2, 3, 3, 5, 7, 6],
    'Result': [-1, -1, -1, 1, 1, 1]
}

df = pd.DataFrame(data)

# Separate X and Y
X = df[['Hours', 'Attendance']].values
Y = df['Result'].values

# Initialize parameters
w = np.zeros(X.shape[1])
b = 0
lr = 0.01
epochs = 1000
C = 1

# Training
for _ in range(epochs):

    for i in range(len(X)):

        condition = Y[i] * (np.dot(X[i], w) + b)

        if condition >= 1:
            w -= lr * w

        else:
            w -= lr * (w - C * Y[i] * X[i])
            b += lr * C * Y[i]

# Prediction
new = np.array([5, 5])

result = np.dot(new, w) + b

print("Prediction:", 1 if result >= 0 else -1)