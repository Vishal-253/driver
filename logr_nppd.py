import pandas as pd
import numpy as np

# Dataset
data = {
    'Hours': [1, 2, 3, 4, 5, 6],
    'Result': [0, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

X = df['Hours'].values
Y = df['Result'].values

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Initialize parameters
m = 0
c = 0
lr = 0.1
epochs = 1000

# Gradient descent
for _ in range(epochs):

    z = m * X + c
    pred = sigmoid(z)

    dm = np.mean((pred - Y) * X)
    dc = np.mean(pred - Y)

    m -= lr * dm
    c -= lr * dc

# Prediction
x_new = 4
prob = sigmoid(m * x_new + c)

print("Probability:", prob)
print("Prediction:", 1 if prob >= 0.5 else 0)