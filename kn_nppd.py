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

# New data point
new = 3.5
k = 3

# Calculate distances
distances = np.abs(X - new)

# Get indices of K nearest neighbours
indices = np.argsort(distances)[:k]

# Get their classes
nearest = Y[indices]

# Majority voting
prediction = np.bincount(nearest).argmax()

print("Nearest Neighbours:", nearest)
print("Prediction:", prediction)