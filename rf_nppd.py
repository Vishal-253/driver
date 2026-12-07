import pandas as pd
import numpy as np

# Dataset
data = {
    'Hours': [1, 2, 3, 6, 7, 8],
    'Attendance': [2, 3, 3, 5, 7, 6],
    'Result': [0, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# Extract features
X = df[['Hours', 'Attendance']].values
Y = df['Result'].values

# New data
new = np.array([5, 5])

# Simple decision trees
pred1 = 0 if new[0] <= 4 else 1
pred2 = 0 if new[1] <= 4 else 1
pred3 = 0 if np.sum(new) <= 8 else 1

# Collect predictions
predictions = np.array([pred1, pred2, pred3])

# Majority voting
final_prediction = np.bincount(predictions).argmax()

print("Tree Predictions:", predictions)
print("Final Prediction:", final_prediction)