import pandas as pd
import numpy as np

# Dataset
data = {
    'Hours': [1, 2, 3, 4, 5, 6],
    'Result': [-1, -1, -1, 1, 1, 1]
}

df = pd.DataFrame(data)

X = df['Hours'].values
Y = df['Result'].values

n = len(Y)

# Initialize weights
weights = np.ones(n) / n

stumps = []
alphas = []

# Training
for _ in range(3):

    best_error = float('inf')

    for threshold in X:

        pred = np.where(X <= threshold, -1, 1)

        error = np.sum(weights * (pred != Y))

        if error < best_error:
            best_error = error
            best_pred = pred

    if best_error >= 0.5:
        break

    alpha = 0.5 * np.log((1 - best_error) / best_error)

    weights *= np.exp(-alpha * Y * best_pred)
    weights /= np.sum(weights)

    stumps.append(best_pred)
    alphas.append(alpha)

# Final prediction
final_score = np.zeros(n)

for pred, alpha in zip(stumps, alphas):
    final_score += alpha * pred

prediction = np.where(final_score >= 0, 1, -1)
