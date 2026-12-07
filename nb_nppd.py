import pandas as pd
import numpy as np

# Dataset
data = {
    'Weather': ['Sunny', 'Rainy', 'Sunny', 'Cloudy',
                'Rainy', 'Sunny', 'Cloudy', 'Rainy'],
    'Play': [0, 1, 0, 1, 1, 0, 1, 1]
}

df = pd.DataFrame(data)

# New data
new = 'Sunny'

# Calculate probabilities
classes = df['Play'].unique()

scores = {}

for c in classes:

    # Prior probability
    prior = np.mean(df['Play'] == c)

    # Likelihood with Laplace smoothing
    count = len(df[(df['Weather'] == new) & (df['Play'] == c)])

    class_count = np.sum(df['Play'] == c)
    total_categories = df['Weather'].nunique()

    likelihood = (count + 1) / (class_count + total_categories)

    scores[c] = prior * likelihood

# Prediction
prediction = max(scores, key=scores.get)

print("Probabilities:", scores)
print("Prediction:", prediction)