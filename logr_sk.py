import pandas as pd
from sklearn.linear_model import LogisticRegression

# Dataset
data = {
    'Hours': [1, 2, 3, 4, 5, 6],
    'Result': [0, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# Separate X and Y
X = df[['Hours']]
Y = df['Result']

# Create model
model = LogisticRegression()

# Train model
model.fit(X, Y)

# Prediction
prediction = model.predict([[4]])

# Probability
probability = model.predict_proba([[4]])

print("Prediction:", prediction[0])
print("Probability:", probability)