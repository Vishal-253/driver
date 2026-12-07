import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

# Dataset
data = {
    'Hours': [1, 2, 3, 4, 5, 6],
    'Result': [0, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# Separate X and Y
X = df[['Hours']]
Y = df['Result']

# Create KNN model
model = KNeighborsClassifier(n_neighbors=3)

# Train model
model.fit(X, Y)

# Prediction
prediction = model.predict([[3.5]])

print("Prediction:", prediction[0])