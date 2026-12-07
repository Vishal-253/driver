import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Dataset
data = {
    'Hours': [1, 2, 3, 6, 7, 8],
    'Attendance': [2, 3, 3, 5, 7, 6],
    'Result': [0, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# Separate X and Y
X = df[['Hours', 'Attendance']]
Y = df['Result']

# Create Random Forest model
model = RandomForestClassifier(n_estimators=10, random_state=42)

# Train model
model.fit(X, Y)

# Prediction
prediction = model.predict([[5, 5]])

print("Prediction:", prediction[0])
print("Accuracy:", model.score(X, Y))