import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

# Dataset
data = {
    'Hours': [1, 2, 3, 4, 5, 6],
    'Result': [0, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# Separate X and Y
X = df[['Hours']]
Y = df['Result']

# Create weak learner
base = DecisionTreeClassifier(max_depth=1)

# Create AdaBoost model
model = AdaBoostClassifier(
    estimator=base,
    n_estimators=10,
    learning_rate=1.0,
    random_state=42
)

# Train model
model.fit(X, Y)

# Prediction
prediction = model.predict([[4]])

print("Prediction:", prediction[0])
print("Accuracy:", model.score(X, Y))