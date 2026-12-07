import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB

# Dataset
data = {
    'Weather': ['Sunny', 'Rainy', 'Sunny', 'Cloudy',
                'Rainy', 'Sunny', 'Cloudy', 'Rainy'],
    'Play': [0, 1, 0, 1, 1, 0, 1, 1]
}

df = pd.DataFrame(data)

# Convert text into numbers
le = LabelEncoder()

X = le.fit_transform(df['Weather']).reshape(-1, 1)
Y = df['Play']

# Create model
model = CategoricalNB()

# Train model
model.fit(X, Y)

# Predict new data
new = le.transform(['Sunny']).reshape(-1, 1)

prediction = model.predict(new)
probability = model.predict_proba(new)

print("Prediction:", prediction[0])
print("Probability:", probability)