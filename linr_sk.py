import pandas as pd
from sklearn.linear_model import LinearRegression

# Create dataset
data = {
    'Hours': [1, 2, 3, 4, 5],
    'Marks': [2, 4, 5, 4, 5]
}

df = pd.DataFrame(data)

# Separate input and output
X = df[['Hours']]
Y = df['Marks']

# Create model
model = LinearRegression()

# Train model
model.fit(X, Y)

# Prediction
prediction = model.predict([[6]])

print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("Prediction:", prediction[0])