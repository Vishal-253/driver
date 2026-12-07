import math

# Dataset
X = [1, 2, 3, 4, 5, 6]
Y = [0, 0, 0, 1, 1, 1]

m = 0
c = 0
lr = 0.1
epochs = 1000

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# Training
for _ in range(epochs):

    dm = 0
    dc = 0

    for i in range(len(X)):
        z = m * X[i] + c
        pred = sigmoid(z)

        dm += (pred - Y[i]) * X[i]
        dc += pred - Y[i]

    m -= lr * dm / len(X)
    c -= lr * dc / len(X)

# Prediction
x_new = 4
probability = sigmoid(m * x_new + c)

if probability >= 0.5:
    print("Pass")
else:
    print("Fail")