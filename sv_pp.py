# Dataset
X = [[1, 2], [2, 3], [3, 3],
     [6, 5], [7, 7], [8, 6]]

Y = [-1, -1, -1, 1, 1, 1]

# Initialize parameters
w = [0, 0]
b = 0
lr = 0.01
epochs = 1000
C = 1

# Training
for _ in range(epochs):

    for i in range(len(X)):

        dot = w[0]*X[i][0] + w[1]*X[i][1]
        condition = Y[i] * (dot + b)

        if condition >= 1:
            w[0] -= lr * w[0]
            w[1] -= lr * w[1]

        else:
            w[0] -= lr * (w[0] - C*Y[i]*X[i][0])
            w[1] -= lr * (w[1] - C*Y[i]*X[i][1])
            b += lr * C * Y[i]

# Prediction
new = [5, 5]

result = w[0]*new[0] + w[1]*new[1] + b

if result >= 0:
    print("Class: Positive")
else:
    print("Class: Negative")