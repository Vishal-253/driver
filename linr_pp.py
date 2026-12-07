# Dataset
x = [1, 2, 3, 4, 5]
y = [2, 4, 5, 4, 5]

n = len(x)

# Calculate mean
x_mean = sum(x) / n
y_mean = sum(y) / n

# Calculate slope (m)
num = 0
den = 0

for i in range(n):
    num += (x[i] - x_mean) * (y[i] - y_mean)
    den += (x[i] - x_mean) ** 2

m = num / den

# Calculate intercept (c)
c = y_mean - m * x_mean

# Prediction
x_new = 6
y_pred = m * x_new + c

print("Slope:", m)
print("Intercept:", c)
print("Prediction:", y_pred)