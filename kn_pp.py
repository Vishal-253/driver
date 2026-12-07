import math

# Dataset
X = [1, 2, 3, 4, 5, 6]
Y = [0, 0, 0, 1, 1, 1]

# New data point
new = 3.5
k = 3

distances = []

# Calculate distances
for i in range(len(X)):
    d = math.sqrt((X[i] - new) ** 2)
    distances.append((d, Y[i]))

# Sort distances
distances.sort()

# Select K nearest neighbours
nearest = distances[:k]

# Count classes
votes = [item[1] for item in nearest]

# Majority voting
prediction = max(set(votes), key=votes.count)

print("Nearest Neighbours:", nearest)
print("Prediction:", prediction)