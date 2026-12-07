# Dataset
X = ['Sunny', 'Rainy', 'Sunny', 'Cloudy',
     'Rainy', 'Sunny', 'Cloudy', 'Rainy']

Y = [0, 1, 0, 1, 1, 0, 1, 1]

# New data
new = 'Sunny'

# Calculate prior probabilities
classes = set(Y)
total = len(Y)

for c in classes:

    prior = Y.count(c) / total

    # Count matching features and classes
    count = 0
    class_count = Y.count(c)

    for i in range(total):
        if X[i] == new and Y[i] == c:
            count += 1

    # Laplace smoothing
    likelihood = (count + 1) / (class_count + len(set(X)))

    probability = prior * likelihood

    print("Class:", c)
    print("Probability:", probability)