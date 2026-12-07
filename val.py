
import numpy as np

# Transition probabilities: P[state, action, next_state]
P = np.array([
    [[0.8, 0.2], [0.1, 0.9]],
    [[0.7, 0.3], [0.2, 0.8]]
])

# Rewards: R[state, action]
R = np.array([
    [5, 10],
    [2, 0]
])

gamma = 0.9

# Initialize state values
V = [0, 0]

# Value Iteration
while True:
    old_V = V.copy()

    for s in range(2):
        values = []

        for a in range(2):
            value = R[s][a] + gamma * sum(
                P[s][a][next_s] * old_V[next_s]
                for next_s in range(2)
            )
            values.append(value)

        V[s] = max(values)

    if np.allclose(V, old_V):
        break

# Extract optimal policy
policy = []

for s in range(2):
    values = []

    for a in range(2):
        value = R[s][a] + gamma * sum(
            P[s][a][next_s] * V[next_s]
            for next_s in range(2)
        )
        values.append(value)

    policy.append(np.argmax(values))

print("Optimal Values:", V)
print("Optimal Policy:", policy)
