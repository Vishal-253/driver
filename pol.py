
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

# Initialize random policy
policy = [0, 0]
V = [0, 0]

while True:

    # 1. Policy Evaluation
    while True:
        old_V = V.copy()

        for s in range(2):
            a = policy[s]
            V[s] = R[s][a] + gamma * sum(
                P[s][a][next_s] * old_V[next_s]
                for next_s in range(2)
            )

        if np.allclose(V, old_V):
            break

    # 2. Policy Improvement
    stable = True

    for s in range(2):
        old_action = policy[s]

        values = [
            R[s][a] + gamma * sum(
                P[s][a][next_s] * V[next_s]
                for next_s in range(2)
            )
            for a in range(2)
        ]

        policy[s] = np.argmax(values)

        if old_action != policy[s]:
            stable = False

    if stable:
        break

print("Optimal Policy:", policy)
print("Optimal Value:", V)
