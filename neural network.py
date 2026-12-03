
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

X = np.array([[0,0], [0,1], [1,0], [1,1]])
Y = np.array([[0], [1], [1], [0]])

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))

def fitness(p):
    w1 = p[:4].reshape(2, 2)
    b1 = p[4:6]
    w2 = p[6:8].reshape(2, 1)
    b2 = p[8]
    out = sigmoid(sigmoid(X @ w1 + b1) @ w2 + b2)
    return np.mean((Y - out)**2)

n, dim = 40, 9
pos = np.random.uniform(-2, 2, (n, dim))
vel = np.random.uniform(-1, 1, (n, dim))
pbest = pos.copy()
pfit = np.array([fitness(p) for p in pos])
idx = np.argmin(pfit)
gbest = pbest[idx].copy()
history = []

for _ in range(300):
    for i in range(n):
        vel[i] = (
            0.7 * vel[i]
            + 1.5 * np.random.rand(dim) * (pbest[i] - pos[i])
            + 1.5 * np.random.rand(dim) * (gbest - pos[i])
        )
        pos[i] += vel[i]
        f = fitness(pos[i])

        if f < pfit[i]:
            pbest[i] = pos[i].copy()
            pfit[i] = f

    gbest = pbest[np.argmin(pfit)].copy()
    history.append(fitness(gbest))

print("Best Weights and Biases:", gbest)
print("Minimum Training Error:", round(fitness(gbest), 6))

plt.plot(range(1, 301), history)
plt.title("PSO Neural Network Training")
plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error")
plt.grid()
plt.tight_layout()
plt.show()
