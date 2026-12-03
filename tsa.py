import numpy as np
import random
import matplotlib.pyplot as plt

cities = np.array([[0, 0], [2, 6], [5, 3], [7, 8], [8, 2]])
n = len(cities)

d = np.linalg.norm(cities[:, None] - cities, axis=2)
np.fill_diagonal(d, 1e-10)
pheromone = np.ones((n, n))
best_route = None
best_dist = float("inf")
history = []

for _ in range(100):
    for _ in range(10):
        route = [random.randrange(n)]

        while len(route) < n:
            current = route[-1]
            choices = [j for j in range(n) if j not in route]
            weights = [pheromone[current, j] / d[current, j] for j in choices]
            route.append(random.choices(choices, weights=weights, k=1)[0])

        length = sum(d[route[i], route[(i + 1) % n]] for i in range(n))

        if length < best_dist:
            best_route = route[:]
            best_dist = length

        for i in range(n):
            a, b = route[i], route[(i + 1) % n]
            pheromone[a, b] += 1 / length
            pheromone[b, a] += 1 / length

    pheromone *= 0.8
    history.append(best_dist)

print("Best Route:", [x + 1 for x in best_route] + [best_route[0] + 1])
print("Shortest Distance:", round(best_dist, 2))

closed_route = best_route + [best_route[0]]

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(cities[closed_route, 0], cities[closed_route, 1], "o-")
plt.title("Best TSP Route")
plt.xlabel("X")
plt.ylabel("Y")

plt.subplot(1, 2, 2)
plt.plot(history)
plt.title("Convergence Graph")
plt.xlabel("Iteration")
plt.ylabel("Shortest Distance")

plt.tight_layout()
plt.show()