import numpy as np
import matplotlib.pyplot as plt

# 1. Define cities and their coordinates
cities = {
    "A": (2, 10),
    "B": (5, 10),
    "C": (8, 8),
    "D": (6, 5),
    "E": (8, 2),
    "F": (11, 1),
    "G": (2, 3),
    "H": (13, 6),
    "I": (10,2)
}

names = list(cities.keys())
coords = np.array([cities[c] for c in names])
n = len(cities)

# 2. Calculate distances between every pair of cities
distance = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        distance[i][j] = np.linalg.norm(coords[i] - coords[j])

# ACO parameters
num_ants = n
iterations = 100
alpha = 1.0       # Pheromone importance
beta = 3.0        # Distance heuristic importance
rho = 0.5         # Pheromone evaporation rate
Q = 100.0         # Pheromone deposit constant

pheromone = np.ones((n, n))
rng = np.random.default_rng(42)

best_route = None
best_distance = float("inf")
best_history = []

# 3. Run ACO
for iteration in range(iterations):
    all_routes = []
    all_lengths = []

    for ant in range(num_ants):
        start = ant % n
        route = [start]
        unvisited = set(range(n))
        unvisited.remove(start)

        # Construct a complete tour
        while unvisited:
            current = route[-1]
            choices = sorted(unvisited)

            probabilities = []
            for city in choices:
                tau = pheromone[current][city] ** alpha
                eta = (1.0 / (distance[current][city] + 1e-10)) ** beta
                probabilities.append(tau * eta)

            probabilities = np.array(probabilities)
            probabilities /= probabilities.sum()

            next_city = rng.choice(
                choices, p=probabilities
            )

            route.append(next_city)
            unvisited.remove(next_city)

        # Return to the starting city
        route.append(start)

        # Calculate total tour distance
        length = sum(
            distance[route[i]][route[i + 1]]
            for i in range(n)
        )

        all_routes.append(route)
        all_lengths.append(length)

        if length < best_distance:
            best_distance = length
            best_route = route.copy()

    # 4. Evaporate pheromones
    pheromone *= (1 - rho)

    # 5. Deposit pheromones based on route quality
    for route, length in zip(all_routes, all_lengths):
        deposit = Q / length

        for i in range(len(route) - 1):
            a, b = route[i], route[i + 1]
            pheromone[a][b] += deposit
            pheromone[b][a] += deposit

    best_history.append(best_distance)

# 6. Display best route and distance
route_names = [names[i] for i in best_route]

print("Best Route:", " -> ".join(route_names))
print(f"Shortest Distance: {best_distance:.2f} units")

# 7. Graph 1: Best route
plt.figure(figsize=(8, 6))

route_coords = coords[best_route]

plt.plot(
    route_coords[:, 0],
    route_coords[:, 1],
    marker="o",
    linestyle="-",
    linewidth=2
)

for i, name in enumerate(names):
    plt.annotate(
        name,
        coords[i],
        xytext=(5, 5),
        textcoords="offset points"
    )

plt.title(f"ACO Best TSP Route (Distance = {best_distance:.2f})")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.grid(True)
plt.tight_layout()
# plt.show()

# 8. Graph 2: Convergence of best distance
plt.figure(figsize=(8, 5))

plt.plot(
    range(1, iterations + 1),
    best_history,
    linewidth=2
)

plt.title("ACO Convergence Graph")
plt.xlabel("Iteration")
plt.ylabel("Best Route Distance")
plt.grid(True)
plt.tight_layout()
plt.show()
