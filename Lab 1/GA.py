import numpy as np

np.random.seed(42)

# Stock names
stocks = ["A", "B", "C", "D", "E"]
n = len(stocks)

# Sample historical returns
returns = np.array([
    [0.01, 0.02, 0.015, 0.01, 0.018],
    [0.02, 0.01, 0.02, 0.012, 0.015],
    [-0.01, 0.01, -0.005, 0.008, 0.002],
    [0.015, 0.018, 0.012, 0.01, 0.016],
    [0.01, 0.015, 0.018, 0.009, 0.014],
    [0.02, 0.012, 0.015, 0.011, 0.018],
    [-0.005, 0.008, 0.002, 0.006, 0.004]
])

mean_return = np.mean(returns, axis=0)
covariance = np.cov(returns, rowvar=False)


# Calculate portfolio return, risk and Sharpe ratio
def calculate(weights):

    weights = weights / np.sum(weights)

    ret = np.dot(weights, mean_return)
    risk = np.sqrt(
        np.dot(weights, np.dot(covariance, weights))
    )

    sharpe = ret / risk

    return ret, risk, sharpe


# Fitness = Sharpe Ratio
def fitness(weights):
    ret, risk, sharpe = calculate(weights)
    return sharpe


# Genetic Algorithm
population_size = 50
generations = 100
mutation_rate = 0.1

# Initial population
population = np.random.dirichlet(
    np.ones(n),
    population_size
)

for generation in range(generations):

    # Calculate fitness
    scores = np.array([
        fitness(x) for x in population
    ])

    # Select best half
    best_indices = np.argsort(scores)[
        -population_size // 2:
    ]

    parents = population[best_indices]

    # Create new population
    new_population = list(parents)

    while len(new_population) < population_size:

        p1, p2 = parents[
            np.random.randint(len(parents), size=2)
        ]

        # Crossover
        alpha = np.random.random()
        child = alpha * p1 + (1 - alpha) * p2

        # Mutation
        if np.random.random() < mutation_rate:

            index = np.random.randint(n)

            child[index] += np.random.normal(0, 0.05)

        # Keep weights positive
        child = np.maximum(child, 0)

        # Total investment = 100%
        child = child / np.sum(child)

        new_population.append(child)

    population = np.array(new_population)


# Best portfolio
scores = np.array([
    fitness(x) for x in population
])

best = population[np.argmax(scores)]

ret, risk, sharpe = calculate(best)


# Output
print("Optimal Portfolio")
print("------------------")

for i in range(n):
    print(
        stocks[i],
        ":",
        round(best[i] * 100, 2),
        "%"
    )

print("\nExpected Return:",
      round(ret * 100, 2), "%")

print("Risk:",
      round(risk * 100, 2), "%")

print("Sharpe Ratio:",
      round(sharpe, 2))