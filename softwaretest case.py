
import math
import random
import numpy as np
import matplotlib.pyplot as plt

random.seed(42)
np.random.seed(42)

# Program under test
def classify(x):
    if x < 0:
        return "Negative"
    elif x == 0:
        return "Zero"
    elif x < 10:
        return "Small Positive"
    else:
        return "Large Positive"


# Fitness function
def fitness(x, target):
    if target == "Negative":
        return max(0, x + 1)

    elif target == "Zero":
        return abs(x)

    elif target == "Small Positive":
        if 1 <= x <= 9:
            return 0
        return 1 - x if x < 1 else x - 9

    elif target == "Large Positive":
        return max(0, 10 - x)


# Levy flight using Mantegna's method
def levy_flight():
    beta = 1.5

    sigma = (
        math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
        / (
            math.gamma((1 + beta) / 2)
            * beta * 2 ** ((beta - 1) / 2)
        )
    ) ** (1 / beta)

    u = np.random.normal(0, sigma)
    v = np.random.normal(0, 1)

    return u / (abs(v) ** (1 / beta) + 1e-12)


# Cuckoo Search algorithm
def cuckoo_search(target, nests=25, iterations=100, pa=0.25):
    population = np.random.uniform(-20, 20, nests)

    best_index = np.argmin([fitness(x, target) for x in population])
    best = population[best_index]

    history = []

    for iteration in range(iterations):
        # Generate a new candidate using Levy flight
        i = np.random.randint(nests)

        candidate = population[i] + levy_flight() * (
            population[i] - best
        )
        candidate = np.clip(candidate, -20, 20)

        # Replace a random nest if the candidate is better
        j = np.random.randint(nests)

        if fitness(candidate, target) < fitness(population[j], target):
            population[j] = candidate

        # Abandon and replace some nests
        for k in range(nests):
            if random.random() < pa:
                population[k] = np.random.uniform(-20, 20)

        # Update the best solution
        current_index = np.argmin(
            [fitness(x, target) for x in population]
        )
        current_best = population[current_index]

        if fitness(current_best, target) < fitness(best, target):
            best = current_best

        history.append(fitness(best, target))

        # Stop if the target branch is reached
        if fitness(best, target) == 0:
            history.extend([0] * (iterations - len(history)))
            break

    return int(round(best)), history


# Generate test cases
targets = [
    "Negative",
    "Zero",
    "Small Positive",
    "Large Positive"
]

test_cases = []
all_history = []

for target in targets:
    x, history = cuckoo_search(target)
    test_cases.append((x, classify(x)))
    all_history.append(history)


# Display results
print("\nCUCKOO SEARCH - SOFTWARE TEST CASE GENERATION")
print("-" * 48)

for i, (x, result) in enumerate(test_cases, start=1):
    print(f"Test Case {i}: Input = {x}, Output = {result}")

covered_branches = set(result for _, result in test_cases)
coverage = len(covered_branches) / len(targets) * 100

print(f"\nBranch Coverage: {coverage:.0f}%")


# GRAPH 1: Fitness convergence
plt.figure(figsize=(9, 5))

for target, history in zip(targets, all_history):
    plt.plot(history, label=target)

plt.title("Cuckoo Search - Fitness Convergence")
plt.xlabel("Iteration")
plt.ylabel("Best Fitness (lower is better)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# GRAPH 2: Branch coverage
branch_names = targets

covered = [
    100 if branch in covered_branches else 0
    for branch in branch_names
]

plt.figure(figsize=(9, 5))

bars = plt.bar(
    branch_names,
    covered,
    color="cornflowerblue",
    edgecolor="black"
)

plt.title("Software Test Case Branch Coverage")
plt.xlabel("Program Branch")
plt.ylabel("Coverage (%)")
plt.ylim(0, 110)
plt.xticks(rotation=15)

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2,
        f"{bar.get_height():.0f}%",
        ha="center"
    )

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
