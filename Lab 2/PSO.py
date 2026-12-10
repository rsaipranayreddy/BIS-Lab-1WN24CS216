import numpy as np

np.random.seed(42)

# -------------------------------------------------
# Sample binary classification data
# 0 = Normal traffic
# 1 = Attack traffic
# -------------------------------------------------

X = np.array([
    [0.1, 0.2, 0.1, 0.3],
    [0.2, 0.1, 0.2, 0.2],
    [0.15, 0.2, 0.1, 0.25],
    [0.8, 0.9, 0.7, 0.8],
    [0.9, 0.8, 0.9, 0.7],
    [0.75, 0.85, 0.8, 0.9],
    [0.2, 0.15, 0.2, 0.1],
    [0.85, 0.75, 0.9, 0.85]
])

y = np.array([
    0, 0, 0, 1, 1, 1, 0, 1
])


# -------------------------------------------------
# Simple VQCNN-like prediction model
# -------------------------------------------------

def predict(X, weights):

    score = np.dot(X, weights)

    return (score >= 0.5).astype(int)


# -------------------------------------------------
# Fitness Function
# -------------------------------------------------

def fitness(weights):

    predictions = predict(X, weights)

    accuracy = np.mean(predictions == y)

    return accuracy


# -------------------------------------------------
# PSO Parameters
# -------------------------------------------------

num_particles = 20
dimensions = 4
iterations = 50

w = 0.7          # Inertia weight
c1 = 1.5         # Cognitive coefficient
c2 = 1.5         # Social coefficient


# -------------------------------------------------
# Initialize particles
# -------------------------------------------------

positions = np.random.uniform(
    0, 1,
    (num_particles, dimensions)
)

velocities = np.random.uniform(
    -0.1, 0.1,
    (num_particles, dimensions)
)


# Personal best
pbest_positions = positions.copy()

pbest_scores = np.array([
    fitness(p)
    for p in positions
])


# Global best
best_index = np.argmax(pbest_scores)

gbest_position = pbest_positions[
    best_index
].copy()

gbest_score = pbest_scores[
    best_index
]


# -------------------------------------------------
# PSO Optimization
# -------------------------------------------------

for iteration in range(iterations):

    for i in range(num_particles):

        r1 = np.random.random(dimensions)
        r2 = np.random.random(dimensions)

        # Update velocity
        velocities[i] = (
            w * velocities[i]
            + c1 * r1 *
            (pbest_positions[i] - positions[i])
            + c2 * r2 *
            (gbest_position - positions[i])
        )

        # Update position
        positions[i] += velocities[i]

        # Keep parameters between 0 and 1
        positions[i] = np.clip(
            positions[i],
            0,
            1
        )

        # Calculate fitness
        score = fitness(positions[i])

        # Update personal best
        if score > pbest_scores[i]:

            pbest_scores[i] = score
            pbest_positions[i] = positions[i].copy()

        # Update global best
        if score > gbest_score:

            gbest_score = score
            gbest_position = positions[i].copy()

    if iteration % 10 == 0:

        print(
            "Iteration:",
            iteration,
            "Best Accuracy:",
            round(gbest_score * 100, 2),
            "%"
        )


# -------------------------------------------------
# Final Results
# -------------------------------------------------

predictions = predict(X, gbest_position)

print("\n-----------------------------")
print("PSO-VQCNN OPTIMIZATION")
print("-----------------------------")

print("Optimized Parameters:")
print(np.round(gbest_position, 4))

print("\nFinal Predictions:")
print(predictions)

print("\nActual Labels:")
print(y)

print(
    "\nFinal Accuracy:",
    round(gbest_score * 100, 2),
    "%"
)