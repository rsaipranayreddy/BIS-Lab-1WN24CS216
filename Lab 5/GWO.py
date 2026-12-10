
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from sklearn.datasets import load_breast_cancer
# 1. Load dataset
data = load_breast_cancer()
X, y = data.data, data.target
names = data.feature_names
n_features = X.shape[1]

rng = np.random.default_rng(42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 2. GWO parameters
n_wolves = 10
iterations = 30
alpha_weight = 0.99
beta_weight = 0.01

# 3. Fitness function
def fitness(position):
    selected = position > 0

    if not np.any(selected):
        selected[np.argmax(position)] = True

    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    )

    model.fit(X_train[:, selected], y_train)
    prediction = model.predict(X_test[:, selected])

    accuracy = accuracy_score(y_test, prediction)

    value = (
        alpha_weight * (1 - accuracy)
        + beta_weight * (np.sum(selected) / n_features)
    )

    return value, selected, accuracy

# 4. Initialize wolves
wolves = rng.uniform(-6, 6, (n_wolves, n_features))

best_position = None
best_fitness = float("inf")
history = []

# 5. Main GWO algorithm
for iteration in range(iterations):

    scores = [fitness(w)[0] for w in wolves]

    order = np.argsort(scores)

    alpha = wolves[order[0]].copy()
    beta = wolves[order[1]].copy()
    delta = wolves[order[2]].copy()

    if scores[order[0]] < best_fitness:
        best_fitness = scores[order[0]]
        best_position = alpha.copy()

    a = 2 - (2 * iteration / iterations)

    new_wolves = []

    for wolf in wolves:
        positions = []

        for leader in [alpha, beta, delta]:
            r1 = rng.random(n_features)
            r2 = rng.random(n_features)

            A = 2 * a * r1 - a
            C = 2 * r2

            D = np.abs(C * leader - wolf)
            X = leader - A * D

            positions.append(X)

        new_position = np.mean(positions, axis=0)
        new_wolves.append(np.clip(new_position, -6, 6))

    wolves = np.array(new_wolves)
    history.append(best_fitness)

# 6. Final selected features
final_fitness, selected, final_accuracy = fitness(best_position)

# 7. Compare KNN using all features
all_model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

all_model.fit(X_train, y_train)
all_prediction = all_model.predict(X_test)
all_accuracy = accuracy_score(y_test, all_prediction)

# 8. Print final results
print("\n====== GWO MACHINE LEARNING RESULTS ======")
print("Dataset: Breast Cancer")
print("Total Features:", n_features)
print("Selected Features:", np.sum(selected))
print("Best Fitness:", round(final_fitness, 5))
print("Selected Feature Accuracy:",
      round(final_accuracy * 100, 2), "%")

# print("\nSelected Features:")
# for name in np.array(names)[selected]:
#     print(name)

print("\n====== ACCURACY COMPARISON ======")
print("KNN with all features:",
      round(all_accuracy * 100, 2), "%")
print("KNN with selected features:",
      round(final_accuracy * 100, 2), "%")

# 9. Graph 1: GWO Convergence
plt.figure(figsize=(7, 5))
plt.plot(range(1, iterations + 1), history, marker="o")
plt.title("GWO Convergence Graph")
plt.xlabel("Iterations")
plt.ylabel("Best Fitness")
plt.grid()
plt.tight_layout()
plt.show()

# 10. Graph 2: ML Accuracy Comparison
plt.figure(figsize=(7, 5))
plt.bar(
    ["All Features", "Selected Features"],
    [all_accuracy * 100, final_accuracy * 100]
)
plt.title("KNN Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 105)
plt.grid(axis="y")
plt.tight_layout()
# plt.show()
