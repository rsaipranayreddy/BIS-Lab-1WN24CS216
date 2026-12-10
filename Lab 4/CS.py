import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

rng = np.random.default_rng(42)

# Load dataset
data = load_breast_cancer()
X, y = data.data, data.target
names = np.array(data.feature_names)
d = X.shape[1]

# Split dataset
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
)

# Parameters
N, iterations, Pa = 12, 20, 0.25

# Convert position into binary feature selection
def binary(x):
    p = 1 / (1 + np.exp(-np.clip(x, -20, 20)))
    mask = rng.random(d) < p
    if not mask.any():
        mask[np.argmax(p)] = True
    return mask

# Evaluate using SVM
def evaluate(x):
    mask = binary(x)
    model = make_pipeline(StandardScaler(), SVC())
    model.fit(X_train[:, mask], y_train)
    acc = accuracy_score(y_val, model.predict(X_val[:, mask]))
    return {"x": x.copy(), "mask": mask,
            "acc": acc, "n": mask.sum()}

# Pareto dominance: maximize accuracy, minimize features
def dominates(a, b):
    return (a["acc"] >= b["acc"] and a["n"] <= b["n"]
            and (a["acc"] > b["acc"] or a["n"] < b["n"]))

# Update non-dominated solution archive
def update(archive, s):
    if any(np.array_equal(a["mask"], s["mask"]) for a in archive):
        return archive
    if any(dominates(a, s) for a in archive):
        return archive
    return [a for a in archive if not dominates(s, a)] + [s]

# Initialize nests
positions = rng.uniform(-1, 1, (N, d))
nests = [evaluate(x) for x in positions]
archive = []
for s in nests:
    archive = update(archive, s)

history, feature_history = [], []

# Main Cuckoo Search
for iteration in range(iterations):

    for i in range(N):
        # Levy flight
        step = (0.6966 * rng.normal(size=d) /
                (np.abs(rng.normal(size=d))**(2/3) + 1e-9))

        new_x = np.clip(positions[i] + 0.2 * step, -6, 6)
        s = evaluate(new_x)
        archive = update(archive, s)

        if dominates(s, nests[i]) or rng.random() < 0.2:
            positions[i], nests[i] = new_x, s

    # Abandon and replace worst nests
    for i in rng.choice(N, max(1, round(Pa*N)), replace=False):
        positions[i] = rng.uniform(-2, 2, d)
        nests[i] = evaluate(positions[i])
        archive = update(archive, nests[i])

    best_acc = max(s["acc"] for s in archive)
    near = [s for s in archive if s["acc"] >= best_acc - 0.02]

    history.append(best_acc)
    feature_history.append(min(s["n"] for s in near))

# Select best compromise
best_acc = max(s["acc"] for s in archive)
near = [s for s in archive if s["acc"] >= best_acc - 0.02]
best = min(near, key=lambda s: (s["n"], -s["acc"]))
mask = best["mask"]

# Compare SVM using all features and selected features
def test_accuracy(features):
    model = make_pipeline(StandardScaler(), SVC())
    model.fit(X_dev[:, features], y_dev)
    return accuracy_score(y_test, model.predict(X_test[:, features]))

all_acc = test_accuracy(np.ones(d, dtype=bool))
selected_acc = test_accuracy(mask)

# Display results
print("MOBCSA - Machine Learning")
print("Total Features:", d)
print("Selected Features:", best["n"])
print("Selected Genes/Features:", list(names[mask]))
print("Validation Accuracy:", round(best["acc"]*100, 2), "%")
print("All Features Test Accuracy:", round(all_acc*100, 2), "%")
print("Selected Features Test Accuracy:", round(selected_acc*100, 2), "%")

# Graph 1: Cuckoo Search convergence
plt.figure()
plt.plot(history, marker='o')
plt.title("CS: Accuracy vs Iterations")
plt.xlabel("Iteration")
plt.ylabel("Best Accuracy (%)")
plt.grid()
# plt.show()

# Graph 2: Feature selection
plt.figure()
plt.plot(feature_history, marker='o')
plt.title("CS: Feature Selection Progress")
plt.xlabel("Iteration")
plt.ylabel("Selected Features")
plt.grid()
plt.show()

# Graph 3: ML accuracy comparison
plt.figure()
plt.bar(["All Features", "CS Selected"], [all_acc*100, selected_acc*100])
plt.title("SVM Classification Accuracy")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 105)
# plt.show()