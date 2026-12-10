
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

# Create high-dimensional, multi-class dataset
X, y = make_classification(
    n_samples=180, n_features=60, n_informative=12,
    n_redundant=8, n_classes=3,
    n_clusters_per_class=1, random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.25,
    random_state=42, stratify=y_train
)

scaler = StandardScaler()
X_fit = scaler.fit_transform(X_fit)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# GEP parameters
HEAD = 7
TAIL = HEAD + 1
POP = 30
GEN = 20
MUT = 0.08

FUNCS = ['+', '-', '*', '/']
TERMS = [f'x{i}' for i in range(X.shape[1])] + ['1', '0.5', '-1']
ALL = FUNCS + TERMS

# Convert chromosome into expression tree
def decode(ch):
    root = [ch[0], []]
    queue = [root]
    k = 1

    while queue and k < len(ch):
        node = queue.pop(0)

        if node[0] in FUNCS:
            for _ in range(2):
                child = [ch[k], []]
                k += 1
                node[1].append(child)

                if child[0] in FUNCS:
                    queue.append(child)

    return root

# Evaluate expression tree
def execute(node, X):
    op, children = node

    if op.startswith('x'):
        return X[:, int(op[1:])]
    if op == '1':
        return np.ones(len(X))
    if op == '0.5':
        return np.full(len(X), 0.5)
    if op == '-1':
        return np.full(len(X), -1.0)

    a = execute(children[0], X)
    b = execute(children[1], X)

    if op == '+':
        result = a + b
    elif op == '-':
        result = a - b
    elif op == '*':
        result = a * b
    else:
        result = a / np.where(np.abs(b) < 0.001, 1, b)

    return np.clip(result, -20, 20)

# Sigmoid output
def predict(ch, X):
    z = execute(decode(ch), X)
    return 1 / (1 + np.exp(-np.clip(z, -15, 15)))

# Fitness using binary cross-entropy
def fitness(ch, X1, y1, X2, y2):
    p1 = np.clip(predict(ch, X1), 1e-7, 1-1e-7)
    p2 = np.clip(predict(ch, X2), 1e-7, 1-1e-7)

    loss1 = -np.mean(y1*np.log(p1) + (1-y1)*np.log(1-p1))
    loss2 = -np.mean(y2*np.log(p2) + (1-y2)*np.log(1-p2))

    complexity = sum(g in FUNCS for g in ch)

    return 0.6*loss1 + 0.4*loss2 + 0.001*complexity

# Initialize chromosome
def create_chromosome(rng):
    return (
        [rng.choice(ALL) for _ in range(HEAD)] +
        [rng.choice(TERMS) for _ in range(TAIL)]
    )

# Selection using tournament
def select(pop, scores, rng):
    ids = rng.choice(len(pop), 3, replace=False)
    return pop[ids[np.argmin(scores[ids])]].copy()

# Crossover
def crossover(a, b, rng):
    point = rng.integers(1, len(a))
    child = a[:point] + b[point:]

    for i in range(HEAD, len(child)):
        if child[i] in FUNCS:
            child[i] = rng.choice(TERMS)

    return child

# Mutation
def mutate(ch, rng):
    for i in range(len(ch)):
        if rng.random() < MUT:
            ch[i] = rng.choice(ALL if i < HEAD else TERMS)
    return ch

# Evolve one binary GEP classifier
def evolve(X1, y1, X2, y2, seed):
    rng = np.random.default_rng(seed)

    pop = [create_chromosome(rng) for _ in range(POP)]
    best, best_score = None, float('inf')
    history = []

    for gen in range(GEN):
        scores = np.array([
            fitness(ch, X1, y1, X2, y2) for ch in pop
        ])

        i = np.argmin(scores)

        if scores[i] < best_score:
            best_score = scores[i]
            best = pop[i].copy()

        history.append(best_score)

        new_pop = [best.copy()]

        while len(new_pop) < POP:
            p1 = select(pop, scores, rng)
            p2 = select(pop, scores, rng)

            child = crossover(p1, p2, rng)
            child = mutate(child, rng)
            new_pop.append(child)

        pop = new_pop

    return best, history

# Build multi-class GEP ensemble
classes = np.unique(y)
models, histories, outputs = [], [], []

for c in classes:
    model, history = evolve(
        X_fit, (y_fit == c).astype(int),
        X_val, (y_val == c).astype(int),
        seed=42 + int(c)
    )

    models.append(model)
    histories.append(history)
    outputs.append(predict(model, X_test))

# Combine sigmoid outputs
probabilities = np.column_stack(outputs)
probabilities /= np.maximum(
    probabilities.sum(axis=1, keepdims=True), 1e-12
)

y_pred = classes[np.argmax(probabilities, axis=1)]
acc = accuracy_score(y_test, y_pred)

# Final results
print("\n--- GEP PATTERN RECOGNITION RESULTS ---")
print("Number of Features:", X.shape[1])
print("Number of Classes:", len(classes))
print("GEP Classifiers:", len(models))
print("Generations:", GEN)
print("Best Fitness:", round(min(
    fitness(m, X_fit, (y_fit == c).astype(int),
            X_val, (y_val == c).astype(int))
    for m, c in zip(models, classes)
), 4))
print("Classification Accuracy:", round(acc*100, 2), "%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Graphs
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(np.mean(histories, axis=0), marker='o')
plt.xlabel("Generations")
plt.ylabel("Best Fitness")
plt.title("GEP Fitness Convergence")
plt.grid()

plt.subplot(1, 2, 2)
plt.imshow(confusion_matrix(y_test, y_pred))
plt.title("Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.colorbar()

plt.tight_layout()
plt.show()
