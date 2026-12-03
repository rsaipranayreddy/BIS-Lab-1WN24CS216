import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Generate CNC Machining Time-Series Data
# ==========================================
np.random.seed(42)
n_samples = 150
t = np.arange(n_samples)

v = 150 + 20 * np.sin(t / 10) + np.random.normal(0, 2.0, n_samples)      # Cutting speed
f = 0.25 + 0.05 * np.cos(t / 8) + np.random.normal(0, 0.005, n_samples)   # Feed rate
ap = 1.5 + 0.3 * np.sin(t / 15) + np.random.normal(0, 0.03, n_samples)    # Depth of cut
tc = 12 + 2 * np.cos(t / 12) + np.random.normal(0, 0.15, n_samples)       # Cutting time

# Ground-truth energy consumption (kJ)
energy_true = 0.045 * (v * f * ap * tc) + 0.12 * np.sqrt(v) + np.random.normal(0, 0.15, n_samples)

X_complete = np.column_stack([v, f, ap, tc])

# Inject 20% missing values
missing_rate = 0.20
M = (np.random.rand(*X_complete.shape) > missing_rate).astype(float)
X_incomplete = np.where(M == 1, X_complete, np.nan)

# Normalize to [0, 1]
x_min = np.nanmin(X_incomplete, axis=0)
x_max = np.nanmax(X_incomplete, axis=0)
X_norm = np.where(M == 1, (X_incomplete - x_min) / (x_max - x_min + 1e-8), 0.0)

# ==========================================
# 2. Stage 1: GAIN Data Imputation
# ==========================================
dim = X_complete.shape[1]
h_dim = 16
lr = 0.02

W_g1, b_g1 = np.random.randn(dim * 2, h_dim) * 0.1, np.zeros(h_dim)
W_g2, b_g2 = np.random.randn(h_dim, dim) * 0.1, np.zeros(dim)
W_d1, b_d1 = np.random.randn(dim * 2, h_dim) * 0.1, np.zeros(h_dim)
W_d2, b_d2 = np.random.randn(h_dim, dim) * 0.1, np.zeros(dim)

sigmoid = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -15, 15)))
relu = lambda z: np.maximum(0, z)

for _ in range(2000):
    Z = np.random.uniform(0, 0.01, size=X_norm.shape)
    X_tilde = M * X_norm + (1 - M) * Z

    g_in = np.hstack([X_tilde, M])
    g_h = relu(g_in @ W_g1 + b_g1)
    G_out = sigmoid(g_h @ W_g2 + b_g2)
    X_hat = M * X_norm + (1 - M) * G_out

    B = (np.random.rand(*M.shape) < 0.9).astype(float)
    H = B * M + 0.5 * (1 - B)

    d_in = np.hstack([X_hat, H])
    d_h = relu(d_in @ W_d1 + b_d1)
    D_prob = sigmoid(d_h @ W_d2 + b_d2)

    d_grad_out = (D_prob - M) / n_samples
    W_d2 -= lr * (d_h.T @ d_grad_out)
    b_d2 -= lr * np.sum(d_grad_out, axis=0)
    d_grad_h = (d_grad_out @ W_d2.T) * (d_h > 0)
    W_d1 -= lr * (d_in.T @ d_grad_h)
    b_d1 -= lr * np.sum(d_grad_h, axis=0)

    adv_grad = -((1 - M) / (D_prob + 1e-6)) * D_prob * (1 - D_prob) @ W_d2.T
    adv_x = (adv_grad * (d_h > 0)) @ W_d1[:dim, :].T
    mse_grad = 10.0 * M * (G_out - X_norm)
    g_grad_out = ((1 - M) * adv_x + mse_grad) * G_out * (1 - G_out) / n_samples

    W_g2 -= lr * (g_h.T @ g_grad_out)
    b_g2 -= lr * np.sum(g_grad_out, axis=0)
    g_grad_h = (g_grad_out @ W_g2.T) * (g_h > 0)
    W_g1 -= lr * (g_in.T @ g_grad_h)
    b_g1 -= lr * np.sum(g_grad_h, axis=0)

Z_final = np.random.uniform(0, 0.01, size=X_norm.shape)
X_tilde_final = M * X_norm + (1 - M) * Z_final
G_final = sigmoid(relu(np.hstack([X_tilde_final, M]) @ W_g1 + b_g1) @ W_g2 + b_g2)
X_imputed = (M * X_norm + (1 - M) * G_final) * (x_max - x_min + 1e-8) + x_min

# ==========================================
# 3. Stage 2: Gene Expression Programming (GEP)
# ==========================================
FUNCTIONS = {
    '+': (2, lambda a, b: a + b),
    '-': (2, lambda a, b: a - b),
    '*': (2, lambda a, b: a * b),
    'sqrt': (1, lambda a: np.sqrt(np.abs(a) + 1e-6)),
}
TERMINALS = ['v', 'f', 'ap', 'tc', 'c1', 'c2']
CONSTANTS = {'c1': 0.045, 'c2': 0.12}

NUM_GENES, HEAD_LEN = 2, 8
TAIL_LEN = HEAD_LEN + 1
GENE_LEN = HEAD_LEN + TAIL_LEN

def create_chromosome():
    return [
        [np.random.choice(list(FUNCTIONS.keys()) + TERMINALS) for _ in range(HEAD_LEN)]
        + [np.random.choice(TERMINALS) for _ in range(TAIL_LEN)]
        for _ in range(NUM_GENES)
    ]

def decode_gene(gene, data_dict, as_str=False):
    arities = [FUNCTIONS[g][0] if g in FUNCTIONS else 0 for g in gene]
    children = [[] for _ in range(len(gene))]
    idx = 1
    for i in range(len(gene)):
        for _ in range(arities[i]):
            if idx < len(gene):
                children[i].append(idx)
                idx += 1

    def eval_node(node):
        sym = gene[node]
        if sym in FUNCTIONS:
            args = [eval_node(c) for c in children[node]]
            if as_str:
                return f"{sym}({args[0]})" if len(args) == 1 else f"({args[0]} {sym} {args[1]})"
            return FUNCTIONS[sym][1](*args)
        if as_str:
            return str(CONSTANTS.get(sym, sym))
        return np.full(len(data_dict['v']), CONSTANTS[sym]) if sym in CONSTANTS else data_dict[sym]

    return eval_node(0)

def eval_chromosome(chrom, data_dict):
    return sum(decode_gene(g, data_dict, as_str=False) for g in chrom)

def chrom_formula(chrom):
    return " + ".join(decode_gene(g, {}, as_str=True) for g in chrom)

split = 110
train_data = {k: X_imputed[:split, i] for i, k in enumerate(['v', 'f', 'ap', 'tc'])}
test_data = {k: X_imputed[split:, i] for i, k in enumerate(['v', 'f', 'ap', 'tc'])}
y_train, y_test = energy_true[:split], energy_true[split:]

population = [create_chromosome() for _ in range(300)]
best_chrom, best_rmse = None, float('inf')
history_rmse = []

for _ in range(200):
    scored = []
    for chrom in population:
        pred = eval_chromosome(chrom, train_data)
        rmse = np.sqrt(np.mean((y_train - pred) ** 2))
        if np.isnan(rmse) or np.isinf(rmse):
            rmse = 1e9
        scored.append((rmse, chrom))
        if rmse < best_rmse:
            best_rmse = rmse
            best_chrom = [g.copy() for g in chrom]

    history_rmse.append(best_rmse)
    scored.sort(key=lambda x: x[0])
    elites = [c for _, c in scored[:25]]
    next_pop = [[g.copy() for g in c] for c in elites]

    while len(next_pop) < 300:
        p1, p2 = elites[np.random.randint(len(elites))], elites[np.random.randint(len(elites))]
        child = []
        for g_idx in range(NUM_GENES):
            cx = np.random.randint(1, GENE_LEN)
            gene = p1[g_idx][:cx] + p2[g_idx][cx:]
            for pos in range(GENE_LEN):
                if np.random.rand() < 0.08:
                    gene[pos] = (
                        np.random.choice(list(FUNCTIONS.keys()) + TERMINALS)
                        if pos < HEAD_LEN else np.random.choice(TERMINALS)
                    )
            child.append(gene)
        next_pop.append(child)
    population = next_pop

# ==========================================
# 4. Print Output & Show Graph
# ==========================================
y_pred_test = eval_chromosome(best_chrom, test_data)
test_rmse = np.sqrt(np.mean((y_test - y_pred_test) ** 2))
test_mae = np.mean(np.abs(y_test - y_pred_test))

print("=== GAIN-GEP Time-Series Forecasting Results ===")
print(f"Missing Data Rate : {missing_rate * 100:.0f}%")
print(f"Evolved Equation  : E = {chrom_formula(best_chrom)}")
print(f"Test RMSE         : {test_rmse:.4f} kJ")
print(f"Test MAE          : {test_mae:.4f} kJ")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(t[split:], y_test, 'o-', label='Actual Energy (kJ)', color='#1f77b4', linewidth=2)
axes[0].plot(t[split:], y_pred_test, 's--', label='GAIN-GEP Forecast (kJ)', color='#ff7f0e', linewidth=2)
axes[0].set_title(f'CNC Energy Forecast (20% Missing Data)\nRMSE = {test_rmse:.3f} kJ | MAE = {test_mae:.3f} kJ')
axes[0].set_xlabel('Time Step (Machining Cycle)')
axes[0].set_ylabel('Energy Consumption (kJ)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history_rmse, color='#2ca02c', linewidth=2)
axes[1].set_title('GEP Fitness Convergence Over Generations')
axes[1].set_xlabel('Generation')
axes[1].set_ylabel('Training RMSE (kJ)')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('gain_gep_forecast.png', dpi=150)
plt.show()