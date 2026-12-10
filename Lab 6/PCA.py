
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

# Read grayscale image
path = os.path.join(os.path.dirname(__file__), "image.jpg")
img = cv2.imread(path, 0)

if img is None:
    raise FileNotFoundError("Image not found!")

# Calculate local mean
mean_img = cv2.blur(img, (3, 3))

# Create 2D histogram
h, _, _ = np.histogram2d(
    img.ravel(), mean_img.ravel(),
    bins=256, range=[[0, 256], [0, 256]]
)

# Integral images
def integral(a):
    return np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

def rect(a, x1, y1, x2, y2):
    return a[x2, y2] - a[x1, y2] - a[x2, y1] + a[x1, y1]

H = integral(h)
X = integral(h * np.arange(256)[:, None])
Y = integral(h * np.arange(256)[None, :])

total = h.sum()
gx = (h * np.arange(256)[:, None]).sum() / total
gy = (h * np.arange(256)[None, :]).sum() / total

# 2D Otsu fitness function
def fitness(pos):
    s, t = np.clip(pos.astype(int), 1, 254)

    w0 = rect(H, 0, 0, s+1, t+1) / total
    w1 = rect(H, s+1, t+1, 256, 256) / total

    if w0 == 0 or w1 == 0:
        return -1

    x0 = rect(X, 0, 0, s+1, t+1) / (w0 * total)
    y0 = rect(Y, 0, 0, s+1, t+1) / (w0 * total)

    x1 = rect(X, s+1, t+1, 256, 256) / (w1 * total)
    y1 = rect(Y, s+1, t+1, 256, 256) / (w1 * total)

    return w0*((x0-gx)**2 + (y0-gy)**2) + \
           w1*((x1-gx)**2 + (y1-gy)**2)

# Initialize population
size = 6
population = np.random.randint(30, 220, (size, size, 2))
best = None
best_score = -1
history = []

# Cellular Genetic Algorithm
for iteration in range(30):
    new_population = population.copy()

    for i in range(size):
        for j in range(size):

            neighbours = [
                population[(i+di)%size, (j+dj)%size]
                for di in [-1, 0, 1]
                for dj in [-1, 0, 1]
            ]

            parent = max(neighbours, key=fitness)

            # Crossover and mutation
            child = np.where(
                np.random.rand(2) < 0.5,
                population[i, j], parent
            )

            child = np.clip(
                child + np.random.randint(-10, 11, 2),
                1, 254
            )

            if fitness(child) > fitness(population[i, j]):
                new_population[i, j] = child

    population = new_population

    current = max(population.reshape(-1, 2), key=fitness)

    if fitness(current) > best_score:
        best_score = fitness(current)
        best = current.copy()

    history.append(best_score)

# Segmentation
s, t = best.astype(int)
segmented = ((img > s) & (mean_img > t))

# Final results
white = np.sum(segmented)
black = segmented.size - white

print("\n--- 2D OTSU CELLULAR GA RESULTS ---")
print("Best Threshold 1:", s)
print("Best Threshold 2:", t)
print("Best Fitness:", round(best_score, 3))
print("Total Pixels:", segmented.size)
print("Foreground Pixels:", white)
print("Background Pixels:", black)
print("Iterations:", 30)
print("Segmentation Completed Successfully!")

# Fitness Convergence Graph
# Display original, segmented image and convergence graph
plt.figure(figsize=(12, 4))

# Original image
plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis('off')

# Processed image
plt.subplot(1, 3, 2)
plt.imshow(segmented, cmap='gray')
plt.title("Segmented Image")
plt.axis('off')

# Fitness convergence
plt.subplot(1, 3, 3)
plt.plot(range(1, 31), history, marker='o')
plt.xlabel("Iterations")
plt.ylabel("Best Fitness")
plt.title("Fitness Convergence")
plt.grid()

plt.tight_layout()
plt.show()
