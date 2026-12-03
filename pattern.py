
import numpy as np
import matplotlib.pyplot as plt

# Sample experimental data
iterations = np.array([10, 20, 30, 40, 50, 60])

accuracy = [65, 72, 78, 84, 89, 93]
execution_time = [0.2, 0.4, 0.7, 1.0, 1.4, 1.8]
active_cells = [900, 820, 740, 650, 570, 500]

grid_sizes = [10, 20, 30, 40, 50]
serial_time = [0.2, 0.8, 1.8, 3.2, 5.0]
parallel_time = [0.1, 0.3, 0.6, 1.0, 1.5]

# Create graphs
plt.figure(figsize=(12, 8))

# Graph 1: Accuracy
plt.subplot(2, 2, 1)
plt.plot(iterations, accuracy, marker='o', color='blue')
plt.title("Accuracy vs Iterations")
plt.xlabel("Iterations")
plt.ylabel("Accuracy (%)")
plt.grid()

# Graph 2: Execution Time
plt.subplot(2, 2, 2)
plt.plot(iterations, execution_time, marker='s', color='red')
plt.title("Execution Time vs Iterations")
plt.xlabel("Iterations")
plt.ylabel("Time (seconds)")
plt.grid()

# Graph 3: Active Cells
plt.subplot(2, 2, 3)
plt.bar(iterations, active_cells, color='green')
plt.title("Active Cells vs Iterations")
plt.xlabel("Iterations")
plt.ylabel("Active Cells")

# Graph 4: Serial vs Parallel
plt.subplot(2, 2, 4)
plt.plot(grid_sizes, serial_time,
         marker='o', label='Serial')
plt.plot(grid_sizes, parallel_time,
         marker='s', label='Parallel')
plt.title("Serial vs Parallel Execution")
plt.xlabel("Grid Size")
plt.ylabel("Time (seconds)")
plt.legend()
plt.grid()

plt.tight_layout()
plt.show()
