import random
import matplotlib.pyplot as plt

jobs = [[3, 2, 2], [2, 4, 3], [4, 3, 1]]
n = len(jobs)
m = 3

schedule = []
machine_time = [0] * m
job_time = [0] * n

for j in range(n):
    for machine in range(m):
        start = max(job_time[j], machine_time[machine])
        finish = start + jobs[j][machine]

        schedule.append((j, machine, start, finish))
        job_time[j] = finish
        machine_time[machine] = finish

print("Job Schedule:")
for j, machine, start, finish in schedule:
    print(f"Job {j+1}, Machine {machine+1}: {start}-{finish}")

for j, machine, start, finish in schedule:
    plt.barh(machine, finish-start, left=start,
             edgecolor="black")
    plt.text((start+finish)/2, machine, f"J{j+1}",
             ha="center", va="center")

plt.yticks(range(m), ["Machine 1", "Machine 2", "Machine 3"])
plt.xlabel("Time")
plt.ylabel("Machines")
plt.title("Job Scheduling Gantt Chart")
plt.grid(axis="x")
plt.tight_layout()
plt.show()