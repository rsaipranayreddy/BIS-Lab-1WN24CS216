
import heapq

def a_star(graph, heuristic, start, goal):

    # Check for invalid start and goal nodes
    if start not in graph:
        print("Invalid start node")
        return

    if goal not in graph:
        print("Goal node does not exist")
        return

    # Initialize priority queue
    pq = [(heuristic[start], start)]

    g = {start: 0}
    parent = {start: None}

    while pq:
        f, current = heapq.heappop(pq)

        # Check if goal is reached
        if current == goal:
            path = []
            node = goal

            while node is not None:
                path.append(node)
                node = parent[node]

            path.reverse()

            print("Path:", path)
            print("Total Cost:", g[goal])
            return

        # Explore neighbouring nodes
        for neighbour, cost in graph[current].items():

            new_cost = g[current] + cost

            if neighbour not in g or new_cost < g[neighbour]:

                g[neighbour] = new_cost
                parent[neighbour] = current

                f_value = new_cost + heuristic[neighbour]

                heapq.heappush(
                    pq, (f_value, neighbour)
                )

    print("No path exists")


# Base Graph for Test Cases 1-5 and 7-8
graph = {
    'A': {'B': 1, 'C': 2, 'H': 7},
    'B': {'D': 4, 'E': 6},
    'C': {'F': 3, 'G': 2},
    'D': {'E': 7},
    'E': {},
    'F': {'H': 1},
    'G': {'H': 2},
    'H': {}
}

heuristic = {
    'A': 5, 'B': 3, 'C': 4, 'D': 2,
    'E': 6, 'F': 3, 'G': 1, 'H': 0
}


# Test Case 1
print("\nTest Case 1 - Find the optimal path")
a_star(graph, heuristic, 'A', 'H')


# Test Case 2
print("\nTest Case 2 - Start node is the goal")
a_star(graph, heuristic, 'A', 'A')


# Test Case 3
print("\nTest Case 3 - Intermediate node")
a_star(graph, heuristic, 'A', 'D')


# Test Case 4
print("\nTest Case 4 - Another branch")
a_star(graph, heuristic, 'A', 'F')


# Test Case 5
print("\nTest Case 5 - Goal node does not exist")
a_star(graph, heuristic, 'A', 'Z')


# Test Case 6 - Disconnected goal node
print("\nTest Case 6 - Disconnected goal")

graph6 = {
    'A': {'B': 2},
    'B': {'A': 2},
    'C': {}
}

heuristic6 = {
    'A': 2,
    'B': 1,
    'C': 0
}

a_star(graph6, heuristic6, 'A', 'C')


# Test Case 7 - Direct path versus alternative path
print("\nTest Case 7 - Direct vs Alternative path")
a_star(graph, heuristic, 'A', 'H')


# Test Case 8 - Invalid start node
print("\nTest Case 8 - Invalid start node")
a_star(graph, heuristic, 'X', 'H')




