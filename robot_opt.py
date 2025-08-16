import random
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

# -------------------- CONFIG --------------------
GRID_SIZE = 25
START = (0, 0)
GOAL = (GRID_SIZE-1, GRID_SIZE-1)

# Random obstacles
np.random.seed(42)
OBSTACLES = set()
while len(OBSTACLES) < 60:
    ox, oy = np.random.randint(0, GRID_SIZE, size=2)
    if (ox, oy) not in [START, GOAL]:
        OBSTACLES.add((ox, oy))
OBSTACLES = list(OBSTACLES)

POP_SIZE = 60
MAX_GEN = 60
BASE_MUTATION_RATE = 0.4
PATH_LENGTH = 130
MOVES = [(0,1),(0,-1),(1,0),(-1,0)]  # right, left, down, up

# -------------------- UTILITIES --------------------
def is_valid(cell):
    x, y = cell
    return 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE and cell not in OBSTACLES

def distance(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

# Biased random path toward goal
def random_path():
    path = []
    pos = START
    for _ in range(PATH_LENGTH):
        dx, dy = GOAL[0]-pos[0], GOAL[1]-pos[1]
        options = [m for m in MOVES if (m[0]*dx + m[1]*dy) > 0]
        move = random.choice(options) if options else random.choice(MOVES)
        path.append(move)
        new_pos = (pos[0]+move[0], pos[1]+move[1])
        if is_valid(new_pos):
            pos = new_pos
    return path

def decode_path(path):
    pos = START
    visited = [pos]
    for move in path:
        new_pos = (pos[0]+move[0], pos[1]+move[1])
        if is_valid(new_pos):
            pos = new_pos
        visited.append(pos)
    return visited

# -------------------- FITNESS --------------------
def fitness(path):
    visited = decode_path(path)
    end = visited[-1]
    collisions = sum(1 for c in visited if c in OBSTACLES)
    dist_to_goal = distance(end, GOAL)
    unique_cells = len(set(visited))

    # Reward closer to goal + unique cells, penalize collisions
    score = (GRID_SIZE*2 - dist_to_goal)*10 + unique_cells*2 - collisions*50

    # Moderate bonus if goal reached
    if end == GOAL:
        score += 500

    return max(score, 1)

# -------------------- GA FUNCTIONS --------------------
def selection(pop):
    scores = [fitness(p) for p in pop]
    return random.choices(pop, weights=scores, k=2)

def crossover(p1, p2):
    point = random.randint(1, PATH_LENGTH-2)
    return p1[:point] + p2[point:]

def mutate(path, mutation_rate):
    new_path = []
    pos = START
    for step in path:
        if random.random() < mutation_rate:
            dx, dy = GOAL[0]-pos[0], GOAL[1]-pos[1]
            options = [m for m in MOVES if (m[0]*dx + m[1]*dy) > 0]
            step = random.choice(options) if options and random.random() < 0.7 else random.choice(MOVES)
        new_path.append(step)
        new_pos = (pos[0]+step[0], pos[1]+step[1])
        if is_valid(new_pos):
            pos = new_pos
    return new_path

# -------------------- GA MAIN LOOP --------------------
def genetic_algorithm():
    population = [random_path() for _ in range(POP_SIZE)]
    best_score = float('-inf')
    history = []
    best_paths = []
    stagnant_count = 0
    mutation_rate = BASE_MUTATION_RATE
    elite_count = 3  # Keep top 3 elites

    for gen in range(MAX_GEN):
        # Evaluate all paths
        scores = [fitness(p) for p in population]
        sorted_indices = np.argsort(scores)[::-1]  # descending
        elites = [population[i] for i in sorted_indices[:elite_count]]
        top_score = scores[sorted_indices[0]]
        best_path = elites[0]

        # Stagnation check
        if top_score > best_score:
            best_score = top_score
            stagnant_count = 0
            mutation_rate = BASE_MUTATION_RATE
        else:
            stagnant_count += 1
            if stagnant_count > 3:
                mutation_rate = min(0.8, mutation_rate + 0.1)  # adaptive mutation

        # Print info
        print(f"Gen {gen}: Best fitness = {best_score:.1f} (Mutation={mutation_rate:.2f})")

        # Generate new population
        new_pop = elites.copy()  # preserve top N
        while len(new_pop) < POP_SIZE:
            p1, p2 = selection(population)
            child = crossover(p1, p2)
            child = mutate(child, mutation_rate)
            new_pop.append(child)
        population = new_pop

        history.append(best_score)
        best_paths.append(best_path)

    return best_paths, history

# -------------------- VISUALIZATION --------------------
def animate_evolution(paths, history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    def update(frame):
        ax1.clear()
        ax2.clear()

        visited = decode_path(paths[frame])
        grid = np.zeros((GRID_SIZE, GRID_SIZE))
        for ox, oy in OBSTACLES:
            grid[oy, ox] = -1
        for (x, y) in visited:
            grid[y, x] = 0.5
        sx, sy = START
        gx, gy = GOAL
        grid[sy, sx] = 0.8
        grid[gy, gx] = 1.0

        ax1.set_title(f"Robot Navigation - Generation {frame}")
        ax1.imshow(grid, cmap="coolwarm", origin="lower")

        for rx, ry in visited:
            ax1.scatter(rx, ry, c='lime', s=60, marker='o')
        ax1.scatter(*START, c='blue', s=80, label='Start')
        ax1.scatter(*GOAL, c='red', s=80, label='Goal')
        ax1.legend(loc='upper right')

        ax2.set_title("Fitness over Generations")
        ax2.plot(history[:frame+1], color='blue')
        ax2.set_xlim(0, len(history))
        ax2.set_ylim(0, max(history) * 1.1)

    ani = animation.FuncAnimation(fig, update, frames=len(paths), interval=200, repeat=False)
    plt.show()

# -------------------- RUN --------------------
if __name__ == "__main__":
    best_paths, history = genetic_algorithm()
    animate_evolution(best_paths, history)
