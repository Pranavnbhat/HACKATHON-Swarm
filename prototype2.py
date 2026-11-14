"""
Swarm construction - PROTOTYPE 2
Several robots build the parallelogram at the same time. The simulation
now runs in TICKS: every tick, each robot takes exactly one small action.

Run:  python swarm_prototype_v2.py
Needs: pip install matplotlib numpy pillow
"""
import random
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap

# ---------------------------------------------------------------
# PART 1: BLUEPRINT AND WORLD (same as prototype 1)
# ---------------------------------------------------------------
BLUEPRINT = [
    "..............",
    "..............",
    "......#######.",
    ".....#######..",
    "....#######...",
    "...#######....",
    "..............",
    "..............",
]
DEPOT = (7, 0)
PICKUP_RADIUS = 1  # a robot within this distance of the depot can pick up a block

ROWS, COLS = len(BLUEPRINT), len(BLUEPRINT[0])
TARGETS = {
    (r, c)
    for r, row in enumerate(BLUEPRINT)
    for c, ch in enumerate(row)
    if ch == "#"
}


def neighbours(cell):
    r, c = cell
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS:
            yield (nr, nc)


def dist_from_depot(cell):
    return abs(cell[0] - DEPOT[0]) + abs(cell[1] - DEPOT[1])


# NEW: the pickup zone is every cell close enough to the depot.
PICKUP_ZONE = {
    (r, c)
    for r in range(ROWS)
    for c in range(COLS)
    if dist_from_depot((r, c)) <= PICKUP_RADIUS
}


# ---------------------------------------------------------------
# PART 2: THE ORDERING RULE (unchanged)
# ---------------------------------------------------------------
def can_build(cell, built):
    if cell in built:
        return False
    for n in neighbours(cell):
        farther = dist_from_depot(n) > dist_from_depot(cell)
        if n in TARGETS and n not in built and farther:
            return False
    return True


# ---------------------------------------------------------------
# PART 3: MOVEMENT (BFS, now aware of other robots)
# Other robots are obstacles too, so `blocked` = blocks + robots.
# ---------------------------------------------------------------
def bfs_path(start, goals, blocked):
    queue = deque([start])
    came_from = {start: None}
    while queue:
        cur = queue.popleft()
        if cur in goals:
            path = []
            while cur is not None:
                path.append(cur)
                cur = came_from[cur]
            return path[::-1]
        for n in neighbours(cur):
            if n not in blocked and n not in came_from:
                came_from[n] = cur
                queue.append(n)
    return None


def plan_trip(pos, built, others):
    """Choose the closest allowed target. `others` = cells other robots stand on."""
    blocked = built | others
    best = None
    for target in TARGETS:
        if target in others or not can_build(target, built):
            continue  # someone is standing there, or the rule says not yet
        stand_cells = {n for n in neighbours(target) if n not in blocked}
        path = bfs_path(pos, stand_cells, blocked)
        if path is not None and (best is None or len(path) < len(best[1])):
            best = (target, path)
    return best


# ---------------------------------------------------------------
# PART 4: THE ROBOT (NEW)
# Each robot remembers only its own position, whether it carries a
# block, and the cell it is currently heading for.
# ---------------------------------------------------------------
class Robot:
    def __init__(self, pos):
        self.pos = pos
        self.carrying = False
        self.target = None


def wiggle(robot, built, others, rng):
    """Stuck or blocked? Half the time, step to a random free neighbour."""
    free = [n for n in neighbours(robot.pos) if n not in built and n not in others]
    if free and rng.random() < 0.5:
        robot.pos = rng.choice(free)


def robot_step(robot, built, robots, rng):
    """ONE action for ONE robot: move one cell, pick up, place, or wait."""
    others = {r.pos for r in robots if r is not robot}
    blocked = built | others

    # --- Empty-handed: get to the pickup zone and grab a block -------
    if not robot.carrying:
        if robot.pos in PICKUP_ZONE:
            robot.carrying = True
            robot.target = None
            return
        goals = {c for c in PICKUP_ZONE if c not in others}
        path = bfs_path(robot.pos, goals, blocked)
        if path is not None and len(path) > 1:
            robot.pos = path[1]
        else:
            wiggle(robot, built, others, rng)
        return

    # --- Carrying: make sure the target is still valid ---------------
    if robot.target is not None and not can_build(robot.target, built):
        robot.target = None  # someone else built it, or it's not allowed now
    if robot.target is None:
        trip = plan_trip(robot.pos, built, others)
        if trip is None:
            wiggle(robot, built, others, rng)  # nothing to build right now
            return
        robot.target = trip[0]

    # --- Walk toward a cell next to the target, then place -----------
    stand_cells = {n for n in neighbours(robot.target) if n not in blocked}
    path = bfs_path(robot.pos, stand_cells, blocked)
    if path is None:
        wiggle(robot, built, others, rng)
    elif len(path) == 1:  # already in position
        if robot.target in others:
            return  # a robot is standing on the target, wait
        built.add(robot.target)
        robot.carrying = False
        robot.target = None
    else:
        robot.pos = path[1]


# ---------------------------------------------------------------
# PART 5: THE SIMULATION (now a loop of ticks)
# ---------------------------------------------------------------
def simulate(n_robots, seed=0, record=True):
    rng = random.Random(seed)  # fixed seed = reproducible run
    cells = sorted(
        ((r, c) for r in range(ROWS) for c in range(COLS)),
        key=lambda cell: (dist_from_depot(cell), cell),
    )
    robots = [Robot(cell) for cell in cells[:n_robots]]  # spawn near the depot
    built = set()

    def snapshot():
        return (set(built), [(r.pos, r.carrying) for r in robots])

    frames = [snapshot()] if record else []
    tick, last_progress, last_count = 0, 0, 0

    while len(built) < len(TARGETS):
        order = robots[:]
        rng.shuffle(order)  # random turn order each tick, so nobody is favoured
        for robot in order:
            robot_step(robot, built, robots, rng)
        tick += 1
        if record:
            frames.append(snapshot())

        if len(built) != last_count:
            last_count, last_progress = len(built), tick
        elif tick - last_progress > 2000:
            raise RuntimeError("No progress for 2000 ticks - the swarm is stuck!")

    return tick, frames


# ---------------------------------------------------------------
# PART 6: DRAWING
# ---------------------------------------------------------------
COLOURS = ListedColormap([
    "#f4f1ea", "#d6cdb8", "#2b6cb0", "#38a169", "#ed8936", "#e53e3e",
])


def to_grid(built, robots):
    g = np.zeros((ROWS, COLS))
    for r, c in TARGETS:
        g[r, c] = 1
    for r, c in built:
        g[r, c] = 2
    g[DEPOT] = 3
    for pos, carrying in robots:
        g[pos] = 5 if carrying else 4
    return g


def save_gif(frames, filename="build_v2.gif", every=2):
    shown = frames[::every] + [frames[-1]] * 15
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.set_xticks(np.arange(-0.5, COLS, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, ROWS, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    image = ax.imshow(to_grid(*shown[0]), cmap=COLOURS, vmin=0, vmax=5)

    def update(i):
        built, robots = shown[i]
        image.set_data(to_grid(built, robots))
        ax.set_title(f"Blocks placed: {len(built)} / {len(TARGETS)}")
        return (image,)

    FuncAnimation(fig, update, frames=len(shown)).save(
        filename, writer=PillowWriter(fps=20), dpi=70
    )
    plt.close(fig)


# ---------------------------------------------------------------
# PART 7: A FIRST MINI-EXPERIMENT, THEN THE GIF
# Same blueprint, different robot counts, averaged over 20 seeds.
# ---------------------------------------------------------------
if __name__ == "__main__":
    SEEDS = range(20)
    print("robots | average ticks to finish")
    for n in (1, 2, 3, 5):
        results = [simulate(n, seed, record=False)[0] for seed in SEEDS]
        print(f"{n:>6} | {sum(results) / len(results):.0f}")

    ticks, frames = simulate(3, seed=0)
    assert frames[-1][0] == TARGETS, "Built structure does not match the blueprint!"
    print(f"\n3 robots, seed 0: finished in {ticks} ticks, structure matches blueprint.")
    save_gif(frames)
    print("Saved build_v2.gif")