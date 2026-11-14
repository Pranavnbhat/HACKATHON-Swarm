"""
Swarm construction - PROTOTYPE 1
One robot builds a parallelogram from a blueprint, following a local
ordering rule. Saves the build as build.gif.

Run:  python swarm_prototype.py
Needs: pip install matplotlib numpy pillow
"""
from collections import deque

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap

# ---------------------------------------------------------------
# PART 1: THE BLUEPRINT
# '#' = a cell that must end up holding a block. '.' = must stay empty.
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
DEPOT = (7, 0)  # (row, col) where robots pick up blocks

ROWS, COLS = len(BLUEPRINT), len(BLUEPRINT[0])
TARGETS = {
    (r, c)
    for r, row in enumerate(BLUEPRINT)
    for c, ch in enumerate(row)
    if ch == "#"
}


# ---------------------------------------------------------------
# PART 2: HELPER FUNCTIONS (the robot's "senses")
# ---------------------------------------------------------------
def neighbours(cell):
    """The up/down/left/right cells that exist on the grid."""
    r, c = cell
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS:
            yield (nr, nc)


def dist_from_depot(cell):
    """Walking distance to the depot on an empty grid."""
    return abs(cell[0] - DEPOT[0]) + abs(cell[1] - DEPOT[1])


# ---------------------------------------------------------------
# PART 3: THE ORDERING RULE (the important part)
# A cell may be built only if every blueprint neighbour that is
# FARTHER from the depot is already built. So the structure grows
# from the far end back toward the depot, and the robot never
# walls itself off from cells it still has to reach.
# It only looks at the cell's 4 neighbours: a local rule.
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
# PART 4: MOVEMENT
# Breadth-first search finds the shortest walk. Built blocks are
# walls the robot cannot step through. (Later, ACO replaces this.)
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
    return None  # no route exists


def plan_trip(pos, built):
    """Pick the closest buildable cell; return (target, path to stand next to it)."""
    best = None
    for target in TARGETS:
        if not can_build(target, built):
            continue
        stand_cells = {n for n in neighbours(target) if n not in built}
        path = bfs_path(pos, stand_cells, built)
        if path is not None and (best is None or len(path) < len(best[1])):
            best = (target, path)
    return best


# ---------------------------------------------------------------
# PART 5: THE SIMULATION
# The robot's loop: pick up -> walk -> place -> walk back.
# We record a snapshot after every step to animate later.
# ---------------------------------------------------------------
def simulate():
    built = set()
    pos = DEPOT
    frames = [(set(built), pos, False)]  # (blocks, robot position, carrying?)

    while len(built) < len(TARGETS):
        trip = plan_trip(pos, built)
        if trip is None:
            raise RuntimeError("Robot is stuck - the ordering rule failed!")
        target, path = trip

        for step in path[1:]:  # walk to the site, carrying a block
            pos = step
            frames.append((set(built), pos, True))

        built.add(target)  # place the block
        frames.append((set(built), pos, False))

        back = bfs_path(pos, {DEPOT}, built)  # walk back to the depot
        for step in back[1:]:
            pos = step
            frames.append((set(built), pos, False))

    return frames


# ---------------------------------------------------------------
# PART 6: DRAWING
# Turn each snapshot into a grid of colour codes, then animate.
# ---------------------------------------------------------------
COLOURS = ListedColormap([
    "#f4f1ea",  # 0 empty floor
    "#d6cdb8",  # 1 target cell, not built yet
    "#2b6cb0",  # 2 built block
    "#38a169",  # 3 depot
    "#ed8936",  # 4 robot, empty-handed
    "#e53e3e",  # 5 robot, carrying a block
])


def to_grid(built, pos, carrying):
    g = np.zeros((ROWS, COLS))
    for r, c in TARGETS:
        g[r, c] = 1
    for r, c in built:
        g[r, c] = 2
    g[DEPOT] = 3
    g[pos] = 5 if carrying else 4
    return g


def save_gif(frames, filename="build.gif", every=2):
    shown = frames[::every] + [frames[-1]] * 15  # hold the last frame
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.set_xticks(np.arange(-0.5, COLS, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, ROWS, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    image = ax.imshow(to_grid(*shown[0]), cmap=COLOURS, vmin=0, vmax=5)

    def update(i):
        built, pos, carrying = shown[i]
        image.set_data(to_grid(built, pos, carrying))
        ax.set_title(f"Blocks placed: {len(built)} / {len(TARGETS)}")
        return (image,)

    FuncAnimation(fig, update, frames=len(shown)).save(
        filename, writer=PillowWriter(fps=20), dpi=70
    )
    plt.close(fig)


# ---------------------------------------------------------------
# PART 7: RUN IT AND CHECK THE RESULT
# ---------------------------------------------------------------
if __name__ == "__main__":
    frames = simulate()
    final_built = frames[-1][0]
    assert final_built == TARGETS, "Built structure does not match the blueprint!"
    print(f"Done in {len(frames) - 1} steps. Structure matches the blueprint exactly.")
    save_gif(frames)
    print("Saved build.gif")