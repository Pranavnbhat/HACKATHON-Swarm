"""
Swarm construction - v6 BACKEND: STIGMERGY MARKERS (no pygame / pybullet here)

Same interface the frontend already uses (Swarm, Robot, validate_blueprint,
logic_tick, inject_failure, built, targets, depots, robots[i].pos ...).

WHAT v6 ADDS
  1. DEPOSIT   When a robot successfully places a block, it marks every cell
               of the trip it just made (pickup -> placement) with a marker.
               Short trips leave stronger marks per cell (ACO-style Q / length).
  2. EVAPORATE Every tick all markers shrink by EVAPORATION; tiny ones vanish.
  3. FOLLOW    Robots route with Dijkstra where a marked cell is CHEAPER to
               enter, so they prefer cells earlier robots used successfully.
               (Before v6, markers only broke BFS ties, i.e. did nothing.)

The marker grid is exposed as `swarm.markers` (dict {(col, lane): strength})
so the 3D frontend can draw it, e.g. as coloured floor tiles.

Test without any GUI:   python swarm_v6.py        (writes v6_markers_demo.png)
"""

import heapq
import math
import random
from collections import deque

# ==============================================================================
# CONFIGURATION
# ==============================================================================
WALL_LANE_Y = 0
BUILD_LANES = (-1, 1)
GROUND_LANES = range(-2, 6)
DEPOT = (0, 4)                 # single-depot mode
PICKUP_RADIUS = 1

# --- stigmergy marker settings (the v6 knobs) --------------------------------
EVAPORATION = 0.96             # markers keep 96% per tick (half-life ~17 ticks)
MARKER_MIN = 0.05              # below this a marker is deleted
MARKER_MAX = 5.0               # cap so one hot cell cannot dominate forever
DEPOSIT_Q = 18.0               # total marker "budget" of one successful trip
MARKER_PULL = 0.25             # cost of entering a cell = 1 / (1 + PULL * marker)
MARKED_THRESHOLD = 0.5         # a cell counts as "marked" for statistics above this


def validate_blueprint(grid):
    """Every '#' block must connect to the ground row (no floating blocks)."""
    if not grid or not grid[0]:
        raise ValueError("Blueprint is empty.")
    height, width = len(grid), len(grid[0])
    blocks = {(r, c) for r in range(height) for c in range(width) if grid[r][c] == "#"}
    if not blocks:
        raise ValueError("Draw at least one block.")
    supported = {(height - 1, c) for c in range(width) if grid[height - 1][c] == "#"}
    queue = deque(supported)
    while queue:
        r, c = queue.popleft()
        for nr, nc in ((r - 1, c), (r, c - 1), (r, c + 1)):
            if (nr, nc) in blocks and (nr, nc) not in supported:
                supported.add((nr, nc))
                queue.append((nr, nc))
    if supported != blocks:
        raise ValueError("Floating blocks detected! Every block must connect to the ground.")


# ==============================================================================
# WORLD HELPERS
# ==============================================================================
def neighbours(cell, width):
    col, lane = cell
    for dc, dl in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nc, nl = col + dc, lane + dl
        if 0 <= nc < width and nl in GROUND_LANES:
            yield (nc, nl)


def dist_from_depot(cell, depot=DEPOT):
    return abs(cell[0] - depot[0]) + abs(cell[1] - depot[1])


def get_wall_obstacles(built, depots):
    """Built ground-level wall blocks and depot pallets cannot be walked through."""
    wall_cells = {(col, WALL_LANE_Y) for (level, col) in built if level == 0}
    return wall_cells | set(depots)


def can_build(target, built):
    """Gravity rule: ground level, or on a built block, or bridging two pillars."""
    if target in built:
        return False
    level, col = target
    if level == 0 or (level - 1, col) in built:
        return True
    left_ok = (level, col - 1) in built and (level - 1, col - 1) in built
    right_ok = (level, col + 1) in built and (level - 1, col + 1) in built
    return left_ok or right_ok


def get_stand_cells(target, robot_pos, blocked):
    col = target[1]
    candidates = {(col, lane) for lane in BUILD_LANES}
    return {c for c in candidates if c not in blocked or c == robot_pos}


# ==============================================================================
# MARKER-AWARE ROUTING (NEW in v6)
# ==============================================================================
def step_cost(cell, markers):
    """Entering a marked cell is cheaper. No markers -> every step costs 1."""
    if not markers:
        return 1.0
    return 1.0 / (1.0 + MARKER_PULL * markers.get(cell, 0.0))


def dijkstra(start, blocked, width, markers=None, goals=None):
    """
    Cheapest-cost search from `start`.  Returns (cost, came_from).
    With `goals`, stops as soon as the cheapest goal is reached.
    With markers=None this is plain shortest-path (all steps cost 1).
    """
    cost = {start: 0.0}
    came_from = {start: None}
    heap = [(0.0, 0, start)]
    counter = 1  # tie-breaker so equal costs pop in insertion order
    done = set()
    while heap:
        c, _, cur = heapq.heappop(heap)
        if cur in done:
            continue
        done.add(cur)
        if goals is not None and cur in goals:
            break
        for n in neighbours(cur, width):
            if n in blocked or n in done:
                continue
            nc = c + step_cost(n, markers)
            if nc < cost.get(n, math.inf) - 1e-12:
                cost[n] = nc
                came_from[n] = cur
                heapq.heappush(heap, (nc, counter, n))
                counter += 1
    return cost, came_from


def build_path(came_from, goal):
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = came_from[cur]
    return path[::-1]


def route_path(start, goals, blocked, width, markers=None):
    """Cheapest path from start to the cheapest reachable goal, or None."""
    if start in goals:
        return [start]
    cost, came_from = dijkstra(start, blocked, width, markers, goals)
    reachable = [g for g in goals if g in cost and g in came_from]
    if not reachable:
        return None
    best = min(reachable, key=lambda g: (cost[g], g))
    return build_path(came_from, best)


def plan_trip(pos, targets, built, blocked, width, markers=None):
    """Pick the buildable target whose standing cell is cheapest to reach."""
    cost, came_from = dijkstra(pos, blocked, width, markers)
    best = None
    for target in sorted(targets):
        if (target[1], WALL_LANE_Y) in blocked and target[0] == 0:
            continue
        if not can_build(target, built):
            continue
        reachable = [c for c in get_stand_cells(target, pos, blocked) if c in cost]
        if not reachable:
            continue
        stand = min(reachable, key=lambda c: (cost[c], c))
        if best is None or cost[stand] < best[0]:
            best = (cost[stand], target, stand)
    if best is None:
        return None
    return best[1], build_path(came_from, best[2])


# ==============================================================================
# ROBOT
# ==============================================================================
class Robot:
    def __init__(self, robot_id, pos):
        self.robot_id = robot_id
        self.pos = pos
        self.previous_pos = pos
        self.yaw = 0.0
        self.previous_yaw = 0.0
        self.carrying = False
        self.target = None
        self.placing_target = None
        self.failed = False
        self.trail = []          # cells walked since pickup (used for deposits)


def step_to(robot, next_cell, swarm_stats=None, markers=None):
    dc = next_cell[0] - robot.pos[0]
    dl = next_cell[1] - robot.pos[1]
    if dc or dl:
        robot.yaw = math.atan2(dl, dc)
    robot.pos = next_cell
    if robot.carrying:
        robot.trail.append(next_cell)
    if swarm_stats is not None and robot.carrying:
        swarm_stats["carry_steps"] += 1
        if markers and markers.get(next_cell, 0.0) >= MARKED_THRESHOLD:
            swarm_stats["marked_carry_steps"] += 1


def wiggle(robot, blocked, width, rng, stats=None):
    free = [n for n in neighbours(robot.pos, width) if n not in blocked]
    if free and rng.random() < 0.5:
        step_to(robot, rng.choice(free), stats)


def deposit_trail(robot, markers):
    """Successful trip -> mark its cells. Short trips mark each cell more."""
    cells = list(dict.fromkeys(robot.trail))   # unique, order kept
    if not cells:
        return 0
    amount = DEPOSIT_Q / len(cells)
    for cell in cells:
        markers[cell] = min(MARKER_MAX, markers.get(cell, 0.0) + amount)
    return len(cells)


def robot_step(robot, targets, built, robots, pickup_zone, depots, width, rng,
               markers=None, stats=None):
    """ONE action for ONE robot. `markers` is None when markers are disabled."""
    if robot.failed:
        return
    if robot.placing_target is not None:
        robot.placing_target = None
        robot.carrying = False
        robot.target = None
        return

    others = {r.pos for r in robots if r is not robot}
    blocked = get_wall_obstacles(built, depots) | others

    # --- empty-handed: go to the pickup zone ---------------------------------
    if not robot.carrying:
        if robot.pos in pickup_zone:
            robot.carrying = True
            robot.target = None
            robot.trail = [robot.pos]
            return
        goals = {c for c in pickup_zone if c not in blocked}
        path = route_path(robot.pos, goals, blocked, width, markers)
        if path is not None and len(path) > 1:
            step_to(robot, path[1], stats, markers)
        else:
            wiggle(robot, blocked, width, rng, stats)
        return

    # --- carrying: choose / validate target ----------------------------------
    if robot.target is not None and not can_build(robot.target, built):
        robot.target = None
    if robot.target is None:
        trip = plan_trip(robot.pos, targets, built, blocked, width, markers)
        if trip is None:
            wiggle(robot, blocked, width, rng, stats)
            return
        robot.target = trip[0]

    stand_cells = get_stand_cells(robot.target, robot.pos, blocked)
    path = route_path(robot.pos, stand_cells, blocked, width, markers)
    if path is None:
        wiggle(robot, blocked, width, rng, stats)
    elif len(path) == 1:
        if (robot.target[1], WALL_LANE_Y) in others:
            return
        if can_build(robot.target, built):
            robot.yaw = math.pi / 2 if robot.pos[1] < WALL_LANE_Y else -math.pi / 2
            robot.placing_target = robot.target
            built.add(robot.target)
            if markers is not None:
                n = deposit_trail(robot, markers)
                if stats is not None and n:
                    stats["deposits"] += 1
            robot.trail = []
    else:
        step_to(robot, path[1], stats, markers)


# ==============================================================================
# SWARM
# ==============================================================================
class Swarm:
    """
    use_aco      : legacy switch used by the frontend. True = dual depot + markers.
    dual_depot   : override depot count only (None -> follows use_aco).
    use_markers  : override markers only    (None -> follows use_aco).
    Splitting them lets experiments tell "second depot" from "markers".
    """

    def __init__(self, blueprint, robot_count, seed, use_aco=True,
                 dual_depot=None, use_markers=None):
        self.blueprint = blueprint
        self.height = len(blueprint)
        self.width = len(blueprint[0])
        self.rng = random.Random(seed)
        self.use_aco = use_aco
        self.dual_depot = use_aco if dual_depot is None else dual_depot
        self.use_markers = use_aco if use_markers is None else use_markers

        self.depots = [(1, 4), (self.width - 2, 4)] if self.dual_depot else [DEPOT]
        self.targets = {
            (self.height - 1 - r, c)
            for r, row in enumerate(blueprint)
            for c, ch in enumerate(row)
            if ch == "#"
        }
        self.pickup_zone = {
            (c, l)
            for c in range(self.width)
            for l in GROUND_LANES
            if (c, l) not in self.depots
            and l != WALL_LANE_Y
            and any(dist_from_depot((c, l), d) <= PICKUP_RADIUS for d in self.depots)
        }
        cells = sorted(
            [(c, l) for c in range(self.width) for l in GROUND_LANES
             if (c, l) not in self.depots and l != WALL_LANE_Y],
            key=lambda cell: (min(dist_from_depot(cell, d) for d in self.depots),
                              cell[1], cell[0]),
        )
        self.robots = [Robot(i, cells[i % len(cells)]) for i in range(robot_count)]
        self.built = set()
        self.markers = {} if self.use_markers else None
        self.pheromones = self.markers            # alias: old frontend name
        self.stats = {"carry_steps": 0, "marked_carry_steps": 0, "deposits": 0}
        self.tick = 0
        self.finished = False

    def logic_tick(self):
        for r in self.robots:
            r.previous_pos = r.pos
            r.previous_yaw = r.yaw

        order = self.robots[:]
        self.rng.shuffle(order)
        for robot in order:
            robot_step(robot, self.targets, self.built, self.robots,
                       self.pickup_zone, self.depots, self.width, self.rng,
                       self.markers, self.stats)

        if self.markers is not None:           # EVAPORATION
            for cell in list(self.markers):
                self.markers[cell] *= EVAPORATION
                if self.markers[cell] < MARKER_MIN:
                    del self.markers[cell]

        self.tick += 1
        self.finished = (len(self.built) == len(self.targets)) and all(
            r.placing_target is None for r in self.robots)

    def marker_grid(self):
        """Copy of the marker field for the frontend: {(col, lane): 0..MARKER_MAX}."""
        return dict(self.markers) if self.markers else {}

    def inject_failure(self):
        active = [r for r in self.robots if not r.failed]
        if len(active) <= 1:
            return None
        victim = self.rng.choice(active)
        victim.failed = True
        victim.carrying = False
        victim.placing_target = None
        victim.target = None
        return victim


# ==============================================================================
# HEADLESS DEMO: proves markers appear, evaporate and influence movement
# ==============================================================================
def _demo(filename="v6_markers_demo.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    blueprint = [
        "................",
        "....########....",
        "....###..###....",
        "....###..###....",
        "....###..###....",
        "....###..###....",
    ]
    sw = Swarm(blueprint, 12, seed=42, use_aco=True)
    lanes = list(GROUND_LANES)
    snaps = {}
    want = {6, 20, 40}
    while not sw.finished and sw.tick < 3000:
        sw.logic_tick()
        if sw.tick in want:
            snaps[sw.tick] = (dict(sw.markers), set(sw.built), [r.pos for r in sw.robots])
    done_tick = sw.tick
    snaps[done_tick] = (dict(sw.markers), set(sw.built), [r.pos for r in sw.robots])
    for _ in range(60):                      # no more deposits: watch them fade
        sw.logic_tick()
    snaps[done_tick + 60] = (dict(sw.markers), set(sw.built), [r.pos for r in sw.robots])

    ticks = sorted(snaps)
    fig, axes = plt.subplots(len(ticks), 1, figsize=(9, 2.4 * len(ticks)), constrained_layout=True)
    for ax, t in zip(np.atleast_1d(axes), ticks):
        markers, built, rpos = snaps[t]
        grid = np.zeros((len(lanes), sw.width))
        for (c, l), v in markers.items():
            grid[lanes.index(l), c] = v
        im = ax.imshow(grid, cmap="YlOrRd", vmin=0, vmax=MARKER_MAX, origin="lower",
                       extent=(-0.5, sw.width - 0.5, lanes[0] - 0.5, lanes[-1] + 0.5))
        for (lv, c) in built:
            if lv == 0:
                ax.add_patch(plt.Rectangle((c - 0.5, -0.5), 1, 1, color="#444"))
        ax.scatter([p[0] for p in rpos], [p[1] for p in rpos], s=18, c="#1a4a8a", zorder=3)
        for d in sw.depots:
            ax.scatter(*d, marker="s", s=60, c="#118855", zorder=3)
        ax.set_title(f"tick {t}: {len(built)}/{len(sw.targets)} blocks, "
                     f"{len(markers)} marked cells, peak {max(markers.values(), default=0):.2f}",
                     fontsize=9)
        ax.set_yticks(lanes)
        ax.set_xticks(range(sw.width))
        ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=list(np.atleast_1d(axes)), label="marker strength", shrink=0.6)
    fig.savefig(filename, dpi=90, bbox_inches="tight")
    print(f"saved {filename} (finished at tick {done_tick})")


if __name__ == "__main__":
    _demo()
