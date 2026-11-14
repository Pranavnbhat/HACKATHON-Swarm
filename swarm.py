"""
================================================================================
SWARM CONSTRUCTION — PYGAME 2D EDITOR + 60 FPS PYBULLET 3D + FULL COLLISIONS
================================================================================

COLLISION SYSTEM SUMMARY (FOR YOUR VIVA):
1. WALL-TO-ROBOT COLLISION:
   - The vertical wall is built along `lane = 0` (Y = 0.0 in 3D space).
   - Whenever a ground-level block `(level=0, col)` is placed, the floor cell
     `(col, 0)` becomes permanently solid (`wall_cells`).
   - Robots CANNOT walk through built wall columns! They must route around the
     left/right ends of the wall or walk through open doorway/archway gaps.

2. ROBOT-TO-ROBOT COLLISION (ZERO 60 FPS CLIPPING):
   - In addition to preventing two robots from sharing a cell, `logic_tick()`
     blocks both the *old* cell and *new* cell of every moving robot during a tick.
   - This prevents "tailgating/corner clipping" during the 60 FPS interpolation!

3. PYBULLET 3D COLLISION SHAPES:
   - Placed wall blocks, the floor, and robot chassis now register real 3D
     `p.createCollisionShape(p.GEOM_BOX, ...)` hitboxes inside PyBullet.

INSTALL & RUN:
    py -3.11 -m pip install pybullet pygame matplotlib
    py -3.11 vertical_swarm.py
================================================================================
"""

import json
import math
import random
import time
from collections import deque
from pathlib import Path

try:
    import pygame
except ImportError as exc:
    raise SystemExit("Pygame is not installed. Run: py -3.11 -m pip install pygame") from exc

try:
    import pybullet as p
    import pybullet_data
except ImportError as exc:
    raise SystemExit("PyBullet is not installed. Run: py -3.11 -m pip install pybullet") from exc


# ==============================================================================
# GLOBAL CONFIGURATION CONSTANTS
# ==============================================================================

PRESET_BLUEPRINTS = {
    "Archway Wall": [
        "................",
        "....########....",
        "....###..###....",
        "....###..###....",
        "....###..###....",
        "....###..###....",
    ],
    "Solid Wall": [
        "................",
        "................",
        "....########....",
        "....########....",
        "....########....",
        "....########....",
    ],
    "Twin Towers": [
        "................",
        "...###....###...",
        "...###....###...",
        "...###....###...",
        "...##########...",
        "...##########...",
    ],
}

DEFAULT_ROBOTS = 14          # PS4 requires simulating between 10 and 50 agents
SEED = 42                    # Fixed random seed guarantees reproducible experiments

# Timing Constants
BASE_TICK_SECONDS = 0.22     # Real-world seconds per backend grid decision at 1x speed
RENDER_FPS = 60              # Target frontend framerate (60 frames per second)

# 3D World Dimensions (in meters inside PyBullet)
CELL = 1.25                  # Width and depth of 1 floor grid square (1.25m x 1.25m)
BLOCK_HEIGHT = 0.80          # Vertical height (Z-axis) of 1 placed wall block
BLOCK_WIDTH = 1.14           # Horizontal width (X-axis) of 1 placed wall block
ROBOT_Z = 0.36               # Base elevation (Z-axis) of a robot's chassis above floor

# Construction Site Floor Layout
WALL_LANE_Y = 0              # The wall physically occupies lane 0 (Y = 0.0m)
BUILD_LANE_Y = -1            # Robots stand at lane -1 (in front of the wall) to build
GROUND_LANES = range(-2, 6)  # Walkable floor lanes: -2 and -1 (front), 0 (wall), 1..5 (back)
PICKUP_RADIUS = 1            # Manhattan distance from a depot within which a robot can grab a block


# ##############################################################################
#
#   PART A: FRONTEND (YOUR PART TO STUDY — PYGAME 2D UI & PYBULLET 3D ENGINE)
#
# ##############################################################################

# ==============================================================================
# SECTION 1 (FRONTEND): PYGAME 2D BLUEPRINT EDITOR & LAUNCHER
# ==============================================================================

class BlueprintEditor:
    """
    Interactive 60 FPS Pygame 2D dashboard for designing blueprints and launching PyBullet.
    """

    def __init__(self):
        initial = PRESET_BLUEPRINTS["Archway Wall"]
        self.blueprint = [list(row) for row in initial]
        self.rows = len(self.blueprint)
        self.cols = len(self.blueprint[0])

        self.cell_px = 38
        self.grid_x = 30
        self.grid_y = 100
        self.grid_w = self.cols * self.cell_px
        self.grid_h = self.rows * self.cell_px

        self.win_w = self.grid_x * 2 + self.grid_w
        self.win_h = self.grid_y + self.grid_h + 185

        self.num_robots = DEFAULT_ROBOTS
        self.use_aco = True
        self.status_msg = "Tip: Leave side columns empty so robots can walk around the wall!"
        self.status_color = (159, 179, 200)
        self.result = None

        self.is_painting = False
        self.paint_mode = "#"
        self.dragging_slider = False

    def apply_preset(self, name):
        self.blueprint = [list(row) for row in PRESET_BLUEPRINTS[name]]
        self.status_msg = f"Loaded preset: {name}"
        self.status_color = (98, 176, 232)

    def clear(self):
        self.blueprint = [["." for _ in range(self.cols)] for _ in range(self.rows)]
        self.status_msg = "Cleared blueprint grid."
        self.status_color = (159, 179, 200)

    def save_json(self):
        path = Path("wall_blueprint.json")
        payload = {"grid": ["".join(r) for r in self.blueprint]}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.status_msg = f"Saved blueprint to {path.name}"
        self.status_color = (66, 219, 128)

    def load_json(self):
        path = Path("wall_blueprint.json")
        if not path.exists():
            self.status_msg = "No wall_blueprint.json found in current folder!"
            self.status_color = (242, 100, 100)
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            grid = data["grid"]
            validate_blueprint(grid)
            self.blueprint = [list(r) for r in grid]
            self.status_msg = f"Loaded {path.name} successfully!"
            self.status_color = (66, 219, 128)
        except Exception as exc:
            self.status_msg = f"Load Error: {exc}"
            self.status_color = (242, 100, 100)

    def update_slider_from_mouse(self, mouse_x, slider_rect):
        ratio = (mouse_x - slider_rect.x) / float(slider_rect.width)
        ratio = max(0.0, min(1.0, ratio))
        self.num_robots = int(round(10 + ratio * 40))

    def paint_cell_at_mouse(self, mx, my, start_click=False):
        c = (mx - self.grid_x) // self.cell_px
        r = (my - self.grid_y) // self.cell_px
        if 0 <= r < self.rows and 0 <= c < self.cols:
            if start_click:
                self.paint
