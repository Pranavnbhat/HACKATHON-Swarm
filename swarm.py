"""
================================================================================
SWARM CONSTRUCTION — PYGAME 2D EDITOR + 60 FPS PYBULLET 3D + PROTOTYPE 2 BACKEND
================================================================================

ARCHITECTURE OVERVIEW (FOR YOUR PRESENTATION / VIVA):
  - PART A (YOUR FRONTEND):
      * SECTION 1: Pygame 2D Blueprint Editor & Launcher UI
      * SECTION 2: PyBullet 3D Renderer, Camera Controller & 60 FPS Interpolator
  - PART B (TEAMMATE'S BACKEND — PROTOTYPE 2):
      * SECTION 3: Exact functions from `prototype2.py` (`neighbours`,
        `dist_from_depot`, `can_build`, `bfs_path`, `plan_trip`, `wiggle`,
        `robot_step`) adapted to place blocks on the vertical wall plane, with
        an optional toggle for PS4 Ant Colony Optimization (ACO) pheromones.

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
        "....########....",
        "....########....",
    ],
    "Solid Wall": [
        "................",
        "................",
        "....########....",
        "....########....",
        "....########....",
        "....########....",
    ],
    "Pyramid": [
        "................",
        ".......##.......",
        "......####......",
        ".....######.....",
        "....########....",
        "...##########...",
    ],
}

DEFAULT_ROBOTS = 12          # PS4 requires 10–50 agents (adjustable via slider)
SEED = 42                    # Fixed seed for reproducible runs (same as prototype2.py)

# Frontend Timing Constants
BASE_TICK_SECONDS = 0.22     # Seconds per discrete grid step at 1x speed
RENDER_FPS = 60              # Locked 60 FPS visual interpolation rate

# 3D World Dimensions (in meters inside PyBullet)
CELL = 1.25                  # Width/depth of 1 floor grid cell (1.25m x 1.25m)
BLOCK_HEIGHT = 0.80          # Vertical height (Z-axis) of 1 wall block
BLOCK_WIDTH = 1.14           # Horizontal width (X-axis) of 1 wall block
ROBOT_Z = 0.36               # Base height of robot body above the ground

# Grid Layout Constants (Matching Prototype 2 + Vertical Wall)
DEPOT = (0, 4)               # (col, lane) material depot location
PICKUP_RADIUS = 1            # Distance from depot where robots can pick up blocks
BUILD_LANE_Y = -1            # Y-lane directly in front of the vertical wall (Y = 0)
GROUND_LANES = range(-1, 6)  # Walkable floor lanes: -1 (front) to 5 (back)


# ##############################################################################
#
#   PART A: FRONTEND (YOUR PART TO STUDY — PYGAME 2D UI & PYBULLET 3D ENGINE)
#
# ##############################################################################

# ==============================================================================
# SECTION 1 (FRONTEND): PYGAME 2D BLUEPRINT EDITOR & LAUNCHER
#
# HOW PYGAME WORKS:
# 1. `pygame.display.set_mode((width, height))` creates the 2D window surface.
# 2. Inside the `while running:` loop (running 60 times/sec):
#    - `pygame.event.get()` reads mouse clicks (`MOUSEBUTTONDOWN`), mouse drags
#      (`MOUSEMOTION`), and window close (`QUIT`).
#    - `pygame.Rect(x, y, w, h)` defines rectangular hitboxes for every button,
#      grid cell, and slider. Calling `rect.collidepoint(mx, my)` checks if the
#      user's mouse `(mx, my)` is inside that button!
#    - `pygame.draw.rect()` and `screen.blit()` draw the UI shapes and text,
#      and `pygame.display.flip()` refreshes the monitor.
# ==============================================================================

class BlueprintEditor:
    """
    60 FPS Pygame 2D Frontend Editor.
    Allows drawing blueprints, selecting presets, adjusting robot count (3–50),
    toggling strict Prototype 2 mode vs. ACO mode, and launching PyBullet 3D.
    """

    def __init__(self):
        initial = PRESET_BLUEPRINTS["Archway Wall"]
        self.blueprint = [list(row) for row in initial]
        self.rows = len(self.blueprint)
        self.cols = len(self.blueprint[0])

        # Pixel sizing for the 2D grid
        self.cell_px = 38
        self.grid_x = 30
        self.grid_y = 100
        self.grid_w = self.cols * self.cell_px
        self.grid_h = self.rows * self.cell_px

        self.win_w = self.grid_x * 2 + self.grid_w
        self.win_h = self.grid_y + self.grid_h + 185

        self.num_robots = DEFAULT_ROBOTS
        self.use_aco = True
        self.status_msg = "Click & drag to draw blocks. Bottom row is the ground foundation."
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
        self.status_msg = f"Saved to {path.name}"
        self.status_color = (66, 219, 128)

    def load_json(self):
        path = Path("wall_blueprint.json")
        if not path.exists():
            self.status_msg = "No wall_blueprint.json found in current directory!"
            self.status_color = (242, 100, 100)
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            grid = data["grid"]
            validate_blueprint(grid)
            self.blueprint = [list(r) for r in grid]
            self.status_msg = f"Loaded {path.name}!"
            self.status_color = (66, 219, 128)
        except Exception as exc:
            self.status_msg = f"Load Error: {exc}"
            self.status_color = (242, 100, 100)

    def update_slider_from_mouse(self, mouse_x, slider_rect):
        """Maps mouse X coordinate along `slider_rect` to robot count (3 to 50)."""
        ratio = (mouse_x - slider_rect.x) / float(slider_rect.width)
        ratio = max(0.0, min(1.0, ratio))
        self.num_robots = int(round(3 + ratio * 47))

    def paint_cell_at_mouse(self, mx, my, start_click=False):
        """Converts pixel `(mx, my)` to grid `(row, col)` and toggles '#' / '.'."""
        c = (mx - self.grid_x) // self.cell_px
        r = (my - self.grid_y) // self.cell_px
        if 0 <= r < self.rows and 0 <= c < self.cols:
            if start_click:
                self.paint_mode = "." if self.blueprint[r][c] == "#" else "#"
            self.blueprint[r][c] = self.paint_mode

    def run(self):
        """Runs the interactive Pygame event & render loop at 60 FPS."""
        pygame.init()
        screen = pygame.display.set_mode((self.win_w, self.win_h))
        pygame.display.set_caption("Swarm Construction — Pygame Blueprint Editor")
        clock = pygame.time.Clock()

        font_title = pygame.font.SysFont("segoeui", 20, bold=True)
        font_ui = pygame.font.SysFont("segoeui", 14, bold=True)
        font_small = pygame.font.SysFont("segoeui", 13)

        # Top right action buttons: Save, Load, Clear
        top_buttons = []
        bx = self.win_w - 30
        for label, action in [("Save", self.save_json), ("Load", self.load_json), ("Clear", self.clear)]:
            rect = pygame.Rect(bx - 64, 16, 64, 30)
            top_buttons.append((label, rect, action, (36, 52, 68)))
            bx -= 70

        # Preset template buttons
        preset_buttons = []
        px = 95
        for name in PRESET_BLUEPRINTS:
            w = len(name) * 8 + 24
            rect = pygame.Rect(px, 58, w, 28)
            preset_buttons.append((name, rect))
            px += w + 8

        # Slider and Mode Toggle Hitboxes
        ctrl_y = self.grid_y + self.grid_h + 18
        slider_rect = pygame.Rect(self.grid_x + 145, ctrl_y + 10, 175, 10)
        aco_rect = pygame.Rect(self.win_w - 275, ctrl_y + 3, 245, 26)

        # Bottom Launch & Benchmark Buttons
        btn_y = ctrl_y + 52
        bench_rect = pygame.Rect(self.grid_x, btn_y, 240, 42)
        launch_rect = pygame.Rect(self.win_w - self.grid_x - 270, btn_y, 270, 42)

        running = True
        while running:
            mx, my = pygame.mouse.get_pos()

            # --- 1. EVENT HANDLING ---
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    grid_rect = pygame.Rect(self.grid_x, self.grid_y, self.grid_w, self.grid_h)
                    if grid_rect.collidepoint(mx, my):
                        self.is_painting = True
                        self.paint_cell_at_mouse(mx, my, start_click=True)

                    for _, rect, action, _ in top_buttons:
                        if rect.collidepoint(mx, my):
                            action()

                    for name, rect in preset_buttons:
                        if rect.collidepoint(mx, my):
                            self.apply_preset(name)

                    if slider_rect.inflate(16, 20).collidepoint(mx, my):
                        self.dragging_slider = True
                        self.update_slider_from_mouse(mx, slider_rect)

                    if aco_rect.collidepoint(mx, my):
                        self.use_aco = not self.use_aco

                    if bench_rect.collidepoint(mx, my):
                        grid_str = ["".join(r) for r in self.blueprint]
                        try:
                            validate_blueprint(grid_str)
                            self.status_msg = "Running headless benchmark experiments..."
                            self.status_color = (98, 176, 232)
                            pygame.display.flip()
                            generate_ps4_charts(grid_str)
                            self.status_msg = "Completed PS4 Benchmark Charts!"
                            self.status_color = (66, 219, 128)
                        except ValueError as exc:
                            self.status_msg = f"Invalid Blueprint: {exc}"
                            self.status_color = (242, 100, 100)

                    if launch_rect.collidepoint(mx, my):
                        grid_str = ["".join(r) for r in self.blueprint]
                        try:
                            validate_blueprint(grid_str)
                            self.result = (grid_str, self.num_robots, self.use_aco)
                            running = False
                        except ValueError as exc:
                            self.status_msg = f"Validation Error: {exc}"
                            self.status_color = (242, 100, 100)

                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    self.is_painting = False
                    self.dragging_slider = False

                elif event.type == pygame.MOUSEMOTION:
                    if self.is_painting:
                        self.paint_cell_at_mouse(mx, my, start_click=False)
                    if self.dragging_slider:
                        self.update_slider_from_mouse(mx, slider_rect)

            # --- 2. RENDERING ---
            screen.fill((18, 24, 31))

            screen.blit(font_title.render("Swarm Construction — Blueprint Designer", True, (240, 244, 248)), (self.grid_x, 16))
            screen.blit(font_small.render("Presets:", True, (159, 179, 200)), (self.grid_x, 63))

            for label, rect, _, base_col in top_buttons:
                col = tuple(min(255, c + 20) for c in base_col) if rect.collidepoint(mx, my) else base_col
                pygame.draw.rect(screen, col, rect, border_radius=5)
                txt = font_small.render(label, True, (220, 230, 240))
                screen.blit(txt, txt.get_rect(center=rect.center))

            for name, rect in preset_buttons:
                col = (38, 58, 78) if rect.collidepoint(mx, my) else (26, 38, 52)
                pygame.draw.rect(screen, col, rect, border_radius=5)
                txt = font_small.render(name, True, (98, 176, 232))
                screen.blit(txt, txt.get_rect(center=rect.center))

            # Draw 2D Grid
            for r in range(self.rows):
                for c in range(self.cols):
                    rx = self.grid_x + c * self.cell_px
                    ry = self.grid_y + r * self.cell_px
                    cell_rect = pygame.Rect(rx, ry, self.cell_px, self.cell_px)

                    if self.blueprint[r][c] == "#":
                        pygame.draw.rect(screen, (217, 155, 82), cell_rect)
                        pygame.draw.rect(screen, (250, 227, 198), cell_rect.inflate(-8, -8), width=1)
                    else:
                        bg = (34, 48, 62) if cell_rect.collidepoint(mx, my) else (24, 34, 44)
                        pygame.draw.rect(screen, bg, cell_rect)
                    pygame.draw.rect(screen, (40, 55, 71), cell_rect, width=1)

            # Draw Robot Count Slider
            lbl_swarm = font_ui.render(f"Robots: {self.num_robots:2d}", True, (217, 226, 236))
            screen.blit(lbl_swarm, (self.grid_x, ctrl_y + 4))
            pygame.draw.rect(screen, (36, 59, 83), slider_rect, border_radius=5)

            knob_ratio = (self.num_robots - 3) / 47.0
            knob_x = int(slider_rect.x + knob_ratio * slider_rect.width)
            pygame.draw.rect(screen, (56, 190, 201), (slider_rect.x, slider_rect.y, knob_x - slider_rect.x, slider_rect.height), border_radius=5)
            pygame.draw.circle(screen, (240, 248, 255), (knob_x, slider_rect.centery), 9)

            # Draw ACO vs Pure Prototype 2 Checkbox
            box_rect = pygame.Rect(aco_rect.x, aco_rect.y + 3, 20, 20)
            pygame.draw.rect(screen, (20, 125, 100) if self.use_aco else (36, 52, 68), box_rect, border_radius=4)
            pygame.draw.rect(screen, (98, 176, 232), box_rect, width=1, border_radius=4)
            if self.use_aco:
                pygame.draw.line(screen, (255, 255, 255), (box_rect.x + 4, box_rect.y + 10), (box_rect.x + 8, box_rect.y + 15), 2)
                pygame.draw.line(screen, (255, 255, 255), (box_rect.x + 8, box_rect.y + 15), (box_rect.x + 16, box_rect.y + 5), 2)
            mode_label = "ACO + Dual Depot (PS4)" if self.use_aco else "Strict Prototype 2 Mode"
            screen.blit(font_small.render(mode_label, True, (240, 244, 248)), (box_rect.right + 8, aco_rect.y + 3))

            # Draw Bottom Buttons
            b_col = (58, 98, 156) if bench_rect.collidepoint(mx, my) else (43, 76, 126)
            pygame.draw.rect(screen, b_col, bench_rect, border_radius=6)
            b_txt = font_ui.render("Run PS4 Benchmark Charts", True, (255, 255, 255))
            screen.blit(b_txt, b_txt.get_rect(center=bench_rect.center))

            l_col = (25, 148, 115) if launch_rect.collidepoint(mx, my) else (20, 125, 100)
            pygame.draw.rect(screen, l_col, launch_rect, border_radius=6)
            l_txt = font_ui.render("Launch 60 FPS PyBullet 3D", True, (255, 255, 255))
            screen.blit(l_txt, l_txt.get_rect(center=launch_rect.center))

            screen.blit(font_small.render(self.status_msg, True, self.status_color), (self.grid_x, btn_y + 52))

            pygame.display.flip()
            clock.tick(60)

        pygame.quit()
        return self.result


# ==============================================================================
# SECTION 2 (FRONTEND): PYBULLET 3D ENGINE, CAMERA & 60 FPS INTERPOLATION
#
# HOW PYBULLET WORKS:
# - `p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], rgbaColor=[r,g,b,a])`
#   creates a 3D box appearance.
# - `p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis, basePosition=[x,y,z])`
#   places that box into the 3D scene and returns its integer `body_id`.
# - `p.resetBasePositionAndOrientation(body_id, [x, y, z], quaternion)` moves
#   `body_id` to `[x, y, z]`. Calling this 60 times/sec with interpolated
#   coordinates creates butter-smooth 60 FPS movement.
# ==============================================================================

PALETTE = [
    (0.15, 0.75, 0.95, 1),  # Cyan
    (1.00, 0.58, 0.20, 1),  # Orange
    (0.42, 0.86, 0.50, 1),  # Mint Green
    (0.78, 0.50, 0.96, 1),  # Purple
    (0.98, 0.80, 0.24, 1),  # Yellow
    (0.22, 0.86, 0.80, 1),  # Teal
]


def world_x(col, width):
    """Maps a 2D grid column index to a centered 3D X coordinate in meters."""
    return (col - (width - 1) / 2.0) * CELL


def world_y(lane):
    """Maps a 2D floor lane index to a 3D Y coordinate in meters."""
    return lane * CELL


def smoothstep(t):
    """
    Cubic Hermite easing curve: f(t) = 3t^2 - 2t^3.
    Ensures smooth acceleration at the start of a cell step (t=0) and smooth
    deceleration at the end (t=1) instead of robotic linear snapping.
    """
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def lerp_angle(a, b, t):
    """Shortest-path angular interpolation in radians across the -pi/+pi boundary."""
    diff = (b - a + math.pi) % (2.0 * math.pi) - math.pi
    return a + diff * t


def make_box(half_extents, color, pos):
    """Spawns a kinematic 3D box in PyBullet and returns its integer `body_id`."""
    vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
    return p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=-1,
        baseVisualShapeIndex=vis_id,
        basePosition=pos
    )


def set_pose(body_id, pos, yaw=0.0):
    """Moves `body_id` to `pos = [x, y, z]` and rotates it around the Z-axis by `yaw` radians."""
    quat = p.getQuaternionFromEuler([0.0, 0.0, yaw])
    p.resetBasePositionAndOrientation(body_id, pos, quat)


class CameraController:
    """
    Interactive 3D Orbit Camera Controller.
    Supports both mouse controls and keyboard shortcuts:
      - Arrow Keys : Rotate (Yaw) and Tilt (Pitch)
      - + / - or W/S : Zoom In and Out
      - R : Reset Camera to default view
    """

    def __init__(self, swarm_width, swarm_height):
        self.default_dist = max(12.5, swarm_width * 1.05)
        self.default_yaw = 30.0
        self.default_pitch = -30.0
        self.target = [0.0, 1.2, max(1.2, swarm_height * 0.35)]

        self.dist = self.default_dist
        self.yaw = self.default_yaw
        self.pitch = self.default_pitch
        self.apply()

    def apply(self):
        p.resetDebugVisualizerCamera(
            cameraDistance=self.dist,
            cameraYaw=self.yaw,
            cameraPitch=self.pitch,
            cameraTargetPosition=self.target,
        )

    def handle_keys(self, keys):
        changed = False
        cam_info = p.getDebugVisualizerCamera()
        self.yaw = cam_info[8]
        self.pitch = cam_info[9]
        self.dist = cam_info[10]
        self.target = list(cam_info[11])

        if p.B3G_LEFT_ARROW in keys and (keys[p.B3G_LEFT_ARROW] & p.KEY_IS_DOWN):
            self.yaw -= 1.8
            changed = True
        if p.B3G_RIGHT_ARROW in keys and (keys[p.B3G_RIGHT_ARROW] & p.KEY_IS_DOWN):
            self.yaw += 1.8
            changed = True
        if p.B3G_UP_ARROW in keys and (keys[p.B3G_UP_ARROW] & p.KEY_IS_DOWN):
            self.pitch = max(-85.0, self.pitch - 1.5)
            changed = True
        if p.B3G_DOWN_ARROW in keys and (keys[p.B3G_DOWN_ARROW] & p.KEY_IS_DOWN):
            self.pitch = min(-5.0, self.pitch + 1.5)
            changed = True

        if any(k in keys and (keys[k] & p.KEY_IS_DOWN) for k in (ord("="), ord("+"), ord("w"))):
            self.dist = max(3.0, self.dist - 0.25)
            changed = True
        if any(k in keys and (keys[k] & p.KEY_IS_DOWN) for k in (ord("-"), ord("_"), ord("s"))):
            self.dist = min(35.0, self.dist + 0.25)
            changed = True

        if ord("r") in keys and (keys[ord("r")] & p.KEY_WAS_TRIGGERED):
            self.dist = self.default_dist
            self.yaw = self.default_yaw
            self.pitch = self.default_pitch
            changed = True

        if changed:
            self.apply()


def create_robot_visual(robot, width):
    """Creates the 4 3D boxes (Chassis, Top Deck, Front Visor, Carried Block) for a robot."""
    col = PALETTE[robot.robot_id % len(PALETTE)]
    x, y = world_x(robot.pos[0], width), world_y(robot.pos[1])

    chassis = make_box([0.36, 0.26, 0.14], [0.13, 0.17, 0.22, 1], [x, y, ROBOT_Z])
    top_plate = make_box([0.24, 0.20, 0.05], col, [x, y, ROBOT_Z + 0.17])
    visor = make_box([0.07, 0.18, 0.05], [0.92, 0.96, 1.0, 1], [x + 0.30, y, ROBOT_Z + 0.02])
    carried_block = make_box([0.20, 0.20, 0.20], [0.88, 0.68, 0.38, 1], [x, y, -5.0])

    return {
        "bodies": [chassis, top_plate, visor],
        "top": top_plate,
        "carried": carried_block,
        "marked_failed": False,
    }


def update_robot_visual(robot, visual, width, raw_alpha):
    """
    Interpolates robot 3D position, heading rotation, and block elevation at 60 FPS
    between `robot.previous_pos` and `robot.pos`.
    """
    alpha = smoothstep(raw_alpha)

    old_c, old_l = robot.previous_pos
    new_c, new_l = robot.pos
    interp_col = old_c + (new_c - old_c) * alpha
    interp_lane = old_l + (new_l - old_l) * alpha

    x = world_x(interp_col, width)
    y = world_y(interp_lane)

    turn_alpha = smoothstep(min(1.0, raw_alpha * 2.5))
    yaw = lerp_angle(robot.previous_yaw, robot.yaw, turn_alpha)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    if robot.failed and not visual["marked_failed"]:
        p.changeVisualShape(visual["top"], -1, rgbaColor=[0.90, 0.15, 0.15, 1])
        visual["marked_failed"] = True

    # 2D rotation matrix offsets for Chassis, Top Plate, and Front Visor
    local_offsets = [
        (0.00, 0.00, ROBOT_Z),
        (0.00, 0.00, ROBOT_Z + 0.17),
        (0.30, 0.00, ROBOT_Z + 0.02),
    ]
    for body_id, (lx, ly, lz) in zip(visual["bodies"], local_offsets):
        wx = x + (lx * cos_y - ly * sin_y)
        wy = y + (lx * sin_y + ly * cos_y)
        set_pose(body_id, [wx, wy, lz], yaw)

    # Smoothly animate block lifting up onto the wall when placing
    if robot.placing_target is not None and not robot.failed:
        target_level, target_col = robot.placing_target
        target_x = world_x(target_col, width)
        target_z = (target_level + 0.5) * BLOCK_HEIGHT

        bx = x + (target_x - x) * alpha
        by = y + (0.0 - y) * alpha
        bz = (ROBOT_Z + 0.44) + (target_z - (ROBOT_Z + 0.44)) * alpha
        set_pose(visual["carried"], [bx, by, bz], yaw * (1.0 - alpha))
    elif robot.carrying and not robot.failed:
        set_pose(visual["carried"], [x, y, ROBOT_Z + 0.44], yaw)
    else:
        set_pose(visual["carried"], [x, y, -5.0], 0.0)


def create_world(swarm):
    """Builds the static minimalist 3D floor, blueprint wireframe, and Material Depots."""
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 0)
    p.loadURDF("plane.urdf")

    floor_half_w = max(swarm.width * CELL / 2 + 1.8, 7.5)
    make_box([floor_half_w, 5.5, 0.10], [0.10, 0.13, 0.17, 1], [0, 2.0, -0.11])

    for level, c in swarm.targets:
        x = world_x(c, swarm.width)
        z = (level + 0.5) * BLOCK_HEIGHT
        hx, hz = BLOCK_WIDTH / 2, BLOCK_HEIGHT / 2
        corners = [
            [x - hx, -0.02, z - hz], [x + hx, -0.02, z - hz],
            [x + hx, -0.02, z + hz], [x - hx, -0.02, z + hz],
        ]
        for i in range(4):
            p.addUserDebugLine(corners[i], corners[(i + 1) % 4], [0.25, 0.45, 0.65], 1.5)

    for depot_col, depot_lane in swarm.depots:
        dx, dy = world_x(depot_col, swarm.width), world_y(depot_lane)
        make_box([0.85, 0.85, 0.04], [0.12, 0.45, 0.55, 1], [dx, dy, 0.01])
        for i in range(3):
            make_box([0.20, 0.20, 0.20], [0.88, 0.68, 0.38, 1], [dx + (i - 1) * 0.26, dy, 0.24])


def run_simulation(blueprint, num_robots, use_aco):
    """Main 60 FPS PyBullet 3D simulation loop."""
    swarm = Swarm(blueprint, num_robots, SEED, use_aco=use_aco)
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    create_world(swarm)
    camera = CameraController(swarm.width, swarm.height)
    robot_visuals = [create_robot_visual(r, swarm.width) for r in swarm.robots]
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)

    block_visuals = {}
    paused = False
    speed_multiplier = 1.0
    frame_duration = 1.0 / RENDER_FPS
    tick_start_time = time.perf_counter()

    mode_str = "ACO + Dual Depot (PS4)" if use_aco else "Strict Prototype 2"
    print("\n==================================================================")
    print("  60 FPS SWARM SIMULATION RUNNING")
    print(f"  Robots: {num_robots} | Blocks: {len(swarm.targets)} | Backend: {mode_str}")
    print("  Camera Controls:")
    print("    [Arrow Keys]       : Rotate / Tilt Camera")
    print("    [+ / -] or [W / S] : Zoom In / Out (or use Mouse Scroll)")
    print("    [R]                : Reset Camera View")
    print("  Simulation Controls:")
    print("    [1 / 2 / 3]        : Speed 1x / 2x / 4x Turbo")
    print("    [F]                : Fail a Random Robot (Fault Tolerance)")
    print("    [SPACE]            : Pause / Resume")
    print("==================================================================\n")

    try:
        while p.isConnected():
            frame_start = time.perf_counter()
            keys = p.getKeyboardEvents()

            camera.handle_keys(keys)

            if ord(" ") in keys and (keys[ord(" ")] & p.KEY_WAS_TRIGGERED):
                paused = not paused
            if ord("f") in keys and (keys[ord("f")] & p.KEY_WAS_TRIGGERED):
                victim = swarm.inject_failure()
                if victim:
                    print(f"\n[FAULT] Robot #{victim.robot_id} failed at {victim.pos}")
            if ord("1") in keys and (keys[ord("1")] & p.KEY_WAS_TRIGGERED):
                speed_multiplier = 1.0
            if ord("2") in keys and (keys[ord("2")] & p.KEY_WAS_TRIGGERED):
                speed_multiplier = 2.0
            if ord("3") in keys and (keys[ord("3")] & p.KEY_WAS_TRIGGERED):
                speed_multiplier = 4.0

            if paused:
                tick_start_time = frame_start
                time.sleep(frame_duration)
                continue

            current_tick_duration = BASE_TICK_SECONDS / speed_multiplier
            elapsed = frame_start - tick_start_time

            if not swarm.finished and elapsed >= current_tick_duration:
                for level, col in swarm.built:
                    if (level, col) not in block_visuals:
                        x = world_x(col, swarm.width)
                        z = (level + 0.5) * BLOCK_HEIGHT
                        block_visuals[(level, col)] = make_box(
                            [BLOCK_WIDTH / 2, 0.32, BLOCK_HEIGHT / 2],
                            [0.82, 0.66, 0.44, 1], [x, 0.0, z]
                        )

                swarm.logic_tick()
                tick_start_time = frame_start
                elapsed = 0.0

                active = sum(1 for r in swarm.robots if not r.failed)
                print(
                    f"\rTick {swarm.tick:4d} | Built: {len(swarm.built):3d}/{len(swarm.targets):3d} "
                    f"| Active Robots: {active:2d} | Speed: {speed_multiplier:.0f}x",
                    end="", flush=True
                )
                if swarm.finished:
                    print(f"\n\nBuild Complete in {swarm.tick} ticks!")

            raw_alpha = 1.0 if swarm.finished else min(1.0, max(0.0, elapsed / current_tick_duration))
            for robot, visual in zip(swarm.robots, robot_visuals):
                update_robot_visual(robot, visual, swarm.width, raw_alpha)

            work_time = time.perf_counter() - frame_start
            if work_time < frame_duration:
                time.sleep(frame_duration - work_time)

    finally:
        if p.isConnected():
            p.disconnect()


# ##############################################################################
#
#   PART B: BACKEND (PROTOTYPE 2 FUNCTIONS & LOGIC + OPTIONAL PS4 ACO)
#
#   Note: All function names (`neighbours`, `dist_from_depot`, `can_build`,
#   `bfs_path`, `plan_trip`, `wiggle`, `robot_step`, `Robot`) match `prototype2.py`
#   directly so your teammate's backend structure is 100% preserved!
#
# ##############################################################################

def validate_blueprint(grid):
    """Flood-fill check ensuring every '#' block is supported from the ground row."""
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


# --- PART 1 & 2 OF PROTOTYPE 2: NEIGHBOURS, DEPOT DISTANCE & ORDERING RULE ---

def neighbours(cell, width):
    """Exact `neighbours(cell)` generator from Prototype 2 on the ground floor grid."""
    col, lane = cell
    for dc, dl in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nc, nl = col + dc, lane + dl
        if 0 <= nc < width and nl in GROUND_LANES:
            yield (nc, nl)


def dist_from_depot(cell, depot=DEPOT):
    """Exact Manhattan distance function from Prototype 2."""
    return abs(cell[0] - depot[0]) + abs(cell[1] - depot[1])


def can_build(target, built):
    """
    Vertical equivalent of Prototype 2's `can_build(cell, built)`:
    Ensures blocks are built bottom-up (`level == 0` or `(level - 1, col) in built`),
    plus allows bridging across archway openings once the supporting pillars exist.
    """
    if target in built:
        return False
    level, col = target
    if level == 0 or (level - 1, col) in built:
        return True
    left_ok = (level, col - 1) in built and (level - 1, col - 1) in built
    right_ok = (level, col + 1) in built and (level - 1, col + 1) in built
    return left_ok or right_ok


# --- PART 3 OF PROTOTYPE 2: BFS MOVEMENT & TRIP PLANNING ---

def bfs_path(start, goals, blocked, width, pheromones=None):
    """
    Exact `bfs_path(start, goals, blocked)` from Prototype 2.
    When `pheromones` is provided (ACO mode), ties between equal-length paths
    are broken in favor of high-pheromone trails.
    """
    if start in goals:
        return [start]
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

        nbrs = list(neighbours(cur, width))
        if pheromones:
            nbrs.sort(key=lambda n: pheromones.get(n, 0.0), reverse=True)

        for n in nbrs:
            if n not in blocked and n not in came_from:
                came_from[n] = cur
                queue.append(n)
    return None


def plan_trip(pos, targets, built, others, width, pheromones=None):
    """
    Exact `plan_trip(pos, built, others)` from Prototype 2:
    Finds the closest allowed target on the vertical wall and returns `(target, path)`.
    """
    blocked = set(others)
    best = None
    for target in targets:
        if not can_build(target, built):
            continue
        stand_cell = (target[1], BUILD_LANE_Y)
        if stand_cell in blocked and stand_cell != pos:
            continue
        path = bfs_path(pos, {stand_cell}, blocked, width, pheromones)
        if path is not None:
            # In pure Prototype 2 mode (`pheromones=None`), `score = len(path)`
            bonus = sum(pheromones.get(step, 0.0) for step in path) if pheromones else 0.0
            score = len(path) - 0.35 * bonus
            if best is None or score < best[0]:
                best = (score, target, path)
    return (best[1], best[2]) if best else None


# --- PART 4 OF PROTOTYPE 2: THE ROBOT, WIGGLE & ROBOT_STEP ---

class Robot:
    """
    Matches Prototype 2's `Robot` class (`pos`, `carrying`, `target`), plus
    kinematic state variables (`previous_pos`, `yaw`, `placing_target`) for 60 FPS rendering.
    """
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
        self.trail = []


def step_to(robot, next_cell):
    """Updates `robot.pos` and computes the new 3D facing angle `robot.yaw`."""
    dc = next_cell[0] - robot.pos[0]
    dl = next_cell[1] - robot.pos[1]
    if dc or dl:
        robot.yaw = math.atan2(dl, dc)
    robot.pos = next_cell
    if robot.carrying:
        robot.trail.append(next_cell)


def wiggle(robot, others, width, rng):
    """Exact `wiggle` function from Prototype 2: random step when blocked."""
    free = [n for n in neighbours(robot.pos, width) if n not in others]
    if free and rng.random() < 0.5:
        step_to(robot, rng.choice(free))


def robot_step(robot, targets, built, robots, pickup_zone, width, rng, pheromones=None):
    """
    Exact `robot_step(robot, built, robots, rng)` from Prototype 2:
    Executes ONE action for ONE robot: move one cell, pick up, place, or wiggle.
    """
    if robot.failed:
        return
    if robot.placing_target is not None:
        robot.placing_target = None
        robot.carrying = False
        robot.target = None
        return

    others = {r.pos for r in robots if r is not robot}
    blocked = set(others)

    # --- Empty-handed: get to the pickup zone and grab a block ---
    if not robot.carrying:
        if robot.pos in pickup_zone:
            robot.carrying = True
            robot.target = None
            robot.trail = [robot.pos]
            return
        goals = {c for c in pickup_zone if c not in others}
        path = bfs_path(robot.pos, goals, blocked, width, pheromones)
        if path is not None and len(path) > 1:
            step_to(robot, path[1])
        else:
            wiggle(robot, others, width, rng)
        return

    # --- Carrying: make sure the target is still valid ---
    if robot.target is not None and not can_build(robot.target, built):
        robot.target = None
    if robot.target is None:
        trip = plan_trip(robot.pos, targets, built, others, width, pheromones)
        if trip is None:
            wiggle(robot, others, width, rng)
            return
        robot.target = trip[0]

    # --- Walk toward the build lane cell in front of the target, then place ---
    stand_cells = {(robot.target[1], BUILD_LANE_Y)} - blocked
    if (robot.target[1], BUILD_LANE_Y) == robot.pos:
        stand_cells.add(robot.pos)

    path = bfs_path(robot.pos, stand_cells, blocked, width, pheromones)
    if path is None:
        wiggle(robot, others, width, rng)
    elif len(path) == 1:  # Already in position in front of the wall
        if can_build(robot.target, built):
            robot.yaw = math.pi / 2
            robot.placing_target = robot.target
            built.add(robot.target)
            if pheromones is not None:
                for cell in robot.trail:
                    pheromones[cell] = min(5.0, pheromones.get(cell, 0.0) + 1.8)
            robot.trail = []
    else:
        step_to(robot, path[1])


# --- PART 5 OF PROTOTYPE 2: SIMULATION TICK CONTROLLER ---

class Swarm:
    def __init__(self, blueprint, robot_count, seed, use_aco=True):
        self.blueprint = blueprint
        self.height = len(blueprint)
        self.width = len(blueprint[0])
        self.rng = random.Random(seed)
        self.use_aco = use_aco

        # If `use_aco` is False, use the single `DEPOT` from Prototype 2;
        # if True, use Dual Depots + ACO Pheromone trails for PS4.
        self.depots = [(1, 4), (self.width - 2, 4)] if use_aco else [DEPOT]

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
            if any(dist_from_depot((c, l), d) <= PICKUP_RADIUS for d in self.depots)
        }

        cells = sorted(
            [(c, l) for c in range(self.width) for l in GROUND_LANES if (c, l) not in self.depots],
            key=lambda cell: (min(dist_from_depot(cell, d) for d in self.depots), cell[1], cell[0]),
        )
        self.robots = [Robot(i, cells[i % len(cells)]) for i in range(robot_count)]
        self.built = set()
        self.pheromones = {} if use_aco else None
        self.tick = 0
        self.finished = False

    def logic_tick(self):
        for r in self.robots:
            r.previous_pos = r.pos
            r.previous_yaw = r.yaw

        order = self.robots[:]
        self.rng.shuffle(order)  # Random turn order each tick (same as Prototype 2)
        for robot in order:
            robot_step(
                robot, self.targets, self.built, self.robots,
                self.pickup_zone, self.width, self.rng, self.pheromones
            )

        if self.pheromones is not None:
            for cell in list(self.pheromones.keys()):
                self.pheromones[cell] *= 0.96
                if self.pheromones[cell] < 0.05:
                    del self.pheromones[cell]

        self.tick += 1
        self.finished = (len(self.built) == len(self.targets)) and all(
            r.placing_target is None for r in self.robots
        )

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


def generate_ps4_charts(blueprint):
    """Generates the 3 Matplotlib evaluation graphs comparing ACO vs. Prototype 2 Baseline."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install matplotlib to view charts: py -3.11 -m pip install matplotlib")
        return

    print("\nRunning PS4 Headless Experiments (averaging over 3 seeds)...")
    seeds = [1, 2, 3]

    def run_headless(n_robots, use_aco=True, fail_rate=0.0):
        ticks_list = []
        for s in seeds:
            sw = Swarm(blueprint, n_robots, seed=s, use_aco=use_aco)
            fail_count = int(n_robots * fail_rate)
            failed_so_far = 0
            while not sw.finished and sw.tick < 1500:
                if sw.tick == 15 and failed_so_far < fail_count:
                    sw.inject_failure()
                    failed_so_far += 1
                sw.logic_tick()
            ticks_list.append(sw.tick)
        return sum(ticks_list) / len(ticks_list)

    counts = [10, 20, 30, 40]
    aco_times = [run_headless(n, use_aco=True) for n in counts]
    base_times = [run_headless(n, use_aco=False) for n in counts]
    fail_rates = [0.0, 0.10, 0.30]
    fail_times = [run_headless(20, use_aco=True, fail_rate=fr) for fr in fail_rates]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fig.suptitle("PS4 Swarm Construction — ACO vs. Strict Prototype 2 Baseline", fontweight="bold")

    axes[0].plot(counts, aco_times, marker="o", label="ACO + Dual Depot", color="#147d64", linewidth=2)
    axes[0].plot(counts, base_times, marker="s", linestyle="--", label="Prototype 2 Baseline", color="#d9534f", linewidth=2)
    axes[0].set_title("Build Time vs Swarm Size")
    axes[0].set_xlabel("Number of Robots")
    axes[0].set_ylabel("Ticks to Complete")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    efficiency = [len(blueprint) * len(blueprint[0]) / (n * t) for n, t in zip(counts, aco_times)]
    axes[1].bar([str(c) for c in counts], efficiency, color="#2b6cb0")
    axes[1].set_title("Swarm Efficiency (Congestion Curve)")
    axes[1].set_xlabel("Number of Robots")
    axes[1].set_ylabel("Throughput per Robot")
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(["0% Failed", "10% Failed", "30% Failed"], fail_times, color=["#38a169", "#ed8936", "#e53e3e"])
    axes[2].set_title("Fault Tolerance (20 Robots)")
    axes[2].set_ylabel("Ticks to Complete")
    axes[2].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


def main():
    editor = BlueprintEditor()
    selection = editor.run()
    if selection is None:
        return
    blueprint, num_robots, use_aco = selection
    run_simulation(blueprint, num_robots, use_aco)


if __name__ == "__main__":
    main()
