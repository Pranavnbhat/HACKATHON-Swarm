"""
SWARM CONSTRUCTION — 60 FPS PYBULLET FRONTEND + DECENTRALIZED SWARM BACKEND

How to run:
    py -3.11 vertical_swarm.py   (or: python vertical_swarm.py)

Optional (for the Hackathon Benchmark Charts button):
    py -3.11 -m pip install matplotlib
"""

import json
import math
import random
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox

try:
    import pybullet as p
    import pybullet_data
except ImportError as exc:
    raise SystemExit("PyBullet is not installed. Run: pip install pybullet") from exc


# ==============================================================================
# GLOBAL CONFIGURATION
# ==============================================================================

PRESET_BLUEPRINTS = {
    "Archway Wall (Constraint)": [
        "................",
        "....########....",
        "....###..###....",
        "....###..###....",
        "....########....",
        "....########....",
    ],
    "Solid Wall (Simple)": [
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

DEFAULT_ROBOTS = 14          # PS4 requires 10-50 agents
SEED = 42

# Timing & Smoothness Settings
BASE_TICK_SECONDS = 0.22     # Fast default speed (0.22s per grid step)
RENDER_FPS = 60              # 60 frames per second visual loop

# 3D World Dimensions (in meters)
CELL = 1.25                  # Size of 1 floor grid square (1.25m x 1.25m)
BLOCK_HEIGHT = 0.80          # Vertical height of 1 wall block
BLOCK_WIDTH = 1.14           # Horizontal width of 1 wall block
ROBOT_Z = 0.36               # Height of robot center above the ground

# Grid Layout (Two depots prevent single-point congestion as warned in PS4)
BUILD_LANE_Y = -1            # Y-lane right in front of the wall (wall is at Y = 0)
GROUND_LANES = range(-1, 6)  # Walkable floor rows: -1, 0, 1, 2, 3, 4, 5
PICKUP_RADIUS = 1            # Robots within 1 step of any depot can grab a block


# ##############################################################################
#
#   PART A: FRONTEND (YOUR PART TO STUDY — TKINTER UI & PYBULLET 3D ENGINE)
#
#   If you only know Python and zero PyBullet, read the comments in Section 2!
#   Every single `p.<function>()` call is explained in plain Python terms.
#
# ##############################################################################

# ==============================================================================
# SECTION 1 (FRONTEND): TKINTER BLUEPRINT EDITOR & BENCHMARK LAUNCHER
# ==============================================================================

class BlueprintEditor:
    """
    Tkinter GUI window that opens first.
    Lets you:
      1. Draw or pick a blueprint preset.
      2. Choose number of robots (10 to 50) and toggle ACO Optimization on/off.
      3. Launch the 3D PyBullet Simulation OR generate PS4 Benchmark Graphs.
    """

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("PS4 Swarm Construction — Frontend Controller")
        self.root.resizable(False, False)
        self.root.configure(bg="#12181f")

        initial = PRESET_BLUEPRINTS["Archway Wall (Constraint)"]
        self.blueprint = [list(row) for row in initial]
        self.cell_px = 36
        self.result = None

        # --- Top Bar: Presets & File Save/Load ---
        top = tk.Frame(self.root, bg="#12181f", padx=14, pady=10)
        top.pack(fill="x")

        tk.Label(
            top, text="Blueprint Designer", fg="#f0f4f8",
            bg="#12181f", font=("Segoe UI", 12, "bold")
        ).pack(side="left")

        btn_cfg = {"bg": "#1f2933", "fg": "#d9e2ec", "relief": "flat", "padx": 8, "pady": 3}
        tk.Button(top, text="Clear", command=self.clear, **btn_cfg).pack(side="right", padx=2)
        tk.Button(top, text="Load", command=self.load_json, **btn_cfg).pack(side="right", padx=2)
        tk.Button(top, text="Save", command=self.save_json, **btn_cfg).pack(side="right", padx=2)

        preset_bar = tk.Frame(self.root, bg="#12181f", padx=14, pady=2)
        preset_bar.pack(fill="x")
        tk.Label(preset_bar, text="Presets:", fg="#9fb3c8", bg="#12181f").pack(side="left")
        for name in PRESET_BLUEPRINTS:
            tk.Button(
                preset_bar, text=name, bg="#1a2634", fg="#62b0e8",
                relief="flat", padx=8, pady=2, font=("Segoe UI", 8),
                command=lambda n=name: self.apply_preset(n)
            ).pack(side="left", padx=4)

        # --- Center: Interactive Drawing Grid ---
        self.canvas = tk.Canvas(
            self.root,
            width=len(self.blueprint[0]) * self.cell_px,
            height=len(self.blueprint) * self.cell_px,
            bg="#16202a", highlightthickness=1, highlightbackground="#2d3f50"
        )
        self.canvas.pack(padx=14, pady=8)
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.paint_mode = "#"

        # --- Controls Row: Robot Slider (10-50) & ACO Checkbox ---
        ctrl = tk.Frame(self.root, bg="#16202a", padx=14, pady=8)
        ctrl.pack(fill="x", padx=14, pady=4)

        tk.Label(ctrl, text="Swarm Size (10–50):", fg="#d9e2ec", bg="#16202a").pack(side="left")
        self.robot_slider = tk.Scale(
            ctrl, from_=10, to=50, orient="horizontal",
            bg="#16202a", fg="#38bec9", highlightthickness=0, troughcolor="#243b53", length=160
        )
        self.robot_slider.set(DEFAULT_ROBOTS)
        self.robot_slider.pack(side="left", padx=10)

        self.use_aco_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            ctrl, text="Enable ACO Pheromone Logistics", variable=self.use_aco_var,
            bg="#16202a", fg="#f0f4f8", selectcolor="#12181f", activebackground="#16202a"
        ).pack(side="right")

        # --- Bottom Buttons: Benchmark Plots vs. 3D PyBullet Launch ---
        bottom = tk.Frame(self.root, bg="#12181f", padx=14, pady=10)
        bottom.pack(fill="x")

        tk.Button(
            bottom, text="Run PS4 Benchmark Charts",
            bg="#2b4c7e", fg="white", activebackground="#3a629c",
            font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=6,
            command=self.run_benchmarks
        ).pack(side="left")

        tk.Button(
            bottom, text="Launch 60 FPS PyBullet 3D",
            bg="#147d64", fg="white", activebackground="#199473",
            font=("Segoe UI", 10, "bold"), relief="flat", padx=18, pady=6,
            command=self.start_simulation
        ).pack(side="right")

        self.draw()

    def apply_preset(self, name):
        self.blueprint = [list(row) for row in PRESET_BLUEPRINTS[name]]
        self.draw()

    def draw(self):
        self.canvas.delete("all")
        for r, row in enumerate(self.blueprint):
            for c, val in enumerate(row):
                x0, y0 = c * self.cell_px, r * self.cell_px
                x1, y1 = x0 + self.cell_px, y0 + self.cell_px
                fill = "#d99b52" if val == "#" else "#18222c"
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline="#283747")

    def on_click(self, event):
        c, r = event.x // self.cell_px, event.y // self.cell_px
        if 0 <= r < len(self.blueprint) and 0 <= c < len(self.blueprint[0]):
            self.paint_mode = "." if self.blueprint[r][c] == "#" else "#"
            self.blueprint[r][c] = self.paint_mode
            self.draw()

    def on_drag(self, event):
        c, r = event.x // self.cell_px, event.y // self.cell_px
        if 0 <= r < len(self.blueprint) and 0 <= c < len(self.blueprint[0]):
            if self.blueprint[r][c] != self.paint_mode:
                self.blueprint[r][c] = self.paint_mode
                self.draw()

    def clear(self):
        self.blueprint = [["." for _ in self.blueprint[0]] for _ in self.blueprint]
        self.draw()

    def save_json(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            Path(path).write_text(json.dumps({"grid": ["".join(r) for r in self.blueprint]}, indent=2))

    def load_json(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if path:
            data = json.loads(Path(path).read_text())
            self.blueprint = [list(r) for r in data["grid"]]
            self.draw()

    def run_benchmarks(self):
        """Runs headless simulations and pops up the 3 PS4 Evaluation Graphs."""
        grid = ["".join(row) for row in self.blueprint]
        try:
            validate_blueprint(grid)
        except ValueError as exc:
            messagebox.showerror("Invalid Blueprint", str(exc))
            return
        generate_ps4_charts(grid)

    def start_simulation(self):
        grid = ["".join(row) for row in self.blueprint]
        try:
            validate_blueprint(grid)
        except ValueError as exc:
            messagebox.showerror("Invalid Blueprint", str(exc))
            return
        self.result = (grid, self.robot_slider.get(), self.use_aco_var.get())
        self.root.destroy()

    def run(self):
        self.root.mainloop()
        return self.result


# ==============================================================================
# SECTION 2 (FRONTEND): PYBULLET 3D GRAPHICS, CAMERA & 60 FPS INTERPOLATION
#
# PYTHON-TO-PYBULLET CRASH COURSE FOR YOUR PRESENTATION:
# 1. `p.connect(p.GUI)` opens the 3D window.
# 2. Creating a 3D object takes two steps:
#    - `vis_id = p.createVisualShape(...)` defines the shape & RGBA color.
#    - `body_id = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis_id, basePosition=[x,y,z])`
#      places that visual shape in the 3D world and returns an integer `body_id`.
# 3. Moving an object:
#    - `p.resetBasePositionAndOrientation(body_id, [x, y, z], quaternion)` teleports
#      `body_id` to `[x, y, z]`. Calling this 60 times a second with smoothly changing
#      `x, y, z` numbers creates smooth 60 FPS animation!
# 4. Controlling the Camera:
#    - `p.resetDebugVisualizerCamera(cameraDistance, cameraYaw, cameraPitch, cameraTargetPosition)`
#      sets the zoom (`cameraDistance`), horizontal orbit angle (`cameraYaw` in degrees),
#      vertical tilt (`cameraPitch` in degrees), and look-at point (`cameraTargetPosition`).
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
    """Converts a 2D grid column index into a 3D X coordinate (centered at X=0)."""
    return (col - (width - 1) / 2.0) * CELL


def world_y(lane):
    """Converts a 2D floor lane index into a 3D Y coordinate."""
    return lane * CELL


def smoothstep(t):
    """
    S-curve easing function: 3t^2 - 2t^3.
    Takes a linear fraction `t` (0.0 to 1.0) and smooths out the start and end
    so robots accelerate and decelerate smoothly instead of moving robotically.
    """
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def lerp_angle(a, b, t):
    """Smoothly interpolates between two angles in radians along the shortest turn."""
    diff = (b - a + math.pi) % (2.0 * math.pi) - math.pi
    return a + diff * t


def make_box(half_extents, color, pos):
    """
    Creates a 3D box in PyBullet and returns its integer `body_id`.
    - `half_extents`: [half_width_x, half_depth_y, half_height_z] in meters.
    - `color`: [R, G, B, Alpha] where each number is 0.0 to 1.0.
    - `pos`: [x, y, z] starting coordinates in 3D space.
    """
    vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
    return p.createMultiBody(
        baseMass=0,                    # Mass 0 = kinematic/static (won't fall through floor)
        baseCollisionShapeIndex=-1,    # -1 = no physics collision overhead (purely visual)
        baseVisualShapeIndex=vis_id,
        basePosition=pos
    )


def make_cylinder(radius, length, color, pos, orientation):
    """Creates a 3D cylinder (used for wheels and top light beacons)."""
    vis_id = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=length, rgbaColor=color)
    return p.createMultiBody(0, -1, vis_id, pos, orientation)


def set_pose(body_id, pos, yaw=0.0):
    """
    Moves `body_id` to 3D position `pos = [x, y, z]` and rotates it by `yaw` radians.
    PyBullet requires rotations as 4D Quaternions `[qx, qy, qz, qw]`, so we use
    `p.getQuaternionFromEuler([roll, pitch, yaw])` to convert our angle automatically.
    """
    quat = p.getQuaternionFromEuler([0.0, 0.0, yaw])
    p.resetBasePositionAndOrientation(body_id, pos, quat)


class CameraController:
    """
    Manages interactive camera rotation and zooming in PyBullet.
    Users can control the camera using:
      - Mouse: Left-Drag or Alt+Left-Drag, Scroll Wheel
      - Keyboard: Arrow Keys (Rotate/Tilt), +/- or W/S (Zoom), R (Reset View)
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
        """Tells PyBullet to move the 3D camera to our current yaw, pitch, and zoom."""
        p.resetDebugVisualizerCamera(
            cameraDistance=self.dist,
            cameraYaw=self.yaw,
            cameraPitch=self.pitch,
            cameraTargetPosition=self.target,
        )

    def handle_keys(self, keys):
        """
        Reads currently pressed keys from `p.getKeyboardEvents()` and rotates/zooms
        the camera smoothly at 60 FPS.
        """
        changed = False
        # Sync with current mouse camera position first so mouse + keys work together
        cam_info = p.getDebugVisualizerCamera()
        self.yaw = cam_info[8]
        self.pitch = cam_info[9]
        self.dist = cam_info[10]
        self.target = list(cam_info[11])

        # Left / Right Arrow Keys (or A / D): Orbit camera horizontally
        if p.B3G_LEFT_ARROW in keys and (keys[p.B3G_LEFT_ARROW] & p.KEY_IS_DOWN):
            self.yaw -= 1.8
            changed = True
        if p.B3G_RIGHT_ARROW in keys and (keys[p.B3G_RIGHT_ARROW] & p.KEY_IS_DOWN):
            self.yaw += 1.8
            changed = True

        # Up / Down Arrow Keys: Tilt camera pitch up and down
        if p.B3G_UP_ARROW in keys and (keys[p.B3G_UP_ARROW] & p.KEY_IS_DOWN):
            self.pitch = max(-85.0, self.pitch - 1.5)
            changed = True
        if p.B3G_DOWN_ARROW in keys and (keys[p.B3G_DOWN_ARROW] & p.KEY_IS_DOWN):
            self.pitch = min(-5.0, self.pitch + 1.5)
            changed = True

        # '+' / '=' / 'W' to Zoom In, '-' / 'S' to Zoom Out
        if any(k in keys and (keys[k] & p.KEY_IS_DOWN) for k in (ord("="), ord("+"), ord("w"))):
            self.dist = max(3.0, self.dist - 0.25)
            changed = True
        if any(k in keys and (keys[k] & p.KEY_IS_DOWN) for k in (ord("-"), ord("_"), ord("s"))):
            self.dist = min(35.0, self.dist + 0.25)
            changed = True

        # 'R' key: Reset camera to default angle and zoom
        if ord("r") in keys and (keys[ord("r")] & p.KEY_WAS_TRIGGERED):
            self.dist = self.default_dist
            self.yaw = self.default_yaw
            self.pitch = self.default_pitch
            changed = True

        if changed:
            self.apply()


def create_robot_visual(robot, width):
    """
    Spawns the 3D parts for one robot and returns a dictionary of their `body_id`s.
    To keep 60 FPS fast even with 30-50 robots, we build each robot out of 4 clean
    shapes: Chassis, Colored Top Deck, Beacon Light, and Carried Block.
    """
    col = PALETTE[robot.robot_id % len(PALETTE)]
    x, y = world_x(robot.position[0], width), world_y(robot.position[1])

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
    Updates a single robot's 3D position and rotation for the current 60 FPS frame.
    `raw_alpha` is the fraction (0.0 to 1.0) of time elapsed in the current tick.
    """
    alpha = smoothstep(raw_alpha)

    # 1. Linearly interpolate between the previous grid cell and new grid cell
    old_c, old_l = robot.previous_position
    new_c, new_l = robot.position
    interp_col = old_c + (new_c - old_c) * alpha
    interp_lane = old_l + (new_l - old_l) * alpha

    x = world_x(interp_col, width)
    y = world_y(interp_lane)

    # 2. Smoothly interpolate the robot's heading angle (`yaw`)
    turn_alpha = smoothstep(min(1.0, raw_alpha * 2.5))
    yaw = lerp_angle(robot.previous_yaw, robot.yaw, turn_alpha)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    # 3. If the robot failed ('F' key), change its top plate color to bright red
    if robot.failed and not visual["marked_failed"]:
        p.changeVisualShape(visual["top"], -1, rgbaColor=[0.90, 0.15, 0.15, 1])
        visual["marked_failed"] = True

    # 4. Move the 3 body parts (Chassis, Top Deck, Front Visor)
    local_offsets = [
        (0.00, 0.00, ROBOT_Z),
        (0.00, 0.00, ROBOT_Z + 0.17),
        (0.30, 0.00, ROBOT_Z + 0.02),
    ]
    for body_id, (lx, ly, lz) in zip(visual["bodies"], local_offsets):
        wx = x + (lx * cos_y - ly * sin_y)
        wy = y + (lx * sin_y + ly * cos_y)
        set_pose(body_id, [wx, wy, lz], yaw)

    # 5. Move the carried block (including upward elevator lift when placing!)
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
    """Builds the static minimalist 3D floor, blueprint wireframe, and 2 depots."""
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 0)
    p.loadURDF("plane.urdf")

    # Dark minimalist platform floor
    floor_half_w = max(swarm.width * CELL / 2 + 1.8, 7.5)
    make_box([floor_half_w, 5.5, 0.10], [0.10, 0.13, 0.17, 1], [0, 2.0, -0.11])

    # Blueprint target wireframe outlines on the vertical wall plane (Y = 0)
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

    # Render both Material Depots (Left & Right) to prevent depot bottlenecks
    for depot_col, depot_lane in swarm.depots:
        dx, dy = world_x(depot_col, swarm.width), world_y(depot_lane)
        make_box([0.85, 0.85, 0.04], [0.12, 0.45, 0.55, 1], [dx, dy, 0.01])
        for i in range(3):
            make_box([0.20, 0.20, 0.20], [0.88, 0.68, 0.38, 1], [dx + (i - 1) * 0.26, dy, 0.24])


def run_simulation(blueprint, num_robots, use_aco):
    """
    Main 60 FPS PyBullet Frontend Loop.
    Notice we DO NOT lock `COV_ENABLE_RENDERING` inside the loop anymore—this keeps
    the mouse camera rotation/zoom 100% responsive and eliminates GPU lock stutter!
    """
    swarm = Swarm(blueprint, num_robots, SEED, use_aco=use_aco)
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    # Disable rendering ONLY once during initial world creation so it loads instantly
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

    print("\n==================================================================")
    print("  60 FPS SWARM SIMULATION RUNNING")
    print(f"  Robots: {num_robots} | Blocks: {len(swarm.targets)} | ACO Logistics: {'ON' if use_aco else 'OFF'}")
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

            # 1. Process Camera Rotation & Zoom Keys
            camera.handle_keys(keys)

            # 2. Process Simulation Shortcut Keys
            if ord(" ") in keys and (keys[ord(" ")] & p.KEY_WAS_TRIGGERED):
                paused = not paused
            if ord("f") in keys and (keys[ord("f")] & p.KEY_WAS_TRIGGERED):
                victim = swarm.inject_failure()
                if victim:
                    print(f"\n[FAULT] Robot #{victim.robot_id} failed at {victim.position}")
            if ord("1") in keys and (keys[ord("1")] & p.KEY_WAS_TRIGGERED):
                speed_multiplier = 1.0
                print("\n[SPEED] 1x Normal")
            if ord("2") in keys and (keys[ord("2")] & p.KEY_WAS_TRIGGERED):
                speed_multiplier = 2.0
                print("\n[SPEED] 2x Fast")
            if ord("3") in keys and (keys[ord("3")] & p.KEY_WAS_TRIGGERED):
                speed_multiplier = 4.0
                print("\n[SPEED] 4x Turbo")

            if paused:
                tick_start_time = frame_start
                time.sleep(frame_duration)
                continue

            current_tick_duration = BASE_TICK_SECONDS / speed_multiplier
            elapsed = frame_start - tick_start_time

            # 3. Trigger discrete backend step when the tick timer finishes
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

            # 4. Smoothly interpolate all robots for the current 60 FPS frame
            raw_alpha = 1.0 if swarm.finished else min(1.0, max(0.0, elapsed / current_tick_duration))
            for robot, visual in zip(swarm.robots, robot_visuals):
                update_robot_visual(robot, visual, swarm.width, raw_alpha)

            # 5. Sleep for the remainder of the 1/60s frame budget
            work_time = time.perf_counter() - frame_start
            if work_time < frame_duration:
                time.sleep(frame_duration - work_time)

    finally:
        if p.isConnected():
            p.disconnect()


# ##############################################################################
#
#   PART B: BACKEND (DECENTRALIZED SWARM LOGIC, ACO & PS4 BENCHMARKS)
#
# ##############################################################################

def validate_blueprint(grid):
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
        raise ValueError("Every block must connect down to the ground foundation.")


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def ground_neighbours(cell, width):
    col, lane = cell
    for dc, dl in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nxt = (col + dc, lane + dl)
        if 0 <= nxt[0] < width and nxt[1] in GROUND_LANES:
            yield nxt


def bfs_path(start, goals, blocked, width, pheromones=None):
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

        nbrs = list(ground_neighbours(cur, width))
        if pheromones:
            nbrs.sort(key=lambda n: pheromones.get(n, 0.0), reverse=True)
        for nxt in nbrs:
            if nxt not in blocked and nxt not in came_from:
                came_from[nxt] = cur
                queue.append(nxt)
    return None


class Robot:
    def __init__(self, robot_id, position):
        self.robot_id = robot_id
        self.position = position
        self.previous_position = position
        self.yaw = 0.0
        self.previous_yaw = 0.0
        self.carrying = False
        self.target = None
        self.placing_target = None
        self.failed = False
        self.trail = []


class Swarm:
    def __init__(self, blueprint, robot_count, seed, use_aco=True):
        self.blueprint = blueprint
        self.height = len(blueprint)
        self.width = len(blueprint[0])
        self.rng = random.Random(seed)
        self.use_aco = use_aco

        # Two depots (Left & Right) to prevent single-depot congestion
        self.depots = [(1, 4), (self.width - 2, 4)]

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
            if any(manhattan((c, l), d) <= PICKUP_RADIUS for d in self.depots)
        }

        spawn_cells = sorted(
            [(c, l) for c in range(self.width) for l in GROUND_LANES if (c, l) not in self.depots],
            key=lambda cell: (min(manhattan(cell, d) for d in self.depots), cell[1], cell[0])
        )
        self.robots = [Robot(i, spawn_cells[i % len(spawn_cells)]) for i in range(robot_count)]
        self.built = set()
        self.pheromones = {}
        self.tick = 0
        self.finished = False

    def can_build(self, target):
        if target in self.built:
            return False
        level, col = target
        if level == 0 or (level - 1, col) in self.built:
            return True
        left_ok = (level, col - 1) in self.built and (level - 1, col - 1) in self.built
        right_ok = (level, col + 1) in self.built and (level - 1, col + 1) in self.built
        return left_ok or right_ok

    def plan_trip(self, robot, blocked):
        best = None
        pheromone_map = self.pheromones if self.use_aco else None
        for target in self.targets:
            if not self.can_build(target):
                continue
            stand = (target[1], BUILD_LANE_Y)
            if stand in blocked and stand != robot.position:
                continue
            path = bfs_path(robot.position, {stand}, blocked, self.width, pheromone_map)
            if path is not None:
                if self.use_aco:
                    bonus = sum(self.pheromones.get(step, 0.0) for step in path)
                    score = len(path) - 0.35 * bonus
                else:
                    # Naive baseline: random tie-breaking without distance/pheromone optimization
                    score = len(path) + self.rng.uniform(0, 4.0)
                if best is None or score < best[0]:
                    best = (score, target)
        return best[1] if best else None

    def move_robot(self, robot, next_cell):
        dc = next_cell[0] - robot.position[0]
        dl = next_cell[1] - robot.position[1]
        if dc or dl:
            robot.yaw = math.atan2(dl, dc)
        robot.position = next_cell
        if robot.carrying:
            robot.trail.append(next_cell)

    def wiggle(self, robot, blocked):
        free = [n for n in ground_neighbours(robot.position, self.width) if n not in blocked]
        if free and self.rng.random() < 0.55:
            self.move_robot(robot, self.rng.choice(free))

    def step_robot(self, robot):
        if robot.failed:
            return
        if robot.placing_target is not None:
            robot.placing_target = None
            robot.carrying = False
            robot.target = None
            return

        others = {other.position for other in self.robots if other is not robot}
        blocked = set(others)
        pheromone_map = self.pheromones if self.use_aco else None

        if not robot.carrying:
            if robot.position in self.pickup_zone:
                robot.carrying = True
                robot.target = None
                robot.trail = [robot.position]
                return
            goals = {c for c in self.pickup_zone if c not in blocked}
            path = bfs_path(robot.position, goals, blocked, self.width, pheromone_map)
            if path and len(path) > 1:
                self.move_robot(robot, path[1])
            else:
                self.wiggle(robot, blocked)
            return

        if robot.target is not None and not self.can_build(robot.target):
            robot.target = None
        if robot.target is None:
            robot.target = self.plan_trip(robot, blocked)
            if robot.target is None:
                self.wiggle(robot, blocked)
                return

        stand = (robot.target[1], BUILD_LANE_Y)
        path = bfs_path(robot.position, {stand}, blocked, self.width, pheromone_map)
        if path is None:
            robot.target = None
            self.wiggle(robot, blocked)
        elif len(path) == 1:
            if self.can_build(robot.target):
                robot.yaw = math.pi / 2
                robot.placing_target = robot.target
                self.built.add(robot.target)
                if self.use_aco:
                    for cell in robot.trail:
                        self.pheromones[cell] = min(5.0, self.pheromones.get(cell, 0.0) + 1.8)
                robot.trail = []
        else:
            self.move_robot(robot, path[1])

    def logic_tick(self):
        for r in self.robots:
            r.previous_position = r.position
            r.previous_yaw = r.yaw

        order = self.robots[:]
        self.rng.shuffle(order)
        for robot in order:
            self.step_robot(robot)

        if self.use_aco:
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
    """
    Runs headless simulations required by the PS4 Problem Statement and plots:
      1. Build Time vs. Swarm Size (10, 20, 30, 40 robots)
      2. ACO Logistics vs. Naive Baseline
      3. Fault Tolerance (0%, 10%, 30% Robot Failure Rates)
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        messagebox.showinfo("Matplotlib Needed", "Run: pip install matplotlib")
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
    fig.suptitle("PS4 Swarm Construction — Evaluation Metrics (Averaged over 3 Seeds)", fontweight="bold")

    # Chart 1: ACO vs Baseline across Agent Counts
    axes[0].plot(counts, aco_times, marker="o", label="ACO Pheromone Logistics", color="#147d64", linewidth=2)
    axes[0].plot(counts, base_times, marker="s", linestyle="--", label="Naive Baseline", color="#d9534f", linewidth=2)
    axes[0].set_title("Build Time vs Swarm Size")
    axes[0].set_xlabel("Number of Robots")
    axes[0].set_ylabel("Ticks to Complete")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Chart 2: Per-Robot Efficiency
    efficiency = [len(blueprint) * len(blueprint[0]) / (n * t) for n, t in zip(counts, aco_times)]
    axes[1].bar([str(c) for c in counts], efficiency, color="#2b6cb0")
    axes[1].set_title("Swarm Efficiency (Congestion Curve)")
    axes[1].set_xlabel("Number of Robots")
    axes[1].set_ylabel("Throughput per Robot")
    axes[1].grid(True, axis="y", alpha=0.3)

    # Chart 3: Fault Tolerance (0%, 10%, 30% failures)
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
