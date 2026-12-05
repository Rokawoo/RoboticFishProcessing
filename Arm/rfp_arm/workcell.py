"""
The workcell (SF-10, SF-11, AS-11, AS-51, AS-40): frames, tool, zones, observation poses,
slots and every motion and gripper limit, from Arm/configs/workcell.yaml with
control_panel.yaml on top. The limits' defaults are the dataclasses here, and nowhere else.
Positions are in the arm's base frame {B}; the files use degrees, the code radians. No ROS.
"""

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rfp_arm.collision import CollisionModel, load_collision_model
from rfp_arm.poses import invert, tool_down, transform

DEFAULT_FILE = Path(__file__).resolve().parents[1] / "configs" / "workcell.yaml"


PANEL_FILE = Path(__file__).resolve().parents[2] / "control_panel.yaml"
PANEL_SECTIONS = ("run", "workcell", "vision", "control", "simulation")
# m past the pick area's edge a fish's middle still counts as inside (CS-13): vision puts it
# a few mm to cm off; the plan's own checks still decide whether it is picked
PICK_AREA_TOLERANCE = 0.03
# How far j6 may turn unless the panel says otherwise (tool.wrist_range_deg): the vacuum
# tube runs into the gripper, so the wrist never winds a full turn. 0: the tube hangs free
WRIST_RANGE_DEG = (-170.0, 170.0)
HEADING_DEG = 0.0  # where placed fish point their heads: from +X toward +Y (AS-52)


def panel_section(panel: Path | None, name: str) -> dict:
    """One section of the control panel file (control_panel.yaml); {} without the file."""
    import yaml

    if panel is None or not panel.is_file():
        return {}
    data = yaml.safe_load(panel.read_text(encoding="utf-8")) or {}
    unknown = sorted(set(data) - set(PANEL_SECTIONS)) if isinstance(data, dict) else ["?"]
    if unknown:
        raise ValueError(f"{panel.name}: unknown section(s): {', '.join(unknown)}")
    section = data.get(name) or {}
    if not isinstance(section, dict):
        raise TypeError(f"{panel.name}: '{name}' must be a mapping of settings")
    return section


def merged(base: dict, over: dict) -> dict:
    """`base` with the values of `over` on top; mappings inside are merged, not replaced."""
    result = dict(base)
    for key, value in over.items():
        both = isinstance(value, dict) and isinstance(result.get(key), dict)
        result[key] = merged(result[key], value) if both else value
    return result


class WorkcellError(ValueError):
    """The workcell file is missing something, or its values contradict each other."""


def turn_xy(points, angle: float) -> np.ndarray:
    """Points (x, y): one, or (n, 2), turned `angle` (rad) about the base's axis,
    counter-clockwise seen from above."""
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(points, float) @ np.array([[c, s], [-s, c]])


def apart(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two convex polygons (n, 2) are apart (touching counts as apart)."""
    for poly in (a, b):
        for p, q in zip(poly, np.roll(poly, -1, axis=0)):
            normal = np.array([q[1] - p[1], p[0] - q[0]])
            pa, pb = a @ normal, b @ normal
            if pa.max() <= pb.min() + 1e-12 or pb.max() <= pa.min() + 1e-12:
                return True
    return False


@dataclass(frozen=True)
class Rect:
    """Rectangle on the table: x and y ranges in the cell's frame, which is turned `yaw` (rad)
    about the arm's base from {B} (the workcell's cell_yaw_deg)."""

    x: tuple[float, float]
    y: tuple[float, float]
    yaw: float = 0.0

    def local(self, xy) -> np.ndarray:
        """Points of {B} (x, y, more ignored; one or (n, ...)) in the rectangle's frame."""
        return turn_xy(np.asarray(xy, float)[..., :2], -self.yaw)

    def base(self, xy) -> np.ndarray:
        """Points of the rectangle's frame in {B}."""
        return turn_xy(xy, self.yaw)

    def inside(self, points, margin: float = 0.0) -> np.ndarray:
        """Which points are inside, at least `margin` from the edges (< 0: that far out)."""
        p = self.local(points)
        x, y = p[..., 0], p[..., 1]
        return (
            (self.x[0] + margin <= x)
            & (x <= self.x[1] - margin)
            & (self.y[0] + margin <= y)
            & (y <= self.y[1] - margin)
        )

    def contains(self, xy, margin: float = 0.0) -> bool:
        return bool(self.inside(xy, margin))

    def corners(self) -> np.ndarray:
        """(4, 2) corners in {B}, around the rectangle."""
        (x0, x1), (y0, y1) = self.x, self.y
        return self.base(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))

    @property
    def center(self) -> np.ndarray:
        return self.base(np.array([sum(self.x) / 2, sum(self.y) / 2]))

    def grown(self, by: float) -> "Rect":
        return Rect((self.x[0] - by, self.x[1] + by), (self.y[0] - by, self.y[1] + by), self.yaw)

    def overlaps(self, other: "Rect") -> bool:
        """Whether their insides overlap (edges touching don't)."""
        return not apart(self.corners(), other.corners())


@dataclass(frozen=True)
class Box:
    """Box: x and y ranges in a frame turned `yaw` about the arm's base from {B}, and z."""

    name: str
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]
    yaw: float = 0.0

    @property
    def footprint(self) -> Rect:
        return Rect(self.x, self.y, self.yaw)

    def contains(self, point, margin: float = 0.0) -> bool:
        """Whether `point` is inside; with a margin > 0, also if it is that close outside."""
        if not self.z[0] - margin <= point[2] <= self.z[1] + margin:
            return False
        return self.footprint.contains(point, -margin)

    @property
    def center(self) -> tuple[float, float, float]:
        x, y = self.footprint.center
        return float(x), float(y), sum(self.z) / 2

    @property
    def size(self) -> tuple[float, float, float]:
        return tuple(high - low for low, high in (self.x, self.y, self.z))


@dataclass(frozen=True)
class ObservationPose:
    """Where the arm looks at the table from: taught joint positions, or a camera pose."""

    name: str
    joints: tuple[float, ...] | None = None  # rad, in the robot's joint order
    camera: np.ndarray | None = None  # 4x4 T_base_camera, looking straight down


@dataclass
class MotionLimits:
    tcp_speed_max: float = 0.25  # m/s, every motion (SF-21, AS-42)
    tcp_accel_max: float = 0.5  # m/s2, straight moves (AS-43)
    approach_speed: float = 0.05  # m/s, onto the fish (AS-22)
    carry_speed: float = 0.20  # m/s, straight moves with a fish
    free_speed: float = 0.25  # m/s, straight moves without a fish
    # Point-to-point: shares of the joint limits, lowered where any point of the arm would be
    # too fast. With a fish on the cups (a carry that can't go straight):
    ptp_velocity_scale: float = 0.30
    ptp_acceleration_scale: float = 0.30
    # Without one (to look, to the grasp, back): mostly the wrist turning, which hardly moves
    # the TCP (at 0.10 a half turn took 10 s)
    free_ptp_velocity_scale: float = 0.30
    free_ptp_acceleration_scale: float = 0.30
    max_joint_travel_deg: float = 200.0  # a plan that turns a joint further is refused
    goal_tolerance: float = 0.002  # m: a move ending further from its target failed (AS-12)
    planning_time: float = 5.0  # s
    pilz_max_trans_vel: float = 1.0  # MoveIt's pilz_cartesian_limits.yaml, if it can't be read
    pilz_max_trans_acc: float = 2.25
    # A straight carry turns the tool the short way, which can wind the wrist (j6) into its
    # stop where the planned turn goes the other way round: then carry point-to-point
    carry_ptp_fallback: bool = True
    # Lift, carry and lower as one trajectory, each corner rounded by up to this (m), where
    # the arm can plan that (MoveIt with Pilz's sequence service); 0: a stop at each corner
    blend_radius: float = 0.05
    # Every speed above (tcp_speed_max, approach, carry and free speeds) and the ptp scales
    # (at most 1) times this, at load: 1.5 runs half as fast again, 0.5 half as fast
    speed_scale: float = 1.0

    def scaled(self) -> "MotionLimits":
        """A copy with speed_scale applied (and set to 1: applying it again changes nothing)."""
        k = self.speed_scale
        if k <= 0:
            raise WorkcellError("motion.speed_scale must be above 0")
        return dataclasses.replace(
            self,
            tcp_speed_max=self.tcp_speed_max * k,
            approach_speed=self.approach_speed * k,
            carry_speed=self.carry_speed * k,
            free_speed=self.free_speed * k,
            ptp_velocity_scale=min(self.ptp_velocity_scale * k, 1.0),
            ptp_acceleration_scale=min(self.ptp_acceleration_scale * k, 1.0),
            free_ptp_velocity_scale=min(self.free_ptp_velocity_scale * k, 1.0),
            free_ptp_acceleration_scale=min(self.free_ptp_acceleration_scale * k, 1.0),
            speed_scale=1.0,
        )

    def ptp_scales(self, holding: bool) -> tuple[float, float]:
        """(velocity, acceleration) scale of a point-to-point move with or without a fish."""
        if holding:
            return self.ptp_velocity_scale, self.ptp_acceleration_scale
        return self.free_ptp_velocity_scale, self.free_ptp_acceleration_scale


@dataclass
class GraspSettings:
    """Table AS-1. Distances in meters, times in seconds."""

    pregrasp_distance: float = 0.10  # above the grasp point
    press_distance: float = 0.010  # past the grasp point, compressing the bellows
    dry_run_standoff: float = 0.05  # dry run: stop this far short of the fish (CS-93)
    lift_length_share: float = 0.6  # lift height = this share of the fish's length + margin
    lift_margin: float = 0.05
    lift_height_max: float = 0.50  # above the table, whatever the fish's length
    # Carried just over what vision saw on the way (control's carry_over_seen): a held fish
    # hangs its height plus this share of its length below the cups (its ends droop)
    droop_share: float = 0.10
    release_clearance: float = 0.015  # cup faces above the fish's resting height (AS-24)
    retreat_distance: float = 0.10
    seal_timeout: float = 1.0  # no hold this long after the approach: E_NO_SEAL
    seal_dwell: float = 0.6  # without a vacuum switch: wait this long for the vacuum to build
    release_dwell: float = 0.6  # without a vacuum switch: wait this long for it to let go
    drop_time: float = 0.1  # holding not reported this long while carrying: E_DROP
    release_timeout: float = 1.0  # vacuum still there this long after release: E_RELEASE
    max_approach_tilt_deg: float = 15.0  # the cups lean at most this far onto a fish (AS-21)
    # Feeling for the fish (arms that report joint torques): from feel_start above where
    # vision saw it, down at feel_speed until contact_force pushes back, then press_distance
    # on (or to press_force_max). Nothing by feel_max_depth: E_NO_SEAL. Tune the forces with
    # --mode check. False: blind, to the expected surface + press_distance
    feel_contact: bool = True
    feel_start: float = 0.015  # m
    feel_speed: float = 0.02  # m/s
    contact_force: float = 15.0  # N pushing back: the cups are on the fish
    press_force_max: float = 40.0  # N: stop pressing, whatever press_distance says
    feel_max_depth: float = 0.015  # m past the expected surface with no contact: E_NO_SEAL
    # m: the deepest the cups ever go past the fish's measured surface, feeling or not (past
    # the bellows' stroke the arm pushes into the fish; the table's clearance still holds)
    max_press: float = 0.015
    # Controller commands sent before pressing and after the hold is confirmed, e.g. the
    # controller's ImpedanceControlStartStop(...) for a compliant wrist (parameters still to
    # be found on the arm)
    press_start_commands: tuple[str, ...] = ()
    press_end_commands: tuple[str, ...] = ()


@dataclass
class GripperSettings:
    """How the vacuum is switched (AS-30): "serial" or "http", the ESP32 valve board over USB
    or Wi-Fi (it can't tell whether the cups hold: the camera confirms that); "controller",
    the control box's I/O with a vacuum switch. Test: python Arm/scripts/gripper_bench.py on"""

    driver: str = "serial"
    serial_port: str = "/dev/ttyACM0"  # Windows: COM3, ...
    serial_baud: int = 115200
    http_host: str = ""  # the board's address; 192.168.4.1 on its own access point
    valve_timeout: float = 2.0  # s to wait for the board's answer
    valve_inverted: bool = False  # True: the vacuum is on while the valve is off
    # driver "controller" only
    vacuum_do: int = 0
    blowoff_do: int = 1
    holding_di: int = 0  # vacuum switch output 1: on at the holding threshold (AS-31)
    vacuum_di: int = 1  # vacuum switch output 2: on while vacuum is 2.5 kPa or more (AS-33)
    vacuum_switch: bool = True  # False: no switch wired; the hold is checked by vision only
    blowoff_time: float = 0.2  # s; 0: no blow-off
    state_timeout: float = 0.5  # s without an I/O reading: gripper error (Table AS-4)


@dataclass
class Workcell:
    verified: bool  # a person measured this cell and set every value; the real arm needs it
    group: str
    base_frame: str
    tip_link: str
    joints: tuple[str, ...]
    tcp: np.ndarray  # 4x4 T_tip_tcp: cup face center, z out of the cups, x along the footprint
    camera: np.ndarray  # 4x4 T_tip_camera: the camera's optical frame (hand-eye calibration)
    calibrated: bool
    calibration_version: str
    tool_box: Box | None  # cups, bracket and camera as a box in the tip link frame (collisions)
    table_z: float
    table_clearance: float  # the cups and the camera stay at least this far above the table
    work_zone: Box
    pick_area: Rect
    placement_zone: Rect
    exclusion_zones: list[Box]
    observation_poses: list[ObservationPose]
    placement_heading: float  # rad (AS-52)
    slots: list[tuple[float, float]]
    # rad the layout (zones, slots, observation poses, heading) is turned about the base
    cell_yaw: float = 0.0
    # Camera height above the table (m) for a look centered on one fish; None: no such looks
    close_look_height: float | None = None
    # How far the last joint may turn (rad): the vacuum tube must not wind up
    wrist_range: tuple[float, float] = tuple(math.radians(v) for v in WRIST_RANGE_DEG)
    motion: MotionLimits = field(default_factory=MotionLimits)
    grasp: GraspSettings = field(default_factory=GraspSettings)
    gripper: GripperSettings = field(default_factory=GripperSettings)
    # The arm's own body (links and gripper) as spheres: paths and poses that run the arm
    # into itself are refused; None: not checked
    collision: CollisionModel | None = None
    source: Path | None = None

    # -- frames ------------------------------------------------------------
    def tcp_of_tip(self, t_base_tip: np.ndarray) -> np.ndarray:
        return t_base_tip @ self.tcp

    def tip_of_tcp(self, t_base_tcp: np.ndarray) -> np.ndarray:
        return t_base_tcp @ invert(self.tcp)

    def camera_of_tcp(self, t_base_tcp: np.ndarray) -> np.ndarray:
        return t_base_tcp @ invert(self.tcp) @ self.camera

    def tcp_of_camera(self, t_base_camera: np.ndarray) -> np.ndarray:
        return t_base_camera @ invert(self.camera) @ self.tcp

    def close_look_camera(self, xy, yaw: float) -> np.ndarray:
        """T_base_camera looking straight down at `xy` from close_look_height, the image's
        x axis (its long side) along `yaw`."""
        return tool_down((float(xy[0]), float(xy[1]), self.table_z + self.close_look_height), yaw)

    def observation_tcp(self, pose: ObservationPose) -> np.ndarray | None:
        """TCP pose of an observation pose given as a camera pose (None for taught joints)."""
        return None if pose.camera is None else self.tcp_of_camera(pose.camera)

    # -- the pick area (CS-13) ---------------------------------------------
    def in_pick_area(self, xy) -> bool:
        """Whether a fish's middle seen at `xy` counts as in the pick area."""
        return self.pick_area.contains(xy, -PICK_AREA_TOLERANCE)

    @property
    def pick_area_seen(self) -> Rect:
        """The pick area as vision checks it: PICK_AREA_TOLERANCE wider."""
        return self.pick_area.grown(PICK_AREA_TOLERANCE)

    # -- limits (SF-10, SF-13) ---------------------------------------------
    def pose_problem(
        self,
        t_base_tcp: np.ndarray,
        fish_length: float = 0.0,
        work_zone: bool = True,
        fish_middle_x: float = 0.0,
    ) -> str | None:
        """
        Why the tool may not be at this TCP pose, or None: the TCP, the camera and (with
        `fish_length`) both ends of a held fish, lying along the TCP's x with its middle
        `fish_middle_x` from it, outside every exclusion zone, inside the work zone (unless
        `work_zone` is False) and clear of the table.
        """
        tcp = t_base_tcp[:3, 3]
        points = [("TCP", tcp, True), ("camera", self.camera_of_tcp(t_base_tcp)[:3, 3], True)]
        if fish_length > 0:
            x = t_base_tcp[:3, 0]
            middle = tcp + x * fish_middle_x
            ends = (middle + x * fish_length / 2, middle - x * fish_length / 2)
            points += [("fish end", end, False) for end in ends]
        zone = self.work_zone
        floor = self.table_z + self.table_clearance
        for name, point, is_tool in points:
            for exclusion in self.exclusion_zones:
                if exclusion.contains(point):
                    return (
                        f"{name} would enter the exclusion zone '{exclusion.name}' at {_mm(point)}"
                    )
            over_table = zone.footprint.contains(point, -1e-9)
            if work_zone and (not over_table or point[2] > zone.z[1] + 1e-9):
                return f"{name} would leave the work zone at {_mm(point)}"
            if over_table and is_tool and point[2] < floor - 1e-9:
                return (
                    f"{name} would be {(point[2] - self.table_z) * 1000:.1f} mm above the table "
                    f"(minimum {self.table_clearance * 1000:.1f} mm)"
                )
        return None

    # -- self-check ----------------------------------------------------------
    def problems(self) -> list[str]:
        """What is wrong with the workcell's own values (empty = consistent)."""
        found = []
        zone = self.work_zone.footprint
        for name, rect in (("pick area", self.pick_area), ("placement zone", self.placement_zone)):
            if not zone.inside(rect.corners(), -1e-9).all():
                found.append(f"the {name} is not inside the work zone")
        if self.pick_area.overlaps(self.placement_zone):
            found.append("the placement zone overlaps the pick area (AS-51)")
        if not self.slots:  # one is enough: placed fish are taken away, the slots used in turn
            found.append("the placement zone needs a slot (AS-51)")
        for i, slot in enumerate(self.slots, 1):
            if not self.placement_zone.contains(slot):
                found.append(f"slot {i} is outside the placement zone")
        if not self.observation_poses:
            found.append("no observation pose")
        if self.close_look_height is not None and self.close_look_height <= 0.1:
            found.append("observation.close_height must be above 0.1 m")
        for pose in self.observation_poses:
            tcp = self.observation_tcp(pose)
            if tcp is not None and (problem := self.pose_problem(tcp)):
                found.append(f"observation pose '{pose.name}': {problem}")
            if pose.joints is not None and len(pose.joints) != len(self.joints):
                found.append(f"observation pose '{pose.name}' needs {len(self.joints)} joints")
            elif pose.joints is not None and not (
                self.wrist_range[0] <= pose.joints[-1] <= self.wrist_range[1]
            ):
                found.append(f"observation pose '{pose.name}' turns the wrist past its range")
        if self.work_zone.z[0] < self.table_z - 1e-9:
            found.append("the work zone starts below the table")
        limits = self.motion
        for name in ("approach_speed", "carry_speed", "free_speed"):
            if not 0 < getattr(limits, name) <= limits.tcp_speed_max:
                found.append(f"motion.{name} must be above 0 and at most tcp_speed_max")
        scales = (*limits.ptp_scales(True), *limits.ptp_scales(False))
        if not all(0 < scale <= 1 for scale in scales):
            found.append("motion.*ptp_*_scale must be above 0 and at most 1")
        g = self.grasp
        if not 0 < g.max_press:
            found.append("grasp.max_press must be above 0")
        if not 0 <= g.press_distance <= g.max_press:
            found.append("grasp.press_distance must be at least 0 and at most max_press")
        if self.gripper.driver not in ("serial", "http", "controller"):
            found.append("gripper.driver must be 'serial', 'http' or 'controller'")
        elif self.gripper.driver == "serial" and not self.gripper.serial_port:
            found.append("gripper.serial_port is empty")
        elif self.gripper.driver == "http" and not self.gripper.http_host:
            found.append("gripper.http_host is empty")
        return found


def _mm(point) -> str:
    return "(" + ", ".join(f"{v * 1000:.0f}" for v in point) + ") mm"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_workcell(path: Path | None = None, panel: Path | None = PANEL_FILE) -> Workcell:
    """The workcell of a YAML file (default: Arm/configs/workcell.yaml) with the control
    panel's `workcell` section on top (`panel=None`: without it), checked."""
    import yaml

    path = path or DEFAULT_FILE
    if not path.is_file():
        raise WorkcellError(f"workcell file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        workcell = workcell_from_mapping(merged(data, panel_section(panel, "workcell")))
    except (KeyError, TypeError, ValueError, yaml.YAMLError) as e:
        detail = f"missing '{e.args[0]}'" if isinstance(e, KeyError) else str(e)
        raise WorkcellError(f"{path.name}: {detail}") from None
    workcell.source = path
    problems = workcell.problems()
    if problems:
        raise WorkcellError(f"{path.name}: " + "; ".join(problems))
    return workcell


def workcell_from_mapping(data: dict) -> Workcell:
    allowed = {"verified", "robot", "tool", "camera", "table", "cell_yaw_deg", "zones",
               "observation", "placement", "motion", "grasp", "gripper"}  # fmt: skip
    _only(data, "workcell", allowed)
    robot, tool, camera, table = data["robot"], data["tool"], data["camera"], data["table"]
    zones, observation, placement = data["zones"], data["observation"], data["placement"]
    table_z = float(table["z"])
    yaw = math.radians(float(data.get("cell_yaw_deg", 0.0)))
    work = zones["work"]
    body = tool.get("body")
    model = tool.get("collision_model")

    poses = []
    for i, entry in enumerate(observation["poses"], 1):
        _only(entry, f"observation pose {i}", {"name", "joints_deg", "camera_xy", "yaw_deg"})
        name = str(entry.get("name", f"pose {i}"))
        if "joints_deg" in entry:
            joints = tuple(math.radians(float(v)) for v in entry["joints_deg"])
            poses.append(ObservationPose(name, joints=joints))
        else:  # in the cell's frame, turned with it
            x, y = turn_xy([float(v) for v in entry["camera_xy"]], yaw)
            z = table_z + float(observation["height"])
            look = math.radians(float(entry.get("yaw_deg", 0.0))) + yaw
            poses.append(ObservationPose(name, camera=tool_down((x, y, z), look)))

    return Workcell(
        verified=bool(data.get("verified", False)),
        group=str(robot["group"]),
        base_frame=str(robot["base_frame"]),
        tip_link=str(robot["tip_link"]),
        joints=tuple(str(j) for j in robot["joints"]),
        tcp=_pose(tool["tcp"]),
        camera=_pose(camera["mount"]),
        calibrated=bool(camera.get("calibrated", False)),
        calibration_version=str(camera.get("calibration_version", "")),
        tool_box=None if body is None else Box("tool", *(_range(body[k]) for k in "xyz")),
        wrist_range=tuple(
            math.radians(v) for v in _range(tool.get("wrist_range_deg", WRIST_RANGE_DEG))
        ),
        table_z=table_z,
        table_clearance=float(table.get("clearance", 0.005)),
        work_zone=Box(
            "work zone",
            _range(work["x"]),
            _range(work["y"]),
            (table_z, table_z + float(work["height"])),
            yaw,
        ),
        pick_area=_rect(zones["pick_area"], yaw),
        placement_zone=_rect(zones["placement"], yaw),
        exclusion_zones=[
            Box(str(z["name"]), _range(z["x"]), _range(z["y"]), _range(z["z"]), yaw)
            for z in zones.get("exclusion") or []
        ],
        observation_poses=poses,
        close_look_height=(
            float(observation["close_height"])
            if observation.get("close_height") is not None
            else None
        ),
        placement_heading=math.radians(float(placement.get("heading_deg", HEADING_DEG))) + yaw,
        slots=[tuple(float(v) for v in turn_xy(slot, yaw)) for slot in placement["slots"]],
        cell_yaw=yaw,
        motion=_settings(MotionLimits, data.get("motion"), "motion").scaled(),
        grasp=_settings(GraspSettings, data.get("grasp"), "grasp"),
        gripper=_settings(GripperSettings, data.get("gripper"), "gripper"),
        collision=load_collision_model(DEFAULT_FILE.parent / model) if model else None,
    )


def _only(data, where: str, allowed: set[str]) -> None:
    if not isinstance(data, dict):
        raise TypeError(f"{where}: expected a mapping")
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{where}: unknown entry {', '.join(unknown)}")


def _range(values) -> tuple[float, float]:
    low, high = (float(v) for v in values)
    if low >= high:
        raise ValueError(f"range [{low}, {high}] must be [min, max]")
    return low, high


def _rect(data: dict, yaw: float = 0.0) -> Rect:
    return Rect(_range(data["x"]), _range(data["y"]), yaw)


def _pose(data: dict) -> np.ndarray:
    _only(data, "pose", {"xyz", "rpy_deg"})
    rpy = [math.radians(float(v)) for v in data.get("rpy_deg", (0, 0, 0))]
    return transform([float(v) for v in data["xyz"]], rpy)


def _settings(cls, data: dict | None, where: str):
    data = data or {}
    _only(data, where, {f.name for f in dataclasses.fields(cls)})
    return cls(**data)


def describe(workcell: Workcell) -> list[str]:
    """A few lines for the operator: what this workcell is (zones and heading as the files
    have them, in the cell's frame)."""
    pick, place = workcell.pick_area, workcell.placement_zone
    turn = math.degrees(workcell.cell_yaw)
    heading = math.degrees(math.remainder(workcell.placement_heading - workcell.cell_yaw, math.tau))
    return [
        f"table at z = {workcell.table_z * 1000:.0f} mm; work zone {_span(workcell.work_zone)}"
        + (f"; the cell turned {turn:.1f} deg about the arm" if abs(turn) > 1e-6 else ""),
        (
            f"pick area x {_pair(pick.x)}, y {_pair(pick.y)} mm; placement zone "
            f"x {_pair(place.x)}, y {_pair(place.y)} mm, {len(workcell.slots)} slots, "
            f"heading {heading:.0f} deg"
        ),
        (
            f"{len(workcell.observation_poses)} observation pose(s); "
            f"camera calibration: {workcell.calibration_version or 'none'}"
            f"{'' if workcell.calibrated else ' (NOT calibrated)'}"
        ),
    ]


def _pair(values) -> str:
    return f"{values[0] * 1000:.0f}..{values[1] * 1000:.0f}"


def _span(box: Box) -> str:
    return f"x {_pair(box.x)}, y {_pair(box.y)}, z {_pair(box.z)} mm"
