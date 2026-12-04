"""
The virtual cell's state: the arm's joints, the fish on the table and on the cups, and the
little physics the cycle needs. Each cup is a ray along the tool's axis that touches within
its stroke and pushes back like a spring; the vacuum holds a fish once enough cups touch. A
held fish moves with the cups once they lift; let go, it lies flat where it is.
"""

from collections.abc import Callable

import numpy as np
import vtk
from rfp_arm.kinematics import FR5, Chain
from rfp_arm.poses import from_parts, invert, rot_z, yaw_of
from rfp_arm.workcell import Workcell
from rfp_vision.geometry import Intrinsics, to_frame
from rfp_vision.settings import VisionSettings

from rfp_sim.assets import FishModel
from rfp_sim.settings import SimSettings

STARTS = np.radians(  # postures tried for the first observation pose (elbow up, tool down)
    [[20, -100, -100, -70, 90, -60], [160, -80, 100, -110, -90, 0], [0, -90, -90, -90, 90, 0],
     [180, -90, 90, -90, -90, 0], [-90, -90, -90, -90, 90, 0], [90, -90, 90, -90, -90, 0]]
)  # fmt: skip
BASE_CLEARANCE = 0.15  # m from the arm's base axis that a fish on the table stays
BACK_OFF = 0.05  # m behind a cup face where its ray starts
REACH = 0.05  # m in front of it where the ray ends


class Fish:
    def __init__(self, name: str, model: FishModel, pose: np.ndarray):
        self.name = name
        self.model = model
        self.pose = pose  # 4x4 in {B}
        self.held: np.ndarray | None = None  # T_tcp_fish while on the cups
        self.taken_from: np.ndarray | None = None  # placed, then taken away: where it lay
        self._locator = _locator(model)

    def hit(self, start: np.ndarray, end: np.ndarray) -> float | None:
        """Distance from `start` (in {B}) to where the segment first meets the fish."""
        if self.taken_from is not None:
            return None
        return self._hit(start, end, self.pose)

    def top_at(self, xy, pose: np.ndarray | None = None) -> float | None:
        """z in {B} where a vertical line at `xy` first meets the fish from above, lying at
        `pose` (default: where it lies). None: the line misses it."""
        pose = self.pose if pose is None else pose
        high = float(pose[2, 3]) + 1.0
        start, end = np.array([xy[0], xy[1], high]), np.array([xy[0], xy[1], high - 2.0])
        distance = self._hit(start, end, pose)
        return None if distance is None else high - distance

    def _hit(self, start: np.ndarray, end: np.ndarray, pose: np.ndarray) -> float | None:
        to_fish = invert(pose)
        a, b = (to_frame(to_fish, p)[0] for p in (start, end))
        points = vtk.vtkPoints()
        if (
            not self._locator.IntersectWithLine(a, b, points, None)
            or points.GetNumberOfPoints() == 0
        ):
            return None
        hits = np.array([points.GetPoint(i) for i in range(points.GetNumberOfPoints())])
        return float(np.linalg.norm(hits - a, axis=1).min())

    def outline(self) -> np.ndarray:
        """Top-view outline in {B} (n, 2), as it lies."""
        xy = self.model.outline
        return xy @ self.pose[:2, :2].T + self.pose[:2, 3]


class World:
    def __init__(
        self,
        workcell: Workcell,
        settings: SimSettings,
        model: FishModel,
        chain: Chain = FR5,
        lens: Intrinsics | None = None,
    ):
        """`lens`: the camera's image size and field of view (VisionSettings.lens())."""
        self.workcell = workcell
        self.settings = settings
        self.lens = lens if lens is not None else VisionSettings().lens()
        self.model = model
        self.chain = chain
        self.fish: list[Fish] = []
        self.vacuum = False
        self.listeners: list[Callable[[], None]] = []  # called after every change
        self._drop = settings.drop
        self._grabbed_at: np.ndarray | None = None
        self.joints = self.start_joints()
        self.relaxed_wrist = float(self.joints[-1])  # the vacuum tube hangs untwisted here

    # -- arm -------------------------------------------------------------------
    def start_joints(self) -> np.ndarray:
        """The arm at the first observation pose in the posture the layout check assumes
        (facing it, elbow up, the wrist in its range; layout.reach_joints), else in any
        posture with the wrist (last joint) as near 0 as it goes."""
        from rfp_arm.layout import reach_joints

        first = self.workcell.observation_poses[0]
        if first.joints is not None:
            return np.array(first.joints, float)
        tcp = self.workcell.observation_tcp(first)
        facing = reach_joints(self.workcell, tcp, self.chain)
        if facing is not None:
            return facing
        tip = self.workcell.tip_of_tcp(tcp)
        found = [q for q in (self.chain.ik(tip, seed) for seed in STARTS) if q is not None]
        if not found:
            raise ValueError("the arm can't reach the first observation pose")
        return min(found, key=lambda q: abs(q[-1]))

    def tip(self) -> np.ndarray:
        return self.chain.fk(self.joints)

    def tcp(self) -> np.ndarray:
        return self.workcell.tcp_of_tip(self.tip())

    def camera_pose(self) -> np.ndarray:
        return self.workcell.camera_of_tcp(self.tcp())

    def set_joints(self, joints) -> None:
        self.joints = np.array(joints, float)
        tcp = self.tcp()
        held = self.holding
        if held is not None:
            follows = tcp @ held.held
            if follows[2, 3] < self.workcell.table_z - 1e-9:  # pressed on: the table holds it up
                held.held = self._hanging(tcp, held)
            else:  # lifting or moving: it comes along
                held.pose = follows
            if self._should_drop(tcp):
                self._drop = ""
                self.let_go()
        elif self.vacuum:
            self.try_grab()
        self.changed()

    def changed(self) -> None:
        for listener in self.listeners:
            listener()

    # -- cups and fish -----------------------------------------------------------
    def cups(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """(center of the cup face, tool axis) of each cup, in {B}."""
        tcp = self.tcp()
        axis = tcp[:3, 2]
        s = self.settings
        return [
            (tcp[:3, :3] @ (x, y, 0.0) + tcp[:3, 3], axis)
            for x in s.cup_rows
            for y in s.cup_columns
        ]

    def cup_gaps(self) -> list[tuple[float | None, Fish | None]]:
        """Per cup: (m from its face to the fish ahead, < 0 when pressed in; that fish)."""
        result = []
        for center, axis in self.cups():
            start, end = center - axis * BACK_OFF, center + axis * REACH
            best = (None, None)
            for fish in self.fish:
                distance = fish.hit(start, end)
                if distance is not None and (best[0] is None or distance - BACK_OFF < best[0]):
                    best = (distance - BACK_OFF, fish)
            result.append(best)
        return result

    def contact_force(self) -> float:
        """N the fish pushes back on the cups: springs while they compress, stiff beyond."""
        s = self.settings
        force = 0.0
        for gap, _ in self.cup_gaps():
            if gap is not None and gap < 0:
                pressed = -gap
                force += s.cup_stiffness * min(pressed, s.cup_stroke)
                force += 20 * s.cup_stiffness * max(0.0, pressed - s.cup_stroke)
        return force

    def _hanging(self, tcp: np.ndarray, fish: Fish) -> np.ndarray:
        """T_tcp_fish of a fish the cups press onto the table, as it will hang once lifted:
        the bellows spring back by what they are pressed in (cups_spring_back), so it hangs
        that much farther along the tool than now (the camera's hold check sees it so)."""
        relative = invert(tcp) @ fish.pose
        if self.settings.cups_spring_back:
            pressed = [-gap for gap, f in self.cup_gaps() if f is fish and gap is not None]
            pressed = [p for p in pressed if p > 0]
            if pressed:
                relative[2, 3] += min(float(np.median(pressed)), self.settings.cup_stroke)
        return relative

    @property
    def holding(self) -> Fish | None:
        return next((f for f in self.fish if f.held is not None), None)

    def set_vacuum(self, on: bool) -> None:
        self.vacuum = on
        if on:
            self.try_grab()
        else:
            self.let_go()
        self.changed()

    def try_grab(self) -> Fish | None:
        """With the vacuum on: hold the fish that enough cups touch."""
        touching: dict[int, int] = {}
        for gap, fish in self.cup_gaps():
            if gap is not None and gap <= self.settings.seal_gap:
                touching[id(fish)] = touching.get(id(fish), 0) + 1
        for fish in self.fish:
            if touching.get(id(fish), 0) >= self.settings.seal_cups:
                tcp = self.tcp()
                fish.held = self._hanging(tcp, fish)  # sealed already pressed in, perhaps
                self._grabbed_at = tcp[:3, 3].copy()
                self.take_away_placed()
                return fish
        return None

    def take_away_placed(self) -> None:
        """Placed fish are taken away (by hand, or a conveyor) before their slot is used
        again: by the time the next fish is on the cups, those lying in the placement zone
        are gone, remembered where they lay."""
        for fish in self.fish:
            lying = fish.held is None and fish.taken_from is None
            if lying and self.workcell.placement_zone.contains(fish.pose[:2, 3]):
                fish.taken_from = fish.pose.copy()

    def let_go(self) -> None:
        fish = self.holding
        if fish is not None:
            fish.held = None
            self.settle(fish)

    def settle(self, fish: Fish) -> None:
        """The fish lies down where it is, flat on the table, keeping its heading."""
        x, y = fish.pose[:2, 3]
        fish.pose = from_parts(rot_z(yaw_of(fish.pose)), (x, y, self.workcell.table_z))

    def _should_drop(self, tcp: np.ndarray) -> bool:
        if not self._drop or self._grabbed_at is None:
            return False
        moved = tcp[:3, 3] - self._grabbed_at
        if self._drop == "lift":
            return moved[2] > 0.08
        return float(np.hypot(moved[0], moved[1])) > 0.15  # "carry"

    # -- laying fish out ---------------------------------------------------------------
    def place_fish(self, count: int, seed: int) -> list[str]:
        """Lay `count` fish on the table where an observation pose sees all of each, apart.
        Returns a warning for each fish that found no place."""
        s = self.settings
        rng = np.random.default_rng(seed)
        intrinsics = self.lens
        cameras = [self._observation_camera(p) for p in self.workcell.observation_poses]
        warnings = []
        for i in range(count):
            for _ in range(2000):
                camera = cameras[rng.integers(len(cameras))]
                yaw = yaw_of(camera) + rng.choice([0.0, np.pi])
                yaw += np.radians(rng.uniform(-s.max_heading_offset_deg, s.max_heading_offset_deg))
                along = np.array([np.cos(yaw), np.sin(yaw)])
                across = np.array([-along[1], along[0]])
                center = (
                    camera[:2, 3]
                    + along * rng.uniform(-0.05, 0.05)
                    + across * rng.uniform(-0.08, 0.08)
                )
                pose = from_parts(rot_z(yaw), (center[0], center[1], self.workcell.table_z))
                fish = Fish(f"fish {i + 1}", self.model, pose)
                if self._fits(fish, camera, intrinsics):
                    self.fish.append(fish)
                    break
            else:
                warnings.append(f"no free place in view for fish {i + 1}")
        self.changed()
        return warnings

    def _observation_camera(self, pose) -> np.ndarray:
        if pose.camera is not None:
            return pose.camera
        return self.workcell.camera_of_tcp(self.workcell.tcp_of_tip(self.chain.fk(pose.joints)))

    def _fits(self, fish: Fish, camera: np.ndarray, intrinsics: Intrinsics) -> bool:
        if not self.workcell.pick_area.contains(fish.pose[:2, 3], 0.02):
            return False
        outline = fish.outline()
        # Seen from the camera: all of the fish (a sample of its mesh) 25 px inside the frame
        points = np.asarray(fish.model.mesh.points)[:: max(1, fish.model.mesh.n_points // 4000)]
        in_camera = to_frame(invert(camera) @ fish.pose, points)
        pixels = intrinsics.project(in_camera)
        margin = 25
        inside = (
            (in_camera[:, 2] > 0).all()
            and (pixels[:, 0] >= margin).all()
            and (pixels[:, 1] >= margin).all()
            and (pixels[:, 0] <= intrinsics.width - 1 - margin).all()
            and (pixels[:, 1] <= intrinsics.height - 1 - margin).all()
        )
        return inside and self._apart(outline)

    def scatter_fish(self, count: int, seed: int) -> list[str]:
        """Lay `count` fish as they really lie: each one's middle anywhere in the pick area,
        at any heading, all of it on the table and clear of the arm's base, apart. Returns a
        warning for each fish that found no place."""
        rng = np.random.default_rng(seed)
        cell = self.workcell
        zone = cell.work_zone
        warnings = []
        for i in range(count):
            for _ in range(2000):
                pick = cell.pick_area
                xy = pick.base(np.array([rng.uniform(*pick.x), rng.uniform(*pick.y)]))
                pose = from_parts(rot_z(rng.uniform(-np.pi, np.pi)), (*xy, cell.table_z))
                fish = Fish(f"fish {i + 1}", self.model, pose)
                outline = fish.outline()
                on_table = bool(zone.footprint.inside(outline).all())
                clear = np.hypot(outline[:, 0], outline[:, 1]).min() >= BASE_CLEARANCE
                if on_table and clear and self._apart(outline):
                    self.fish.append(fish)
                    break
            else:
                warnings.append(f"no free place for fish {i + 1}")
        self.changed()
        return warnings

    def _apart(self, outline: np.ndarray) -> bool:
        """Whether a fish with this top-view outline lies 3 cm or more from every other."""
        for other in self.fish:
            gaps = np.linalg.norm(outline[:, None, :] - other.outline()[None, :, :], axis=2)
            if (
                gaps.min() < 0.03
                or _inside(outline, other.outline())
                or _inside(other.outline(), outline)
            ):
                return False
        return True


_LOCATORS: dict[int, tuple[FishModel, vtk.vtkOBBTree]] = {}


def _locator(model: FishModel) -> vtk.vtkOBBTree:
    """The model's ray-casting tree, built once (a second for a 100k-triangle fish)."""
    if id(model) not in _LOCATORS:
        tree = vtk.vtkOBBTree()
        tree.SetDataSet(model.mesh)
        tree.BuildLocator()
        _LOCATORS[id(model)] = (model, tree)  # the model is kept so its id stays unique
    return _LOCATORS[id(model)][1]


def _inside(points: np.ndarray, polygon: np.ndarray) -> bool:
    """Whether any of `points` lies inside `polygon` (even-odd rule)."""
    x, y = polygon[:, 0], polygon[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    for px, py in points[:: max(1, len(points) // 50)]:
        crosses = ((y > py) != (yn > py)) & (px < (xn - x) * (py - y) / (yn - y + 1e-12) + x)
        if np.count_nonzero(crosses) % 2:
            return True
    return False
