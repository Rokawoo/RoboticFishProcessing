"""Shared by the arm, control and simulation tests: the default workcell with the tests'
own layout (and changes), a clock that only moves when told, a fake control box I/O and a
small inverse kinematics solver."""

import copy
import re
from pathlib import Path

import numpy as np
import yaml
from rfp_arm.kinematics import FR5, Chain
from rfp_arm.layout import Layout, with_layout
from rfp_arm.workcell import DEFAULT_FILE, Workcell, workcell_from_mapping

# The FR5 reaching forward over the table with the tool pointing down, well inside its
# joint limits: where solve_ik starts from
SEED = np.radians([20.0, -100.0, -100.0, -70.0, 90.0, -60.0])

# The layout the tests are written for: the placeholder cell in front of the arm (+X), its
# placement zone on the +Y side. The shipped layout is the real cell's, and the setup
# editor saves into those files: tests take this one so neither breaks them.
TEST_LAYOUT = Layout(
    work={"x": [-0.40, 1.30], "y": [-0.85, 0.85], "height": 1.0},
    pick_area={"x": [0.20, 0.60], "y": [-0.35, 0.15]},
    placement_zone={"x": [0.15, 0.55], "y": [0.30, 0.72]},
    exclusions=[
        {"name": "operator side", "x": [1.00, 1.30], "y": [-0.85, 0.85], "z": [0.00, 1.50]}
    ],
    poses=[
        {"name": "right", "camera_xy": [0.40, -0.18], "yaw_deg": -90.0},
        {"name": "left", "camera_xy": [0.40, 0.02], "yaw_deg": -90.0},
    ],
    heading_deg=0.0,
    slots=[[0.36, 0.37], [0.20, 0.57]],
)


# The camera mount and look height the tests are written for: the shipped ones are the real
# cell's, measured and saved by calibration
TEST_CAMERA = {
    "mount": {"xyz": [0.0, -0.104, 0.163], "rpy_deg": [0, 0, 0]},
    "calibrated": False,
    "calibration_version": "nominal-0",
}
TEST_LOOK_HEIGHT = 0.45
TEST_TABLE_Z = 0.0  # the shipped table.z is the real cell's, from its touch-off


def use_test_camera(workcell_file: Path) -> None:
    """Writes TEST_CAMERA, TEST_LOOK_HEIGHT and TEST_TABLE_Z into a copy of the shipped
    workcell file."""
    text = workcell_file.read_text(encoding="utf-8")
    mount = TEST_CAMERA["mount"]
    for key, value in (
        ("mount", f"{{xyz: {mount['xyz']}, rpy_deg: {mount['rpy_deg']}}}"),
        ("calibrated", "false"),
        ("height", str(TEST_LOOK_HEIGHT)),
        ("z", str(TEST_TABLE_Z)),
    ):
        text, count = re.subn(rf"(?m)^  {key}: [^#\n]*", f"  {key}: {value}  ", text)
        assert count == 1, key
    workcell_file.write_text(text, encoding="utf-8")


def frozen_layout() -> Layout:
    """A copy of TEST_LAYOUT, to change."""
    return copy.deepcopy(TEST_LAYOUT)


def workcell_data() -> dict:
    """The mapping of Arm/configs/workcell.yaml with the tests' layout, camera mount, look
    height and table, to change and load."""
    data = yaml.safe_load(DEFAULT_FILE.read_text(encoding="utf-8"))
    for section in ("motion", "grasp", "gripper"):  # the defaults, to change in a test
        data.setdefault(section, {})
    data["camera"].update(copy.deepcopy(TEST_CAMERA))
    data["observation"]["height"] = TEST_LOOK_HEIGHT
    data["table"]["z"] = TEST_TABLE_Z
    return with_layout(data, TEST_LAYOUT)


def make_workcell(change=None) -> Workcell:
    """The default workcell; `change(data)` edits its mapping first."""
    data = workcell_data()
    if change is not None:
        change(data)
    workcell = workcell_from_mapping(data)
    assert workcell.problems() == []
    return workcell


class FakeClock:
    """clock() and sleep() for code that waits: time passes only in sleep() and advance()."""

    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeIO:
    """Control box I/O (gripper.GripperIO) with outputs that just remember their state."""

    def __init__(self):
        self.outputs: dict[int, bool] = {}
        self.inputs: dict[int, bool] = {}
        self.calls: list[tuple[int, bool]] = []
        self.seconds_since_reading = 0.0

    def set_output(self, index: int, on: bool) -> None:
        self.outputs[index] = on
        self.calls.append((index, on))

    def output(self, index: int) -> bool | None:
        return self.outputs.get(index, False)

    def input(self, index: int) -> bool | None:
        return self.inputs.get(index, False)

    def age(self) -> float:
        return self.seconds_since_reading


def _twist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """6-vector taking pose a to pose b: translation, then rotation vector (base frame)."""
    r = b[:3, :3] @ a[:3, :3].T
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    rotation = axis / 2 if angle < 1e-6 else axis / (2 * np.sin(angle)) * angle
    return np.concatenate([b[:3, 3] - a[:3, 3], rotation])


def solve_ik(target_tip: np.ndarray, seed=SEED, chain: Chain = FR5, steps: int = 300):
    """Joint positions putting the tip link at `target_tip` (damped least squares from
    `seed`), or None. Enough for tests; the real arm's IK is MoveIt's."""
    seed = np.array(seed, float)
    q = seed.copy()
    lower = np.array([j.lower for j in chain.joints])
    upper = np.array([j.upper for j in chain.joints])
    for _ in range(steps):
        now = chain.fk(q)
        error = _twist(now, target_tip)
        if np.linalg.norm(error[:3]) < 1e-7 and np.linalg.norm(error[3:]) < 1e-6:
            # the same angles, as near to the seed as the joint limits allow
            q = q - 2 * np.pi * np.round((q - seed) / (2 * np.pi))
            q = np.where(q > upper, q - 2 * np.pi, np.where(q < lower, q + 2 * np.pi, q))
            return q if ((q >= lower) & (q <= upper)).all() else None
        jacobian = np.zeros((6, len(q)))
        for i in range(len(q)):
            bumped = q.copy()
            bumped[i] += 1e-6
            jacobian[:, i] = _twist(now, chain.fk(bumped)) / 1e-6
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-6 * np.eye(6), error)
        q = q + np.clip(step, -0.3, 0.3)
    return None
