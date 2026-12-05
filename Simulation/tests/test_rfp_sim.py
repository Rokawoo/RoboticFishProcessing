"""Tests for the 3D simulation: fish models, the virtual cell's contact physics, the virtual
arm and camera, and a whole cycle in it. Rendering is offscreen and small; skipped without
pyvista (the `sim` extra)."""

import dataclasses
import math
import sys
import types
import zipfile
from pathlib import Path

import pytest

pv = pytest.importorskip("pyvista")
np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Arm" / "tests"))
from arm_helpers import (  # the tests' own layout
    frozen_layout,
    make_workcell,
    use_test_camera,
)
from rfp_arm.interfaces import ArmError, GripperState, MotionAborted
from rfp_arm.poses import invert, rotation_angle, tool_down, yaw_of
from rfp_sim.assets import load_fish, read_3mf, stand_in_fish
from rfp_sim.devices import VirtualArm, VirtualGripper
from rfp_sim.render import TruthDetector, VirtualCamera
from rfp_sim.settings import SimSettings, load_settings
from rfp_sim.world import Fish, World
from rfp_vision.settings import VisionSettings

CELL = make_workcell()


SMALL = VisionSettings(width=320, height=180)  # the camera as set, rendering small and fast
LENS = SMALL.lens()


def settings(**changes) -> SimSettings:
    """No pacing."""
    return SimSettings(**{"speed": 0.0, **changes})


def world_with_fish(lens=LENS, **changes) -> World:
    world = World(CELL, settings(**changes), stand_in_fish(0.65), lens=lens)
    assert world.place_fish(1, 3) == []
    return world


EVEN = -0.03  # m along the stand-in from its middle where all six cups (160 mm) reach it


def press_onto(world: World, fish: Fish, depth: float, along: float = EVEN) -> None:
    """Put the cups `depth` m below the fish's top, `along` from its middle (the arm, by IK)."""
    top = fish.model.mesh.bounds[5]
    xy = fish.pose[:2, 3] + fish.pose[:2, 0] * along
    tcp = tool_down((*xy, CELL.table_z + top - depth), yaw_of(fish.pose))
    world.set_joints(world.chain.ik(CELL.tip_of_tcp(tcp), world.joints))


# ---------------------------------------------------------------------------
# Fish models
# ---------------------------------------------------------------------------
def test_3mf_files_are_read_in_meters_with_their_build_transform(tmp_path):
    model = """<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
 <resources><object id="1" type="model"><mesh>
  <vertices><vertex x="0" y="0" z="0"/><vertex x="100" y="0" z="0"/>
   <vertex x="0" y="50" z="0"/><vertex x="0" y="0" z="20"/></vertices>
  <triangles><triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/>
   <triangle v1="0" v2="3" v3="2"/><triangle v1="1" v2="2" v3="3"/></triangles>
 </mesh></object></resources>
 <build><item objectid="1" transform="1 0 0 0 1 0 0 0 1 10 0 0"/></build>
</model>"""
    path = tmp_path / "part.3mf"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("3D/3dmodel.model", model)
    vertices, triangles = read_3mf(path)
    assert triangles.shape == (4, 3)
    assert np.allclose(vertices.min(axis=0), (0.01, 0, 0)) and np.allclose(
        vertices.max(axis=0), (0.11, 0.05, 0.02)
    )
    fish = load_fish(path, 0.5, head="-x", up="+z")  # scaled to 0.5 m, its -x end now at +x
    assert fish.length == pytest.approx(0.5) and fish.mesh.bounds[4] == pytest.approx(0.0)
    tall_end = fish.mesh.points[np.argmax(fish.mesh.points[:, 2])]
    assert tall_end[0] > 0  # the corner that was at x = 0 (the tall one) is toward the head
    with pytest.raises(ValueError, match="different axes"):
        load_fish(path, 0.5, head="+z", up="+z")


def test_the_stand_in_fish_is_centered_like_vision_sees_it():
    fish = stand_in_fish(0.55)
    assert fish.length == pytest.approx(0.55, abs=0.02) and fish.mesh.bounds[4] == pytest.approx(
        0.0
    )
    outline = fish.outline
    area = 0.5 * abs(
        np.dot(outline[:, 0], np.roll(outline[:, 1], 1))
        - np.dot(outline[:, 1], np.roll(outline[:, 0], 1))
    )
    assert area > 0.03 and np.abs(outline.mean(axis=0)).max() < 0.03  # origin near the middle
    assert load_fish(None, 0.4).source == "plain stand-in shape"


def test_settings_without_the_panel_are_the_defaults():
    assert load_settings(panel=None) == SimSettings()


# ---------------------------------------------------------------------------
# The cell
# ---------------------------------------------------------------------------
def test_the_arm_starts_at_the_first_observation_pose_with_the_wrist_near_zero():
    world = world_with_fish()
    first = CELL.observation_tcp(CELL.observation_poses[0])
    assert np.allclose(world.tcp(), first, atol=1e-5)
    assert abs(math.degrees(world.joints[-1])) < 30
    fish = world.fish[0]
    assert CELL.pick_area.contains(fish.pose[:2, 3]) and fish.pose[2, 3] == CELL.table_z


def test_cups_feel_the_fish_and_the_vacuum_holds_it_only_when_they_touch():
    world = world_with_fish()
    fish = world.fish[0]
    press_onto(world, fish, -0.02)  # 2 cm above it
    gaps = [gap for gap, _ in world.cup_gaps()]
    assert all(g is not None and 0.0 < g < 0.04 for g in gaps) and world.contact_force() == 0.0
    world.set_vacuum(True)
    assert world.holding is None  # not touching: nothing to hold
    press_onto(world, fish, 0.008)  # 8 mm pressed in
    assert world.holding is fish  # the vacuum was on: it sealed on touching
    force = world.contact_force()
    press_onto(world, fish, 0.011)
    assert world.contact_force() > force > 1.0  # springs: more pressure, more force
    assert fish.pose[2, 3] == CELL.table_z  # the table holds it up while pressed
    press_onto(world, fish, -0.10)  # lifted 10 cm
    assert fish.pose[2, 3] > CELL.table_z + 0.08  # it comes along
    world.set_vacuum(False)
    assert world.holding is None and fish.pose[2, 3] == CELL.table_z  # lies down again
    assert np.allclose(fish.pose[:3, 2], (0, 0, 1))


def test_lifted_the_bellows_spring_back_and_the_fish_hangs_farther_from_the_cups():
    """As on the real gripper: the camera's hold reference is taken pressed on, and a held fish
    then hangs the bellows' compression farther from the lens."""
    for spring_back in (True, False):
        world = world_with_fish(cups_spring_back=spring_back)
        fish = world.fish[0]
        world.set_vacuum(True)
        press_onto(world, fish, 0.002)
        press_onto(world, fish, 0.022)  # pressed 20 mm farther in
        pressed = invert(world.tcp()) @ fish.pose
        # the cups' own compression: the side cups meet the round body lower than its top
        squeezed = [-gap for gap, f in world.cup_gaps() if f is fish and gap is not None]
        bellows = min(float(np.median([s for s in squeezed if s > 0])), world.settings.cup_stroke)
        assert 0.01 < bellows <= 0.022
        press_onto(world, fish, 0.022 - bellows / 2)  # halfway back up the bellows
        assert (fish.pose[2, 3] == CELL.table_z) == spring_back  # they extend, the fish stays
        press_onto(world, fish, -0.10)
        hanging = invert(world.tcp()) @ fish.pose
        assert world.holding is fish and fish.pose[2, 3] > CELL.table_z + 0.05
        farther = bellows if spring_back else 0.0
        assert hanging[2, 3] - pressed[2, 3] == pytest.approx(farther, abs=0.002)


def test_a_fish_can_be_dropped_on_purpose_to_test_drop_detection():
    world = world_with_fish(drop="lift")
    fish = world.fish[0]
    world.set_vacuum(True)
    press_onto(world, fish, 0.008)
    press_onto(world, fish, -0.05)
    assert world.holding is fish
    press_onto(world, fish, -0.12)  # 8 cm above where it was grabbed: dropped
    assert world.holding is None and fish.pose[2, 3] == CELL.table_z
    world.set_vacuum(False)
    world.set_vacuum(True)
    press_onto(world, fish, 0.008)
    press_onto(world, fish, -0.15)
    assert world.holding is fish  # only the first time


def test_moves_are_timed_like_the_arm_s_planner_from_rest_to_rest():
    # Without speeding up and slowing down, the simulation's short moves took a third of the
    # time they take on the arm, and the empty arm looked much faster than it will be
    import yaml
    from rfp_sim.devices import JOINT_ACCELS, JOINT_SPEEDS, rest_to_rest, rest_to_rest_time

    limits_file = Path(__file__).resolve().parents[2] / "Arm" / "ros" / "joint_limits.yaml"
    limits = yaml.safe_load(limits_file.read_text(encoding="utf-8"))["joint_limits"]
    assert list(JOINT_SPEEDS) == [limits[f"j{i}"]["max_velocity"] for i in range(1, 7)]
    assert list(JOINT_ACCELS) == [limits[f"j{i}"]["max_acceleration"] for i in range(1, 7)]
    assert rest_to_rest_time(0.1, 0.25, 0.5) == pytest.approx(2 * math.sqrt(0.1 / 0.5))  # short
    assert rest_to_rest_time(0.4, 0.25, 0.5) == pytest.approx(0.4 / 0.25 + 0.25 / 0.5)
    times, shares = rest_to_rest(0.4, 0.25, 0.5, 0.05)
    speeds = np.diff(shares * 0.4) / np.diff(times)
    assert shares[0] == 0 and shares[-1] == pytest.approx(1) and speeds.max() <= 0.25 + 1e-9
    assert np.all(np.diff(shares) >= 0) and speeds[0] < 0.05 and speeds[-1] < 0.05  # at rest
    # 20 deg of the base at the workcell's 0.3 scales: 1.36 s, not the 0.37 s it took
    world = world_with_fish()
    arm = VirtualArm(world, CELL)
    turned = world.joints.copy()
    turned[0] += math.radians(20)
    arm.move_joints(turned)
    accel = CELL.motion.ptp_scales(holding=False)[1]  # nothing on the cups
    least = 2 * math.sqrt(math.radians(20) / (accel * JOINT_ACCELS[0]))
    assert arm.moves[-1][1] >= least - 0.01


def test_a_carry_runs_as_one_blended_move_without_stopping_at_its_corners():
    # The real arm runs lift, carry and lower as one blended move (Pilz's sequence); the
    # simulation moved one at a time, planning each and stopping at every corner
    from rfp_sim.devices import rounded_path

    world = world_with_fish()
    arm = VirtualArm(world, CELL)
    start = arm.tcp_pose()
    up, over, down = start.copy(), start.copy(), start.copy()
    up[2, 3] += 0.15
    over[:3, 3] += (0.0, 0.20, 0.15)
    down[:3, 3] += (0.0, 0.20, 0.0)
    path = rounded_path([start, up, over, down], 0.05)
    corner = up[:3, 3]
    nearest = min(float(np.linalg.norm(p[:3, 3] - corner)) for p in path)
    assert 0.01 < nearest < 0.05  # rounded, inside the blend sphere
    gaps = np.linalg.norm(np.diff([p[:3, 3] for p in path], axis=0), axis=1)
    assert gaps.max() < 0.003 and np.allclose(path[-1], down)

    assert arm.move_through([up, over, down], 0.2, 0.5, 0.05)
    assert arm.moves[-1][0] == "blend" and np.allclose(arm.tcp_pose(), down, atol=1e-5)
    blended = arm.moves[-1][1]
    alone = VirtualArm(world_with_fish(), CELL)
    for pose in (up, over, down):
        alone.move_lin(pose, 0.2, 0.5)
    assert blended < sum(duration for _, duration in alone.moves[-3:]) - 0.3  # no stops
    # what it can't plan: nothing moved, then the moves go one at a time
    beyond = down.copy()
    beyond[:3, 3] += (2.0, 0.0, 0.0)
    assert not arm.move_through([up, beyond], 0.2, 0.5, 0.05)
    assert np.allclose(arm.tcp_pose(), down, atol=1e-5)
    assert not arm.move_through([up, over], 0.2, 0.5, 0.0)  # no blending asked


def test_virtual_arm_plans_checks_and_moves():
    world = world_with_fish()
    steps = []
    arm = VirtualArm(world, CELL, on_step=lambda: steps.append(1))
    start = arm.tcp_pose()
    target = start.copy()
    target[:3, 3] += (0.05, 0.10, -0.15)
    arm.move_lin(target, 0.1, 0.5)
    assert np.allclose(arm.tcp_pose(), target, atol=1e-5) and len(steps) >= 30  # 0.18 m at 0.1 m/s
    # timed as Pilz's LIN: 0.187 m at the speed, plus speeding up and slowing down (0.2 s)
    assert arm.moves[-1][0] == "lin" and arm.moves[-1][1] == pytest.approx(2.07, abs=0.03)  # s
    arm.move_ptp(start)
    assert np.allclose(arm.tcp_pose(), start, atol=1e-5)
    assert abs(arm.wrist_angle(start) - arm.wrist_angle()) < 1e-3
    low = start.copy()
    low[2, 3] = CELL.table_z + 0.001
    with pytest.raises(ArmError, match="above the table"):
        arm.move_lin(low, 0.1, 0.5)
    with pytest.raises(MotionAborted, match="enough"):
        arm.move_lin(target, 0.1, 0.5, tick=lambda: "enough")
    gripper = VirtualGripper(world)
    assert not gripper.has_switch and gripper.state() == GripperState.VACUUM_OFF
    gripper.vacuum_on()
    assert (
        gripper.state() == GripperState.NO_SEAL
        and VirtualGripper(world, True).state() == GripperState.NO_SEAL
    )


# ---------------------------------------------------------------------------
# The camera, and a whole cycle
# ---------------------------------------------------------------------------
def test_virtual_camera_sees_the_table_and_the_fish_where_they_are():
    from rfp_vision.fish_list import FishLocator
    from rfp_vision.settings import VisionSettings

    world = world_with_fish()
    camera = VirtualCamera(world, {})
    detector = TruthDetector(camera)
    try:
        fish = world.fish[0]
        pose = min(
            CELL.observation_poses, key=lambda p: np.linalg.norm(p.camera[:2, 3] - fish.pose[:2, 3])
        )
        world.set_joints(world.chain.ik(CELL.tip_of_tcp(CELL.observation_tcp(pose)), world.joints))
        frame = camera.read()
        assert frame.color.shape == (180, 320, 3) and frame.depth.shape == (180, 320)
        table = frame.depth[0:15, 0:15][frame.depth[0:15, 0:15] > 0]
        assert np.median(table) == pytest.approx(0.45, abs=0.005)  # the table, 450 mm below
        found = detector.detect(frame.color)
        assert len(found) == 1 and found[0].conf == 0.99
        settings = VisionSettings(check_size=False, stable_frames=1)
        located = FishLocator(settings, CELL.table_z, CELL.pick_area).locate(
            frame, found, world.camera_pose()
        )
        seen = located.fish[0]
        assert seen.vision_ok, seen.failures
        assert np.linalg.norm(seen.middle[:2] - fish.pose[:2, 3]) < 0.015
        ahead = (seen.grasp_point[:2] - seen.middle[:2]) @ fish.pose[:2, 0]  # toward the head
        # toward the balance point, as far as all six cups (200 mm) still seal on this one
        assert 0.03 < ahead <= 0.126 * seen.total_length + 0.001
        error = math.remainder(seen.heading - yaw_of(fish.pose), math.tau)
        assert abs(error) < math.radians(8)  # head end found from the shape and the slope
    finally:
        camera.close()


def test_a_whole_cycle_in_the_virtual_cell():
    from rfp_controlsys.console import Console
    from rfp_controlsys.cycle import PickPlaceCycle
    from rfp_controlsys.selector import RuleSelector
    from rfp_controlsys.settings import ControlSettings
    from rfp_vision.fish_list import FishLocator
    from rfp_vision.settings import VisionSettings
    from rfp_vision.vision_system import VisionSystem

    world = world_with_fish()
    camera = VirtualCamera(world, {})
    try:
        vision_settings = VisionSettings(check_size=False)
        locator = FishLocator(vision_settings, CELL.table_z, CELL.pick_area)
        vision = VisionSystem(camera, TruthDetector(camera), locator, vision_settings)
        arm, gripper = VirtualArm(world, CELL), VirtualGripper(world)
        cycle = PickPlaceCycle(
            arm, gripper, vision, RuleSelector(), CELL, ControlSettings(settle_s=0.0),
            Console(window=False, interactive=False), sleep=lambda seconds: None,
        )  # fmt: skip
        report = cycle.run()
        assert report.ended == "pick area clear" and report.successes == 1, report
        fish = world.fish[0]
        assert np.linalg.norm(fish.pose[:2, 3] - CELL.slots[0]) < 0.03  # in its slot (AS-53)
        assert abs(
            math.remainder(yaw_of(fish.pose) - CELL.placement_heading, math.tau)
        ) < math.radians(8)
        assert world.holding is None and not world.vacuum
    finally:
        camera.close()


def test_a_fish_cut_off_by_the_view_is_placed_after_a_look_from_above_it():
    import dataclasses

    from rfp_arm.poses import from_parts, rot_z
    from rfp_controlsys.console import Console
    from rfp_controlsys.cycle import PickPlaceCycle
    from rfp_controlsys.selector import RuleSelector
    from rfp_controlsys.settings import ControlSettings
    from rfp_vision.fish_list import FishLocator
    from rfp_vision.settings import VisionSettings
    from rfp_vision.vision_system import VisionSystem

    def run(cell):
        world = World(cell, settings(), stand_in_fish(0.79), lens=LENS)
        # along X: longer than the 0.50 m the camera sees that way from 450 mm
        world.fish = [Fish("fish 1", world.model, from_parts(rot_z(0.1), (0.36, -0.10, 0)))]
        camera = VirtualCamera(world, {})
        try:
            vision_settings = VisionSettings(check_size=False)
            locator = FishLocator(vision_settings, cell.table_z, cell.pick_area)
            vision = VisionSystem(camera, TruthDetector(camera), locator, vision_settings)
            console = Console(window=False, interactive=False)
            states = []
            console.state = lambda state, detail="": states.append(f"{state} {detail}")
            cycle = PickPlaceCycle(
                VirtualArm(world, cell), VirtualGripper(world), vision, RuleSelector(), cell,
                ControlSettings(settle_s=0.0), console, sleep=lambda seconds: None,
            )  # fmt: skip
            return cycle.run(1), states, world
        finally:
            camera.close()

    # the camera over its middle, along it, as high as its expected length needs
    report, states, world = run(CELL)
    assert report.successes == 1, report
    heights = [float(s.split(" from ")[1].split(" m")[0]) for s in states if "look at x" in s]
    assert heights and max(heights) > 0.46  # higher than the 0.45 m views it doesn't fit
    assert CELL.placement_zone.contains(world.fish[0].pose[:2, 3])
    low = dataclasses.replace(CELL, close_look_height=None)  # no look higher than 450 mm
    report, states, world = run(low)
    heights = [float(s.split(" from ")[1].split(" m")[0]) for s in states if "look at x" in s]
    assert heights and max(heights) <= 0.451, heights


def test_the_camera_s_mount_is_measured_from_a_few_moves_over_a_fish():
    import dataclasses

    from rfp_arm.poses import from_parts, rot_z
    from rfp_controlsys.calibrate import measure
    from rfp_vision.fish_list import FishLocator
    from rfp_vision.settings import VisionSettings
    from rfp_vision.vision_system import VisionSystem

    # The camera really sits half a turn round from what the workcell says: the arm then
    # goes the other way than the fish in the image
    turned = CELL.camera @ from_parts(rot_z(math.pi), (0.0, 0.0, 0.0))
    real = dataclasses.replace(CELL, camera=turned)
    world = World(real, settings(), stand_in_fish(0.35), lens=LENS)
    world.fish = [Fish("fish 1", world.model, from_parts(rot_z(0.0), (0.40, -0.10, 0.0)))]
    tcp = real.tcp_of_camera(tool_down((0.40, -0.10, 0.40), 0.0))
    world.set_joints(world.chain.ik(real.tip_of_tcp(tcp), world.joints))
    camera = VirtualCamera(world, {})
    try:
        vision_settings = VisionSettings()
        locator = FishLocator(vision_settings, CELL.table_z, CELL.pick_area)
        vision = VisionSystem(camera, TruthDetector(camera), locator, vision_settings)
        said = []
        result = measure(VirtualArm(world, real), vision, CELL, log=said.append,
                         sleep=lambda seconds: None)  # fmt: skip
    finally:
        camera.close()
    assert result.turned_deg == pytest.approx(180.0, abs=2.0) and not result.mirrored
    assert math.degrees(rotation_angle(result.mount, turned)) < 2.0
    assert np.linalg.norm(result.mount[:3, 3] - turned[:3, 3]) < 0.01
    assert result.rms_m < 0.005 and len(said) == result.poses == 12
    assert np.allclose(world.tcp(), tcp, atol=1e-4)  # back where it started


def test_a_real_run_measures_an_uncalibrated_camera_first(tmp_path):
    # camera.calibrated false: the first real run measures where the camera sits (here half
    # a turn round from the file) over a fish in view, keeps to that one fish with another
    # in view, saves it with calibrated: true and goes on with the file read again
    import dataclasses
    import shutil

    from rfp_arm.layout import save_layout
    from rfp_arm.poses import from_parts, rot_z
    from rfp_arm.workcell import DEFAULT_FILE, load_workcell
    from rfp_controlsys import pick_place
    from rfp_controlsys.console import Console
    from rfp_vision.fish_list import FishLocator
    from rfp_vision.settings import VisionSettings
    from rfp_vision.vision_system import VisionSystem

    path = tmp_path / "workcell.yaml"
    shutil.copy(DEFAULT_FILE, path)  # the shipped file: its camera section is what is saved
    use_test_camera(path)  # uncalibrated, a nominal mount, looking from 0.45 m
    save_layout(frozen_layout(), path, None)  # the tests' layout, made for that camera
    cell = load_workcell(path, panel=None)
    assert not cell.calibrated
    real = dataclasses.replace(cell, camera=cell.camera @ from_parts(rot_z(math.pi), (0, 0, 0)))
    world = World(real, settings(), stand_in_fish(0.35), lens=LENS)
    view = cell.observation_poses[0].camera  # wherever the file's first look is
    look, across, down = view[:2, 3], view[:2, 0], view[:2, 1]  # the image's x and y on the table
    along = rot_z(math.atan2(across[1], across[0]))  # the fish along the image's long side
    world.fish = [
        Fish("fish 1", world.model, from_parts(along, (*look - 0.02 * down, 0.0))),
        Fish("fish 2", world.model, from_parts(along, (*look - 0.02 * across + 0.15 * down, 0.0))),
    ]
    camera = VirtualCamera(world, {})
    try:
        vision_settings = VisionSettings()
        locator = FishLocator(vision_settings, cell.table_z, cell.pick_area_seen)
        vision = VisionSystem(camera, TruthDetector(camera), locator, vision_settings)
        console = Console(window=False, interactive=False)
        new = pick_place.calibrate_first(
            VirtualArm(world, cell), vision, cell, console, None, None, sleep=lambda s: None
        )
    finally:
        camera.close()
    assert new.calibrated and "calibrated: true" in path.read_text(encoding="utf-8")
    assert path.with_name("workcell.yaml.bak").is_file()
    assert math.degrees(rotation_angle(new.camera, real.camera)) < 2.0
    assert np.linalg.norm(new.camera[:2, 3] - real.camera[:2, 3]) < 0.01


def test_the_twin_follows_the_arm_and_shows_what_vision_finds():
    from rfp_sim.twin import Twin
    from rfp_vision.fish_list import FishLocator
    from rfp_vision.settings import VisionSettings

    world = world_with_fish()
    fish = world.fish[0]
    pose = min(  # the view that sees all of it
        CELL.observation_poses, key=lambda p: np.linalg.norm(p.camera[:2, 3] - fish.pose[:2, 3])
    )
    world.set_joints(world.chain.ik(CELL.tip_of_tcp(CELL.observation_tcp(pose)), world.joints))
    camera = VirtualCamera(world, {})
    detector = TruthDetector(camera)
    twin = Twin(CELL, {}, settings=settings(), show=False, lens=LENS)
    try:
        arm = VirtualArm(world, CELL)
        twin.follow(arm)
        twin.update()
        assert np.allclose(twin.joints, world.joints)  # where the arm is
        # the camera's view as a pyramid from the lens down to the table, as in sim3d
        edges, sides = twin.cone
        lens = world.camera_pose()[:3, 3]
        assert np.allclose(edges.points[0], lens, atol=1e-6)
        assert np.allclose(edges.points[1:, 2], CELL.table_z, atol=1e-6)
        assert np.allclose(sides.points, edges.points)
        frame = camera.read()
        locator = FishLocator(VisionSettings(check_size=False), CELL.table_z, CELL.pick_area)
        fish_list = locator.locate(frame, detector.detect(frame.color), world.camera_pose())
        assert fish_list.valid
        twin.show_fish(fish_list, frame)
        # the outline, six cups and the heading of the fish; the depth as points
        assert len(twin.vision.actors) == 8 and twin.vision.cloud is not None
        moved = world.joints.copy()
        moved[0] += 0.2
        world.set_joints(moved)
        twin._drawn = 0.0
        twin.update()
        assert np.allclose(twin.joints, moved)
        twin.show_fish(fish_list, frame)  # the next look replaces the last
        assert len(twin.vision.actors) == 8
    finally:
        twin.close()
        camera.close()


def test_the_3d_simulation_shows_what_vision_finds_over_the_true_fish():
    from rfp_sim.render import Viewer
    from rfp_vision.fish_list import FishLocator

    world = world_with_fish(window=(320, 200))
    fish = world.fish[0]
    pose = min(  # the view that sees all of it
        CELL.observation_poses, key=lambda p: np.linalg.norm(p.camera[:2, 3] - fish.pose[:2, 3])
    )
    world.set_joints(world.chain.ik(CELL.tip_of_tcp(CELL.observation_tcp(pose)), world.joints))
    camera = VirtualCamera(world, {})
    detector = TruthDetector(camera)
    viewer = Viewer(world, {}, camera, show=False)
    try:
        frame = camera.read()
        locator = FishLocator(VisionSettings(check_size=False), CELL.table_z, CELL.pick_area)
        fish_list = locator.locate(frame, detector.detect(frame.color), world.camera_pose())
        assert fish_list.valid
        viewer.show_fish(fish_list, frame)
        viewer.update()
        # the outline, six cups and the heading, and the depth as points, as in the twin
        assert len(viewer.vision.actors) == 8 and viewer.vision.cloud is not None
        outline = viewer.vision.actors[0].GetMapper().GetInput().points
        middle = tuple(float(v) for v in fish.pose[:2, 3])
        assert cv2.pointPolygonTest(outline[:, :2].astype(np.float32), middle, False) > 0  # on it
        heights = pv.wrap(viewer.vision.cloud.GetMapper().GetInput()).points[:, 2] - CELL.table_z
        assert abs(np.median(heights)) < 0.01 and heights.max() > 0.05  # the table, the fish
    finally:
        viewer.close()
        camera.close()


def test_a_placed_fish_is_taken_away_once_the_next_is_on_the_cups():
    world = World(CELL, settings(), stand_in_fish(0.65), lens=LENS)
    world.scatter_fish(2, 1)
    placed, picked = world.fish
    placed.pose = placed.pose.copy()
    placed.pose[:2, 3] = CELL.slots[0]  # lying in its slot
    camera = VirtualCamera(world, {})
    try:
        press_onto(world, picked, 0.01)
        world.set_vacuum(True)
        assert world.holding is picked
        assert placed.taken_from is not None and np.allclose(
            placed.taken_from[:2, 3], CELL.slots[0]
        )
        top = placed.taken_from[:3, 3] + (0.0, 0.0, 0.5)
        assert placed.hit(top, top - (0.0, 0.0, 1.0)) is None  # nothing there to touch
        camera.scene.update()
        assert not camera.scene.fish[0].visibility and camera.scene.fish[1].visibility
    finally:
        camera.close()


def test_back_from_a_place_at_the_end_of_its_range_the_wrist_turns_back_first():
    from rfp_arm.grasp import WRIST_MOVE
    from rfp_controlsys.console import Console
    from rfp_controlsys.cycle import PickPlaceCycle
    from rfp_controlsys.selector import RuleSelector
    from rfp_controlsys.settings import ControlSettings

    class Still:  # the camera's frames while the arm moves
        def frame(self):
            return types.SimpleNamespace(color=np.zeros((4, 4, 3), np.uint8))

    world = World(CELL, settings(), stand_in_fish(0.79), lens=LENS)
    arm = VirtualArm(world, CELL)
    cycle = PickPlaceCycle(
        arm, VirtualGripper(world), Still(), RuleSelector(), CELL, ControlSettings(settle_s=0.0),
        Console(window=False, interactive=False), sleep=lambda seconds: None,
    )  # fmt: skip
    look = CELL.observation_poses[0]
    there = arm.wrist_angle(CELL.observation_tcp(look))
    wound = world.joints.copy()
    wound[-1] = math.radians(170)  # as a place can leave it: 184 deg from the pose's
    world.set_joints(wound)
    assert abs(there - wound[-1]) > WRIST_MOVE
    cycle._go_to(look)
    assert len(arm.wrist_turns) == 2 and max(arm.wrist_turns) <= WRIST_MOVE
    assert arm.wrist_angle() == pytest.approx(there, abs=1e-3)
    assert np.allclose(arm.tcp_pose(), CELL.observation_tcp(look), atol=1e-4)
    cycle._go_to(CELL.observation_poses[1])  # a short turn: one move
    assert len(arm.wrist_turns) == 3


def test_fish_can_lie_anywhere_in_the_pick_area_as_real_fish_do():
    world = World(CELL, settings(), stand_in_fish(0.79), lens=LENS)
    assert world.scatter_fish(3, seed=4) == []
    zone, base_clear = CELL.work_zone, 0.15
    for fish in world.fish:
        outline = fish.outline()
        assert CELL.pick_area.contains(fish.pose[:2, 3])
        assert (outline[:, 0] >= zone.x[0]).all() and (outline[:, 0] <= zone.x[1]).all()
        assert (outline[:, 1] >= zone.y[0]).all() and (outline[:, 1] <= zone.y[1]).all()
        assert np.hypot(outline[:, 0], outline[:, 1]).min() >= base_clear  # not under the arm
    a, b, c = (f.outline() for f in world.fish)
    for one, other in ((a, b), (a, c), (b, c)):
        assert np.linalg.norm(one[:, None] - other[None], axis=2).min() >= 0.03
    again = World(CELL, settings(), stand_in_fish(0.79), lens=LENS)
    again.scatter_fish(3, seed=4)
    assert all(np.allclose(x.pose, y.pose) for x, y in zip(world.fish, again.fish))


def test_a_fish_model_knows_where_it_balances():
    from rfp_sim.assets import _center_of_mass

    box = pv.Box(bounds=(-0.3, 0.5, -0.1, 0.1, 0.0, 0.2)).triangulate()
    faces = box.faces.reshape(-1, 4)[:, 1:]
    assert np.allclose(_center_of_mass(np.asarray(box.points), faces), (0.1, 0.0, 0.1))
    # the plain stand-in is heavier toward its head (+x), like a catfish
    assert stand_in_fish(0.79).center_of_mass[0] > 0.01


def test_the_benchmark_scores_each_fish_against_the_truth():
    from rfp_controlsys.settings import ControlSettings
    from rfp_sim.benchmark import build_bench, report_lines, run_scene, summarize
    from rfp_vision.settings import StandIn

    sim = settings(fish_model="none.stl", fish_length=0.65, placement="view", seed=3,
                   download_robot_meshes=False)  # fmt: skip  # the plain stand-in shape
    vision = dataclasses.replace(SMALL, check_size=False, stand_in=StandIn(balance_ahead_share=0.0))
    bench = build_bench(CELL, vision, ControlSettings(settle_s=0.0), sim, None, False)
    try:
        rows = run_scene(bench, seed=1) + run_scene(bench, seed=2)  # the same cell, reused
    finally:
        bench.session.close()
    assert [r["outcome"] for r in rows] == ["placed", "placed"], rows
    for row in rows:
        assert row["ended"] == "pick area clear" and row["head_right"] == 1
        assert row["slot_error_mm"] < 30 and abs(row["heading_error_deg"]) < 8
        # the cups at the outline's middle (no shift here): behind its center of mass
        assert abs(row["grasp_from_middle_mm"]) < 25 and row["grasp_from_com_mm"] < 0
        assert abs(row["grasp_height_mm"]) < 10  # vision's top under the cups against the truth
        # alone on the table: carried low (its height, droop and lift_margin), clear of it
        assert row["carry_mm"] < 250 and row["carry_clearance_mm"] >= 40
    summary = summarize(rows)
    assert summary["placed"] == 2 and summary["fish"] == 2 and summary["failures"] == {}
    assert summary["grasp_height_mm"]["p10"] <= summary["grasp_height_mm"]["p90"]
    assert summary["carry_clearance_mm"] == min(row["carry_clearance_mm"] for row in rows)
    assert any("(was" in line for line in report_lines(summary, summary))


@pytest.mark.skipif(not pv.system_supports_plotting(), reason="needs a display")
def test_closing_the_3d_window_is_noticed_and_asks_the_run_to_stop():
    from rfp_controlsys.console import Console
    from rfp_sim.render import Viewer

    world = world_with_fish(window=(320, 200))
    viewer = Viewer(world, {}, show=True)
    console = Console(window=False, interactive=False)
    viewer.on_close = console.request_stop
    try:
        assert not viewer.closed and not console.stop_requested()
        viewer.plotter.iren.interactor.ExitCallback()  # the event the close button raises
        assert viewer.closed and console.stop_requested()
        viewer.update()  # harmless afterwards
        viewer.wait(0.05, 1.0)
    finally:
        viewer.close()


@pytest.mark.skipif(
    sys.platform != "win32" or not pv.system_supports_plotting(), reason="needs a Windows display"
)
def test_the_close_button_destroys_the_window_and_the_video_is_still_saved(tmp_path):
    import ctypes

    from rfp_sim.render import Viewer

    video = tmp_path / "view.mp4"
    world = world_with_fish(window=(320, 200))
    viewer = Viewer(world, {}, show=True, video=str(video))
    try:
        viewer.wait(0.2, 1.0)
        user32 = ctypes.windll.user32
        window = int(viewer.plotter.render_window.GetGenericWindowId().split("_")[1], 16)
        assert user32.IsWindow(window)
        user32.PostMessageW(window, 0x0010, 0, 0)  # WM_CLOSE, as the X button sends
        viewer.wait(0.2, 1.0)  # used to draw into the destroyed window and raise
        assert viewer.closed and not user32.IsWindow(window)
    finally:
        viewer.close()
    frames = cv2.VideoCapture(str(video))
    assert frames.isOpened() and frames.read()[0]
    frames.release()


# ---------------------------------------------------------------------------
# The arm's model, the gripper, the camera's depth holes
# ---------------------------------------------------------------------------
def test_fr5_meshes_are_downloaded_once_and_checked(tmp_path, monkeypatch):
    import hashlib
    import urllib.error

    from rfp_sim import assets

    files = {"base_link": b"solid base", "wrist3_link": b"solid wrist"}
    monkeypatch.setattr(
        assets, "FR5_SHA256", {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    )
    asked = []

    def fetch(url):
        asked.append(url)
        return files[url.split("/")[-1][:-4]]

    cache = tmp_path / "fr5"
    folder, source = assets.find_robot_meshes("", tmp_path, cache, download=True, fetch=fetch)
    assert folder == cache and "downloaded" in source and len(asked) == 2
    assert assets.FR5_COMMIT in asked[0] and asked[0].startswith(
        "https://raw.githubusercontent.com/"
    )
    assert (cache / "wrist3_link.STL").read_bytes() == b"solid wrist"
    folder, source = assets.find_robot_meshes("", tmp_path, cache, download=True, fetch=fetch)
    assert folder == cache and len(asked) == 2  # kept: not fetched again

    other = tmp_path / "other"
    assert assets.find_robot_meshes("", tmp_path, other, download=False)[0] is None
    tampered = assets.download_fr5_meshes(other, lambda url: b"something else")
    assert "isn't the expected file" in tampered and not list(other.glob("*.STL"))

    def offline(url):
        raise urllib.error.URLError("no network")

    assert "can't download" in assets.download_fr5_meshes(tmp_path / "x", offline)
    assert assets.find_robot_meshes("mine", tmp_path, cache)[0] is None  # configured, missing
    (tmp_path / "mine").mkdir()
    assert assets.find_robot_meshes("mine", tmp_path, cache)[0] == tmp_path / "mine"


def test_the_camera_has_no_depth_at_the_fish_edges_like_the_d405():
    world = world_with_fish(lens=VisionSettings(width=640, height=360).lens())
    holes = VirtualCamera(world, {}, labels=True)
    whole = VirtualCamera(world, {}, labels=True)
    whole.world = world
    try:
        fish = world.fish[0]
        pose = min(
            CELL.observation_poses, key=lambda p: np.linalg.norm(p.camera[:2, 3] - fish.pose[:2, 3])
        )
        world.set_joints(world.chain.ik(CELL.tip_of_tcp(CELL.observation_tcp(pose)), world.joints))
        frame = holes.read()
        mask = holes.last_masks[0]
        edge = mask ^ cv2.erode(mask, np.ones((3, 3), np.uint8))
        # no depth along the outline, except where a thin fin lies flat (a step under 1 cm)
        assert (frame.depth[edge > 0] == 0).mean() > 0.75
        inside = cv2.erode(mask, np.ones((15, 15), np.uint8)) > 0
        assert (frame.depth[inside] > 0).mean() > 0.97  # the body itself is measured
        world.settings.depth_edge_holes_px = 0
        assert (whole.read().depth[edge > 0] > 0).mean() > 0.9  # switched off: depth everywhere
    finally:
        holes.close()
        whole.close()


def test_the_drawn_gripper_matches_the_settings():
    """The CAD model's cups are where the TCP, the seal and vision's footprint put them, and
    the camera sits on the model's camera, looking out of it."""
    from rfp_sim.assets import load_gripper
    from rfp_sim.render import without_camera_body
    from rfp_sim.settings import gripper_path
    from rfp_vision.settings import load_settings as vision_settings

    settings = load_settings(panel=None)
    gripper = load_gripper(gripper_path(settings))
    assert CELL.tcp[2, 3] == pytest.approx(gripper.tcp_z, abs=0.0005)
    assert np.allclose(CELL.tcp[:2, 3], 0) and np.allclose(CELL.tcp[:3, 2], (0, 0, 1))
    layout = sorted((x, y) for x in settings.cup_rows for y in settings.cup_columns)
    assert np.allclose(sorted(map(tuple, gripper.cups)), layout, atol=0.0005)
    vision = vision_settings(panel=None)
    span = gripper.cups.max(axis=0) - gripper.cups.min(axis=0) + 2 * gripper.cup_radius
    assert np.allclose(vision.cup_footprint_m, span, atol=0.001)
    assert vision.cup_diameter_m == pytest.approx(2 * gripper.cup_radius, abs=0.001)
    low, high = np.array(gripper.mesh.bounds).reshape(3, 2).T
    body = CELL.tool_box
    assert body.x[0] <= low[0] + 1e-3 and body.x[1] >= high[0] - 1e-3  # MoveIt's box holds it
    assert body.y[0] <= low[1] + 1e-3 and body.y[1] >= high[1] - 1e-3
    assert body.z[1] < gripper.tcp_z  # short of the cup faces
    # the lens on the model's surface, and nothing of the gripper ahead of it once its own
    # housing is left out
    lens = CELL.camera[:3, 3]
    _, nearest = gripper.mesh.find_closest_cell(lens, return_closest_point=True)
    assert np.linalg.norm(nearest - lens) < 0.002
    seen = without_camera_body(gripper.mesh, CELL.camera)
    local = (seen.points - lens) @ CELL.camera[:3, :3]
    ahead = local[local[:, 2] > 0.0]
    half_width = math.tan(math.radians(vision.hfov_deg / 2))
    half_height = half_width * vision.height / vision.width
    in_view = (np.abs(ahead[:, 0]) < half_width * ahead[:, 2]) & (
        np.abs(ahead[:, 1]) < half_height * ahead[:, 2]
    )
    assert not in_view.any()  # the cups stay just outside the image (33 deg off the axis)


def test_the_camera_s_depth_noise_is_a_stereo_camera_s():
    """It grows with the square of the distance (Intel's RMS error at the D405's own 1280 px,
    whatever the image's size), neighboring pixels err together, and part of it stays from
    frame to frame while the camera is still: only the rest averages out over a look."""
    lens = VisionSettings(width=640, height=360).lens()
    world = world_with_fish(lens=lens)
    camera = VirtualCamera(world, {})
    s = world.settings
    try:
        fish = world.fish[0]
        pose = min(
            CELL.observation_poses, key=lambda p: np.linalg.norm(p.camera[:2, 3] - fish.pose[:2, 3])
        )
        world.set_joints(world.chain.ik(CELL.tip_of_tcp(CELL.observation_tcp(pose)), world.joints))
        subpixel, s.depth_subpixel_px = s.depth_subpixel_px, 0.0
        clean = camera.read().depth
        s.depth_subpixel_px = subpixel
        first, second = camera.read().depth, camera.read().depth
        seen = (clean > 0) & (first > 0) & (second > 0)
        a, b = (first - clean)[seen], (second - clean)[seen]
        native_fx = lens.fx * 1280 / lens.width
        unit = subpixel / (native_fx * s.depth_baseline_m)  # RMS per m^2 of distance
        z = clean[seen]
        assert np.sqrt(np.mean((a / z**2) ** 2)) == pytest.approx(unit, rel=0.1)
        table = z > np.median(z) - 0.01
        near = z < z[table].mean() - 0.05  # the fish's top
        ratio = np.sqrt(np.mean(a[near] ** 2) / np.mean(a[table] ** 2))
        assert ratio == pytest.approx((z[near] ** 2).mean() / (z[table] ** 2).mean(), rel=0.15)
        assert np.corrcoef(a, b)[0, 1] == pytest.approx(s.depth_noise_still_share, abs=0.05)
        noise = np.where(seen, first - clean, 0.0)
        right = seen[:, :-1] & seen[:, 1:]
        assert np.corrcoef(noise[:, :-1][right], noise[:, 1:][right])[0, 1] > 0.7  # together
        moved = world.joints.copy()
        moved[0] += 0.01
        world.set_joints(moved)
        s.depth_subpixel_px = 0.0
        clean_moved = camera.read().depth
        s.depth_subpixel_px = subpixel
        after = camera.read().depth  # the camera moved: what stayed is new too
        both = seen & (after > 0) & (clean_moved > 0)
        assert abs(np.corrcoef((after - clean_moved)[both], noise[both])[0, 1]) < 0.1
        camera.reseed(11)
        again = camera.read().depth
        camera.reseed(11)
        assert np.array_equal(again, camera.read().depth)  # the same seed, the same noise
    finally:
        camera.close()


def test_a_lens_measured_inside_the_camera_housing_still_sees_the_table():
    """The mount as measured can put the lens behind the model's glass (on the robot PC 20 mm,
    after the camera read the table low): the camera then saw only the inside of its housing,
    no depth anywhere, and vision refused every fish (the benchmark placed none)."""
    cell = make_workcell()
    cell.camera = cell.camera.copy()
    cell.camera[:3, 3] -= 0.02 * cell.camera[:3, 2]  # 2 cm back along the optical axis
    world = World(cell, settings(), stand_in_fish(0.65), lens=LENS)
    camera = VirtualCamera(world, {})
    try:
        tcp = cell.observation_tcp(cell.observation_poses[0])
        world.set_joints(world.chain.ik(cell.tip_of_tcp(tcp), world.joints))
        depth = camera.read().depth
        assert (depth > 0).mean() > 0.9 and np.median(depth[depth > 0]) > 0.3  # the table
    finally:
        camera.close()


def test_a_gripper_model_is_imported_into_the_tip_link_frame():
    from rfp_sim.assets import FLANGE_Z, import_gripper

    # millimeters, cups down (-z), the flange disk on top off the origin, a camera on an arm
    parts = [pv.Cylinder(center=(10, 20, 75), direction=(0, 0, 1), radius=40, height=10),
             pv.Box((-90, 110, -10, 50, 0, 70)),
             pv.Box((-11, 31, -100, -10, 30, 50))]  # fmt: skip
    parts += [
        pv.Cylinder(center=(10 + x, 20 + y, -30), direction=(0, 0, 1), radius=20, height=60)
        for x in (-80, 0, 80)
        for y in (-30, 30)
    ]
    cad = pv.merge([p.triangulate() for p in parts])
    gripper = import_gripper(cad)
    assert gripper.tcp_z == pytest.approx(FLANGE_Z + 0.140)
    assert gripper.mesh.points[:, 2].min() == pytest.approx(FLANGE_Z)
    assert np.allclose(sorted(map(tuple, gripper.cups)),
                       sorted((x, y) for x in (-0.08, 0, 0.08) for y in (-0.03, 0.03)),
                       atol=1e-3)  # fmt: skip
    assert gripper.cup_radius == pytest.approx(0.02, abs=1e-3)
    camera = gripper.mesh.points[gripper.mesh.points[:, 1] < -0.05]
    assert camera[:, 0].mean() == pytest.approx(0.0, abs=0.002)  # turned over about y
    turned = import_gripper(cad, turn_deg=90)
    assert turned.mesh.points[:, 0].max() > 0.1  # the camera arm now along +x
    side = import_gripper(cad.rotate_x(-90, inplace=False), up="+y")  # the cups along -y
    assert side.tcp_z == pytest.approx(FLANGE_Z + 0.140) and len(side.cups) == 6


def test_the_vacuum_tube_coils_round_the_wrist_as_it_turns():
    from rfp_sim.render import Viewer

    world = world_with_fish(window=(320, 200))
    viewer = Viewer(world, {}, show=False)
    try:
        assert viewer.scene.tube.n_points > 100
        poses = world.chain.link_poses(world.joints)
        relaxed = viewer.scene.tube_centerline(poses)
        world.joints[-1] = world.relaxed_wrist + math.radians(150)
        twisted = viewer.scene.tube_centerline(world.chain.link_poses(world.joints))
        tip = world.chain.fk(world.joints)
        start = np.linalg.inv(tip) @ np.append(twisted[0], 1.0)
        end = np.linalg.inv(tip) @ np.append(twisted[23], 1.0)  # where it leaves the wrist
        turned = math.atan2(end[1], end[0]) - math.atan2(start[1], start[0])
        assert abs(math.remainder(turned + math.radians(150), math.tau)) < 0.05  # wound by 150 deg
        assert np.allclose(relaxed[-1], twisted[-1])  # the forearm end doesn't move
        viewer.update()
        assert "tube twisted +150" in viewer.text.GetText(2)  # 2: upper left
    finally:
        viewer.close()


# ---------------------------------------------------------------------------
# The arm's collision model (Arm/configs/collision_model.yaml)
# ---------------------------------------------------------------------------
def test_the_collision_model_covers_the_arm_and_the_gripper_as_built():
    import hashlib

    import yaml
    from rfp_arm.collision import BODY_NAMES, DEFAULT_MODEL, GRIPPER, load_collision_model
    from rfp_arm.kinematics import FR5
    from rfp_sim.assets import find_robot_meshes, load_gripper, robot_link_meshes
    from rfp_sim.settings import MESH_CACHE, SIM_DIR, gripper_path, load_settings

    sim = load_settings(panel=None)
    stl = gripper_path(sim)
    made_from = yaml.safe_load(DEFAULT_MODEL.read_text(encoding="utf-8"))["gripper_sha256"]
    assert made_from == hashlib.sha256(stl.read_bytes()).hexdigest(), (
        "the gripper's model changed: run Simulation/make_collision_model.py"
    )
    model = load_collision_model()
    meshes = {GRIPPER: load_gripper(stl).mesh}
    folder, _ = find_robot_meshes(sim.robot_meshes, SIM_DIR, MESH_CACHE, False)
    if folder is not None:  # FAIRINO's, downloaded by the setup (not in Git)
        meshes.update(robot_link_meshes(folder, ["base_link", *FR5.links]))
    bodies = {body.name: body for body in model.bodies}
    for link, mesh in meshes.items():
        body = bodies[BODY_NAMES[link]]
        points = np.asarray(mesh.points, float)
        covered = np.zeros(len(points), bool)
        for x, y, z, r in body.spheres:  # every point of the mesh is in one of the spheres
            covered |= ((points - (x, y, z)) ** 2).sum(axis=1) <= (r + 1e-6) ** 2
        assert covered.all(), f"{body.name}: {(~covered).sum()} points outside its spheres"
        low, high = np.array(mesh.bounds[::2]), np.array(mesh.bounds[1::2])
        reach = body.margin + 0.004  # and the voxels' error
        assert ((body.spheres[:, :3] - body.spheres[:, 3:]) >= low - reach).all(), body.name
        assert ((body.spheres[:, :3] + body.spheres[:, 3:]) <= high + reach).all(), body.name


# ---------------------------------------------------------------------------
# The layout editor (pick_place.py --mode setup)
# ---------------------------------------------------------------------------
def test_dragging_a_corner_or_a_slot_and_adding_one():
    from rfp_arm.layout import FishSize
    from rfp_sim.layout_editor import free_spot, moved, with_slot

    layout = frozen_layout()
    pick, zone = layout.pick_area, layout.placement_zone
    # a corner moves its two sides; the opposite corner stays, and they can't cross
    bigger = moved(layout, ("pick_area", 1, 0), (0.652, -0.398))
    assert bigger.pick_area == {"x": [pick["x"][0], 0.65], "y": [-0.40, pick["y"][1]]}
    crossed = moved(layout, ("pick_area", 1, 0), (0.0, 0.5))
    assert crossed.pick_area["x"] == pytest.approx([pick["x"][0], pick["x"][0] + 0.05])
    assert crossed.pick_area["y"] == pytest.approx([pick["y"][1] - 0.05, pick["y"][1]])
    # the camera's views follow the pick area, at the same place in it
    for old, new in zip(layout.poses, bigger.poses):
        share = [(old["camera_xy"][i] - pick[a][0]) / (pick[a][1] - pick[a][0])
                 for i, a in enumerate("xy")]  # fmt: skip
        assert [(new["camera_xy"][i] - bigger.pick_area[a][0])
                / (bigger.pick_area[a][1] - bigger.pick_area[a][0])
                for i, a in enumerate("xy")] == pytest.approx(share, abs=0.01)  # fmt: skip
    # a slot dragged out of the placement zone takes the zone along; shrunk, it keeps them in
    out = moved(layout, ("slot", 0), (0.60, 0.25))
    assert out.slots[0] == [0.6, 0.25]
    assert out.placement_zone == {"x": [zone["x"][0], 0.62], "y": [0.23, zone["y"][1]]}
    small = moved(layout, ("placement_zone", 0, 1), (0.30, 0.50))
    assert all(small.placement_zone["x"][0] + 0.02 <= x and y <= 0.48 for x, y in small.slots)
    # an added slot: where a whole fish fits, clear of the others, within reach when carrying
    fish = FishSize(0.80, 0.20, 0.20, 0.10)
    big = moved(layout, ("work", 0, 1), (-0.40, 1.20))
    (x, y), clear = free_spot(big, fish, reach=0.90)
    assert clear and math.hypot(x + 0.10, y) <= 0.90
    added, clear = with_slot(big, fish, reach=0.90)
    assert clear and added.slots[-1] == [x, y] and len(added.slots) == 3
    assert added.placement_zone["y"][1] >= y + 0.02  # grown to hold it
    for sx, sy in layout.slots:  # beside each, or ahead of or behind it
        assert abs(sy - y) >= fish.width + 0.02 - 1e-9 or abs(sx - x) >= fish.length + 0.02 - 1e-9
    # no room left (the tests' cell, the largest stand-ins): the least overlap, said so
    _, clear = with_slot(layout, FishSize(1.0, 0.25, 0.21, 0.126), reach=0.675)
    assert not clear


def test_the_layout_turns_to_face_where_the_real_arm_points(tmp_path):
    # The cell drawn turned from the real table: point the arm at the pick area's middle on
    # the real table (pendant), click "Face the arm": the layout turns about the arm to it
    import shutil

    from rfp_arm.kinematics import FR5
    from rfp_arm.layout import load_layout_data, reach_joints, save_layout
    from rfp_arm.workcell import DEFAULT_FILE, PANEL_FILE
    from rfp_sim.layout_editor import LayoutEditor

    workcell, panel = tmp_path / "workcell.yaml", tmp_path / "control_panel.yaml"
    shutil.copy(DEFAULT_FILE, workcell)
    shutil.copy(PANEL_FILE, panel)
    use_test_camera(workcell)
    save_layout(frozen_layout(), workcell, panel)
    pointing = []
    editor = LayoutEditor(workcell, panel, off_screen=True, log=lambda text: None,
                          arm_joints=lambda: pointing[-1] if pointing else None)  # fmt: skip
    try:
        editor.face_arm()  # no ROS, or nothing publishing the joints: says what to start
        assert "can't read the arm" in editor.message and editor.layout.yaw_deg == 0.0
        pointing.append("the driver is still starting: click again in a few seconds")
        editor.face_arm()  # the reader's own words, shown as they are
        assert editor.message == pointing.pop() and editor.layout.yaw_deg == 0.0
        middle = editor.cell.pick_area.center
        bearing = math.atan2(middle[1], middle[0]) + math.radians(30.0)
        reach = float(np.hypot(*middle))
        target = tool_down((reach * math.cos(bearing), reach * math.sin(bearing), 0.2), 0.0)
        pointing.append(reach_joints(editor.cell, target))
        editor.face_arm()
        assert editor.layout.yaw_deg == pytest.approx(30.0, abs=0.06)
        center = editor.cell.pick_area.center  # the drawn cell follows
        assert math.atan2(center[1], center[0]) == pytest.approx(bearing, abs=0.002)
        assert not [f for f in editor.findings if f.error]
        assert "cell_yaw_deg in workcell.yaml" in editor.save()
        assert load_layout_data(workcell, panel)[1].yaw_deg == pytest.approx(30.0, abs=0.06)
        folded = np.radians([0.0, -135.0, 110.0, -30.0, -90.0, 0.0])  # the TCP over the base
        assert np.hypot(*editor.cell.tcp_of_tip(FR5.fk(folded))[:2, 3]) < 0.15
        pointing.append(folded)
        editor.face_arm()
        assert "nowhere in particular" in editor.message
        assert editor.layout.yaw_deg == pytest.approx(30.0, abs=0.06)  # unchanged
    finally:
        editor.plotter.close()


def test_dragging_a_keep_out_zone():
    from rfp_sim.layout_editor import moved

    layout = frozen_layout()
    table, band = layout.work, layout.exclusions[0]
    # the operator's side: along the table's whole far (+X) edge, 0.30 m deep
    assert band["x"] == [1.0, 1.3] and band["y"] == table["y"]
    # its ball takes it along the table edge nearest where it is dropped, as deep
    side = moved(layout, ("keep_out", 0), (0.90, -0.60)).exclusions[0]
    assert side["x"] == pytest.approx(table["x"]) and side["y"] == pytest.approx([-0.85, -0.55])
    back = moved(layout, ("keep_out", 0), (-0.30, 0.10)).exclusions[0]  # behind the arm
    assert back["x"] == pytest.approx([-0.40, -0.10]) and back["y"] == pytest.approx(table["y"])
    assert (back["name"], back["z"]) == (band["name"], band["z"])
    # the table sized takes it along
    bigger = moved(layout, ("work", 1, 1), (1.50, 1.00)).exclusions[0]
    assert bigger["x"] == pytest.approx([1.20, 1.50])
    assert bigger["y"] == pytest.approx([-0.85, 1.00])
    # any other box moves as it is, its middle to the ball, and stays when the table is sized
    pump = {"name": "pump", "x": [0.80, 0.90], "y": [0.50, 0.60], "z": [0.0, 0.5]}
    layout.exclusions.append(pump)
    there = moved(layout, ("keep_out", 1), (1.00, -0.50)).exclusions[1]
    assert there["x"] == pytest.approx([0.95, 1.05]) and there["y"] == pytest.approx([-0.55, -0.45])
    assert moved(layout, ("work", 1, 1), (1.50, 1.00)).exclusions[1] == pump


def test_the_layout_editor_turns_drags_checks_and_saves(tmp_path):
    import copy
    import shutil

    from rfp_arm.layout import load_layout_data, save_layout
    from rfp_arm.workcell import DEFAULT_FILE, PANEL_FILE
    from rfp_sim.layout_editor import LayoutEditor

    workcell, panel = tmp_path / "workcell.yaml", tmp_path / "control_panel.yaml"
    shutil.copy(DEFAULT_FILE, workcell)
    shutil.copy(PANEL_FILE, panel)
    use_test_camera(workcell)  # the camera the tests' layout is made for
    save_layout(frozen_layout(), workcell, panel)  # the tests' layout, in the shipped files
    said = []
    editor = LayoutEditor(workcell, panel, off_screen=True, log=said.append)
    try:
        assert not [f for f in editor.findings if f.error]  # the layout works
        # notes are shown in the window; hints about the heading (not edited there) aren't
        notes = [f for f in editor.findings if not f.error and not f.minor]
        assert any(f.minor for f in editor.findings)
        assert editor.plotter.actors["notes"].GetInput().count("note: ") == len(notes)
        slot = list(editor.layout.slots[1])
        editor.drag(("slot", 1), (0.38, 0.62))  # out of reach when carrying
        assert any(f.error and f.text.startswith("slot 2") for f in editor.findings)
        assert editor.message == "slot 2 at (380, 620) mm"
        assert editor.save() == [] and "click Save again" in editor.message  # asks first
        editor.drag(("slot", 1), slot)
        balls = {handle: widget.GetCenter() for widget, handle in editor.handles}
        assert balls[("slot", 1)][:2] == pytest.approx(slot)  # the balls follow the layout
        editor.add_slot()
        assert len(editor.layout.slots) == 3
        assert ("slot", 2) in [handle for _, handle in editor.handles]  # a ball for it
        editor.remove_slot()
        editor.remove_slot()
        editor.remove_slot()  # one at least
        assert len(editor.layout.slots) == 1 and editor.message.startswith("one slot at least")
        # a table dragged too small for any grid line still draws (it is all problems)
        editor.drag(("work", 0, 0), (-0.39, -0.84))
        editor.drag(("work", 1, 1), (-0.34, -0.79))
        assert editor.layout.work["x"] == pytest.approx([-0.39, -0.34])
        assert any(f.error for f in editor.findings)
        editor.undo()
        first = list(editor.layout.slots[0])
        editor.turn(1)  # the table a quarter turn round the arm
        assert editor.layout.slots[0] == pytest.approx([-first[1], first[0]])
        # the operator's side, now beyond the arm (+Y), to the table's +X edge
        editor.drag(("keep_out", 0), (0.80, 0.60))
        operator = copy.deepcopy(editor.layout.exclusions[0])
        assert operator["x"] == pytest.approx([0.55, 0.85])
        assert editor.message.startswith("keep out 'operator side': x 550..850")
        balls = {handle: widget.GetCenter() for widget, handle in editor.handles}
        assert balls[("keep_out", 0)][:2] == pytest.approx((0.70, 0.45))  # in its middle
        written = editor.save()
        assert "placement.slots in workcell.yaml" in written
        assert "zones.exclusion in workcell.yaml" in written
        assert any(line.startswith("✅ Saved") for line in said) and "sim3d" in said[-1]
        _, saved = load_layout_data(workcell, panel)
        assert saved.heading_deg == pytest.approx(90.0)  # in the panel, which overrides it
        assert saved.slots == editor.layout.slots
        assert saved.exclusions[0]["x"] == pytest.approx(operator["x"])
        assert saved.exclusions[0]["y"] == pytest.approx(operator["y"])
        assert not any(f.error for f in editor.findings)
        editor.undo()
        assert editor.layout.slots == saved.slots  # undo goes back to what was saved
    finally:
        editor.plotter.close()
