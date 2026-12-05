#!/usr/bin/env python3
"""
Pick and place: find each fish with the camera on the arm, pick it up with the suction
gripper and set it down in a slot with a uniform heading, until the pick area is clear.

Usage:
    python pick_place.py                          # pick the mode in a popup
    python pick_place.py --mode setup             # lay out the cell
    python pick_place.py --mode sim3d             # the whole cycle in a virtual cell
    python pick_place.py --mode sim --cycles 2    # on MoveIt's mock arm (robot PC)
    python pick_place.py --mode check             # nothing moves: camera, fish, arm, force
    python pick_place.py --mode dry-run --step    # THE ARM MOVES, vacuum off
    python pick_place.py --mode run               # THE ARM MOVES and picks fish
    python pick_place.py --mode run --calibrate   # measure the camera's mount again first

Modes, in the order to bring a cell up:
    setup    Lay out the cell in 3D, checked against what the arm reaches and the camera sees.
    sim3d    The whole cycle in a virtual cell, through the real vision code. No hardware, no
             ROS; --video records the 3D view.
    sim      The whole cycle on MoveIt with mock hardware, in the 3D twin (robot PC).
    check    Nothing moves: the driver, the arm's state and the gripper, then live what the
             camera sees and the force on the gripper. Without the arm: the camera alone.
    dry-run  THE ARM MOVES: whole cycles, vacuum off, every approach stopping 50 mm short.
    run      THE ARM MOVES and picks fish. Both first measure the camera's mount while it
             isn't calibrated (or with --calibrate).

--device: "realsense", a RealSense serial number, a camera index (color only) or a recording
(.bag/.db3 with depth, any video without).

On the robot PC run it through ./robot.sh: modes that need MoveIt start it and the arm's
driver when they aren't running, and stop them at the end. Option defaults: control_panel.yaml.
q or Esc in the camera window, or Ctrl+C, stops the arm. Runs are logged in ControlSys/runs/.
"""

import argparse
import contextlib
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "Vision" / "data"))  # pipeline_common: popups
try:
    from pipeline_common import ask_choice, fix_console
except ImportError:  # installed without the repository around it
    ask_choice = None

    def fix_console() -> None:
        pass


from rfp_arm.bringup import Bringup, launch_command
from rfp_arm.fairino import FairinoIO
from rfp_arm.gripper import NoGripper, SimGripper, make_gripper
from rfp_arm.interfaces import ArmError, GripperState
from rfp_arm.workcell import DEFAULT_FILE as WORKCELL_FILE
from rfp_arm.workcell import Workcell, WorkcellError, describe, load_workcell
from rfp_vision.camera import CameraError, arm_camera, list_realsense, open_camera
from rfp_vision.detector import MODELS_DIR, FishDetector, find_weights, list_runs
from rfp_vision.fish_list import FishLocator
from rfp_vision.overlay import draw_axes, draw_fish_list
from rfp_vision.settings import VisionSettings
from rfp_vision.settings import load_settings as load_vision_settings
from rfp_vision.vision_system import VisionSystem

from rfp_controlsys.console import Console, ask
from rfp_controlsys.cycle import (
    LENS_WARNING_DEG,
    PickPlaceCycle,
    cup_rims,
    lowest_lip,
    table_seen,
)
from rfp_controlsys.run_log import RunLog
from rfp_controlsys.selector import RuleSelector
from rfp_controlsys.settings import PANEL_FILE, ControlSettings, run_defaults
from rfp_controlsys.settings import load_settings as load_control_settings

MODES = {  # in the order to bring a cell up: no hardware, the arm still, the arm moving
    "setup": "lay out the cell in a 3D editor, checked as you go",
    "sim3d": "the whole cycle in a virtual cell; no hardware",
    "sim": "the whole cycle on MoveIt's mock arm (robot PC)",
    "check": "camera, fish, and the arm's driver, state and force; nothing moves",
    "dry-run": "THE ARM MOVES: whole cycles, vacuum off, approaches 50 mm short",
    "run": "THE ARM MOVES: picks and places fish",
}
ROS_MODES = ("sim", "check", "dry-run", "run")
REAL_MODES = ("check", "dry-run", "run")
MOVING_MODES = ("dry-run", "run")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def pick_mode() -> str:
    if ask_choice is None:
        sys.exit("❌ Pass --mode (one of: " + ", ".join(MODES) + ")")
    names = list(MODES)
    choice = ask_choice("Pick and place", "Mode:", [f"{n:8s}  {MODES[n]}" for n in names])
    if choice is None:
        sys.exit("Cancelled.")
    return names[choice]


def pick_model() -> Path:
    runs = list_runs()
    if not runs:
        sys.exit(
            f"❌ No trained models in {MODELS_DIR}\n"
            "   Train one (python Vision/data/training/train.py) or pass --model <run or .pt>"
        )
    if len(runs) == 1 or ask_choice is None:
        return runs[0]
    choice = ask_choice("Pick and place", "Fish model (newest first):", [r.name for r in runs])
    if choice is None:
        sys.exit("Cancelled.")
    return runs[choice]


def pick_device() -> str:
    cameras = list_realsense()
    if not cameras:
        sys.exit(
            "❌ No RealSense camera found. Plug in the D405, or pass --device "
            "(camera index, serial number, or a recording)"
        )
    if len(cameras) == 1:
        return cameras[0][0]
    if (serial := arm_camera(cameras)) is not None:  # beside another RealSense: the arm's
        return serial
    if ask_choice is None:
        return cameras[0][0]
    labels = [f"{name}  {serial}" for serial, name in cameras]
    choice = ask_choice("Pick and place", "Camera:", labels)
    if choice is None:
        sys.exit("Cancelled.")
    return cameras[choice][0]


def build_vision(
    device, weights: Path | None, settings: VisionSettings, workcell: Workcell, detector=None
) -> VisionSystem:
    """Camera (a device name, or a camera object), model and locator. The first frame warms
    the model up. `detector`: use this instead of loading the model."""
    try:
        camera = (
            device
            if not isinstance(device, str)
            else open_camera(
                device, settings.hfov_deg, (settings.width, settings.height), settings.fps
            )
        )
    except CameraError as e:
        sys.exit(f"❌ {e}")
    print(f"Camera:   {camera.name}" + ("" if camera.has_depth else "  (no depth: table plane)"))
    if detector is None:
        try:
            from pipeline_common import require_ultralytics

            require_ultralytics()  # clear message if PyTorch/Ultralytics is missing or too old
        except ImportError:
            pass
    try:
        if detector is None:
            detector = FishDetector(weights, settings.predict_conf, settings.min_area_share)
        detector.warm_up(camera.read().color)
    except (CameraError, ValueError) as e:
        camera.close()
        sys.exit(f"❌ {e}")
    locator = FishLocator(
        settings, workcell.table_z, workcell.pick_area_seen, detector.version,
        workcell.calibration_version,
    )  # fmt: skip
    return VisionSystem(camera, detector, locator, settings)


ROBOT_SH = REPO / "robot.sh"
ROS_SETUP = Path("/opt/ros/humble/setup.bash")  # what robot.sh sources first
VIA_ROBOT_SH = "RFP_VIA_ROBOT_SH"  # set before going through robot.sh: once only


def through_robot_sh(mode: str | None = None) -> None:
    """On Linux, a mode that reads or moves the arm started without FAIRINO's workspace
    sourced (python3 main.py, not ./robot.sh) runs again through robot.sh, which sources ROS 2,
    ~/.bashrc's setups, the workspace and .venv: its own process and the launch it starts both
    need FAIRINO's packages. `mode`: added to the command line when it was picked in a popup.
    Returns where nothing needs doing (sourced already, Windows, no ROS 2 here: setup's editor
    runs all the same, without reading the arm)."""
    import importlib.util

    if (
        os.name != "posix"
        or os.environ.get(VIA_ROBOT_SH)
        or not ROBOT_SH.is_file()
        or not ROS_SETUP.is_file()
        or importlib.util.find_spec("fairino_msgs") is not None
        or driver_workspace() is None
    ):
        return
    print("FAIRINO's packages aren't sourced here: running again through ./robot.sh")
    sys.stdout.flush()
    os.environ[VIA_ROBOT_SH] = "1"
    extra = ["--mode", mode] if mode else []
    os.execv("/bin/bash", ["bash", str(ROBOT_SH), *sys.argv[1:], *extra])


def driver_workspace(home: Path | None = None) -> Path | None:
    """The workspace with FAIRINO's driver built that robot.sh sources (its driver_workspace:
    $RFP_WS, ~/rfp_ws, any folder in the home but hidden ones, as its glob), or None."""
    home = home or Path.home()
    candidates = [os.environ.get("RFP_WS"), home / "rfp_ws"]
    if home.is_dir():
        candidates += sorted(p for p in home.iterdir() if p.is_dir() and p.name[0] != ".")
    for candidate in filter(None, candidates):
        install = Path(candidate) / "install"
        built = (install / "fairino_hardware").is_dir() or (
            install / "share" / "fairino_hardware"
        ).is_dir()
        if (install / "setup.bash").is_file() and built:
            return Path(candidate)
    return None


def ros_link():
    try:
        from rfp_arm.ros_link import RosLink

        return RosLink()
    except ImportError as e:
        sys.exit(
            f"❌ This mode needs ROS 2 ({e}).\n"
            "   On the robot PC run it through ./robot.sh (it sources ROS 2, the workspace and\n"
            "   .venv): ./robot.sh --mode ...; set that PC up with ./setup.sh --robot first.\n"
            "   Without ROS, --mode sim3d runs the whole cycle and --mode check the camera."
        )


def try_ros_link():
    """A ROS link, or None where there is no ROS (Windows, a PC without it)."""
    try:
        from rfp_arm.ros_link import RosLink

        return RosLink()
    except ImportError:
        return None


def bring_up(link, mode: str, allowed: bool, wait: float = 2.0) -> Bringup | None:
    """MoveIt with the FR5's driver (mock hardware for sim) and FAIRINO's command server,
    started for this run if nothing publishes the arm's joints yet; None if it runs already
    or the control panel says not to (run.bringup). A new node takes a moment to discover
    the publishers there are: up to `wait` s, or a second driver would start beside one."""
    deadline = time.monotonic() + wait
    while link.node.count_publishers("joint_states") == 0:
        if time.monotonic() > deadline:
            break
        time.sleep(0.1)
    else:
        return None
    if not allowed:
        print("   MoveIt isn't running: start it with ./robot.sh ros (run.bringup is off)")
        return None
    hardware = "mock" if mode == "sim" else "real"
    server = None  # FAIRINO's command server with the real arm
    if hardware == "real" and FairinoIO.present(link, wait=0.5):
        server = False  # started by hand: a second one would compete for the controller
        print("   FAIRINO's command server runs already: not starting another (a 3.7 controller")
        print("   takes one SDK connection: if the driver can't connect, stop that server)")
    log = REPO / "ControlSys" / "runs" / "ros_launch.log"
    bringup = Bringup(launch_command(hardware, cmd_server=server), log)
    print(f"Starting MoveIt and the FR5's driver ({hardware} hardware); its log: {log}")
    try:
        bringup.start()
    except RuntimeError as e:
        sys.exit(f"❌ {e}")
    return bringup


LAUNCH_WAIT = 60.0  # s for a launch just started to publish the arm's joints
MISSING_PACKAGE = (
    "FAIRINO's packages aren't sourced (the launch can't find them): source "
    "~/rfp_ws/install/setup.bash, and add that line to ~/.bashrc after the ROS one (or run "
    "through ./robot.sh, which does it)"
)
DRIVER_STOPPED = (
    "FAIRINO's driver stopped: its SDK connection to the controller failed. Is the controller "
    "on and reachable (ping 192.168.58.2)? Is another program connected to it (an old launch: "
    "ps aux | grep fr5_bringup, stop it with kill -INT <pid>)? Then start again"
)


def wait_for_launch(link, bringup: Bringup, timeout: float = LAUNCH_WAIT) -> None:
    """Until the launch just started publishes the arm's joints; exits at once, saying why,
    if it dies on the way (or never gets there)."""
    deadline = time.monotonic() + timeout
    while link.node.count_publishers("joint_states") == 0 or not bringup.running():
        if not bringup.running() or time.monotonic() > deadline:
            state = "stopped" if not bringup.running() else f"no joints after {timeout:.0f} s"
            sys.exit(f"❌ MoveIt and the FR5's driver: {state}. {launch_problem(bringup)}")
        time.sleep(0.5)


def launch_problem(bringup: Bringup) -> str:
    """Why a launch failed, from its log: its first error, a hint, where the log is."""
    log = bringup.log_text()
    why = bringup.first_error() or bringup.last_line() or "no [ERROR] line"
    hint = ""
    if "not found" in log and "package" in log:
        hint = MISSING_PACKAGE
    elif "ros2_control_node" in log and ("died" in log or "stopped" in log):
        hint = DRIVER_STOPPED
    return (
        f"{why}\n" + (f"   {hint}\n" if hint else "") + f"   The launch's log: {bringup.log_file}"
    )


def moveit_arm(link, workcell: Workcell, console: Console, io=None, timeout: float = 15.0):
    """The arm through MoveIt, connected. Nothing moves."""
    try:
        from rfp_arm.moveit_arm import MoveItArm

        arm = MoveItArm(
            link,
            workcell,
            console.confirm_move,
            io.fault if io else None,
            torques=io.joint_torques if io else None,
        )
        arm.connect(timeout)
    except ImportError as e:
        sys.exit(f"❌ MoveIt 2's Python messages aren't available ({e}): install ros-humble-moveit")
    return arm


def fairino_io(link, timeout: float = 5.0) -> FairinoIO:
    try:
        io = FairinoIO(link)
    except ImportError as e:
        sys.exit(f"❌ fairino_msgs isn't available ({e}): {MISSING_PACKAGE}")
    io.connect(timeout, require_state=False)
    if io.stateless:
        print("⚠️  " + io.no_state_reason() + ".")
        print("   Going on without it: no emergency stop, error code or torques read here (the")
        print("   controller still stops the arm; no contact is felt), outputs judged by the")
        print(f"   command's answer (driver {io.driver}). Fix the driver to get them back.")
    return io


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def observe(
    vision: VisionSystem,
    workcell: Workcell,
    console: Console,
    camera_pose,
    twin=None,
    force=None,
    tcp=None,
) -> None:
    """What the camera and the model see and where each fish lies in {B}, live until q, Esc
    or Ctrl+C; with `force` (Arm.contact_force) the force felt on the gripper too, and with
    `tcp` (Arm.tcp_pose) how high the cups are over the table. Nothing moves."""
    if force is not None and force(zero=True) is None:
        force = None  # the controller reports no joint torques
    print()
    print("Watching (q or Esc in the window, or Ctrl+C, to stop). Fish positions in {B}:")
    if force is not None:
        print("   and the force on the gripper, zeroed now: push the cups along its axis, and set")
        print("   the grasp's contact_force and press_force_max from what you read")
    last_print = 0.0
    console.state("observing", "nothing moves")
    while not console.stop_requested():
        frame = vision.frame()
        fish_list = vision.locator.locate(frame, vision.detector.detect(frame.color), camera_pose())
        if twin is not None:
            twin.show_fish(fish_list, frame)
        felt = force() if force is not None else None
        lines = [f"{len(fish_list.valid)} valid of {len(fish_list.fish)} fish"]
        if felt is not None:
            lines.append(f"force on the gripper {felt:.1f} N")
        if tcp is not None:  # the cups on the table: both 0 if tool.tcp, table.z and the mount are
            lowest = lowest_lip(tcp(), cup_rims(vision.settings))
            height = f"cups {(lowest - workcell.table_z) * 1000:.0f} mm over table.z"
            table = None
            if frame.depth is not None:
                table = table_seen(frame, camera_pose(), vision.settings.depth_range_m)
            if table is not None:
                height += f", {(lowest - table) * 1000:.0f} mm over the table the camera sees"
            lines.append(height)
        image = draw_axes(draw_fish_list(frame.color, fish_list, frame.intrinsics), frame,
                          fish_list.camera_pose, workcell.table_z)  # fmt: skip
        console.show(image, lines)
        if time.monotonic() - last_print >= 1.0:
            last_print = time.monotonic()
            seen = "; ".join(_fish_text(f) for f in fish_list.fish) or "no fish"
            extra = "".join(f"; {line}" for line in lines[1:])
            print("   " + seen + extra)
        if not console.window:
            time.sleep(0.2)


def check_camera(vision: VisionSystem, workcell: Workcell, console: Console) -> None:
    """Check without the arm (no ROS here, or the arm isn't up): the camera alone, placed as
    the workcell's first observation pose has it. Nothing moves."""
    first = workcell.observation_poses[0]
    if first.camera is None:
        sys.exit(
            f"❌ Without the arm the camera's pose comes from observation pose '{first.name}', "
            "which is taught joints: give it as camera_xy, or check with the arm."
        )
    print(f"Camera pose: as if at observation pose '{first.name}' (no arm)")
    observe(vision, workcell, console, lambda: first.camera)


def _fish_text(fish) -> str:
    if not fish.vision_ok:
        where = ""
        if fish.seen_at is not None:
            where = f" at x {fish.seen_at[0] * 1000:.0f} y {fish.seen_at[1] * 1000:.0f} mm"
        detail = f" ({fish.detail})" if fish.detail else ""
        return f"fish {fish.fish_id}: {fish.failure_code}{detail}{where}"
    x, y, z = fish.grasp_point * 1000
    heading = f"{np.degrees(fish.heading):.0f} deg" + ("" if fish.heading_known else " (head?)")
    return (
        f"fish {fish.fish_id}: x {x:.0f} y {y:.0f} z {z:.0f} mm, heading {heading}, "
        f"length {fish.total_length * 1000:.0f} mm"
    )


def check(
    arm, io: FairinoIO, vision: VisionSystem, workcell: Workcell, console: Console, twin=None
) -> None:
    """What the arm, the controller and the gripper report, then live what the camera sees
    and the force felt on the gripper (observe). Nothing moves."""
    joints = arm.joints()
    tcp = arm.tcp_pose()
    tip = workcell.tip_of_tcp(tcp)[:3, 3]
    print("\nArm (MoveIt):")
    print("   joints (deg): " + ", ".join(f"{np.degrees(joints[j]):.1f}" for j in workcell.joints))
    print("   tip link (mm): " + ", ".join(f"{v * 1000:.1f}" for v in tip))
    print("   TCP (mm):      " + ", ".join(f"{v * 1000:.1f}" for v in tcp[:3, 3]))
    print(f"   {arm.limits()}")
    problem = workcell.pose_problem(tcp)
    print(f"   TCP now: {'inside the work zone' if problem is None else problem}")
    print("Controller (ros2_cmd_server):")
    firmware = io.firmware()
    print(f"   firmware: {firmware or 'not reported (the driver for 3.7.5 or older says nothing)'}")
    for line in io.report():
        print(f"   {line}")
    flange = io.flange_position()
    if flange is not None:
        offset = np.linalg.norm(np.array(flange) - tip) * 1000
        print(
            f"   controller flange to MoveIt tip link: {offset:.0f} mm apart. Expect the flange\n"
            "   offset along the tool axis (about 100 mm); anything else means the two base\n"
            "   frames differ: sort that out before trusting positions."
        )
    fault = io.fault()
    print(f"   fault: {fault or ('unknown: no state' if io.stateless else 'none')}")
    try:
        gripper = make_gripper(
            workcell.gripper, io, workcell.grasp.release_timeout, start_off=False
        )
        switch = "" if gripper.has_switch else " (no vacuum switch: the camera confirms a hold)"
        print(f"Gripper ({workcell.gripper.driver}): {gripper.state().value}{switch}")
    except ArmError as e:
        print(f"Gripper ({workcell.gripper.driver}): NOT AVAILABLE: {e.message}")
    frame = vision.frame()
    seen, assumed = frame.intrinsics.hfov_deg, vision.settings.hfov_deg
    fix = f": set vision.hfov_deg: {seen:.1f}" if abs(seen - assumed) > LENS_WARNING_DEG else ""
    width, height = frame.size
    print(f"Camera: {width} x {height} px, {seen:.1f} deg wide (settings {assumed:g}{fix})")
    if frame.depth is not None:
        low, high = vision.settings.depth_range_m
        valid = float(((frame.depth >= low) & (frame.depth <= high)).mean())
        print(f"   depth: {valid:.0%} of pixels between {low:g} and {high:g} m (VS-17 wants 95%)")
    print("   Touch the cups to the table (pendant, manual mode) to check tool.tcp, table.z and")
    print("   the camera's mount: the cups' height over both should read about 0 mm.")
    observe(vision, workcell, console, lambda: workcell.camera_of_tcp(arm.tcp_pose()), twin,
            force=arm.contact_force, tcp=arm.tcp_pose)  # fmt: skip
    print("Check done: nothing moved. Next: --mode dry-run --step")


FIRMWARE_STAMP = ".rfp_firmware"  # tools/setup_rfp.py: the firmware a workspace's driver is for


def driver_firmware() -> str | None:
    """The controller firmware the sourced workspace's FAIRINO driver was built for (setup
    writes it beside the build), or None if unknown."""
    for prefix in filter(None, os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep)):
        path = Path(prefix)
        if path.name == "fairino_hardware" and path.parent.name == "install":
            workspace = path.parent.parent  # colcon's install/<package> layout
        elif (path / "share" / "fairino_hardware").is_dir() and path.name == "install":
            workspace = path.parent  # --merge-install
        else:
            continue
        stamp = workspace / FIRMWARE_STAMP
        if stamp.is_file():
            return stamp.read_text(encoding="utf-8").strip() or None
    return None


def firmware_group(text: str | None) -> tuple[int, ...] | None:
    """The driver a firmware version needs, as (major, minor, patch): FAIRINO's are per
    version from 3.7.6 on, one for 3.7.2 to 3.7.5. None if `text` has no version."""
    numbers = re.findall(r"\d+", text or "")
    if len(numbers) < 3:
        return None
    version = tuple(int(n) for n in numbers[:3])
    return (3, 7, 5) if version[:2] == (3, 7) and version[2] <= 5 else version


def check_driver(io: FairinoIO) -> None:
    """The driver built must be the one for the controller's firmware (after a firmware
    update, ./setup.sh --robot builds the new one). Nothing moves; unknown either side: no
    check (the 3.7.5 driver can't tell the firmware)."""
    built, running = driver_firmware(), io.firmware()
    if firmware_group(built) is None or firmware_group(running) is None:
        return
    if firmware_group(built) != firmware_group(running):
        sys.exit(
            f"❌ The controller runs {running}, but FAIRINO's driver was built for {built}: "
            "they must match. Run ./setup.sh --robot (it reads the firmware and builds the "
            "driver for it), then start again."
        )


CALIBRATION_TRIES = 3
CALIBRATION_RMS = 0.01  # m: sightings further apart than this, measured again
SAME_ARM_DEG = 2.0  # MoveIt's joints and the controller's further apart: not the same arm


def same_arm(arm, io: FairinoIO, workcell: Workcell) -> None:
    """MoveIt must be driving this arm: its joint states and the controller's joints agree.
    A MoveIt started beside it with mock hardware (FAIRINO's demo launch) publishes joint
    states too, and a run would plan from where the mock arm is. Nothing moves."""
    controller = io.joint_positions()
    if controller is None:
        return  # no controller state: the fault checks say so
    try:
        moveit = arm.joints()
    except ArmError:
        return
    off = max(
        abs(math.degrees(math.remainder(moveit[name] - value, 2 * math.pi)))
        for name, value in zip(workcell.joints, controller)
    )
    if off > SAME_ARM_DEG:
        sys.exit(
            f"❌ MoveIt's joints differ from the arm's by up to {off:.0f} deg: the MoveIt running "
            "isn't driving this arm (mock hardware, e.g. FAIRINO's demo launch). Close it "
            "(Ctrl+C in its terminal) and start again: this program starts MoveIt with the "
            "real arm itself."
        )


def calibrate_first(
    arm, vision: VisionSystem, workcell: Workcell, console: Console, io, panel, sleep=time.sleep
):
    """Before a real run with the camera not calibrated yet: from the first observation pose,
    measure where the camera sits on the gripper over a fish lying in view (THE ARM MOVES a
    few cm and degrees), save it with `calibrated: true` and read the workcell again. Asks
    the operator for a fish in view when there is none; exits if it can't be measured."""
    from rfp_controlsys.calibrate import measure, save_mount
    from rfp_controlsys.cycle import go_to_pose

    if fault := (io.fault() if io else None):
        sys.exit(f"❌ The controller reports: {fault}")

    def tick() -> str | None:
        console.show(vision.frame().color)
        return "operator stop" if console.stop_requested() else None

    print()
    print("Calibrating the camera (THE ARM MOVES a few cm and degrees)")
    for attempt in range(1, CALIBRATION_TRIES + 1):
        go_to_pose(arm, workcell, workcell.observation_poses[0], tick)
        try:
            result = measure(arm, vision, workcell, tick, sleep=sleep)
        except ValueError as e:
            problem = str(e).split(":")[0]  # the object isn't wholly in view ...
        else:
            for line in result.lines(workcell.camera):
                print(line)
            if result.mirrored:
                sys.exit("❌ The camera's image is mirrored: no mount explains it (see above).")
            if result.rms_m <= CALIBRATION_RMS:
                break
            problem = f"the sightings are {result.rms_m * 1000:.0f} mm apart (did the fish move?)"
        message = (
            f"Camera calibration: {problem}. Lay one fish still in the middle of the pick "
            "area, wholly in the camera's view, then resume."
        )
        if attempt == CALIBRATION_TRIES or not console.alert(message):
            sys.exit(f"❌ {message}")
    version = "measured-" + time.strftime("%Y-%m-%d")
    for line in save_mount(workcell.source, result.mount, version, calibrated=True):
        print(f"   ✅ {line} (a .bak copy of the file is next to it)")
    try:
        return load_workcell(workcell.source, panel)
    except WorkcellError as e:
        sys.exit(f"❌ {e}")


READY_QUESTION = "Clear the controller's errors and switch it to automatic (nothing moves)? [y/N] "


def ready_controller(io: FairinoIO, yes: bool) -> None:
    """Before the arm moves: the controller in automatic with no errors (the driver moves it
    only then). If not, asks to clear its errors and switch it over (nothing moves); -y does
    it without asking. Exits with what to do on the pendant when that can't. Without its
    state (3.7) it can't tell: asks, and a no goes on as the pendant has it."""
    if io.stateless:
        print("⚠️  The controller's mode and errors aren't read here: the driver moves the arm")
        print("   only in automatic mode with no errors.")
        if yes or (sys.stdin.isatty() and ask(READY_QUESTION).strip().lower() in ("y", "yes")):
            _make_ready(io)
        else:
            print("   Left as it is: if the arm doesn't move, set automatic on the pendant.")
        return
    if (fault := io.fault()) is None:
        return
    print(f"⚠️  The controller: {fault}")
    if "emergency stop" in fault:
        sys.exit("❌ Release the emergency stop, clear the error on the pendant, start again.")
    if not yes and not (sys.stdin.isatty() and ask(READY_QUESTION).strip().lower() in ("y", "yes")):
        sys.exit(
            "❌ On the pendant: clear the error and switch to automatic (a joint past its limit: "
            "jog it back into range in manual mode first), then start again."
        )
    _make_ready(io)


def _make_ready(io: FairinoIO) -> None:
    try:
        left = io.make_ready()
    except ArmError as e:
        sys.exit(f"❌ {e}")
    if left:
        sys.exit(
            f"❌ The controller still reports: {left}. On the pendant: a joint past its limit "
            "is jogged back into range in manual mode; then clear the error, switch to automatic "
            "and start again."
        )
    print("   ✅ errors cleared, automatic, enabled")


def start_checks(mode: str, workcell: Workcell, io: FairinoIO | None, gripper) -> None:
    """SF-41: don't start moving the real arm unless these pass."""
    problems = []
    if not workcell.verified:
        name = workcell.source.name if workcell.source else "the workcell"
        problems.append(
            f"{name} is not verified: measure the cell, set its values, then set 'verified: true'"
        )
    fault = io.fault() if io else None
    if fault:
        problems.append(f"the controller reports: {fault}")
    if mode == "run":
        state = gripper.state()
        if state == GripperState.ERROR:
            problems.append("the gripper's I/O can't be read")
        elif state != GripperState.VACUUM_OFF:
            problems.append(f"the gripper reports '{state.value}': turn the vacuum off first")
    if problems:
        sys.exit("❌ Start checks failed (SF-41):\n   - " + "\n   - ".join(problems))


def confirm_real_motion(mode: str, yes: bool) -> None:
    print("\n" + "!" * 60)
    print(f"THE REAL ARM WILL MOVE ({mode}).")
    print("   - someone is at the emergency stop, nobody is inside the work zone")
    print("   - the controller's speed limit and collision detection are set (SF-14, SF-22):")
    print("     this program doesn't set them yet")
    print("   - q or Esc in the camera window, or Ctrl+C, stops the arm where it is")
    print("!" * 60)
    if yes:
        return
    if not sys.stdin.isatty():
        sys.exit("❌ Not confirmed (no terminal). Pass -y to start without the question.")
    if ask('Type "move" to start: ') != "move":
        sys.exit("Cancelled.")


def open_twin(workcell: Workcell, console: Console, arm, panel: Path, wanted: bool, lens=None):
    """The arm's 3D twin (Simulation/rfp_sim/twin.py) following `arm`, its states and what
    vision finds; None if the control panel says not to (run.twin) or pyvista is missing.
    `lens`: the camera's view until its first frame (VisionSettings.lens())."""
    if not wanted:
        return None
    try:
        from rfp_sim.settings import load_settings as load_sim_settings
        from rfp_sim.twin import open_twin as make_twin
    except ImportError as e:
        print(f"   (no 3D twin: {e}; pip install pyvista)")
        return None
    try:
        twin = make_twin(workcell, load_sim_settings(panel=panel), lens)
    except Exception as e:  # noqa: BLE001 - a window that can't open (no display) mustn't stop a run
        print(f"   (no 3D twin: {e})")
        return None
    twin.follow(arm)
    console.on_show = twin.update
    console.on_state = twin.set_status
    print("3D twin:  the arm as its joint states say, the fish vision finds, depth as points")
    return twin


def pace(placed: int, seconds: float) -> str:
    """How fast the cell worked: the run's time (pauses for the operator included) and, with
    fish placed, the time each took and how many an hour that is."""
    minutes, rest = divmod(round(seconds), 60)
    text = f"{minutes} min {rest:02d} s"
    if placed and seconds > 0:
        text += f": {seconds / placed:.0f} s a fish, {3600 * placed / seconds:.0f} an hour"
    return text


def run_cycles(
    mode: str,
    arm,
    gripper,
    vision: VisionSystem,
    workcell: Workcell,
    settings: ControlSettings,
    console: Console,
    max_cycles: int | None,
    controller=None,
    sleep=time.sleep,
    vision_hold: bool | None = None,
    twin=None,
) -> None:
    """`twin`: a 3D window with show_fish (the twin, sim3d's viewer) shown what vision finds."""
    log = RunLog(
        {
            "mode": mode,
            "camera": vision.camera.name,
            "model_version": vision.detector.version,
            "calibration_version": workcell.calibration_version,
            "workcell": str(workcell.source),
        }
    )
    cycle = PickPlaceCycle(
        arm, gripper, vision, RuleSelector(), workcell, settings, console, log,
        dry_run=mode == "dry-run", controller=controller, sleep=sleep,
        vision_hold=mode in ("run", "sim3d") if vision_hold is None else vision_hold,
    )  # fmt: skip
    if twin is not None:
        cycle.on_fish_list = twin.show_fish
    print(f"\nRunning ({mode}). Log: {log.folder}")
    stopped, failure = "", None
    started = time.monotonic()
    console.on_line = log.note  # what the console says, in the run's folder
    try:
        cycle.run(max_cycles)
    except KeyboardInterrupt:
        stopped = "stopped with Ctrl+C"
        arm.stop()
    except Exception as e:  # noqa: BLE001 - one the cycle doesn't know: say what the gripper holds
        stopped, failure = f"stopped by an error: {e!r}", e
        with contextlib.suppress(Exception):  # the error is what to show, not this one
            arm.stop()
    finally:
        console.on_line = None
    if stopped:
        log.note(stopped)
    elapsed = time.monotonic() - started
    report = cycle.report
    report.ended = stopped or report.ended
    log.close(report.as_record())

    print("\n" + "=" * 60)
    print(f"{'⏹️ ' if stopped or report.ended.startswith('stopped') else '🏁'} {report.ended}")
    print(f"   {report.cycles} cycle(s): {report.successes} placed", end="")
    print("".join(f", {n} x {code}" for code, n in report.failures.items()))
    for where in report.skipped:
        print(f"   skipped fish at {where} (attempt limit, CS-62)")
    print(f"   {pace(report.successes, elapsed)}")
    print(f"   log: {log.folder}")
    holding = cycle.sequence is not None and cycle.sequence.holding
    if holding or vacuum_still_on(gripper):
        print("⚠️  The vacuum is still on" + (": a fish may be on the gripper." if holding else "."))
        if console.interactive and ask("   Turn the vacuum off now? [y/N] ") == "y":
            try:
                if cycle.sequence is not None:
                    cycle.sequence.let_go()
                else:
                    gripper.release()
                still = vacuum_still_on(gripper)
                print("   ⚠️  the vacuum still reads on" if still else "   ✅ vacuum off")
            except ArmError as e:
                print(f"   ❌ {e}: python Arm/scripts/gripper_bench.py off")
        else:
            print("   Turn it off with: python Arm/scripts/gripper_bench.py off")
    if failure is not None:
        raise failure
    if mode == "sim3d":
        print("Next: --mode sim on the robot PC (MoveIt's mock hardware in RViz)")
    elif mode == "sim":
        print("Next: --mode check on the real arm, then --mode dry-run --step")
    elif mode == "dry-run":
        print("Next: --mode run, once the dry run looks right (SF-43)")


def vacuum_still_on(gripper) -> bool:
    """Whether the vacuum is on now: the valve board asked where there is one; can't tell
    (the board doesn't answer): True, so the operator is asked."""
    try:
        if hasattr(gripper, "vacuum_is_on"):
            return gripper.vacuum_is_on()
        return gripper.state() != GripperState.VACUUM_OFF
    except ArmError:
        return True


def main() -> None:
    fix_console()
    parser = argparse.ArgumentParser(
        description="Find fish with the camera on the arm, pick them and place them in slots.",
        epilog="Modes: " + "; ".join(f"{name}: {text}" for name, text in MODES.items()),
    )
    parser.add_argument("--mode", choices=list(MODES), help="what to run (popup if not given)")
    parser.add_argument("--device", help="camera: realsense, a serial number, an index, a video")
    parser.add_argument("--model", type=Path, help="run folder or .pt (default: the newest run)")
    parser.add_argument("--workcell", type=Path, help="workcell file (Arm/configs/workcell.yaml)")
    parser.add_argument("--vision", type=Path, help="extra vision settings file (under the panel)")
    parser.add_argument(
        "--control", type=Path, help="extra control settings file (under the panel)"
    )
    parser.add_argument(
        "--cycles", type=int, help="stop after this many grasps (default: no limit)"
    )
    parser.add_argument("--step", action="store_true", help="wait for Enter before every move")
    parser.add_argument("--no-window", action="store_true", help="don't show the camera image")
    parser.add_argument(
        "--any-size", action="store_true", help="skip fish size checks (videos from other cameras)"
    )
    parser.add_argument("-y", "--yes", action="store_true", help="don't ask before moving the arm")
    parser.add_argument(
        "--panel", type=Path, default=PANEL_FILE, help="control panel file (control_panel.yaml)"
    )
    parser.add_argument("--video", help="sim3d: save the 3D view to this .mp4")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="dry-run, run: measure the camera's mount first, even if it is calibrated",
    )
    args = parser.parse_args()
    try:  # the control panel's run section fills in what the command line left out
        run = run_defaults(args.panel)
    except (ValueError, TypeError) as e:
        sys.exit(f"❌ {e}")
    cycles = args.cycles if args.cycles is not None else run["cycles"]
    if cycles is not None and cycles < 1:
        parser.error("--cycles must be 1 or more")
    if (args.mode or run["mode"]) not in (None, *MODES):
        parser.error(f"control panel: unknown mode '{run['mode']}'")
    mode = args.mode or run["mode"] or pick_mode()
    if mode in (*ROS_MODES, "setup"):
        through_robot_sh(mode if args.mode is None else None)
    model = args.model or (Path(run["model"]) if run["model"] else None)
    if mode == "setup":
        setup(args, run["bringup"])
        return
    if mode == "sim3d":
        sim3d(args, run, model, cycles)
        return

    try:
        workcell = load_workcell(args.workcell, args.panel)
        vision_settings = load_vision_settings(args.vision, args.panel)
        control_settings = load_control_settings(args.control, args.panel)
        weights = find_weights(model or pick_model())
    except (WorkcellError, FileNotFoundError, ValueError, TypeError) as e:
        sys.exit(f"❌ {e}")
    if args.any_size or run["any_size"]:
        vision_settings.check_size = False
    device = args.device or (str(run["device"]) if run["device"] is not None else pick_device())

    print("=" * 60)
    print(f"PICK AND PLACE: {mode} ({MODES[mode]})")
    print("=" * 60)
    print(f"Workcell: {workcell.source}" + ("" if workcell.verified else "  (NOT verified)"))
    for line in describe(workcell):
        print(f"          {line}")
    for line in layout_report(workcell, vision_settings):  # fix with --mode setup
        print(f"          {line}")
    print(f"Model:    {weights}")
    vision = build_vision(device, weights, vision_settings, workcell)
    console = Console(window=run["window"] and not args.no_window, step=args.step or run["step"])
    link = bringup = twin = None
    try:
        if mode == "check" and (link := try_ros_link()) is None:
            check_camera(vision, workcell, console)  # no ROS here: the camera alone
            return
        link = link or ros_link()
        if mode == "sim" and FairinoIO.present(link):
            sys.exit(
                "❌ The FAIRINO command server is running: this looks like the real arm, not a "
                "simulation. Use --mode dry-run, or stop ros2_cmd_server."
            )
        bringup = bring_up(link, mode, run["bringup"])
        started = bringup is not None  # a launch just started takes a while to come up
        if started:
            wait_for_launch(link, bringup)
        try:
            io = fairino_io(link, 60.0 if started else 5.0) if mode in REAL_MODES else None
            arm = moveit_arm(link, workcell, console, io, 60.0 if started else 15.0)
        except ArmError as e:
            if mode != "check":
                raise
            print(f"   (the arm isn't there: {e.message}; the camera alone)")
            check_camera(vision, workcell, console)
            return
        print(f"Arm:      MoveIt group '{workcell.group}'; {arm.limits()}")
        if io is not None:
            check_driver(io)
            same_arm(arm, io, workcell)
        if not args.no_window:
            twin = open_twin(
                workcell, console, arm, args.panel, run["twin"], vision_settings.lens()
            )
        if mode == "check":
            check(arm, io, vision, workcell, console, twin)
            return
        if mode == "sim":
            gripper = SimGripper()
        elif mode == "dry-run":
            gripper = NoGripper()
        else:
            gripper = make_gripper(workcell.gripper, io, workcell.grasp.release_timeout)
        if mode in MOVING_MODES:
            ready_controller(io, args.yes)
            start_checks(mode, workcell, io, gripper)
            measure_first = args.calibrate or not workcell.calibrated
            if measure_first:
                print()
                print("First the camera's mount is measured: the arm moves a few cm and degrees")
                print("over a fish lying in view (camera.calibrated is false, or --calibrate).")
            confirm_real_motion(mode, args.yes)
            if measure_first:
                workcell = calibrate_first(arm, vision, workcell, console, io, args.panel)
                arm.workcell = workcell
                if twin is not None:
                    twin.workcell = workcell
        run_cycles(
            mode, arm, gripper, vision, workcell, control_settings, console, cycles,
            io.execute if io else None, twin=twin,
        )  # fmt: skip
    except ArmError as e:
        if bringup is not None:  # what the driver and MoveIt said is in the launch's log
            state = "is running" if bringup.running() else "has stopped"
            sys.exit(f"❌ {e}\n   The launch this started {state}; its log: {bringup.log_file}")
        sys.exit(f"❌ {e}")
    except CameraError as e:
        sys.exit(f"❌ Camera: {e}")
    except KeyboardInterrupt:
        print("\n⏹️  Stopped.")
    finally:
        console.close()
        vision.close()
        if twin is not None:
            twin.close()
        if link is not None:
            link.close()
        if bringup is not None:
            print("Stopping MoveIt and the FR5's driver")
            bringup.stop()


def setup(args, bringup_allowed: bool = True) -> None:
    """The layout editor (Simulation/rfp_sim/layout_editor.py). Nothing moves."""
    try:
        from rfp_sim.layout_editor import edit_layout
    except ImportError as e:
        sys.exit(f"❌ The layout editor needs pyvista ({e}): pip install pyvista")
    print("=" * 60)
    print(f"PICK AND PLACE: setup ({MODES['setup']})")
    print("=" * 60)
    workcell_file = args.workcell or WORKCELL_FILE
    print(f"Workcell: {workcell_file}; control panel: {args.panel}")
    print("Drag the boxes' handles and the balls; the buttons turn the layout (a quarter turn,")
    print("or to face where the real arm points), add or remove slots, and save. Close the")
    print("window when done.")
    read, close = arm_joints_reader(bringup_allowed)
    try:
        edit_layout(workcell_file, args.panel, arm_joints=read)
    except (WorkcellError, FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"❌ {e}")
    finally:
        close()


def arm_joints_reader(bringup_allowed: bool = True):
    """(read, close): read() gives the real arm's joints now (rad, the FR5's order) from
    /joint_states, or a sentence saying why it can't. Nothing publishing them, the first read
    starts MoveIt and the FR5's driver (as a mode does, unless run.bringup is off) and says
    to click again once it is up; close() stops what it started. Reads only: nothing moves."""
    import importlib.util

    if importlib.util.find_spec("rclpy") is None:

        def no_ros() -> str:
            return (
                "can't read the arm: ROS 2 isn't sourced here (on the robot PC: "
                "./robot.sh --mode setup)"
            )

        return no_ros, lambda: None
    from rfp_arm.kinematics import FR5
    from rfp_arm.ros_link import RosLink

    state = {}

    def read() -> list[float] | str:
        if "link" not in state:
            state["link"] = RosLink("rfp_setup")
            state["read"] = state["link"].joint_reader(FR5.joint_names)
            try:  # None: the joints are published already (or bringup is off)
                state["bringup"] = bring_up(state["link"], "check", bringup_allowed)
            except SystemExit as e:
                state["bringup"] = None
                return f"can't read the arm: {e}"
            if state["bringup"] is not None:
                return (
                    "starting MoveIt and the FR5's driver (nothing moves): point the arm at "
                    "the pick area's middle and click again in about 20 s"
                )
        link, launch = state["link"], state["bringup"]
        if launch is not None and not launch.running():
            return "can't read the arm: MoveIt and the driver stopped: " + " ".join(
                launch_problem(launch).split()
            )
        if link.node.count_publishers("joint_states") == 0:
            if launch is not None:
                return "the driver is still starting: click again in a few seconds"
            return "can't read the arm: nothing publishes its joints (start ./robot.sh ros)"
        joints = state["read"]()
        return joints if joints is not None else "can't read the arm: no joints came in 2 s"

    def close() -> None:
        if "link" in state:
            state["link"].close()
        if state.get("bringup") is not None:
            print("Stopping MoveIt and the FR5's driver")
            state["bringup"].stop()

    return read, close


def layout_report(workcell: Workcell, vision_settings: VisionSettings) -> list[str]:
    """What keeps the layout from working, one line each (rfp_arm.layout.check_layout)."""
    from rfp_arm.layout import CameraView, FishSize, check_layout

    size = vision_settings.fish
    longest = size.length_range_m[1]
    fish = FishSize(longest, size.width_range_m[1], size.thickness_range_m[1],
                    size.balance_ahead_share * longest, vision_settings.grasp_behind_m)  # fmt: skip
    view = CameraView(vision_settings.hfov_deg, vision_settings.width, vision_settings.height)
    return [("❌ " if f.error else "⚠️  ") + f.text for f in check_layout(workcell, fish, view)]


def sim3d(args, run: dict, model: Path | None, cycles: int | None) -> None:
    """The cycle in the 3D virtual cell (Simulation/). Nothing real moves."""
    try:
        from rfp_sim.session import build_session
        from rfp_sim.settings import load_settings as load_sim_settings
    except ImportError as e:
        sys.exit(f"❌ The 3D simulation needs pyvista ({e}): pip install pyvista")
    try:
        workcell = load_workcell(args.workcell, args.panel)
        vision_settings = load_vision_settings(args.vision, args.panel)
        control_settings = load_control_settings(args.control, args.panel)
        sim_settings = load_sim_settings(panel=args.panel)
        weights = None if sim_settings.detector == "truth" else find_weights(model or pick_model())
    except (WorkcellError, FileNotFoundError, ValueError, TypeError) as e:
        sys.exit(f"❌ {e}")
    if args.any_size or run["any_size"]:
        vision_settings.check_size = False
    print("=" * 60)
    print(f"PICK AND PLACE: sim3d ({MODES['sim3d']})")
    print("=" * 60)
    for line in layout_report(workcell, vision_settings):  # fix with --mode setup
        print(f"Layout:   {line}")
    window = run["window"] and not args.no_window
    session = build_session(
        workcell, sim_settings, show=window, video=args.video, lens=vision_settings.lens()
    )
    console = Console(window=window, step=args.step or run["step"])
    if session.viewer is not None:
        console.on_state = session.viewer.set_status
        session.viewer.on_close = console.request_stop  # closing the 3D window stops the run
    vision = build_vision(session.camera, weights, vision_settings, workcell, session.detector)
    print(f"Model:    {vision.detector.version}")
    try:
        run_cycles("sim3d", session.arm, session.gripper, vision, workcell, control_settings,
                   console, cycles, sleep=session.wait, twin=session.viewer)  # fmt: skip
        if window and session.viewer is not None and not session.viewer.closed:
            print("Close the 3D window (or press q in it) to finish.")
            while not session.viewer.closed:
                session.viewer.wait(0.1, 1.0)
    except KeyboardInterrupt:
        print("\n⏹️  Stopped.")
    finally:
        console.close()
        session.close()
    if args.video:
        print(f"   3D view saved: {args.video}")


if __name__ == "__main__":
    main()
