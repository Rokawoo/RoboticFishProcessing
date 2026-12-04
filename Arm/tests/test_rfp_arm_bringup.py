"""Tests for starting MoveIt and FAIRINO's driver for a run (rfp_arm/bringup.py, the launch
file, robot.sh) without ROS: the commands, the child process, and when a mode starts it.
Whether the launch itself comes up needs the robot PC: ./robot.sh ros hardware:=mock."""

import ast
import os
import sys
import types
from pathlib import Path

import pytest
from rfp_arm.bringup import LAUNCH_FILE, Bringup, launch_command

REPO = Path(__file__).resolve().parents[2]


def _pick_place():
    """rfp_controlsys.pick_place, or the test skipped without its extras: CI installs only the
    dev extra, and the rest of this file runs there (robot.sh's functions in a real bash)."""
    for module in ("numpy", "cv2", "yaml"):
        pytest.importorskip(module)
    from rfp_controlsys import pick_place

    return pick_place


def test_the_launch_command_says_which_hardware():
    command = launch_command()
    if os.name == "posix":  # robot.sh sources FAIRINO's workspace: python3 main.py finds it
        assert command[:3] == ["bash", str(REPO / "robot.sh"), "ros"]
    else:
        assert command[:3] == ["ros2", "launch", str(LAUNCH_FILE)]
    assert "hardware:=real" in command and "rviz:=false" in command
    assert not any(part.startswith("cmd_server") for part in command)  # the launch decides
    mock = launch_command("mock", rviz=True, cmd_server=False)
    assert {"hardware:=mock", "rviz:=true", "cmd_server:=false"} <= set(mock)
    with pytest.raises(ValueError, match="real' or 'mock"):
        launch_command("sim")


def test_the_launch_file_swaps_in_the_real_driver_without_touching_fairino_s_files():
    source = LAUNCH_FILE.read_text(encoding="utf-8")
    # Humble's sequence service plans with move_group's default pipeline whatever the request
    # names: with OMPL there, blended "LIN" items were RRTConnect paths
    assert ".planning_pipelines(default_planning_pipeline=PIPELINE)" in source
    assert 'PIPELINE = "pilz_industrial_motion_planner"' in source
    tree = ast.parse(source)  # valid Python; it imports ROS only when launched
    names = {node.targets[0].id: node.value for node in tree.body if isinstance(node, ast.Assign)}
    assert ast.literal_eval(names["MOCK"]) == "mock_components/GenericSystem"
    assert ast.literal_eval(names["REAL"]) == "fairino_hardware/FairinoHardwareInterface"
    assert "MoveGroupSequenceService" in ast.literal_eval(names["CAPABILITIES"])
    assert (LAUNCH_FILE.parent / "joint_limits.yaml").is_file()
    assert "ros2_cmd_server" in source and "generate_launch_description" in source


def _launch_module(monkeypatch):
    """The launch file as a module, with stand-ins for ROS's launch package."""
    import importlib.util

    launch = types.ModuleType("launch")
    launch.LaunchDescription = list
    actions = types.ModuleType("launch.actions")
    for name in ("DeclareLaunchArgument", "OpaqueFunction", "Shutdown"):
        setattr(actions, name, lambda *args, **kwargs: kwargs)
    actions.RegisterEventHandler = lambda handler: handler
    handlers = types.ModuleType("launch.event_handlers")
    handlers.OnProcessExit = lambda target_action, on_exit: types.SimpleNamespace(
        target_action=target_action, on_exit=on_exit
    )
    substitutions = types.ModuleType("launch.substitutions")
    substitutions.LaunchConfiguration = str
    stand_ins = {
        "launch": launch,
        "launch.actions": actions,
        "launch.event_handlers": handlers,
        "launch.substitutions": substitutions,
    }
    for name, module in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("fr5_bringup_launch", LAUNCH_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_launch_swaps_either_plugin_and_starts_the_server_once_the_driver_is_up(monkeypatch):
    launch = _launch_module(monkeypatch)
    mock, real = f"<plugin>{launch.MOCK}</plugin>", f"<plugin>{launch.REAL}</plugin>"
    assert launch.swap_plugin(mock, "real") == real == launch.swap_plugin(real, "real")
    assert launch.swap_plugin(real, "mock") == mock == launch.swap_plugin(mock, "mock")
    with pytest.raises(RuntimeError, match="neither"):
        launch.swap_plugin("<robot/>", "real")
    server = object()  # a 3.7 controller takes one SDK connection: the driver's first
    waiting = launch.after_all(["spawner a", "spawner b"], server)
    assert [handler.target_action for handler in waiting] == ["spawner a", "spawner b"]
    assert waiting[0].on_exit(None, None) is None  # one spawner still running
    assert waiting[1].on_exit(None, None) == [server]  # the last one done: the server starts
    assert launch.after_all([], server) == [server]


def test_a_launch_that_dies_on_the_way_up_is_said_at_once(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO / "ControlSys"))
    pick_place = _pick_place()

    link = types.SimpleNamespace(node=types.SimpleNamespace(count_publishers=lambda topic: 0))
    log = tmp_path / "launch.log"
    died = "print('[ERROR] [ros2_control_node-5]: process has died [pid 42, exit code 1]')"
    bringup = Bringup([sys.executable, "-c", died], log)
    bringup.start()
    bringup.process.wait(timeout=30)
    with pytest.raises(SystemExit) as stopped:
        pick_place.wait_for_launch(link, bringup, timeout=5.0)
    bringup.stop()
    said = str(stopped.value)
    assert "stopped" in said and "[ERROR] [ros2_control_node-5]" in said
    assert pick_place.DRIVER_STOPPED in said and str(log) in said
    log.write_text("[ERROR] [launch]: package 'fairino5_v6_moveit2_config' not found\n")
    assert pick_place.MISSING_PACKAGE in _exit_text(pick_place, link, bringup)
    log.write_text("No workspace with FAIRINO's driver (fairino_hardware) built in your home:\n")
    assert "No workspace with FAIRINO's driver" in _exit_text(pick_place, link, bringup)


def _exit_text(pick_place, link, bringup) -> str:
    with pytest.raises(SystemExit) as stopped:
        pick_place.wait_for_launch(link, bringup, timeout=1.0)
    return str(stopped.value)


def test_the_joint_limits_keep_fairino_s_speeds_and_allow_real_accelerations():
    import yaml

    data = yaml.safe_load((LAUNCH_FILE.parent / "joint_limits.yaml").read_text(encoding="utf-8"))
    joints = data["joint_limits"]
    assert sorted(joints) == [f"j{i}" for i in range(1, 7)]
    for limits in joints.values():  # Pilz needs acceleration limits for every joint
        assert limits["has_acceleration_limits"] and 0.7 < limits["max_acceleration"] <= 5.0
        assert limits["max_velocity"] <= 3.2  # FAIRINO's


def test_robot_sh_sources_ros_the_workspace_and_the_environment():
    script = (REPO / "robot.sh").read_text(encoding="utf-8")
    assert "\r\n" not in script  # bash refuses CRLF (.gitattributes keeps LF)
    assert "source /opt/ros/humble/setup.bash" in script
    assert 'source "$workspace/install/setup.bash"' in script and ".venv/bin/activate" in script
    assert "Arm/ros/fr5_bringup.launch.py" in script and 'main.py" "$@"' in script


def test_a_bringup_runs_as_a_child_process_until_stopped(tmp_path):
    log = tmp_path / "launch.log"
    command = [sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"]
    bringup = Bringup(command, log)
    bringup.start()
    try:
        assert bringup.running()
    finally:
        bringup.stop(timeout=5.0)
    assert not bringup.running()
    bringup.stop()  # twice: nothing left to stop
    assert log.is_file()


def test_without_ros_on_the_path_it_says_to_use_robot_sh():
    with pytest.raises(RuntimeError, match="robot.sh"):
        Bringup(["no-such-ros2-command"]).start()


def test_a_mode_starts_moveit_only_if_nothing_runs_and_the_panel_allows_it(monkeypatch, capsys):
    pick_place = _pick_place()

    started = []
    monkeypatch.setattr(Bringup, "start", lambda self: started.append(self.command))

    def link(publishers: int):
        node = types.SimpleNamespace(count_publishers=lambda topic: publishers)
        return types.SimpleNamespace(node=node)

    assert pick_place.bring_up(link(1), "run", True) is None and started == []  # running
    assert pick_place.bring_up(link(0), "run", False, wait=0.2) is None and started == []
    assert "./robot.sh ros" in capsys.readouterr().out
    real = pick_place.bring_up(link(0), "dry-run", True, wait=0.2)
    assert real is not None and "hardware:=real" in started[-1]
    assert "hardware:=mock" in pick_place.bring_up(link(0), "sim", True, wait=0.2).command

    # FAIRINO's command server started by hand, MoveIt not: no second server beside it
    # (both would compete for the controller), even one that sends no state
    def server_only(topic):
        return 0

    node = types.SimpleNamespace(
        count_publishers=server_only,
        get_service_names_and_types=lambda: [("/fairino_remote_command_service", [])],
    )
    pick_place.bring_up(types.SimpleNamespace(node=node), "run", True, wait=0.2)
    assert "cmd_server:=false" in started[-1]
    # found a little later, as a new node discovers what runs: not started twice
    seen = iter([0, 0, 1])
    late = types.SimpleNamespace(node=types.SimpleNamespace(count_publishers=lambda t: next(seen)))
    assert pick_place.bring_up(late, "run", True) is None and len(started) == 3


def _bash() -> str | None:
    """A bash that runs the repository's scripts with this machine's paths (on Windows Git
    Bash, not WSL's), or None."""
    import os
    import shutil
    import subprocess

    git = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git" / "bin" / "bash.exe"
    for bash in (shutil.which("bash"), str(git) if git.is_file() else None):
        if bash is None:
            continue
        try:
            kind = subprocess.run(
                [bash, "-c", "uname -s"], check=False, capture_output=True, text=True, timeout=30
            ).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        if os.name != "nt" or kind.startswith(("MINGW", "MSYS", "CYGWIN")):
            return bash
    return None


def test_robot_sh_sources_what_bashrc_did_and_finds_fairino_s_workspace(tmp_path):
    # On the arm's PC two setup files had to be sourced by hand before anything ran: the
    # script sources the ones ~/.bashrc names and finds the workspace with FAIRINO's driver
    import os
    import subprocess

    bash = _bash()
    if bash is None:
        pytest.skip("no bash that runs the script here")
    home = tmp_path / "home"
    for folder in ("aaa/install", "ws_moveit/install", "fr_ws/install/fairino_hardware"):
        (home / folder).mkdir(parents=True)
    for workspace in ("aaa", "ws_moveit", "fr_ws"):
        (home / workspace / "install" / "setup.bash").write_text("", encoding="utf-8")
    bashrc = [
        "case $- in *i*) ;; *) return;; esac",
        "source /opt/ros/humble/setup.bash",
        "  source ~/ws_moveit/install/setup.bash",
        '. "$HOME/fr_ws/install/setup.bash"',
        "# source ~/old/install/setup.bash",
        "alias ll='ls -l'",
    ]
    (home / ".bashrc").write_bytes(("\n".join(bashrc) + "\n").encode())
    script = Path(__file__).resolve().parents[2] / "robot.sh"
    assert b"\r" not in script.read_bytes()  # bash refuses CRLF (.gitattributes keeps LF)
    found = subprocess.run(
        [
            bash,
            "-c",
            'source "$1"; echo "$HOME"; echo ---; bashrc_setup_files; echo ---; driver_workspace',
            "bash",  # $0: the script as $0 would look run, not sourced, and run its main
            str(script),
        ],
        check=False,
        env={"HOME": home.as_posix(), "PATH": os.environ.get("PATH", "")},  # nothing else leaks in
        capture_output=True,
        text=True,
        timeout=60,
    )
    seen_home, files, workspace = found.stdout.split("---")
    home_text = seen_home.strip()  # as bash writes it (Git Bash: /tmp/... for ...Temp/...)
    assert files.split() == [
        "/opt/ros/humble/setup.bash",
        f"{home_text}/ws_moveit/install/setup.bash",
        f"{home_text}/fr_ws/install/setup.bash",
    ]
    assert workspace.strip() == f"{home_text}/fr_ws"  # the one with the driver built


def test_setup_starts_the_driver_to_read_where_the_arm_points(monkeypatch):
    """--mode setup's 'Face the arm' without ./robot.sh ros running: the first click starts
    MoveIt and the driver, later ones read the joints; closing the editor stops it."""
    import importlib.util

    import rfp_arm.ros_link

    pick_place = _pick_place()

    publishers, closed, started = [0], [], []

    class FakeLink:
        def __init__(self, name):
            self.node = types.SimpleNamespace(count_publishers=lambda topic: publishers[0])

        def joint_reader(self, names):
            return lambda: [0.1] * len(names)

        def close(self):
            closed.append("link")

    class FakeLaunch:
        alive = True
        log_file = Path("launch.log")

        def running(self):
            return self.alive

        def stop(self):
            closed.append("launch")

        def first_error(self):
            return "[ERROR] [ros2_control_node-5]: process has died"

        def last_line(self):
            return None

        def log_text(self):
            return "[ERROR] [ros2_control_node-5]: process has died"

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: object() if name == "rclpy" else find_spec(name, *a),
    )
    monkeypatch.setattr(rfp_arm.ros_link, "RosLink", FakeLink)
    launch = FakeLaunch()
    monkeypatch.setattr(
        pick_place, "bring_up", lambda link, mode, allowed: started.append(mode) or launch
    )
    read, close = pick_place.arm_joints_reader()
    assert "starting MoveIt" in read() and started == ["check"]  # check: the real hardware
    assert "still starting" in read() and started == ["check"]  # started once
    publishers[0] = 1
    assert read() == [0.1] * 6
    launch.alive = False
    said = read()
    assert "stopped" in said and pick_place.DRIVER_STOPPED in said
    close()
    assert closed == ["link", "launch"]


@pytest.mark.skipif(os.name != "posix", reason="robot.sh is the robot PC's (Linux)")
def test_a_mode_started_without_fairino_s_workspace_runs_again_through_robot_sh(
    tmp_path, monkeypatch
):
    # python3 main.py --mode check with only /opt/ros sourced: the launch found FAIRINO's
    # packages through robot.sh, but this process couldn't import fairino_msgs. (os.name
    # isn't faked: on Windows that made every Path a PosixPath and stopped pytest itself.)
    import importlib.util

    pick_place = _pick_place()

    ran = []
    monkeypatch.setattr(pick_place.os, "execv", lambda path, argv: ran.append(argv))
    monkeypatch.setattr(pick_place.sys, "argv", ["main.py", "--cycles", "1"])
    # empty, not deleted: through_robot_sh sets it itself, and delenv of an unset variable
    # records nothing to restore, so it outlived the test
    monkeypatch.setenv(pick_place.VIA_ROBOT_SH, "")
    monkeypatch.delenv("RFP_WS", raising=False)
    find_spec = importlib.util.find_spec
    sourced = [False]
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: (
            (object() if sourced[0] else None) if name == "fairino_msgs" else find_spec(name, *a)
        ),
    )
    monkeypatch.setattr(pick_place.Path, "home", lambda: tmp_path)
    ros = tmp_path / "ros_setup.bash"  # /opt/ros/humble/setup.bash
    monkeypatch.setattr(pick_place, "ROS_SETUP", ros)
    pick_place.through_robot_sh("check")
    assert ran == []  # no ROS 2 here: robot.sh would only refuse
    ros.write_text("", encoding="utf-8")
    pick_place.through_robot_sh("check")
    assert ran == []  # no workspace with FAIRINO's driver: robot.sh would only refuse
    hidden = tmp_path / ".cache" / "install"  # robot.sh's "$HOME"/*/ skips hidden folders
    (hidden / "share" / "fairino_hardware").mkdir(parents=True)
    (hidden / "setup.bash").write_text("", encoding="utf-8")
    assert pick_place.driver_workspace(tmp_path) is None
    (tmp_path / "fr_ws" / "install" / "share" / "fairino_hardware").mkdir(parents=True)
    (tmp_path / "fr_ws" / "install" / "setup.bash").write_text("", encoding="utf-8")
    assert pick_place.driver_workspace(tmp_path) == tmp_path / "fr_ws"
    pick_place.through_robot_sh("check")  # the mode picked in a popup goes on the command line
    assert ran == [["bash", str(REPO / "robot.sh"), "--cycles", "1", "--mode", "check"]]
    pick_place.through_robot_sh("check")  # once only: robot.sh's run doesn't go round again
    assert len(ran) == 1
    monkeypatch.setenv(pick_place.VIA_ROBOT_SH, "")
    sourced[0] = True
    pick_place.through_robot_sh(None)  # ./robot.sh, or sourced by hand: runs here
    assert len(ran) == 1
