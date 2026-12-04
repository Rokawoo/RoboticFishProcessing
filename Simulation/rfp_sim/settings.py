"""Simulation settings: the defaults here, changed in the control panel (control_panel.yaml,
section `simulation`)."""

import dataclasses
from dataclasses import dataclass
from pathlib import Path

from rfp_arm.workcell import PANEL_FILE, merged, panel_section
from rfp_vision.settings import read_settings

SIM_DIR = Path(__file__).resolve().parents[1]
MESH_CACHE = SIM_DIR / "models" / "fr5"  # FAIRINO's FR5 meshes, downloaded (not in Git)


@dataclass
class SimSettings:
    # The fish
    fish_model: str = "models/catfish.3mf"  # .3mf or .stl, relative to Simulation/
    fish_length: float = 0.60  # m snout to tail fin after scaling: about the real fish
    fish_head: str = "-x"  # the model's axis toward the head
    fish_up: str = "+z"  # the model's axis pointing up as the fish lies on the table
    fish_count: int = 1
    seed: int = 1  # where the fish lie; another number, another layout
    # "view": each fish where an observation pose sees all of it, within
    # max_heading_offset_deg of the image's long side (the easy case). "anywhere": anywhere in
    # the pick area at any heading, as fish really lie
    placement: str = "anywhere"
    max_heading_offset_deg: float = 15.0
    fish_color: tuple[float, float, float] = (0.93, 0.93, 0.9)  # the white printed stand-in

    # The arm and the gripper
    robot_meshes: str = ""  # folder with the FR5's STL files; "": ROS's, else the download
    download_robot_meshes: bool = True  # fetch FAIRINO's FR5 meshes once (models/fr5/)
    speed: float = 1.0  # simulated time per real second; 0: as fast as it renders
    step_s: float = 0.05  # simulated seconds between rendered arm poses
    # The gripper as drawn: cups, plate, camera and bracket in the tip link frame (m), from
    # its CAD model by import_gripper.py, relative to Simulation/
    gripper_model: str = "models/gripper.stl"
    # Its cup centers along the tool's x and y (m), for the seal: as import_gripper.py measured
    cup_rows: tuple[float, ...] = (-0.08, 0.0, 0.08)
    cup_columns: tuple[float, ...] = (-0.03, 0.03)
    cup_stroke: float = 0.030  # how far a cup compresses: the 40 mm bellows to about 10 mm
    cup_stiffness: float = 500.0  # N/m per cup
    seal_cups: int = 5  # cups that must touch for the vacuum to hold the fish
    seal_gap: float = 0.002  # m: a cup face this close to the fish touches it
    # Lifted, the bellows spring back: a held fish hangs as far farther from the cups as they
    # were pressed in (up to cup_stroke), as on the real gripper. False: it stays as pressed
    cups_spring_back: bool = True
    drop: str = ""  # "lift" or "carry": lose the first fish then, to test drop detection

    # The camera: its image size and lens are vision's (VisionSettings width, height,
    # hfov_deg), passed in as `lens`; the D405's depth as it measures it:
    depth_range_m: tuple[float, float] = (0.07, 1.0)  # outside it the D405 gives no depth
    depth_noise_m: float = 0.0005
    depth_edge_holes_px: int = 3  # no depth this close to a depth step (stereo occlusion); 0: off
    detector: str = "model"  # "model": the trained YOLO; "truth": the renderer's own masks

    # The 3D view
    window: tuple[int, int] = (1280, 800)


def load_settings(path: Path | None = None, panel: Path | None = PANEL_FILE) -> SimSettings:
    """The defaults, with a settings file's values (`path`, optional) and the control panel's
    `simulation` section on top (`panel=None`: without it)."""
    data = merged(read_settings(path, "simulation settings"), panel_section(panel, "simulation"))
    names = {f.name for f in dataclasses.fields(SimSettings)}
    unknown = sorted(set(data) - names)
    if unknown:
        where = path.name if path else "simulation settings"
        raise ValueError(f"{where}: unknown setting(s): {', '.join(unknown)}")
    return SimSettings(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()})


def model_path(settings: SimSettings) -> Path:
    path = Path(settings.fish_model)
    return path if path.is_absolute() else SIM_DIR / path


def gripper_path(settings: SimSettings) -> Path:
    path = Path(settings.gripper_model)
    return path if path.is_absolute() else SIM_DIR / path
