"""
The Vision System as the Control System uses it (VS-50): a camera, the detector and the
locator behind one `observe()` that returns a fish list, plus the hold monitor. The same
object works with a live D405, a recording or a plain video. No ROS.
"""

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from rfp_vision.camera import Camera, Frame
from rfp_vision.detector import Detection
from rfp_vision.fish_list import FishList, FishLocator, merge_stable
from rfp_vision.geometry import spheres_mask
from rfp_vision.hold_monitor import HoldMonitor
from rfp_vision.settings import VisionSettings


@dataclass
class Observation:
    fish_list: FishList
    frame: Frame  # the last frame used (with the look's depth: average_depth)
    detections: list[Detection]
    hidden: np.ndarray | None = None  # (height, width) bool: the arm's own body (observe)


class VisionSystem:
    def __init__(self, camera: Camera, detector, locator: FishLocator, settings: VisionSettings):
        """`detector`: anything with detect(image) -> list[Detection] (a FishDetector)."""
        self.camera = camera
        self.detector = detector
        self.locator = locator
        self.settings = settings
        self.hold = HoldMonitor(settings.hold, detector)

    def frame(self) -> Frame:
        return self.camera.read()

    def observe(
        self,
        t_base_camera: np.ndarray,
        on_frame: Callable[[Frame], None] | None = None,
        frames: int | None = None,
        hidden: np.ndarray | None = None,
    ) -> Observation:
        """
        One observation with the arm stopped (VS-13): `stable_frames` frames in a row (or
        `frames`: 1 for a quick look while searching), each turned into a fish list; a fish
        is valid only if it is in all of them at the same place (VS-52). Each frame's outlines
        are measured on the look's depth averaged over its frames (average_depth): measured on
        their own depth, noise alone moved a fish between frames by centimeters (whether the
        model's outline took in more than the fish, decided again in each frame) and it was
        set aside as unstable. `t_base_camera` is the camera's pose in {B} during the
        observation; `hidden`: (n, 4) spheres in {B} (center, radius) around the arm's own body
        there, which the camera can't see past (leave_out_arm).
        """
        s = self.settings
        count = max(1, s.stable_frames if frames is None else frames)
        taken = []
        for _ in range(count):
            frame = self.camera.read()
            taken.append((frame, self.detector.detect(frame.color)))
        depth = None
        if s.average_depth and count > 1:
            depth = average_depth([frame for frame, _ in taken], s.depth_agree_share).depth
        mask = None
        if hidden is not None and len(hidden) and s.leave_out_arm:
            mask = spheres_mask(hidden, t_base_camera, taken[-1][0].intrinsics)
        lists = []
        for frame, detections in taken:
            if depth is not None:
                frame = dataclasses.replace(frame, depth=depth)
            lists.append(self.locator.locate(frame, detections, t_base_camera, hidden=mask))
            if on_frame is not None:
                on_frame(frame)
        return Observation(merge_stable(lists, s), frame, detections, mask)

    def close(self) -> None:
        self.camera.close()


def average_depth(frames: list[Frame], agree_share: float) -> Frame:
    """The last frame with its depth averaged over `frames` (taken with the camera still):
    each pixel the last frame measured, with what the others measured there within
    `agree_share` of its distance. Where the last frame measured nothing it stays so, and an
    edge or a stray pixel the frames disagree on keeps the last frame's depth, so the outline
    (from the last frame's color) and the depth stay of one moment and nothing in between
    two surfaces is made up."""
    last = frames[-1]
    reference = last.depth
    if reference is None or len(frames) < 2:
        return last
    measured = reference > 0
    total = np.where(measured, reference, 0).astype(np.float32)
    count = measured.astype(np.float32)
    for frame in frames[:-1]:
        depth = frame.depth
        if depth is None or depth.shape != reference.shape:
            continue
        agree = measured & (depth > 0) & (np.abs(depth - reference) <= agree_share * reference)
        total += np.where(agree, depth, 0)
        count += agree
    average = np.where(measured, total / np.maximum(count, 1), 0).astype(reference.dtype)
    return dataclasses.replace(last, depth=average)
