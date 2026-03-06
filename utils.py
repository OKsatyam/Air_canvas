"""
utils.py — Utility functions for GestureCanvas.

Provides helper functions for distance calculation, finger state detection,
file management, and coordinate transformations.
"""

import os
import math
from datetime import datetime
from typing import Dict, Optional, Tuple

import numpy as np

from config import (
    FINGER_DEFINITIONS,
    THUMB_TIP,
    THUMB_CMC,
    WRIST,
    SAVED_IMAGES_DIR,
)


def calculate_distance(
    p1: Tuple[float, float], p2: Tuple[float, float]
) -> float:
    """
    Calculate Euclidean distance between two 2D points.

    Args:
        p1: First point as (x, y).
        p2: Second point as (x, y).

    Returns:
        Euclidean distance as a float.
    """
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def is_finger_up(
    landmarks: list,
    finger_name: str,
    tip_idx: int,
    pip_idx: int,
    handedness: str = "Right",
) -> bool:
    """
    Determine whether a specific finger is extended (up).

    For the thumb, compares horizontal position relative to the CMC joint,
    accounting for handedness. For other fingers, compares the tip's vertical
    position against the PIP joint (lower y = higher on screen).

    Args:
        landmarks: List of 21 MediaPipe hand landmarks.
        finger_name: Name of the finger ("thumb", "index", etc.).
        tip_idx: Landmark index of the fingertip.
        pip_idx: Landmark index of the PIP / IP joint.
        handedness: "Right" or "Left" (affects thumb logic).

    Returns:
        True if the finger is considered extended.
    """
    tip = landmarks[tip_idx]
    pip = landmarks[pip_idx]

    if finger_name == "thumb":
        cmc = landmarks[THUMB_CMC]
        if handedness == "Right":
            return tip.x < cmc.x
        else:
            return tip.x > cmc.x

    # For all other fingers: tip above PIP means finger is up
    return tip.y < pip.y


def get_finger_states(
    landmarks: list, handedness: str = "Right"
) -> Dict[str, bool]:
    """
    Determine the up/down state of all five fingers.

    Args:
        landmarks: List of 21 MediaPipe hand landmarks.
        handedness: "Right" or "Left".

    Returns:
        Dictionary mapping finger name to boolean (True = up).
    """
    states: Dict[str, bool] = {}
    for name, tip_idx, pip_idx in FINGER_DEFINITIONS:
        states[name] = is_finger_up(landmarks, name, tip_idx, pip_idx, handedness)
    return states


def landmark_to_pixel(
    landmark, frame_width: int, frame_height: int
) -> Tuple[int, int]:
    """
    Convert a normalized MediaPipe landmark to pixel coordinates.

    Args:
        landmark: A MediaPipe landmark with .x and .y in [0, 1].
        frame_width: Width of the frame in pixels.
        frame_height: Height of the frame in pixels.

    Returns:
        Tuple of (x, y) pixel coordinates, clamped to frame bounds.
    """
    x = int(min(max(landmark.x * frame_width, 0), frame_width - 1))
    y = int(min(max(landmark.y * frame_height, 0), frame_height - 1))
    return x, y


def ensure_saved_images_dir() -> str:
    """
    Create the saved-images directory if it does not exist.

    Returns:
        Absolute path to the saved-images directory.
    """
    abs_path = os.path.abspath(SAVED_IMAGES_DIR)
    os.makedirs(abs_path, exist_ok=True)
    return abs_path


def generate_filename() -> str:
    """
    Generate a timestamped filename for a saved drawing.

    Returns:
        Filename string in the format ``drawing_<YYYYMMDD_HHMMSS>.png``.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"drawing_{timestamp}.png"
