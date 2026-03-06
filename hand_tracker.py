"""
hand_tracker.py — MediaPipe hand detection wrapper for GestureCanvas.

Uses the MediaPipe Tasks API (HandLandmarker) for real-time hand landmark
detection.  Compatible with mediapipe >= 0.10.30 which removed the legacy
``mediapipe.solutions`` module.
"""

import os
import cv2
import numpy as np
from typing import Optional, Tuple, List

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

from config import (
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    INDEX_TIP,
)
from utils import landmark_to_pixel


# Path to the hand-landmarker model (bundled with the project)
_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task"
)

# MediaPipe Hand Connections — the 21 landmark pairs that form the skeleton.
# Defined here because ``mediapipe.solutions`` is no longer available.
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index finger
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm
]


class HandTracker:
    """
    Wrapper around MediaPipe HandLandmarker (Tasks API) for real-time
    hand landmark detection.

    Attributes:
        landmarker: MediaPipe HandLandmarker instance.
    """

    def __init__(
        self,
        max_hands: int = MAX_NUM_HANDS,
        detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
    ) -> None:
        """
        Initialize the hand tracker.

        Args:
            max_hands: Maximum number of hands to detect.
            detection_confidence: Minimum detection confidence threshold.
            tracking_confidence: Minimum tracking confidence threshold.
        """
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=tracking_confidence,
        )
        self.landmarker = HandLandmarker.create_from_options(options)

    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[Optional[list], Optional[str]]:
        """
        Process a BGR frame and return detected hand landmarks.

        Args:
            frame: BGR image as a NumPy array.

        Returns:
            A tuple of (landmarks, handedness_label).
            - landmarks: List of 21 NormalizedLandmark objects, or None.
            - handedness_label: "Left" or "Right", or None if no hand found.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = self.landmarker.detect(mp_image)

        if result.hand_landmarks and result.handedness:
            landmarks = result.hand_landmarks[0]
            handedness = result.handedness[0][0].category_name
            return landmarks, handedness

        return None, None

    def get_index_finger_tip(
        self, landmarks: list, frame_width: int, frame_height: int
    ) -> Tuple[int, int]:
        """
        Get the pixel coordinates of the index fingertip.

        Args:
            landmarks: List of 21 NormalizedLandmark from Tasks API.
            frame_width: Width of the frame in pixels.
            frame_height: Height of the frame in pixels.

        Returns:
            Tuple of (x, y) pixel coordinates.
        """
        return landmark_to_pixel(landmarks[INDEX_TIP], frame_width, frame_height)

    def draw_landmarks(
        self, frame: np.ndarray, landmarks: list
    ) -> np.ndarray:
        """
        Draw hand landmarks and skeleton connections on the frame using
        OpenCV primitives (replaces the removed ``mp.solutions.drawing_utils``).

        Args:
            frame: BGR image as a NumPy array.
            landmarks: List of 21 NormalizedLandmark from Tasks API.

        Returns:
            Frame with landmarks drawn.
        """
        if not landmarks:
            return frame

        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # Convert normalized landmarks to pixel coordinates
        points: List[Tuple[int, int]] = []
        for lm in landmarks:
            px = int(min(max(lm.x * w, 0), w - 1))
            py = int(min(max(lm.y * h, 0), h - 1))
            points.append((px, py))

        # Draw connections (skeleton lines)
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                annotated,
                points[start_idx],
                points[end_idx],
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Draw landmark dots
        for px, py in points:
            cv2.circle(annotated, (px, py), 3, (0, 255, 0), -1, cv2.LINE_AA)

        return annotated

    def close(self) -> None:
        """Release MediaPipe resources."""
        self.landmarker.close()
