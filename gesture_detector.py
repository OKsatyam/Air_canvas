"""
gesture_detector.py — Gesture state machine for GestureCanvas.

Detects gestures from finger states and implements a debounced state machine
to prevent flickering. Handles special save-transition logic.
"""

import time
from enum import Enum, auto
from typing import Dict, Optional

from config import GESTURE_DEBOUNCE_FRAMES, SAVE_COOLDOWN_SECONDS


class Gesture(Enum):
    """Enumeration of supported gestures."""

    DRAW = auto()    # Only index finger up
    ERASE = auto()   # Index + middle fingers up
    PAUSE = auto()   # All fingers up (open palm)
    SAVE = auto()    # All fingers down (closed fist) — triggers on transition
    NONE = auto()    # No hand detected or undefined gesture


class GestureDetector:
    """
    Gesture detection state machine with debouncing and save-transition logic.

    The detector requires a gesture to persist for a configurable number of
    consecutive frames before it is accepted, preventing rapid state flicker.
    The SAVE gesture only triggers when transitioning from PAUSE (open palm)
    to a closed fist, and enforces a cooldown to prevent repeated saves.

    Attributes:
        previous_gesture: The last confirmed gesture.
        current_gesture: The currently confirmed gesture.
        candidate_gesture: The gesture being evaluated for confirmation.
        candidate_count: Number of consecutive frames the candidate persisted.
        last_save_time: Timestamp of the last successful save trigger.
    """

    def __init__(self) -> None:
        """Initialize the gesture detector with a clean state."""
        self.previous_gesture: Gesture = Gesture.NONE
        self.current_gesture: Gesture = Gesture.NONE
        self.candidate_gesture: Gesture = Gesture.NONE
        self.candidate_count: int = 0
        self.last_save_time: float = 0.0

    def _classify_gesture(self, finger_states: Dict[str, bool]) -> Gesture:
        """
        Classify a raw gesture from finger states.

        Rules (evaluated in priority order):
            1. All fingers up → PAUSE
            2. All fingers down → SAVE (raw; transition check later)
            3. Only index up → DRAW
            4. Index + middle up → ERASE
            5. Otherwise → NONE

        Args:
            finger_states: Dict mapping finger name to up/down boolean.

        Returns:
            The classified Gesture.
        """
        thumb = finger_states.get("thumb", False)
        index = finger_states.get("index", False)
        middle = finger_states.get("middle", False)
        ring = finger_states.get("ring", False)
        pinky = finger_states.get("pinky", False)

        all_up = all([thumb, index, middle, ring, pinky])
        all_down = not any([thumb, index, middle, ring, pinky])

        if all_up:
            return Gesture.PAUSE

        if all_down:
            return Gesture.SAVE

        # Only index finger up (others down)
        if index and not middle and not ring and not pinky:
            return Gesture.DRAW

        # Index + middle up (others down)
        if index and middle and not ring and not pinky:
            return Gesture.ERASE

        return Gesture.NONE

    def detect(self, finger_states: Optional[Dict[str, bool]]) -> Gesture:
        """
        Detect the current gesture with debouncing and transition logic.

        Args:
            finger_states: Dict mapping finger name to boolean, or None
                           if no hand is detected.

        Returns:
            The confirmed Gesture after debounce filtering.
        """
        # No hand detected — return NONE immediately
        if finger_states is None:
            self._reset_candidate()
            self.previous_gesture = self.current_gesture
            self.current_gesture = Gesture.NONE
            return Gesture.NONE

        raw_gesture = self._classify_gesture(finger_states)

        # Debounce: candidate must persist for N consecutive frames
        if raw_gesture == self.candidate_gesture:
            self.candidate_count += 1
        else:
            self.candidate_gesture = raw_gesture
            self.candidate_count = 1

        if self.candidate_count < GESTURE_DEBOUNCE_FRAMES:
            return self.current_gesture  # Hold previous confirmed gesture

        # Candidate confirmed — apply transition rules
        confirmed = self.candidate_gesture

        # SAVE only triggers on PAUSE → SAVE transition
        if confirmed == Gesture.SAVE:
            if self.current_gesture != Gesture.PAUSE:
                # Not a valid save transition; treat as NONE
                confirmed = Gesture.NONE
            else:
                # Check cooldown
                now = time.time()
                if now - self.last_save_time < SAVE_COOLDOWN_SECONDS:
                    confirmed = Gesture.NONE
                else:
                    self.last_save_time = now

        self.previous_gesture = self.current_gesture
        self.current_gesture = confirmed
        return confirmed

    def _reset_candidate(self) -> None:
        """Reset the debounce candidate tracking."""
        self.candidate_gesture = Gesture.NONE
        self.candidate_count = 0

    def reset(self) -> None:
        """Fully reset the detector to initial state."""
        self.previous_gesture = Gesture.NONE
        self.current_gesture = Gesture.NONE
        self._reset_candidate()
        self.last_save_time = 0.0
