"""
canvas_engine.py — Drawing and canvas management for GestureCanvas.

Maintains a persistent drawing canvas, handles draw/erase operations
with smooth line interpolation, canvas clearing, saving, and overlay
compositing onto the live camera frame.
"""

import os
import cv2
import numpy as np
from typing import Optional, Tuple

from config import (
    CANVAS_WIDTH,
    CANVAS_HEIGHT,
    CANVAS_BG_COLOR,
    COLORS,
    DEFAULT_COLOR,
    DRAW_BRUSH_SIZE,
    ERASER_BRUSH_SIZE,
    SAVED_IMAGES_DIR,
)
from utils import ensure_saved_images_dir, generate_filename


class CanvasEngine:
    """
    Manages the drawing canvas for GestureCanvas.

    The canvas is a white NumPy array that persists across frames. Drawing
    and erasing use smooth line interpolation from previous coordinates to
    the current position.

    Attributes:
        canvas: The drawing surface as a NumPy array (BGR).
        prev_x: Previous x-coordinate for line continuity.
        prev_y: Previous y-coordinate for line continuity.
        current_color: Currently selected drawing color (BGR tuple).
        last_saved_path: Path to the most recently saved image.
    """

    def __init__(
        self,
        width: int = CANVAS_WIDTH,
        height: int = CANVAS_HEIGHT,
    ) -> None:
        """
        Initialize the canvas engine with a blank white canvas.

        Args:
            width: Canvas width in pixels.
            height: Canvas height in pixels.
        """
        self.width = width
        self.height = height
        self.canvas: np.ndarray = self._create_blank_canvas()
        self.prev_x: Optional[int] = None
        self.prev_y: Optional[int] = None
        self.current_color: Tuple[int, int, int] = COLORS[DEFAULT_COLOR]
        self.last_saved_path: Optional[str] = None

    def _create_blank_canvas(self) -> np.ndarray:
        """
        Create a blank white canvas.

        Returns:
            A NumPy array filled with the background color.
        """
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        canvas[:] = CANVAS_BG_COLOR
        return canvas

    def set_color(self, color_name: str) -> None:
        """
        Set the drawing color by name.

        Args:
            color_name: Key from the COLORS dictionary (e.g. "Red").
        """
        if color_name in COLORS:
            self.current_color = COLORS[color_name]

    def draw(self, x: int, y: int) -> None:
        """
        Draw a line segment from the previous position to (x, y).

        If no previous position exists, starts a new stroke at (x, y).

        Args:
            x: Current x-coordinate in canvas space.
            y: Current y-coordinate in canvas space.
        """
        if self.prev_x is not None and self.prev_y is not None:
            cv2.line(
                self.canvas,
                (self.prev_x, self.prev_y),
                (x, y),
                self.current_color,
                DRAW_BRUSH_SIZE,
                lineType=cv2.LINE_AA,
            )
        else:
            # First point of a new stroke — draw a dot
            cv2.circle(
                self.canvas, (x, y), DRAW_BRUSH_SIZE // 2,
                self.current_color, -1, lineType=cv2.LINE_AA,
            )
        self.prev_x = x
        self.prev_y = y

    def erase(self, x: int, y: int) -> None:
        """
        Erase by drawing a thick white line from previous position to (x, y).

        Args:
            x: Current x-coordinate.
            y: Current y-coordinate.
        """
        if self.prev_x is not None and self.prev_y is not None:
            cv2.line(
                self.canvas,
                (self.prev_x, self.prev_y),
                (x, y),
                CANVAS_BG_COLOR,
                ERASER_BRUSH_SIZE,
                lineType=cv2.LINE_AA,
            )
        else:
            cv2.circle(
                self.canvas, (x, y), ERASER_BRUSH_SIZE // 2,
                CANVAS_BG_COLOR, -1, lineType=cv2.LINE_AA,
            )
        self.prev_x = x
        self.prev_y = y

    def reset_prev_point(self) -> None:
        """
        Reset the previous drawing point.

        Must be called when switching between gestures to avoid connecting
        unrelated strokes.
        """
        self.prev_x = None
        self.prev_y = None

    def clear(self) -> None:
        """Clear the canvas to a blank white state and reset coordinates."""
        self.canvas = self._create_blank_canvas()
        self.reset_prev_point()

    def save(self) -> str:
        """
        Save the current canvas to the saved_images directory.

        Returns:
            Absolute path to the saved PNG file.
        """
        save_dir = ensure_saved_images_dir()
        filename = generate_filename()
        filepath = os.path.join(save_dir, filename)
        cv2.imwrite(filepath, self.canvas)
        self.last_saved_path = filepath
        return filepath

    def get_overlay(self, frame: np.ndarray) -> np.ndarray:
        """
        Overlay the canvas drawing onto a camera frame.

        Non-white pixels from the canvas are composited onto the frame,
        preserving the camera feed underneath blank canvas areas.

        Args:
            frame: BGR camera frame (must match canvas dimensions after resize).

        Returns:
            Composited frame with drawings overlaid.
        """
        # Resize frame to match canvas if needed
        if frame.shape[:2] != (self.height, self.width):
            frame = cv2.resize(frame, (self.width, self.height))

        # Create a mask of drawn (non-white) pixels
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 254, 255, cv2.THRESH_BINARY_INV)

        # Apply canvas drawings onto the frame
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        result = np.where(mask_3ch > 0, self.canvas, frame)

        return result

    def get_canvas_bytes(self) -> Optional[bytes]:
        """
        Encode the current canvas as PNG bytes for download.

        Returns:
            PNG-encoded bytes, or None if encoding fails.
        """
        success, encoded = cv2.imencode(".png", self.canvas)
        if success:
            return encoded.tobytes()
        return None
