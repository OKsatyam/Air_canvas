"""
config.py — Configuration constants for GestureCanvas.

Centralizes all tunable parameters: colors, brush sizes, canvas dimensions,
MediaPipe settings, gesture timing, and landmark indices.
"""

# =============================================================================
# Canvas Settings
# =============================================================================
CANVAS_WIDTH = 1280
CANVAS_HEIGHT = 720
CANVAS_BG_COLOR = (255, 255, 255)  # White background (BGR)

# =============================================================================
# Color Palette (BGR format for OpenCV)
# =============================================================================
COLORS = {
    "Red": (0, 0, 255),
    "Green": (0, 200, 0),
    "Blue": (255, 100, 0),
    "Yellow": (0, 255, 255),
    "Black": (0, 0, 0),
}

DEFAULT_COLOR = "Blue"

# =============================================================================
# Brush Settings
# =============================================================================
DRAW_BRUSH_SIZE = 5
ERASER_BRUSH_SIZE = 40

# =============================================================================
# MediaPipe Hands Configuration
# =============================================================================
MAX_NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.6

# =============================================================================
# Hand Landmark Indices (MediaPipe convention)
# =============================================================================
# Fingertip landmark indices
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20

# Finger PIP (proximal interphalangeal) joint indices — used for "up" detection
THUMB_IP = 3
INDEX_PIP = 6
MIDDLE_PIP = 10
RING_PIP = 14
PINKY_PIP = 18

# Thumb CMC (carpometacarpal) for thumb direction detection
THUMB_CMC = 2

# Wrist landmark
WRIST = 0

# Finger definitions: (name, tip_index, pip_index)
FINGER_DEFINITIONS = [
    ("thumb", THUMB_TIP, THUMB_IP),
    ("index", INDEX_TIP, INDEX_PIP),
    ("middle", MIDDLE_TIP, MIDDLE_PIP),
    ("ring", RING_TIP, RING_PIP),
    ("pinky", PINKY_TIP, PINKY_PIP),
]

# =============================================================================
# Gesture Timing
# =============================================================================
GESTURE_DEBOUNCE_FRAMES = 3   # Frames a gesture must persist before switching
SAVE_COOLDOWN_SECONDS = 2.0   # Min seconds between consecutive saves

# =============================================================================
# Frame Processing
# =============================================================================
PROCESS_FRAME_WIDTH = 640       # Resize width for processing (performance)
PROCESS_FRAME_HEIGHT = 480      # Resize height for processing

# =============================================================================
# Saved Images
# =============================================================================
SAVED_IMAGES_DIR = "saved_images"
