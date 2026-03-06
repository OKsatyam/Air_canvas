"""
app.py — Streamlit application entry point for GestureCanvas.

Integrates hand tracking, gesture detection, and canvas drawing into a
real-time web application using streamlit-webrtc for webcam streaming.
"""

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    VideoProcessorBase,
)

from hand_tracker import HandTracker
from gesture_detector import GestureDetector, Gesture
from canvas_engine import CanvasEngine
from config import (
    COLORS,
    DEFAULT_COLOR,
    CANVAS_WIDTH,
    CANVAS_HEIGHT,
    PROCESS_FRAME_WIDTH,
    PROCESS_FRAME_HEIGHT,
)
from utils import ensure_saved_images_dir


# =============================================================================
# Page Configuration
# =============================================================================
st.set_page_config(
    page_title="GestureCanvas — AI Hand Drawing",
    page_icon="✋",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =============================================================================
# Custom CSS
# =============================================================================
def inject_custom_css() -> None:
    """Inject custom CSS for a polished, premium UI."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        * { font-family: 'Inter', sans-serif; }

        .main { background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0f0f23 100%); }

        .stApp {
            background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0f0f23 100%);
        }

        h1 {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 700;
            text-align: center;
            font-size: 2.5rem !important;
            margin-bottom: 0 !important;
        }

        .subtitle {
            text-align: center;
            color: #8888aa;
            font-size: 1rem;
            margin-bottom: 1.5rem;
        }

        .status-box {
            padding: 12px 24px;
            border-radius: 12px;
            text-align: center;
            font-weight: 600;
            font-size: 1.1rem;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.1);
            margin: 8px 0;
        }

        .status-drawing {
            background: linear-gradient(135deg, rgba(0,200,83,0.2), rgba(0,200,83,0.05));
            color: #00c853;
            border-color: rgba(0,200,83,0.3);
        }

        .status-erasing {
            background: linear-gradient(135deg, rgba(255,152,0,0.2), rgba(255,152,0,0.05));
            color: #ff9800;
            border-color: rgba(255,152,0,0.3);
        }

        .status-paused {
            background: linear-gradient(135deg, rgba(33,150,243,0.2), rgba(33,150,243,0.05));
            color: #2196f3;
            border-color: rgba(33,150,243,0.3);
        }

        .status-saved {
            background: linear-gradient(135deg, rgba(156,39,176,0.2), rgba(156,39,176,0.05));
            color: #ce93d8;
            border-color: rgba(156,39,176,0.3);
        }

        .status-idle {
            background: linear-gradient(135deg, rgba(120,120,160,0.2), rgba(120,120,160,0.05));
            color: #7878a0;
            border-color: rgba(120,120,160,0.3);
        }

        .gesture-guide {
            background: rgba(255,255,255,0.03);
            border-radius: 12px;
            padding: 16px;
            border: 1px solid rgba(255,255,255,0.08);
        }

        .gesture-guide h4 { color: #aaaacc; margin-bottom: 8px; }
        .gesture-guide p { color: #7777aa; font-size: 0.85rem; margin: 4px 0; }

        div[data-testid="stHorizontalBlock"] > div > button {
            border-radius: 10px;
            font-weight: 600;
            padding: 8px 16px;
            transition: all 0.2s ease;
            border: 2px solid transparent;
        }

        div[data-testid="stHorizontalBlock"] > div > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 15px rgba(102,126,234,0.3);
        }

        .color-indicator {
            display: inline-block;
            width: 18px;
            height: 18px;
            border-radius: 50%;
            margin-right: 8px;
            vertical-align: middle;
            border: 2px solid rgba(255,255,255,0.3);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# Session State Initialization
# =============================================================================
def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "canvas" not in st.session_state:
        st.session_state.canvas = CanvasEngine(CANVAS_WIDTH, CANVAS_HEIGHT)
    if "gesture_detector" not in st.session_state:
        st.session_state.gesture_detector = GestureDetector()
    if "hand_tracker" not in st.session_state:
        st.session_state.hand_tracker = HandTracker()
    if "selected_color" not in st.session_state:
        st.session_state.selected_color = DEFAULT_COLOR
    if "current_status" not in st.session_state:
        st.session_state.current_status = "idle"
    if "last_saved_path" not in st.session_state:
        st.session_state.last_saved_path = None
    if "saved_image_bytes" not in st.session_state:
        st.session_state.saved_image_bytes = None


# =============================================================================
# Video Processor
# =============================================================================
class GestureVideoProcessor(VideoProcessorBase):
    """
    Real-time video processor for gesture-based drawing.

    Processes each webcam frame through the hand tracker, gesture detector,
    and canvas engine pipeline.
    """

    def __init__(self) -> None:
        """Initialize processor with shared components."""
        self.hand_tracker = HandTracker()
        self.gesture_detector = GestureDetector()
        self.canvas = CanvasEngine(CANVAS_WIDTH, CANVAS_HEIGHT)
        self.selected_color: str = DEFAULT_COLOR
        self.current_status: str = "idle"
        self.last_saved_path: str = ""
        self.saved_image_bytes: bytes = b""
        self._prev_gesture: Gesture = Gesture.NONE

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """
        Process a single video frame.

        Pipeline:
            1. Convert frame to BGR NumPy array.
            2. Flip horizontally for mirror effect.
            3. Detect hand landmarks.
            4. Determine gesture from finger states.
            5. Execute gesture action (draw/erase/pause/save).
            6. Overlay canvas onto frame.
            7. Add status HUD.

        Args:
            frame: Input video frame from webrtc.

        Returns:
            Processed video frame with drawings and HUD.
        """
        img = frame.to_ndarray(format="bgr24")

        # Flip for mirror effect
        img = cv2.flip(img, 1)

        # Resize for consistent processing
        h, w = img.shape[:2]
        img = cv2.resize(img, (CANVAS_WIDTH, CANVAS_HEIGHT))

        # Update color from external selection
        self.canvas.set_color(self.selected_color)

        # --- Hand detection ---
        from utils import get_finger_states

        landmarks, handedness = self.hand_tracker.process_frame(img)

        if landmarks is not None:
            # Get finger states
            finger_states = get_finger_states(landmarks, handedness or "Right")

            # Detect gesture
            gesture = self.gesture_detector.detect(finger_states)

            # Get index fingertip position
            tip_x, tip_y = self.hand_tracker.get_index_finger_tip(
                landmarks, CANVAS_WIDTH, CANVAS_HEIGHT
            )

            # Reset prev point on gesture change
            if gesture != self._prev_gesture:
                self.canvas.reset_prev_point()
                self._prev_gesture = gesture

            # Execute gesture action
            if gesture == Gesture.DRAW:
                self.canvas.draw(tip_x, tip_y)
                self.current_status = "drawing"
            elif gesture == Gesture.ERASE:
                self.canvas.erase(tip_x, tip_y)
                self.current_status = "erasing"
            elif gesture == Gesture.PAUSE:
                self.canvas.reset_prev_point()
                self.current_status = "paused"
            elif gesture == Gesture.SAVE:
                saved_path = self.canvas.save()
                self.last_saved_path = saved_path
                self.saved_image_bytes = self.canvas.get_canvas_bytes() or b""
                self.current_status = "saved"
                # After save, transition to pause
                self.gesture_detector.current_gesture = Gesture.PAUSE
            else:
                self.canvas.reset_prev_point()
                self.current_status = "idle"

            # Draw hand landmarks on frame
            img = self.hand_tracker.draw_landmarks(img, landmarks)

            # Draw cursor indicator
            cursor_color = (0, 255, 0) if gesture == Gesture.DRAW else (0, 165, 255)
            cv2.circle(img, (tip_x, tip_y), 10, cursor_color, 2, cv2.LINE_AA)

        else:
            # No hand detected
            self.gesture_detector.detect(None)
            self.canvas.reset_prev_point()
            self.current_status = "idle"

        # Overlay canvas onto frame
        result = self.canvas.get_overlay(img)

        # Add status HUD
        result = self._draw_hud(result)

        return av.VideoFrame.from_ndarray(result, format="bgr24")

    def _draw_hud(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw a heads-up display with current status on the frame.

        Args:
            frame: BGR image to draw on.

        Returns:
            Frame with HUD overlay.
        """
        status_colors = {
            "drawing": ((0, 200, 83), "DRAWING"),
            "erasing": ((0, 152, 255), "ERASING"),
            "paused": ((243, 150, 33), "PAUSED"),
            "saved": ((176, 39, 156), "SAVED"),
            "idle": ((120, 120, 160), "NO HAND"),
        }

        color, label = status_colors.get(
            self.current_status, ((120, 120, 160), "IDLE")
        )

        # Semi-transparent background bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (CANVAS_WIDTH, 45), (15, 15, 35), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        # Status indicator circle
        cv2.circle(frame, (25, 22), 8, color, -1, cv2.LINE_AA)

        # Status text
        cv2.putText(
            frame,
            f"Status: {label}",
            (45, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Color indicator
        bgr = COLORS.get(self.selected_color, (255, 100, 0))
        cv2.circle(frame, (CANVAS_WIDTH - 30, 22), 10, bgr, -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"Color: {self.selected_color}",
            (CANVAS_WIDTH - 180, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 220),
            1,
            cv2.LINE_AA,
        )

        return frame


# =============================================================================
# UI Layout
# =============================================================================
def render_header() -> None:
    """Render the application header."""
    st.markdown("# ✋ GestureCanvas")
    st.markdown(
        '<p class="subtitle">AI-Powered Hand Gesture Drawing — Draw in the air with your hands</p>',
        unsafe_allow_html=True,
    )


def render_color_palette() -> None:
    """Render the color selection buttons and clear canvas button."""
    cols = st.columns(len(COLORS) + 1)

    # Color map to CSS colors for display
    css_colors = {
        "Red": "#ff1744",
        "Green": "#00c853",
        "Blue": "#2979ff",
        "Yellow": "#ffea00",
        "Black": "#263238",
    }

    for i, (name, _) in enumerate(COLORS.items()):
        with cols[i]:
            css_col = css_colors.get(name, "#ffffff")
            selected = "✓ " if st.session_state.selected_color == name else ""
            if st.button(
                f"{selected}{name}",
                key=f"color_{name}",
                use_container_width=True,
                type="primary" if st.session_state.selected_color == name else "secondary",
            ):
                st.session_state.selected_color = name

    with cols[-1]:
        if st.button("🗑️ Clear Canvas", key="clear_canvas", use_container_width=True):
            st.session_state.canvas = CanvasEngine(CANVAS_WIDTH, CANVAS_HEIGHT)
            st.session_state.current_status = "idle"
            st.rerun()


def render_status_section(ctx) -> None:
    """
    Render the status indicator and download section.

    Args:
        ctx: The webrtc streamer context for accessing the video processor.
    """
    st.markdown("---")

    col1, col2 = st.columns([2, 1])

    with col1:
        # Determine status from processor if available
        status = "idle"
        if ctx and ctx.video_processor:
            status = ctx.video_processor.current_status

        status_map = {
            "drawing": ("status-drawing", "🎨 Drawing Mode — Move your index finger to draw"),
            "erasing": ("status-erasing", "🧹 Erasing Mode — Move to erase strokes"),
            "paused": ("status-paused", "⏸️ Paused — Open palm detected"),
            "saved": ("status-saved", "💾 Image Saved Successfully!"),
            "idle": ("status-idle", "👋 Show your hand to start"),
        }

        css_class, message = status_map.get(status, ("status-idle", "👋 Show your hand"))
        st.markdown(
            f'<div class="status-box {css_class}">{message}</div>',
            unsafe_allow_html=True,
        )

    with col2:
        # Download button
        if ctx and ctx.video_processor and ctx.video_processor.saved_image_bytes:
            st.download_button(
                label="📥 Download Drawing",
                data=ctx.video_processor.saved_image_bytes,
                file_name="gesture_drawing.png",
                mime="image/png",
                use_container_width=True,
            )
        else:
            st.info("💡 Save gesture (fist after open palm) to enable download")


def render_gesture_guide() -> None:
    """Render the gesture reference guide."""
    st.markdown("---")
    st.markdown(
        """
        <div class="gesture-guide">
            <h4>🤚 Gesture Guide</h4>
            <p>☝️ <strong>Index finger only</strong> → Draw</p>
            <p>✌️ <strong>Index + Middle finger</strong> → Erase</p>
            <p>🖐️ <strong>All fingers open</strong> → Pause</p>
            <p>✊ <strong>Closed fist</strong> (after open palm) → Save Image</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# Main Application
# =============================================================================
def main() -> None:
    """Main application entry point."""
    inject_custom_css()
    init_session_state()
    ensure_saved_images_dir()

    render_header()
    render_color_palette()

    st.markdown("---")

    # WebRTC Streamer
    ctx = webrtc_streamer(
        key="gesture-canvas",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=GestureVideoProcessor,
        media_stream_constraints={
            "video": {
                "width": {"ideal": CANVAS_WIDTH},
                "height": {"ideal": CANVAS_HEIGHT},
                "frameRate": {"ideal": 30},
            },
            "audio": False,
        },
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        async_processing=True,
    )

    # Update processor's selected color when it changes in the UI
    if ctx and ctx.video_processor:
        ctx.video_processor.selected_color = st.session_state.selected_color

    render_status_section(ctx)
    render_gesture_guide()

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #555577; font-size: 0.8rem; padding: 16px 0;">
            Built with ❤️ using MediaPipe, OpenCV & Streamlit ·
            <strong>GestureCanvas</strong> v1.0
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
