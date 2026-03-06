# ✋ GestureCanvas — AI-Powered Hand Gesture Drawing

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Tracking-orange?logo=google)
![Streamlit](https://img.shields.io/badge/Streamlit-WebApp-red?logo=streamlit)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)

> **Draw in the air using just your hand.** GestureCanvas is a real-time AI-powered web application that tracks your hand gestures through a webcam and translates them into drawings on a digital canvas.

---

## 🎯 Features

| Feature | Description |
|---|---|
| 🖐️ **Real-Time Hand Tracking** | MediaPipe-powered 21-landmark detection at 30 FPS |
| 🎨 **Gesture-Based Drawing** | Draw using your index finger — smooth, anti-aliased lines |
| 🧹 **Gesture Erasing** | Raise index + middle finger to erase |
| ⏸️ **Pause Control** | Open palm pauses all interactions |
| 💾 **Save via Gesture** | Close your fist after an open palm to save the drawing |
| 🎨 **Color Palette** | 5 colors — Red, Green, Blue, Yellow, Black |
| 📥 **Download Drawings** | One-click download of saved images |
| 🖥️ **Live Overlay** | Drawings composited onto the live webcam feed |
| ⚡ **State Machine** | Debounced gesture detection prevents flickering |

---

## 🤚 Gesture Guide

| Gesture | Fingers | Action |
|---|---|---|
| ☝️ Index only | Index UP, others DOWN | **Draw** |
| ✌️ Peace sign | Index + Middle UP | **Erase** |
| 🖐️ Open palm | All fingers UP | **Pause** |
| ✊ Closed fist | All fingers DOWN (after open palm) | **Save Image** |

> **Note:** Save only triggers when transitioning from an open palm (PAUSE) to a closed fist, preventing accidental saves.

---

## 📁 Project Structure

```
gesture_canvas/
├── app.py                # Streamlit UI + WebRTC integration
├── hand_tracker.py       # MediaPipe hand detection wrapper
├── gesture_detector.py   # Gesture state machine with debouncing
├── canvas_engine.py      # Drawing, erasing, canvas management
├── config.py             # All constants and configuration
├── utils.py              # Helper functions
├── requirements.txt      # Python dependencies
├── README.md             # This file
└── saved_images/         # Auto-created; stores saved drawings
```

---

## 🚀 Installation

### Prerequisites
- Python 3.10 or higher
- A working webcam
- Google Chrome or Microsoft Edge (recommended for WebRTC)

### Steps

1. **Clone or navigate to the project directory:**
   ```bash
   cd gesture_canvas
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ How to Run

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`.

1. Click **START** on the webcam widget.
2. Allow camera access when prompted.
3. Use hand gestures to draw, erase, pause, or save.
4. Select colors from the palette at the top.
5. Download saved drawings from the bottom section.

---

## 🛠️ Configuration

All tunable parameters are centralized in **`config.py`**:

| Parameter | Default | Description |
|---|---|---|
| `CANVAS_WIDTH` | 1280 | Canvas width in pixels |
| `CANVAS_HEIGHT` | 720 | Canvas height in pixels |
| `DRAW_BRUSH_SIZE` | 5 | Drawing line thickness |
| `ERASER_BRUSH_SIZE` | 40 | Eraser brush radius |
| `MIN_DETECTION_CONFIDENCE` | 0.7 | MediaPipe detection threshold |
| `GESTURE_DEBOUNCE_FRAMES` | 3 | Frames before gesture change |
| `SAVE_COOLDOWN_SECONDS` | 2.0 | Minimum time between saves |

---

## 🌐 Deployment

### Streamlit Cloud

1. Push the project to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Connect your GitHub repo and select `gesture_canvas/app.py`.
4. Deploy!

> **Note:** Webcam access requires HTTPS. Streamlit Cloud provides this by default.

### Docker (Optional)

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t gesture-canvas .
docker run -p 8501:8501 gesture-canvas
```

---

## 🧪 Technical Highlights

- **State Machine Architecture:** Gesture detection uses a debounced state machine that requires a gesture to persist for multiple frames before transitioning, eliminating flicker.
- **Save Transition Logic:** Image save only triggers on a PAUSE → SAVE (open palm → fist) transition with a cooldown, preventing accidental rapid saves.
- **Smooth Drawing:** Lines are drawn using `cv2.line()` with anti-aliasing between consecutive fingertip positions.
- **Canvas Overlay:** A mask-based compositing approach renders drawings onto the live camera feed without obscuring the video.
- **Modular Design:** Each responsibility is isolated into its own module, following clean architecture principles.

---

## 🔮 Future Improvements

- [ ] **Multi-color drawing** — Switch colors via pinch gestures
- [ ] **Shape recognition** — Detect and snap circles, rectangles, lines
- [ ] **Undo / Redo** — Gesture-based undo with ring-finger tap
- [ ] **Multi-hand support** — One hand draws, other hand controls
- [ ] **Brush thickness control** — Vary thickness based on finger speed
- [ ] **AI sketch enhancement** — Auto-beautify rough sketches using ML
- [ ] **Collaborative canvas** — Multi-user drawing via WebSocket
- [ ] **Mobile support** — Responsive layout for phone/tablet cameras

---

## 📝 License

This project is developed for academic purposes (IIT Guwahati). Feel free to use and modify for educational projects.

---

<div align="center">
  <strong>Built with ❤️ using MediaPipe, OpenCV & Streamlit</strong>
</div>
