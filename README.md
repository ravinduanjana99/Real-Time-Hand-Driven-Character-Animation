# Real-time Hand & Arm Pose Streaming to Blender

This project is an **experimental tool** that streams **human hand and arm movements** from a webcam (via [MediaPipe](https://developers.google.com/mediapipe)) into **Blender**, where they are applied to an armature in real time.  

⚠️ Currently, only **hands and arms** are supported, and the motion tracking is **not 100% accurate**. It’s a work-in-progress project aimed at testing real-time motion streaming.

---

## Features
- 🎥 Tracks **arms and hands** using a webcam.
- 📡 Streams pose vectors to Blender over **UDP**.
- 🦴 Drives armature bones in Blender (upper arm → forearm → palm).
- ⚡ Low-pass filtering to smooth noisy movements.
- 🖼️ OpenCV preview window with MediaPipe pose landmarks.

---

## Limitations
- ❌ Movements are **not fully accurate** (still jittery or misaligned).
- ❌ Only arms and hands are currently mapped.
- ❌ Not production-ready — meant for experimentation and learning.

---

## Requirements

### Python (Pose Sender)
- Python 3.8+
- `opencv-python`
- `mediapipe`
- `numpy`

Install dependencies:
```bash
pip install opencv-python mediapipe numpy
