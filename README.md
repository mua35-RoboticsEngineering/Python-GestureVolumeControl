# Python Gesture Volume Control

A real-time computer vision application that uses hand tracking to control Windows system volume through simple hand gestures.

The system detects a user's hand through a webcam, identifies the thumb and index fingertip landmarks, calculates the distance between them, and maps this distance to the computer's master audio volume. Bringing the fingers together lowers the volume, while spreading them apart increases it.

The project was developed in Python using OpenCV, CVZone/MediaPipe, NumPy and Pycaw.

---

## Project Overview

This project explores the use of computer vision and human-computer interaction to create a touch-free control interface.

Rather than using a keyboard, mouse or physical volume control, the application continuously analyses webcam frames and interprets the distance between two hand landmarks as an input signal.

The overall process is:

**Webcam Input → Hand Detection → Landmark Extraction → Fingertip Distance Calculation → Volume Mapping → Windows Audio Control**

The implementation is divided into two main Python files:

- `HandTrackingModuleV2.py` – reusable hand detection and landmark processing module
- `GestureVolumeControlV2.py` – main real-time gesture-controlled volume application

---

## System Demonstration

A demonstration video is included in the `Evidence` folder:

`GestureVolumeControlVideo.mp4`

The demonstration shows the system operating in real time and responding to changes in the distance between the thumb and index finger.

The project was also demonstrated with more than one user to verify that the hand-tracking and gesture-control approach was not limited to the developer's own hand.

---

## Key Features

- Real-time webcam processing
- Hand detection and tracking
- 21-point hand landmark identification
- Thumb and index fingertip tracking
- Euclidean distance measurement between landmarks
- Gesture-to-volume mapping
- Live Windows system volume control
- Visual fingertip connection and midpoint feedback
- Real-time volume percentage display
- Dynamic on-screen volume bar
- FPS monitoring
- Modular hand-tracking architecture
- Support for configurable detection confidence
- Adjustable gesture distance thresholds

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Webcam capture, frame processing and visual overlays |
| CVZone | High-level hand-tracking interface |
| MediaPipe | Underlying hand landmark detection |
| NumPy | Interpolation and numerical mapping |
| Pycaw | Windows system audio control |
| Comtypes | Windows COM initialisation for Pycaw |
