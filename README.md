# Real-Time Face Detection System

A lightweight computer vision application developed in Python that accurately detects and tracks human faces in real time using a live webcam feed.

## 🚀 Tech Stack
* **Language:** Python
* **Library:** OpenCV
* **Algorithm:** Haar Cascade Classifier

## ⚙️ How It Works
1. **Camera Initialization:** The script safely accesses the local default webcam using OpenCV's `VideoCapture` module.
2. **Grayscale Preprocessing:** Each incoming frame is converted to grayscale to optimize processing speed and reduce computational latency.
3. **Pattern Matching:** A pre-trained Haar Cascade classifier detects facial structures within the frame.
4. **Visual Tracking:** A bounding box rectangle is dynamically rendered around every detected face in real-time.

## 🛠️ Setup Instructions
1. Install the required dependency:
   ```bash
   pip install opencv-python