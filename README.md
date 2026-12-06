# AI-Based Online Exam Proctoring & Drowsiness Detection System

A real-time computer vision system built using **Python, OpenCV, and YuNet** to prevent exam malpractice and detect candidate drowsiness without requiring high-end GPUs.

## 🎥 Live Demo Video
👉 **[Watch Full Working Demo Video](YOUR_GOOGLE_DRIVE_LINK_HERE)**

## ✨ Key Features
* **Smart Head Pose Monitoring:** Triggers an alert if the candidate looks sideways or backwards for more than **1.5 seconds**, while allowing natural downward head movement for reading question papers.
* **Drowsiness & Eye Closure Detection:** Detects prolonged eye closure (**5.0 seconds**) and alerts the candidate/proctor.
* **Multi-Person Detection & Evidence Capture:** Immediately flags if more than one person appears in the frame and captures instant violation evidence.
* **Lightweight Execution:** Uses OpenCV's `face_detection_yunet_2023mar.onnx` model for fast CPU-based inference.

## 🛠️ Tech Stack
* **Backend:** Python, Flask / FastAPI
* **Computer Vision:** OpenCV, YuNet ONNX Face Detector
* **Frontend:** HTML5, CSS3, JavaScript

## 🚀 How to Run Locally
1. Clone or download this repository:
   ```bash
   git clone https://github.com
   cd AI-Exam-proctoring-system
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Python application:
   ```bash
   python app.py
   ```
4. Open your browser and go to `http://127.0.0.1:5000` (allow webcam access when prompted).
5.
