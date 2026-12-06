# AI-Based Online Exam Proctoring & Drowsiness Detection System

A real-time computer vision system built using Python and OpenCV to prevent exam malpractice and detect student drowsiness without requiring high-end GPUs.

## Key Features
* **Smart Head Pose Monitoring:** Allows reading question papers (downward) and thinking (upward), while alerting on sideways peeking within **1.5 seconds**.
* **Drowsiness Detection:** Detects closed eyes in front of the screen and alerts after **5.0 seconds**.
* **Multiple Person Detection:** Instantly detects if a second person peeks into the frame, highlights both (`Person 1`, `Person 2`), and saves a Date & Time stamped screenshot in `Evidence_Screenshots`.
* **Low-Light & False-Alarm Optimization:** Uses CLAHE contrast enhancement and spatial face filtering (`get_valid_faces`) to prevent false alerts.

## Tech Stack
* **Language:** Python 3
* **Libraries:** OpenCV (`cv2`), NumPy, `winsound`, `datetime`
* **Models:** YuNet Deep Learning Face Detector (`face_detection_yunet_2023mar.onnx`) & Haar Cascade Eye/Face Detectors

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the application:
   ```bash
   python app.py
   ```
