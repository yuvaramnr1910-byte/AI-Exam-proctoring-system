import cv2
import numpy as np
import winsound
import time
import threading
import os
from datetime import datetime

# Create folder for automatic evidence screenshots
SCREENSHOT_DIR = "Evidence_Screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

# Load OpenCV Deep Learning YuNet Face Detector
detector = cv2.FaceDetectorYN.create(
    "face_detection_yunet_2023mar.onnx",
    "",
    (320, 320),
    score_threshold=0.50,
    nms_threshold=0.3,
    top_k=5000
)

# Backup frontal face & eye detectors
face_backup = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

# Alarm sound function
alarm_playing = False
def play_alarm():
    global alarm_playing
    if not alarm_playing:
        alarm_playing = True
        winsound.Beep(1000, 700)
        alarm_playing = False

# Automatic screenshot function with Date & Time stamp on image
last_screenshot_time = 0
was_multiple_people = False

def save_evidence(frame, reason, immediate=False):
    global last_screenshot_time
    current_time = time.time()
    if immediate or (current_time - last_screenshot_time >= 2.5):
        evidence_img = frame.copy()
        now = datetime.now()
        display_stamp = now.strftime("Date: %Y-%m-%d | Time: %H:%M:%S")
        file_stamp = now.strftime("%Y-%m-%d_%H-%M-%S")
        h, w, _ = evidence_img.shape
        cv2.rectangle(evidence_img, (0, h - 45), (w, h), (0, 0, 0), -1)
        cv2.putText(evidence_img, f"{display_stamp}  |  {reason}", (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        filename = f"{SCREENSHOT_DIR}/{reason}_{file_stamp}.jpg"
        cv2.imwrite(filename, evidence_img)
        last_screenshot_time = current_time

# Filter out false/overlapping detections
def get_valid_faces(raw_faces):
    if raw_faces is None or len(raw_faces) == 0:
        return []
    valid = []
    for f in raw_faces:
        x, y, w, h = int(f[0]), int(f[1]), int(f[2]), int(f[3])
        if w < 55 or h < 55:
            continue
        cx, cy = x + w // 2, y + h // 2
        is_duplicate = False
        for vf in valid:
            vx, vy, vw, vh = int(vf[0]), int(vf[1]), int(vf[2]), int(vf[3])
            vcx, vcy = vx + vw // 2, vy + vh // 2
            if abs(cx - vcx) < 75 and abs(cy - vcy) < 75:
                is_duplicate = True
                break
        if not is_duplicate:
            valid.append(f)
    return valid

# Start webcam
cap = cv2.VideoCapture(0)
side_start_time = None
sleep_start_time = None

SIDE_TIME_LIMIT = 1.5   # 1.5 seconds for sideways peeking or turning back
SLEEP_TIME_LIMIT = 5.0  # 5.0 seconds for closing both eyes in front of screen

while True:
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1)
    h, w, _ = image.shape
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector.setInputSize((w, h))

    _, raw_faces = detector.detect(image)
    faces = get_valid_faces(raw_faces)

    status_text = "Status: Normal (Focused)"
    color = (0, 255, 0)
    trigger_alarm = False

    if len(faces) > 0:
        if len(faces) > 1:
            side_start_time = None
            sleep_start_time = None
            status_text = f"VIOLATION: {len(faces)} People Detected! (Screenshot Saved)"
            color = (0, 0, 255)
            trigger_alarm = True
            for idx, face in enumerate(faces, start=1):
                box = list(map(int, face[:4]))
                cv2.rectangle(image, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), (0, 0, 255), 3)
                cv2.putText(image, f"Person {idx}", (box[0], max(box[1] - 10, 75)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            cv2.rectangle(image, (10, 10), (780, 60), (0, 0, 0), -1)
            cv2.putText(image, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
            save_evidence(image, "2_People_Detected", immediate=(not was_multiple_people))
            was_multiple_people = True
        else:
            was_multiple_people = False
            face = faces[0]
            box = list(map(int, face[:4]))
            fx, fy, fw, fh = max(0, box[0]), max(0, box[1]), box[2], box[3]
            right_eye = face[4:6]
            left_eye = face[6:8]
            nose = face[8:10]

            eye_mid_x = (right_eye[0] + left_eye[0]) / 2.0
            eye_dist = abs(left_eye[0] - right_eye[0]) + 1e-5
            turn_ratio = abs(nose[0] - eye_mid_x) / eye_dist

            eye_mid_y = (right_eye[1] + left_eye[1]) / 2.0
            vertical_ratio = (nose[1] - eye_mid_y) / eye_dist

            if turn_ratio > 0.48:
                sleep_start_time = None
                cv2.rectangle(image, (fx, fy), (fx + fw, fy + fh), (0, 165, 255), 2)
                if side_start_time is None:
                    side_start_time = time.time()
                elapsed = time.time() - side_start_time
                direction = "Left" if nose[0] < eye_mid_x else "Right"
                if elapsed >= SIDE_TIME_LIMIT:
                    status_text = f"VIOLATION: Looking {direction} ({elapsed:.1f}s) - Screenshot Saved!"
                    color = (0, 0, 255)
                    trigger_alarm = True
                    cv2.rectangle(image, (10, 10), (780, 60), (0, 0, 0), -1)
                    cv2.putText(image, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
                    save_evidence(image, f"Looking_{direction}")
                else:
                    status_text = f"Warning: Looking {direction} ({elapsed:.1f}s / {SIDE_TIME_LIMIT}s)"
                    color = (0, 165, 255)
            else:
                side_start_time = None
                if vertical_ratio > 0.65 or vertical_ratio < 0.25:
                    sleep_start_time = None
                    cv2.rectangle(image, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
                    status_text = "Status: Reading / Thinking (Allowed)"
                    color = (0, 255, 0)
                else:
                    upper_face_gray = gray[fy:fy + int(fh * 0.55), fx:fx + fw]
                    enhanced_upper = clahe.apply(upper_face_gray)
                    eyes = eye_cascade.detectMultiScale(enhanced_upper, scaleFactor=1.08, minNeighbors=3, minSize=(14, 14))
                    if len(eyes) == 0:
                        cv2.rectangle(image, (fx, fy), (fx + fw, fy + fh), (0, 165, 255), 2)
                        if sleep_start_time is None:
                            sleep_start_time = time.time()
                        elapsed_sleep = time.time() - sleep_start_time
                        if elapsed_sleep >= SLEEP_TIME_LIMIT:
                            status_text = f"VIOLATION: Eyes Closed / Sleeping ({elapsed_sleep:.1f}s) - Screenshot Saved!"
                            color = (0, 0, 255)
                            trigger_alarm = True
                            cv2.rectangle(image, (10, 10), (780, 60), (0, 0, 0), -1)
                            cv2.putText(image, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
                            save_evidence(image, "Eyes_Closed_Sleeping")
                        else:
                            status_text = f"Warning: Eyes Closed ({elapsed_sleep:.1f}s / {SLEEP_TIME_LIMIT}s)"
                            color = (0, 165, 255)
                    else:
                        sleep_start_time = None
                        cv2.rectangle(image, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
                        for (ex, ey, ew, eh) in eyes[:2]:
                            center = (fx + ex + ew // 2, fy + ey + eh // 2)
                            cv2.circle(image, center, 6, (0, 255, 0), 2)
                        status_text = "Status: Normal (Focused)"
                        color = (0, 255, 0)
    else:
        was_multiple_people = False
        enhanced_gray = clahe.apply(gray)
        backup_faces = face_backup.detectMultiScale(enhanced_gray, scaleFactor=1.15, minNeighbors=4, minSize=(70, 70))
        if len(backup_faces) > 0:
            side_start_time = None
            sleep_start_time = None
            (bx, by, bw, bh) = backup_faces[0]
            cv2.rectangle(image, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
            status_text = "Status: Reading / Thinking (Allowed)"
            color = (0, 255, 0)
        else:
            sleep_start_time = None
            if side_start_time is None:
                side_start_time = time.time()
            elapsed_away = time.time() - side_start_time
            if elapsed_away >= SIDE_TIME_LIMIT:
                status_text = f"VIOLATION: Looking Away / Turned Back ({elapsed_away:.1f}s) - Screenshot Saved!"
                color = (0, 0, 255)
                trigger_alarm = True
                cv2.rectangle(image, (10, 10), (780, 60), (0, 0, 0), -1)
                cv2.putText(image, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
                save_evidence(image, "Looking_Away_Or_Turned_Back")
            else:
                status_text = f"Warning: Looking Away / Turned Back ({elapsed_away:.1f}s / {SIDE_TIME_LIMIT}s)"
                color = (0, 165, 255)

    if trigger_alarm:
        threading.Thread(target=play_alarm, daemon=True).start()

    cv2.rectangle(image, (10, 10), (780, 60), (0, 0, 0), -1)
    cv2.putText(image, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
    cv2.imshow('AI Exam Proctoring System', image)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
