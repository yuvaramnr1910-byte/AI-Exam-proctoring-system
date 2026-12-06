from flask import Flask, request, jsonify, send_from_directory
import cv2
import numpy as np
import base64
import time

app = Flask(__name__)

# Load OpenCV Deep Learning YuNet Face Detector
detector = cv2.FaceDetectorYN.create(
    "face_detection_yunet_2023mar.onnx",
    "",
    (320, 320),
    score_threshold=0.50,
    nms_threshold=0.3,
    top_k=5000
)

# State tracking per session
sessions = {}

SIDE_TIME_LIMIT = 1.5
SLEEP_TIME_LIMIT = 5.0

def get_valid_faces(raw_faces):
    if raw_faces is None or len(raw_faces) == 0:
        return []
    valid = []
    for f in raw_faces:
        x, y, w, h = int(f[0]), int(f[1]), int(f[2]), int(f[3])
        if w < 45 or h < 45:
            continue
        cx, cy = x + w // 2, y + h // 2
        is_duplicate = False
        for vf in valid:
            vx, vy, vw, vh = int(vf[0]), int(vf[1]), int(vf[2]), int(vf[3])
            vcx, vcy = vx + vw // 2, vy + vh // 2
            if abs(cx - vcx) < 65 and abs(cy - vcy) < 65:
                is_duplicate = True
                break
        if not is_duplicate:
            valid.append(f)
    return valid

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image provided"}), 400

    session_id = data.get("session_id", "default")
    if session_id not in sessions:
        sessions[session_id] = {"side_start": None, "sleep_start": None}
    state = sessions[session_id]

    # Decode base64 image from browser
    img_data = data["image"].split(",")[1]
    nparr = np.frombuffer(base64.b64decode(img_data), np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "Invalid frame"}), 400

    h, w, _ = image.shape
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector.setInputSize((w, h))

    _, raw_faces = detector.detect(image)
    faces = get_valid_faces(raw_faces)

    response = {
        "persons": len(faces),
        "head": "Forward",
        "eyes": "Open",
        "alert": None,
        "capture_evidence": False
    }

    if len(faces) == 0:
        state["side_start"] = None
        state["sleep_start"] = None
        response["head"] = "No Face"
        response["eyes"] = "-"
        response["alert"] = "NO CANDIDATE DETECTED!"
    elif len(faces) > 1:
        state["side_start"] = None
        state["sleep_start"] = None
        response["head"] = "Multiple Faces"
        response["alert"] = f"VIOLATION: {len(faces)} PEOPLE DETECTED!"
        response["capture_evidence"] = True
    else:
        face = faces[0]
        right_eye = face[4:6]
        left_eye = face[6:8]
        nose = face[8:10]

        eye_mid_x = (right_eye[0] + left_eye[0]) / 2.0
        eye_dist = abs(left_eye[0] - right_eye[0]) + 1e-5
        turn_ratio = abs(nose[0] - eye_mid_x) / eye_dist

        if turn_ratio > 0.45:
            state["sleep_start"] = None
            if state["side_start"] is None:
                state["side_start"] = time.time()
            elapsed = time.time() - state["side_start"]
            response["head"] = f"Turned ({elapsed:.1f}s)"
            if elapsed >= SIDE_TIME_LIMIT:
                response["alert"] = "HEAD TURN VIOLATION (>1.5s)!"
        else:
            state["side_start"] = None
            response["head"] = "Forward"

            # Eye closure check using eye patch contrast around YuNet eye landmarks
            patch_r = max(8, int(eye_dist * 0.18))
            rx, ry = int(right_eye[0]), int(right_eye[1])
            lx, ly = int(left_eye[0]), int(left_eye[1])

            r_patch = gray[max(0, ry - patch_r):min(h, ry + patch_r), max(0, rx - patch_r):min(w, rx + patch_r)]
            l_patch = gray[max(0, ly - patch_r):min(h, ly + patch_r), max(0, lx - patch_r):min(w, lx + patch_r)]

            r_std = float(np.std(r_patch)) if r_patch.size > 0 else 25.0
            l_std = float(np.std(l_patch)) if l_patch.size > 0 else 25.0

            # Closed eyes have significantly lower pixel contrast than open iris/sclera
            if r_std < 14.0 and l_std < 14.0:
                if state["sleep_start"] is None:
                    state["sleep_start"] = time.time()
                sleep_elapsed = time.time() - state["sleep_start"]
                response["eyes"] = f"Closed ({sleep_elapsed:.1f}s)"
                if sleep_elapsed >= SLEEP_TIME_LIMIT:
                    response["alert"] = "DROWSINESS ALERT: EYES CLOSED (>5.0s)!"
            else:
                state["sleep_start"] = None
                response["eyes"] = "Open"

    return jsonify(response)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
