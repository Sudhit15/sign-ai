
import os
import cv2
import numpy as np
import joblib
import mediapipe as mp
def log_memory():
    try:
        with open("/sys/fs/cgroup/memory.current") as f:
            current = int(f.read()) / (1024 * 1024)

        with open("/sys/fs/cgroup/memory.max") as f:
            limit = f.read().strip()

        print(f"DEBUG: Container memory usage: {current:.2f} MB", flush=True)
        print(f"DEBUG: Container memory limit: {limit}", flush=True)
        with open("/sys/fs/cgroup/memory.events") as f:
            print("DEBUG: Memory events:", f.read().replace("\n", " "), flush=True)

    except Exception as e:
        print(f"DEBUG: Memory check unavailable: {e}", flush=True)

from flask import Flask, render_template, request, jsonify

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "deploy", "mlp_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "deploy", "scaler.pkl")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("Loaded trained MLP model and scaler.")

app = Flask(
    __name__,
    template_folder="app/templates"
)

mp_hands = mp.solutions.hands


hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)


CONFIDENCE_THRESHOLD = 0.70


def normalize_landmarks(flattened_landmarks):
    coords = np.array(flattened_landmarks).reshape(21, 3)

    wrist = coords[0]
    coords = coords - wrist

    middle_finger_tip = coords[12]
    hand_size = np.sqrt(np.sum(middle_finger_tip ** 2))

    if hand_size == 0:
        hand_size = 1e-6

    coords = coords / hand_size

    return coords.flatten()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    log_memory()

    if "frame" not in request.files:
        return jsonify({"error": "No image received"}), 400

    image_file = request.files["frame"]

    image_bytes = np.frombuffer(
        image_file.read(), np.uint8
    )

    frame = cv2.imdecode(
        image_bytes, cv2.IMREAD_COLOR
    )

    if frame is None:
        return jsonify({"error": "Invalid image"}), 400

    rgb_frame = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    log_memory()
    print("DEBUG: Starting MediaPipe processing", flush=True)

    results = hands_detector.process(rgb_frame)

    print("DEBUG: MediaPipe processing completed", flush=True)
    log_memory()

    if not results.multi_hand_landmarks:
        return jsonify({
            "prediction": "No hand",
            "confidence": 0
        })

    hand_landmarks = results.multi_hand_landmarks[0]

    flattened = []

    for point in hand_landmarks.landmark:
        flattened.extend([point.x, point.y, point.z])

    normalized = normalize_landmarks(flattened)

    scaled = scaler.transform(
        normalized.reshape(1, -1)
    )
    print("DEBUG: Starting MLP prediction", flush=True)
    probabilities = model.predict_proba(scaled)[0]
    print("DEBUG: MLP prediction completed", flush=True)

    best_index = np.argmax(probabilities)

    confidence = float(probabilities[best_index])

    if confidence >= CONFIDENCE_THRESHOLD:
        prediction = str(model.classes_[best_index])
    else:
        prediction = "Uncertain"

    return jsonify({
        "prediction": prediction,
        "confidence": confidence
    })


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
