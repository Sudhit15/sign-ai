import os
import cv2
import numpy as np
import joblib
import mediapipe as mp

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "mlp_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    print("ERROR: Trained model or scaler not found. Run train_models.py first.")
    exit()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
print("Loaded trained MLP model and scaler.")

CONFIDENCE_THRESHOLD = 0.70

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)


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


video_capture = cv2.VideoCapture(0)

if not video_capture.isOpened():
    print("ERROR: Could not access the webcam.")
    exit()

print("Starting real-time prediction. Press 'Q' to quit.")

while True:
    success, frame = video_capture.read()
    if not success:
        print("Failed to read frame from webcam. Exiting.")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(rgb_frame)

    predicted_letter = "No hand detected"
    confidence_text = ""

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            flattened = []
            for landmark_point in hand_landmarks.landmark:
                flattened.append(landmark_point.x)
                flattened.append(landmark_point.y)
                flattened.append(landmark_point.z)

            normalized = normalize_landmarks(flattened)
            scaled = scaler.transform(normalized.reshape(1, -1))

            probabilities = model.predict_proba(scaled)[0]

            best_index = np.argmax(probabilities)
            best_confidence = probabilities[best_index]
            best_letter = model.classes_[best_index]

            if best_confidence >= CONFIDENCE_THRESHOLD:
                predicted_letter = best_letter
            else:
                predicted_letter = "Uncertain"

            confidence_text = f"Confidence: {best_confidence * 100:.1f}%"

    cv2.putText(frame, f"Prediction: {predicted_letter}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, confidence_text, (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, "Press 'Q' to quit", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.imshow("Real-Time ASL Prediction", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()