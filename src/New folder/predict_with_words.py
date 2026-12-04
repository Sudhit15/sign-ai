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
STABLE_FRAMES_REQUIRED = 15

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

print("Starting real-time word formation. Press 'Q' to quit.")
print("Controls: SPACE = add space | B = backspace | C = clear")

typed_text = ""
last_predicted_letter = None
stable_frame_count = 0
letter_already_added = False

while True:
    success, frame = video_capture.read()
    if not success:
        print("Failed to read frame from webcam. Exiting.")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(rgb_frame)

    current_prediction = "No hand"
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
                current_prediction = best_letter
            else:
                current_prediction = "Uncertain"

            confidence_text = f"Confidence: {best_confidence * 100:.1f}%"

    if current_prediction == last_predicted_letter:
        stable_frame_count += 1
    else:
        stable_frame_count = 0
        letter_already_added = False

    last_predicted_letter = current_prediction

    is_real_letter = current_prediction not in ("Uncertain", "No hand")

    if (is_real_letter
            and stable_frame_count >= STABLE_FRAMES_REQUIRED
            and not letter_already_added):
        typed_text += current_prediction
        letter_already_added = True
        print(f"Confirmed letter: {current_prediction} -> Word so far: '{typed_text}'")

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == 32:
        typed_text += " "
    elif key == ord('b'):
        if len(typed_text) > 0:
            typed_text = typed_text[:-1]
    elif key == ord('c'):
        typed_text = ""

    hold_progress = min(stable_frame_count, STABLE_FRAMES_REQUIRED)

    cv2.putText(frame, f"Prediction: {current_prediction}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(frame, confidence_text, (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Hold: {hold_progress}/{STABLE_FRAMES_REQUIRED}", (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 1)

    panel_height = 100
    panel = np.zeros((panel_height, frame.shape[1], 3), dtype=np.uint8)

    cv2.putText(panel, f"Word: {typed_text}", (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(panel, "SPACE=space  B=backspace  C=clear  Q=quit", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    combined_display = np.vstack((frame, panel))

    cv2.imshow("ASL Real-Time Word Formation", combined_display)

video_capture.release()
cv2.destroyAllWindows()
print(f"\nFinal text: '{typed_text}'")