import os
import csv
import cv2
import mediapipe as mp

label = input("Enter the ASL letter you are about to record (A-Z): ").strip().upper()

if len(label) != 1 or not label.isalpha():
    print("Invalid input. Please enter a single letter, e.g. 'A'.")
    exit()

print(f"Recording samples for letter '{label}'. Press 'S' to save a sample, 'Q' to quit.")

DATASET_DIR = "dataset"
CSV_PATH = os.path.join(DATASET_DIR, "landmarks.csv")

os.makedirs(DATASET_DIR, exist_ok=True)

header = ["label"]
for i in range(21):
    header += [f"x{i}", f"y{i}", f"z{i}"]

file_already_exists = os.path.exists(CSV_PATH)

if not file_already_exists:
    with open(CSV_PATH, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
    print(f"Created new dataset file at {CSV_PATH}")
else:
    print(f"Appending to existing dataset file at {CSV_PATH}")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

video_capture = cv2.VideoCapture(0)

if not video_capture.isOpened():
    print("ERROR: Could not access the webcam.")
    exit()

samples_saved_this_session = 0
current_landmark_row = None

while True:
    success, frame = video_capture.read()
    if not success:
        print("Failed to read frame from webcam. Exiting.")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            flattened = []
            for landmark_point in hand_landmarks.landmark:
                flattened.append(landmark_point.x)
                flattened.append(landmark_point.y)
                flattened.append(landmark_point.z)

            current_landmark_row = flattened

    cv2.putText(frame, f"Label: {label}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Samples saved: {samples_saved_this_session}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "Press 'S' to save, 'Q' to quit", (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Collect ASL Landmarks", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        if current_landmark_row is not None:
            row_to_write = [label] + current_landmark_row
            with open(CSV_PATH, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(row_to_write)
            samples_saved_this_session += 1
            print(f"Saved sample #{samples_saved_this_session} for label '{label}'")
        else:
            print("No hand detected - nothing saved. Make sure your hand is visible.")

    elif key == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
print(f"Done. Saved {samples_saved_this_session} new samples for letter '{label}' this session.")