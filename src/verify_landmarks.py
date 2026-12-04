import cv2
import mediapipe as mp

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

print("Webcam started. Press 'q' in the video window to quit.")

while True:
    success, frame = video_capture.read()

    if not success:
        print("Failed to read frame from webcam. Exiting.")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            wrist = hand_landmarks.landmark[0]
            print(f"Wrist coordinates -> x: {wrist.x:.3f}, y: {wrist.y:.3f}, z: {wrist.z:.3f}")

    cv2.imshow("ASL Landmark Verification", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()