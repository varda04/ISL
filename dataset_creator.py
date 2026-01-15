import cv2
import mediapipe as mp
import numpy as np
import os

# ================= CONFIG =================
SEQUENCE_LENGTH = 30
DATASET_DIR = "dataset"
MODEL_PATH = "hand_landmarker.task"
# ==========================================


# -------- Ask user for label --------
label = input("Enter ISL sign label (e.g. hello, thank_you): ").strip().lower()
label_dir = os.path.join(DATASET_DIR, label)
os.makedirs(label_dir, exist_ok=True)

existing_samples = len(os.listdir(label_dir))
sample_count = existing_samples

print(f"Recording samples for sign: '{label}'")
print("Press 'r' to record a sample | Press 'q' to quit")


# -------- MediaPipe Init --------
mp_hands = mp.tasks.vision

base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
options = mp_hands.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)
landmarker = mp_hands.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = mp_hands.HandLandmarksConnections.HAND_CONNECTIONS


# -------- Utility Functions --------
def extract_frame_vector(detection_result):
    """
    Returns a (126,) vector:
    [LeftHand(63), RightHand(63)]
    """
    left_hand = np.zeros(63, dtype=np.float32)
    right_hand = np.zeros(63, dtype=np.float32)

    if not detection_result.hand_landmarks:
        return np.concatenate([left_hand, right_hand])

    for hand_landmarks, handedness in zip(
        detection_result.hand_landmarks,
        detection_result.handedness
    ):
        label = handedness[0].category_name.lower()

        coords = []
        wrist = hand_landmarks[0]

        for lm in hand_landmarks:
            coords.extend([
                lm.x - wrist.x,
                lm.y - wrist.y,
                lm.z - wrist.z
            ])

        coords = np.array(coords, dtype=np.float32)

        if "left" in label:
            left_hand = coords
        elif "right" in label:
            right_hand = coords

    return np.concatenate([left_hand, right_hand])


def draw_landmarks(image, hand_landmarks):
    h, w = image.shape[:2]
    for lm in hand_landmarks:
        x, y = int(lm.x * w), int(lm.y * h)
        cv2.circle(image, (x, y), 4, (0, 255, 0), -1)

    for conn in HAND_CONNECTIONS:
        start = hand_landmarks[conn.start]
        end = hand_landmarks[conn.end]
        cv2.line(
            image,
            (int(start.x * w), int(start.y * h)),
            (int(end.x * w), int(end.y * h)),
            (0, 255, 0),
            2
        )


def save_sequence(sequence):
    global sample_count
    path = os.path.join(label_dir, f"sample_{sample_count:03d}.npy")
    np.save(path, np.array(sequence))
    print(f"Saved → {path}")
    sample_count += 1


# -------- Recording Loop --------
cap = cv2.VideoCapture(0)

recording = False
sequence = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            draw_landmarks(frame, hand)

    frame_vector = extract_frame_vector(result)

    if recording:
        sequence.append(frame_vector)

        cv2.putText(
            frame,
            f"Recording: {len(sequence)}/{SEQUENCE_LENGTH}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        if len(sequence) == SEQUENCE_LENGTH:
            save_sequence(sequence)
            recording = False
            sequence = []
            print("Recording finished.")

    cv2.imshow("ISL Dataset Recorder", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('r') and not recording:
        recording = True
        sequence = []
        print("Recording started...")

    if key == ord('q'):
        break


# -------- Cleanup --------
cap.release()
cv2.destroyAllWindows()
landmarker.close()