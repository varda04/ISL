import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Hand Landmarker
base_options = mp.tasks.BaseOptions(model_asset_path='hand_landmarker.task')
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)
landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

# Hand connections for drawing
HAND_CONNECTIONS = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

cap = cv2.VideoCapture(0)

def extract_frame_vector(detection_result):
    """
    Returns a (126,) numpy array:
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
        label = handedness[0].category_name  # 'Left' or 'Right'
        print("label: ", label)

        # Extract (x,y,z)
        coords = []
        wrist = hand_landmarks[0]  # landmark 0

        for lm in hand_landmarks:
            coords.extend([
                lm.x - wrist.x,
                lm.y - wrist.y,
                lm.z - wrist.z
            ])

        coords = np.array(coords, dtype=np.float32)

        if label == 'Left':
            left_hand = coords
        else:
            right_hand = coords

    return np.concatenate([left_hand, right_hand])

def draw_landmarks(image, hand_landmarks, connections):
    """Draw hand landmarks and connections on the image"""
    h, w = image.shape[:2]
    
    # Draw landmarks
    for landmark in hand_landmarks:
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        cv2.circle(image, (x, y), 5, (0, 255, 0), -1)
    
    # Draw connections
    for connection in connections:
        start_idx = connection.start
        end_idx = connection.end
        if start_idx < len(hand_landmarks) and end_idx < len(hand_landmarks):
            start_point = (
                int(hand_landmarks[start_idx].x * w),
                int(hand_landmarks[start_idx].y * h)
            )
            end_point = (
                int(hand_landmarks[end_idx].x * w),
                int(hand_landmarks[end_idx].y * h)
            )
            cv2.line(image, start_point, end_point, (0, 255, 0), 2)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # Detect hand landmarks
    detection_result = landmarker.detect(mp_image)
    
    # Draw landmarks
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            draw_landmarks(frame, hand_landmarks, HAND_CONNECTIONS)

    frame_vector = extract_frame_vector(detection_result)
    print("frame_vector shape: ", frame_vector.shape)  # should always be (126,)

    print("frame_vector: ", frame_vector)
    cv2.imshow("Hand Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
landmarker.close()