import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================
# MODEL
# ============================================

MODEL_PATH = "models/face_landmarker.task"


# ============================================
# CREATE FACE LANDMARKER
# ============================================

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = vision.FaceLandmarker.create_from_options(
    options
)


# ============================================
# CAMERA
# ============================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot open webcam.")
    exit()

print("Face Landmark Test Started")
print("Press Q to quit.")


# MediaPipe VIDEO mode needs increasing timestamps
timestamp_ms = 0


# ============================================
# MAIN LOOP
# ============================================

while True:

    success, frame = cap.read()

    if not success:
        print("ERROR: Cannot read webcam.")
        break

    # Mirror
    frame = cv2.flip(frame, 1)

    # BGR → RGB
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp_ms += 33

    # Detect landmarks
    result = landmarker.detect_for_video(
        mp_image,
        timestamp_ms
    )


    # ========================================
    # DRAW LANDMARKS
    # ========================================

    if result.face_landmarks:

        landmarks = result.face_landmarks[0]

        height, width, _ = frame.shape

        for landmark in landmarks:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                frame,
                (x, y),
                1,
                (0, 255, 0),
                -1
            )


        cv2.putText(
            frame,
            f"Landmarks: {len(landmarks)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "FACE LANDMARKS DETECTED",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "NO FACE",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )


    # ========================================
    # SHOW
    # ========================================

    cv2.imshow(
        "M3.1 - Face Landmarks",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================
# CLEANUP
# ============================================

cap.release()
cv2.destroyAllWindows()
landmarker.close()

print("Landmark test closed.")