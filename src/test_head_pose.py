import cv2
import mediapipe as mp
import numpy as np
from collections import deque

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================
# SETTINGS
# ============================================

MODEL_PATH = "models/face_landmarker.task"

YAW_THRESHOLD = 20
PITCH_THRESHOLD = 15

# Number of frames used for smoothing
SMOOTHING_FRAMES = 7


# ============================================
# LOAD MEDIAPIPE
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

print()
print("======================================")
print("STABLE HEAD DIRECTION TEST")
print("======================================")
print()
print("Look STRAIGHT at the camera.")
print("Press C to calibrate.")
print("Press R to recalibrate.")
print("Press Q to quit.")
print()


timestamp_ms = 0

neutral_yaw = None
neutral_pitch = None


# ============================================
# SMOOTHING BUFFERS
# ============================================

yaw_buffer = deque(
    maxlen=SMOOTHING_FRAMES
)

pitch_buffer = deque(
    maxlen=SMOOTHING_FRAMES
)


# ============================================
# 3D FACE MODEL
# ============================================

model_points = np.array([
    (0.0, 0.0, 0.0),          # Nose
    (0.0, -330.0, -65.0),      # Chin
    (-225.0, 170.0, -135.0),   # Left eye
    (225.0, 170.0, -135.0),    # Right eye
    (-150.0, -150.0, -125.0),  # Left mouth
    (150.0, -150.0, -125.0)    # Right mouth
], dtype=np.float64)


# ============================================
# ANGLE DIFFERENCE FUNCTION
# ============================================

def angle_difference(current, neutral):
    """
    Returns the shortest difference between
    two angles.

    Example:

    current = -170
    neutral = 170

    result ≈ +20

    instead of -340.
    """

    difference = current - neutral

    difference = (
        difference + 180
    ) % 360 - 180

    return difference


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

    height, width, _ = frame.shape


    # BGR → RGB
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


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
    # FACE DETECTED
    # ========================================

    if result.face_landmarks:

        landmarks = result.face_landmarks[0]


        # ------------------------------------
        # IMPORTANT LANDMARKS
        # ------------------------------------

        nose = landmarks[1]

        chin = landmarks[152]

        left_eye = landmarks[263]

        right_eye = landmarks[33]

        left_mouth = landmarks[61]

        right_mouth = landmarks[291]


        # ------------------------------------
        # PIXEL COORDINATES
        # ------------------------------------

        image_points = np.array([
            (nose.x * width, nose.y * height),
            (chin.x * width, chin.y * height),
            (left_eye.x * width, left_eye.y * height),
            (right_eye.x * width, right_eye.y * height),
            (left_mouth.x * width, left_mouth.y * height),
            (right_mouth.x * width, right_mouth.y * height)
        ], dtype=np.float64)


        # ====================================
        # CAMERA MATRIX
        # ====================================

        focal_length = width

        center = (
            width / 2,
            height / 2
        )

        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)


        dist_coeffs = np.zeros(
            (4, 1),
            dtype=np.float64
        )


        # ====================================
        # SOLVE POSE
        # ====================================

        success_pose, rotation_vector, translation_vector = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )


        if success_pose:

            rotation_matrix, _ = cv2.Rodrigues(
                rotation_vector
            )


            sy = np.sqrt(
                rotation_matrix[0, 0] ** 2 +
                rotation_matrix[1, 0] ** 2
            )


            pitch = np.degrees(
                np.arctan2(
                    rotation_matrix[2, 1],
                    rotation_matrix[2, 2]
                )
            )


            yaw = np.degrees(
                np.arctan2(
                    -rotation_matrix[2, 0],
                    sy
                )
            )


            roll = np.degrees(
                np.arctan2(
                    rotation_matrix[1, 0],
                    rotation_matrix[0, 0]
                )
            )


            # =================================
            # ADD TO SMOOTHING BUFFER
            # =================================

            yaw_buffer.append(yaw)
            pitch_buffer.append(pitch)


            smooth_yaw = np.mean(
                yaw_buffer
            )

            smooth_pitch = np.mean(
                pitch_buffer
            )


            # =================================
            # CALIBRATION
            # =================================

            if neutral_yaw is None:

                cv2.putText(
                    frame,
                    "LOOK STRAIGHT + PRESS C",
                    (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

            else:

                # ---------------------------------
                # CALCULATE DIFFERENCE
                # ---------------------------------

                yaw_difference = angle_difference(
                    smooth_yaw,
                    neutral_yaw
                )

                pitch_difference = (
                    smooth_pitch - neutral_pitch
                )


                # =================================
                # DETERMINE DIRECTION
                # =================================

                # First check vertical movement

                if pitch_difference < -PITCH_THRESHOLD:

                    direction = "UP"


                elif pitch_difference > PITCH_THRESHOLD:

                    direction = "DOWN"


                # Then horizontal movement

                elif yaw_difference > YAW_THRESHOLD:

                    direction = "LEFT"


                elif yaw_difference < -YAW_THRESHOLD:

                    direction = "RIGHT"


                else:

                    direction = "FORWARD"


                # =================================
                # DISPLAY
                # =================================

                cv2.putText(
                    frame,
                    f"Yaw: {smooth_yaw:.1f}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )


                cv2.putText(
                    frame,
                    f"Pitch: {smooth_pitch:.1f}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )


                cv2.putText(
                    frame,
                    f"Yaw Diff: {yaw_difference:.1f}",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )


                cv2.putText(
                    frame,
                    f"Pitch Diff: {pitch_difference:.1f}",
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )


                cv2.putText(
                    frame,
                    f"HEAD: {direction}",
                    (20, 195),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 255),
                    2
                )


                # =================================
                # DRAW LANDMARKS
                # =================================

                for point in image_points:

                    x = int(point[0])
                    y = int(point[1])

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (255, 0, 0),
                        -1
                    )


    else:

        cv2.putText(
            frame,
            "NO FACE",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2
        )


    # ========================================
    # SHOW
    # ========================================

    cv2.imshow(
        "M3.2 - Stable Head Pose",
        frame
    )


    key = cv2.waitKey(1) & 0xFF


    # ========================================
    # CALIBRATE
    # ========================================

    if key == ord("c"):

        if result.face_landmarks and success_pose:

            neutral_yaw = smooth_yaw
            neutral_pitch = smooth_pitch

            print()
            print("======================================")
            print("CALIBRATION COMPLETE")
            print("======================================")
            print(
                f"Neutral Yaw:   {neutral_yaw:.2f}"
            )
            print(
                f"Neutral Pitch: {neutral_pitch:.2f}"
            )
            print()


    # ========================================
    # RECALIBRATE
    # ========================================

    if key == ord("r"):

        neutral_yaw = None
        neutral_pitch = None

        yaw_buffer.clear()
        pitch_buffer.clear()

        print()
        print("Calibration reset.")
        print("Look straight and press C.")
        print()


    # ========================================
    # QUIT
    # ========================================

    if key == ord("q"):
        break


# ============================================
# CLEANUP
# ============================================

cap.release()
cv2.destroyAllWindows()
landmarker.close()

print("Head pose test closed.")