import time
import cv2
import numpy as np
import insightface

# ============================================
# LOAD STORED EMBEDDING
# ============================================

KNOWN_EMBEDDING = np.load("models/vijay_embedding.npy")

# Threshold (we'll tune later)
SIMILARITY_THRESHOLD = 0.60

# Attendance timing
REQUIRED_SECONDS = 3

attendance_marked = False
first_seen_time = None

# ============================================
# LOAD INSIGHTFACE
# ============================================

print("Loading InsightFace...")

app = insightface.app.FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

app.prepare(ctx_id=0, det_size=(640, 640))

print("Camera starting...")

# ============================================
# START CAMERA
# ============================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam.")
    exit()

# ============================================
# MAIN LOOP
# ============================================

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    faces = app.get(frame)

    status = "NO FACE"
    similarity_text = "--"

    if len(faces) == 1:

        face = faces[0]

        embedding = face.embedding
        embedding = embedding / np.linalg.norm(embedding)

        similarity = np.dot(embedding, KNOWN_EMBEDDING)
        similarity_text = f"{similarity:.2f}"

        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox

        if similarity >= SIMILARITY_THRESHOLD:

            status = "VIJAY"

            if first_seen_time is None:
                first_seen_time = time.time()

            elapsed = time.time() - first_seen_time

            if elapsed >= REQUIRED_SECONDS:
                attendance_marked = True

            color = (0, 255, 0)

        else:

            status = "UNKNOWN"
            first_seen_time = None
            color = (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            frame,
            status,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )

    else:
        first_seen_time = None

    # Attendance display
    attendance_text = "PRESENT" if attendance_marked else "NOT MARKED"

    cv2.putText(
        frame,
        f"Similarity: {similarity_text}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        f"Attendance: {attendance_text}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )

    cv2.imshow("AI Attendance - Vijay Prototype", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()