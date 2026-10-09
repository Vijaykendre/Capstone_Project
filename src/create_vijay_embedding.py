import os
import cv2
import numpy as np
import insightface


# ============================================
# SETTINGS
# ============================================

DATASET_PATH = "dataset/vijay"
OUTPUT_PATH = "models/vijay_embedding.npy"


# ============================================
# LOAD INSIGHTFACE MODEL
# ============================================

print("Loading InsightFace model...")

face_app = insightface.app.FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

face_app.prepare(
    ctx_id=0,
    det_size=(640, 640)
)

print("InsightFace loaded.")


# ============================================
# FIND IMAGES
# ============================================

image_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".JPG",
    ".JPEG",
    ".PNG"
)

image_files = [
    f for f in os.listdir(DATASET_PATH)
    if f.endswith(image_extensions)
]

print(f"\nFound {len(image_files)} images.")


if len(image_files) == 0:
    print("ERROR: No images found.")
    exit()


# ============================================
# EXTRACT FACE EMBEDDINGS
# ============================================

embeddings = []

successful = 0
failed = 0

for filename in image_files:

    image_path = os.path.join(
        DATASET_PATH,
        filename
    )

    image = cv2.imread(image_path)

    if image is None:
        print(f"[ERROR] Could not read: {filename}")
        failed += 1
        continue

    faces = face_app.get(image)

    # We expect exactly one face
    if len(faces) == 0:

        print(f"[NO FACE] {filename}")
        failed += 1
        continue

    if len(faces) > 1:

        print(f"[MULTIPLE FACES] {filename}")
        failed += 1
        continue

    face = faces[0]

    embedding = face.embedding

    # Normalize embedding
    embedding = embedding / np.linalg.norm(embedding)

    embeddings.append(embedding)

    successful += 1

    print(f"[OK] {filename}")


# ============================================
# CHECK RESULTS
# ============================================

print("\n================================")
print("Embedding Generation Complete")
print("================================")

print(f"Total images: {len(image_files)}")
print(f"Successful:   {successful}")
print(f"Failed:       {failed}")


if successful == 0:

    print("\nERROR: No valid face embeddings generated.")
    exit()


# ============================================
# CREATE AVERAGE EMBEDDING
# ============================================

embeddings = np.array(embeddings)

mean_embedding = np.mean(
    embeddings,
    axis=0
)

# Normalize again
mean_embedding = mean_embedding / np.linalg.norm(
    mean_embedding
)


# ============================================
# SAVE
# ============================================

os.makedirs(
    "models",
    exist_ok=True
)

np.save(
    OUTPUT_PATH,
    mean_embedding
)


print("\nVijay embedding saved successfully!")

print(f"Location:")
print(OUTPUT_PATH)

print(f"\nEmbedding shape:")
print(mean_embedding.shape)