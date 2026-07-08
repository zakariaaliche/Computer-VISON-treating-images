"""
===================================================================
PARKING SYSTEM — SIFT License Plate Matching
===================================================================

YOUR FOLDER STRUCTURE:
    plates/             → authorized plates (the DATABASE / train images)
    license plates/     → what the camera sees at the gate (query images)

HOW IT WORKS:
    For each image in "license plates" (camera image at gate),
    we compare it against every image in "plates" (authorized database).
    If enough SIFT descriptors match → ACCESS GRANTED
    Otherwise → ACCESS DENIED
===================================================================
"""

import cv2
import numpy as np
from matplotlib import pyplot as plt
import os

# ==============================================================
# CONFIGURATION — edit these if your folder names are different
# ==============================================================
AUTHORIZED_PLATES_FOLDER = "plates"           # authorized plates database
CAMERA_PLATES_FOLDER     = "license plates"   # what the camera sees at gate
MATCH_THRESHOLD          = 10                 # minimum good matches to grant access
# (you can increase this number to be stricter, or lower it if you get no matches)

# ==============================================================
# HELPER FUNCTIONS
# ==============================================================

def compute_sift_descriptors(image_path):
    """
    Load an image and compute its SIFT keypoints and descriptors.
    Returns (keypoints, descriptors) or (None, None) if image can't be loaded.
    """
    img = cv2.imread(image_path, 0)  # load in grayscale
    if img is None:
        print(f"  [WARNING] Could not load image: {image_path}")
        return None, None

    sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(img, None)
    return kp, des


def count_good_matches(des_query, des_train, ratio=0.75):
    """
    Count how many good SIFT matches exist between two descriptor sets.
    Uses Lowe's ratio test to filter out bad/ambiguous matches.
    
    Returns the number of good matches (higher = more similar images).
    Returns 0 if matching is not possible.
    """
    if des_query is None or des_train is None:
        return 0
    if len(des_query) < 2 or len(des_train) < 2:
        return 0

    bf = cv2.BFMatcher()
    try:
        matches = bf.knnMatch(des_query, des_train, k=2)
    except cv2.error:
        return 0

    good = []
    for m, n in matches:
        if m.distance < ratio * n.distance:  # Lowe's ratio test
            good.append(m)

    return len(good)


def visualize_match(query_path, best_match_path, score):
    """
    Draw and save a visualization showing the matches between
    the query plate and the best matching authorized plate.
    """
    img_q = cv2.imread(query_path, 0)
    img_t = cv2.imread(best_match_path, 0)

    sift = cv2.SIFT_create()
    kp_q, des_q = sift.detectAndCompute(img_q, None)
    kp_t, des_t = sift.detectAndCompute(img_t, None)

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des_q, des_t, k=2)
    good = [[m] for m, n in matches if m.distance < 0.75 * n.distance]

    result_img = cv2.drawMatchesKnn(
        img_q, kp_q, img_t, kp_t, good, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    query_name = os.path.basename(query_path)
    match_name = os.path.basename(best_match_path)

    plt.figure(figsize=(14, 5))
    plt.imshow(result_img)
    plt.title(f'Query: {query_name}  ↔  Best Match: {match_name}  |  Score: {score} good matches')
    plt.axis('off')
    plt.tight_layout()

    save_name = f"result_{query_name}.jpg"
    plt.savefig(save_name, dpi=150)
    plt.show()
    print(f"  Visualization saved as: {save_name}")


# ==============================================================
# MAIN SYSTEM
# ==============================================================

def run_parking_system():
    print("=" * 65)
    print("   PARKING ACCESS CONTROL SYSTEM — SIFT Plate Matching")
    print("=" * 65)

    # --- Check folders exist ---
    if not os.path.isdir(AUTHORIZED_PLATES_FOLDER):
        print(f"\n[ERROR] Authorized plates folder not found: '{AUTHORIZED_PLATES_FOLDER}'")
        print("Make sure your 'plates' folder is in the same directory as this script.")
        return

    if not os.path.isdir(CAMERA_PLATES_FOLDER):
        print(f"\n[ERROR] Camera plates folder not found: '{CAMERA_PLATES_FOLDER}'")
        print("Make sure your 'license plates' folder is in the same directory as this script.")
        return

    # --- Load all authorized plates from database ---
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp')

    authorized_images = [
        os.path.join(AUTHORIZED_PLATES_FOLDER, f)
        for f in os.listdir(AUTHORIZED_PLATES_FOLDER)
        if f.lower().endswith(supported_formats)
    ]

    camera_images = [
        os.path.join(CAMERA_PLATES_FOLDER, f)
        for f in os.listdir(CAMERA_PLATES_FOLDER)
        if f.lower().endswith(supported_formats)
    ]

    print(f"\nAuthorized plates in database : {len(authorized_images)}")
    for p in authorized_images:
        print(f"   - {os.path.basename(p)}")

    print(f"\nCamera images to check        : {len(camera_images)}")
    for p in camera_images:
        print(f"   - {os.path.basename(p)}")

    # --- Pre-compute SIFT descriptors for all authorized plates ---
    print("\nComputing SIFT descriptors for authorized plates database...")
    authorized_descriptors = {}
    for auth_path in authorized_images:
        kp, des = compute_sift_descriptors(auth_path)
        authorized_descriptors[auth_path] = (kp, des)
        name = os.path.basename(auth_path)
        status = f"{len(kp)} keypoints" if kp else "FAILED"
        print(f"   {name}: {status}")

    # --- Now process each camera image ---
    print("\n" + "=" * 65)
    print("   CHECKING VEHICLES AT THE GATE")
    print("=" * 65)

    for query_path in camera_images:
        query_name = os.path.basename(query_path)
        print(f"\n>>> Vehicle at gate: {query_name}")

        kp_q, des_q = compute_sift_descriptors(query_path)
        if des_q is None:
            print("    Could not process this image. Skipping.")
            continue

        print(f"    Keypoints detected: {len(kp_q)}")

        # Compare against every authorized plate
        best_score = 0
        best_match_path = None

        for auth_path, (kp_t, des_t) in authorized_descriptors.items():
            score = count_good_matches(des_q, des_t)
            auth_name = os.path.basename(auth_path)
            print(f"    vs {auth_name}: {score} good matches")

            if score > best_score:
                best_score = score
                best_match_path = auth_path

        # --- Decision ---
        print(f"\n    Best match : {os.path.basename(best_match_path) if best_match_path else 'None'}")
        print(f"    Score      : {best_score} good matches (threshold = {MATCH_THRESHOLD})")

        if best_score >= MATCH_THRESHOLD:
            print(f"    ACCESS GRANTED — Matched with: {os.path.basename(best_match_path)}")
            # Show visualization
            visualize_match(query_path, best_match_path, best_score)
        else:
            print(f"     ACCESS DENIED — No authorized plate matched.")

    print("\n" + "=" * 65)
    print("   Done. Check the result_*.jpg files for visualizations.")
    print("=" * 65)


# Run the system
if __name__ == "__main__":
    run_parking_system()