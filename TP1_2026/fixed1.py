"""
===================================================================
PARKING SYSTEM — SIFT License Plate Matching (FIXED VERSION)
===================================================================

YOUR SETUP:
    plates/          → 6 cropped authorized license plates (DATABASE)
    license plates/  → full car images from the gate camera (QUERY)

THE PROBLEM WITH THE OLD CODE:
    The old code compared the full car image against cropped plates directly.
    This fails because the car image has TONS of keypoints from the car body,
    wheels, windows, background — not just the plate. SIFT got confused.

THE FIX:
    We use a smarter matching strategy:
    1. Use FLANN matcher (faster, more accurate for this case)
    2. Use homography (geometric verification) to confirm the plate
       is actually found in a consistent region of the car image
    3. Lower ratio threshold for small object in big image
    4. Show HOW MANY of the 6 plates match each car

ALL CARS ARE AUTHORIZED — so we expect every car to match one of the 6 plates.
===================================================================
"""

import cv2
import numpy as np
from matplotlib import pyplot as plt
import os

# ==============================================================
# CONFIGURATION
# ==============================================================
AUTHORIZED_PLATES_FOLDER = "plates"          # 6 cropped authorized plates
CAMERA_PLATES_FOLDER     = "license plates"  # full car images from gate camera
MIN_MATCH_COUNT          = 8                 # minimum good matches to confirm a plate found
RATIO_THRESHOLD          = 0.7               # Lowe ratio (lower = stricter)

# ==============================================================
# FUNCTION 1: Compute SIFT descriptors for an image
# ==============================================================
def compute_sift(image_path):
    """
    Loads image in grayscale and computes SIFT keypoints + descriptors.
    Returns (image, keypoints, descriptors) or (None, None, None) on failure.
    """
    img = cv2.imread(image_path, 0)  # 0 = grayscale
    if img is None:
        print(f"  [WARNING] Cannot load: {image_path}")
        return None, None, None

    sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(img, None)

    if des is None or len(kp) == 0:
        print(f"  [WARNING] No keypoints found in: {image_path}")
        return img, [], None

    print(f"  {os.path.basename(image_path)}: {len(kp)} keypoints detected")
    return img, kp, des


# ==============================================================
# FUNCTION 2: Match a small query (plate) inside a large train (car image)
# This is the KEY function — finding a small object inside a big image
# ==============================================================
def match_plate_in_car(des_plate, des_car, kp_plate, kp_car, ratio=0.7):
    """
    Matches descriptors from a cropped plate (small) against a full car image (big).
    
    Uses FLANN matcher which is better than BruteForce for large descriptor sets.
    Applies Lowe's ratio test.
    Uses Homography to geometrically verify the match (not just descriptor similarity).
    
    Returns:
        good_matches  : list of good matches after ratio test
        verified      : True if homography confirms a real spatial match
        num_inliers   : number of geometrically verified matching points
    """
    if des_plate is None or des_car is None:
        return [], False, 0
    if len(des_plate) < 4 or len(des_car) < 4:
        return [], False, 0

    # FLANN parameters for SIFT (float descriptors)
    FLANN_INDEX_KDTREE = 1
    index_params  = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    try:
        matches = flann.knnMatch(des_plate, des_car, k=2)
    except cv2.error as e:
        return [], False, 0

    # Apply Lowe's ratio test
    good = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < ratio * n.distance:
                good.append(m)

    # If not enough good matches, skip homography
    if len(good) < MIN_MATCH_COUNT:
        return good, False, 0

    # HOMOGRAPHY VERIFICATION
    # Even if descriptors match, we verify that the matched points form
    # a consistent geometric transformation (rectangle-like region).
    # This eliminates false matches that happen to have similar descriptors.
    src_pts = np.float32([kp_plate[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_car[m.trainIdx].pt   for m in good]).reshape(-1, 1, 2)

    M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if mask is None:
        return good, False, 0

    # Count inliers (points that fit the geometric model)
    num_inliers = int(mask.sum())
    verified = num_inliers >= 4  # at least 4 geometrically consistent points

    return good, verified, num_inliers


# ==============================================================
# FUNCTION 3: Draw the match visualization
# Shows the car image with the detected plate region highlighted
# ==============================================================
def visualize_result(car_path, plate_path, good_matches, kp_car, kp_plate,
                     num_inliers, score, granted):
    """
    Creates a side-by-side visualization:
    Left  = cropped authorized plate
    Right = full car image
    Lines = matched keypoints between them
    """
    img_car   = cv2.imread(car_path,   0)
    img_plate = cv2.imread(plate_path, 0)

    sift = cv2.SIFT_create()

    # Recompute for drawing (we need fresh keypoints tied to these images)
    kp_p, des_p = sift.detectAndCompute(img_plate, None)
    kp_c, des_c = sift.detectAndCompute(img_car,   None)

    FLANN_INDEX_KDTREE = 1
    index_params  = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des_p, des_c, k=2)
    good = [[m] for m, n in matches
            if len([m, n]) == 2 and m.distance < RATIO_THRESHOLD * n.distance]

    result_img = cv2.drawMatchesKnn(
        img_plate, kp_p,
        img_car,   kp_c,
        good, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    car_name   = os.path.basename(car_path)
    plate_name = os.path.basename(plate_path)
    decision   = "ACCESS GRANTED ✅" if granted else "ACCESS DENIED ❌"

    plt.figure(figsize=(16, 6))
    plt.imshow(result_img, cmap='gray')
    plt.title(
        f'{decision}\n'
        f'Car: {car_name}  |  Matched plate: {plate_name}\n'
        f'Good matches: {score}  |  Verified inliers: {num_inliers}',
        fontsize=11
    )
    plt.axis('off')
    plt.tight_layout()

    save_name = f"result_{car_name}.jpg"
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"    Visualization saved: {save_name}")


# ==============================================================
# MAIN PARKING SYSTEM
# ==============================================================
def run_parking_system():

    print("=" * 65)
    print("   PARKING ACCESS CONTROL SYSTEM — SIFT")
    print("   Small plate (query) searched inside full car image (train)")
    print("=" * 65)

    # --- Check folders ---
    if not os.path.isdir(AUTHORIZED_PLATES_FOLDER):
        print(f"\n[ERROR] Folder not found: '{AUTHORIZED_PLATES_FOLDER}'")
        print("Put your 6 authorized plates in a folder called 'plates'")
        return

    if not os.path.isdir(CAMERA_PLATES_FOLDER):
        print(f"\n[ERROR] Folder not found: '{CAMERA_PLATES_FOLDER}'")
        print("Put your gate camera images in a folder called 'license plates'")
        return

    # --- Get image lists ---
    supported = ('.jpg', '.jpeg', '.png', '.bmp')

    plate_paths = [
        os.path.join(AUTHORIZED_PLATES_FOLDER, f)
        for f in sorted(os.listdir(AUTHORIZED_PLATES_FOLDER))
        if f.lower().endswith(supported)
    ]

    car_paths = [
        os.path.join(CAMERA_PLATES_FOLDER, f)
        for f in sorted(os.listdir(CAMERA_PLATES_FOLDER))
        if f.lower().endswith(supported)
    ]

    print(f"\n📁 Authorized plates database ({len(plate_paths)} plates):")
    for p in plate_paths:
        print(f"   - {os.path.basename(p)}")

    print(f"\n📷 Gate camera images ({len(car_paths)} cars):")
    for c in car_paths:
        print(f"   - {os.path.basename(c)}")

    # -------------------------------------------------------
    # PRE-COMPUTE: SIFT descriptors for all 6 authorized plates
    # We do this ONCE, not repeatedly for every car
    # -------------------------------------------------------
    print("\n--- Computing SIFT for authorized plates database ---")
    plate_data = {}  # dict: path -> (img, kp, des)
    for pp in plate_paths:
        img, kp, des = compute_sift(pp)
        plate_data[pp] = (img, kp, des)

    # -------------------------------------------------------
    # MAIN LOOP: For each car at the gate, search all 6 plates
    # -------------------------------------------------------
    print("\n" + "=" * 65)
    print("   GATE CHECK — Searching each car for authorized plate")
    print("=" * 65)

    summary = []  # store results for final summary table

    for car_path in car_paths:
        car_name = os.path.basename(car_path)
        print(f"\n>>> CAR: {car_name}")

        img_car, kp_car, des_car = compute_sift(car_path)
        if des_car is None:
            print("    Cannot process this car image. Skipping.")
            summary.append((car_name, "ERROR", 0, 0, False))
            continue

        # Compare this car against all 6 authorized plates
        best_score     = 0
        best_inliers   = 0
        best_plate     = None
        best_verified  = False
        best_good      = []

        for plate_path, (img_plate, kp_plate, des_plate) in plate_data.items():
            plate_name = os.path.basename(plate_path)

            good, verified, num_inliers = match_plate_in_car(
                des_plate, des_car,
                kp_plate,  kp_car
            )

            score = len(good)
            print(f"    vs {plate_name}: {score} matches | "
                  f"inliers: {num_inliers} | "
                  f"verified: {'YES' if verified else 'NO'}")

            # We prioritize: verified first, then inlier count, then raw score
            if verified and num_inliers > best_inliers:
                best_score    = score
                best_inliers  = num_inliers
                best_plate    = plate_path
                best_verified = verified
                best_good     = good

            elif not best_verified and score > best_score:
                # Fallback if nothing verified yet
                best_score    = score
                best_inliers  = num_inliers
                best_plate    = plate_path
                best_verified = verified
                best_good     = good

        # --- Decision ---
        print(f"\n    Best match   : {os.path.basename(best_plate) if best_plate else 'None'}")
        print(f"    Good matches : {best_score}")
        print(f"    Inliers      : {best_inliers}")
        print(f"    Verified     : {'YES' if best_verified else 'NO'}")

        # Grant access if either:
        # 1. Homography verified (most reliable), OR
        # 2. Raw score is high enough (fallback)
        granted = best_verified or (best_score >= MIN_MATCH_COUNT)

        if granted:
            plate_label = os.path.basename(best_plate) if best_plate else "unknown"
            print(f"    ✅ ACCESS GRANTED — Plate identified: {plate_label}")
        else:
            print(f"    ❌ ACCESS DENIED — Plate not recognized")

        # Save visualization for this car
        if best_plate:
            visualize_result(
                car_path, best_plate, best_good,
                kp_car, kp_plate,
                best_inliers, best_score, granted
            )

        summary.append((
            car_name,
            os.path.basename(best_plate) if best_plate else "None",
            best_score,
            best_inliers,
            granted
        ))

    # -------------------------------------------------------
    # FINAL SUMMARY TABLE
    # -------------------------------------------------------
    print("\n" + "=" * 65)
    print("   FINAL SUMMARY")
    print("=" * 65)
    print(f"{'Car':<30} {'Matched Plate':<20} {'Score':>6} {'Inliers':>8} {'Decision'}")
    print("-" * 65)
    for car_name, plate_name, score, inliers, granted in summary:
        decision = " GRANTED" if granted else " DENIED"
        print(f"{car_name:<30} {plate_name:<20} {score:>6} {inliers:>8} {decision}")
    print("=" * 65)


if __name__ == "__main__":
    run_parking_system() 