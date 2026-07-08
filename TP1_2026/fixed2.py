import cv2
import numpy as np
import os

# ==========================================================
# CONFIGURATION
# ==========================================================

TRAIN_FOLDER = "plates"
QUERY_FOLDER = "license plates"

MATCH_THRESHOLD = 15   # increase if false matches appear

sift = cv2.SIFT_create()

# ==========================================================
# SIFT COMPUTATION
# ==========================================================

def compute_sift(path):
    img = cv2.imread(path)

    if img is None:
        print("Cannot load:", path)
        return None, None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Gaussian blur (recommended in TP)
    gray = cv2.GaussianBlur(gray,(5,5),1)

    kp, des = sift.detectAndCompute(gray, None)

    return img, kp, des


# ==========================================================
# FLANN MATCH + RANSAC
# ==========================================================

def match_images(des1, des2, kp1, kp2):

    if des1 is None or des2 is None:
        return 0, []

    if len(des1) < 2 or len(des2) < 2:
        return 0, []

    # FLANN parameters
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)

    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)

    # Lowe ratio test
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 4:
        return 0, good

    # RANSAC
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if mask is None:
        return 0, good

    inliers = mask.ravel().sum()

    return inliers, good


# ==========================================================
# LOAD DATABASE
# ==========================================================

database = []

print("Loading authorized plates...\n")

for file in os.listdir(TRAIN_FOLDER):

    path = os.path.join(TRAIN_FOLDER, file)

    img, kp, des = compute_sift(path)

    if des is None:
        continue

    print(file, "-> keypoints:", len(kp))

    database.append({
        "name": file,
        "img": img,
        "kp": kp,
        "des": des
    })


# ==========================================================
# PROCESS QUERY IMAGES
# ==========================================================

print("\nProcessing query images...\n")

for file in os.listdir(QUERY_FOLDER):

    query_path = os.path.join(QUERY_FOLDER, file)

    query_img, kp_q, des_q = compute_sift(query_path)

    if des_q is None:
        continue

    print("=====================================")
    print("Vehicle:", file)
    print("Query keypoints:", len(kp_q))

    best_score = 0
    best_data = None
    best_good = None

    # Compare with database
    for data in database:

        score, good = match_images(des_q, data["des"], kp_q, data["kp"])

        print("   vs", data["name"], "-> inliers:", score)

        if score > best_score:
            best_score = score
            best_data = data
            best_good = good

    if best_data is None:
        print("No match found")
        continue

    print("\nBest match:", best_data["name"])
    print("Inliers:", best_score)

    # ======================================================
    # DECISION
    # ======================================================

    if best_score >= MATCH_THRESHOLD:
        print("ACCESS GRANTED")
    else:
        print("ACCESS DENIED")

    # ======================================================
    # VISUALIZATION
    # ======================================================

    result = cv2.drawMatches(
        query_img,
        kp_q,
        best_data["img"],
        best_data["kp"],
        best_good,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    cv2.imshow("Matching Result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("\nDone.")