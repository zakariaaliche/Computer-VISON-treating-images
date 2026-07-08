"""
TP2 Vision par Ordinateur
Panorama Stitching avec SIFT + Homography + RANSAC

Fonctions:
- Détection SIFT
- Affichage des points clés
- Matching des features
- Filtrage RANSAC
- Calcul Homography
- Warp perspective
- Stitching multi images
"""

import cv2
import numpy as np
import sys


# taille des fenêtres
WINDOW_W = 900
WINDOW_H = 500


def show(name, img):
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, WINDOW_W, WINDOW_H)
    cv2.imshow(name, img)


# ---------------------------------------------------------
# DETECTION + MATCHING
# ---------------------------------------------------------

def detect_matches(img1, img2):

    sift = cv2.SIFT_create(nfeatures=3000)

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    # afficher keypoints
    kp_img1 = cv2.drawKeypoints(img1, kp1, None)
    kp_img2 = cv2.drawKeypoints(img2, kp2, None)

    show("SIFT Keypoints Image1", kp_img1)
    show("SIFT Keypoints Image2", kp_img2)
    cv2.waitKey(0)

    # FLANN matcher
    matcher = cv2.FlannBasedMatcher(
        dict(algorithm=1, trees=5),
        dict(checks=50)
    )

    matches = matcher.knnMatch(des1, des2, k=2)

    good = []

    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    # afficher matches
    match_img = cv2.drawMatches(
        img1, kp1,
        img2, kp2,
        good[:50],
        None
    )

    show("Matches", match_img)
    cv2.waitKey(0)

    return kp1, kp2, good


# ---------------------------------------------------------
# STITCH DEUX IMAGES
# ---------------------------------------------------------

def stitch_pair(img1, img2):

    kp1, kp2, good = detect_matches(img1, img2)

    if len(good) < 10:
        print("Pas assez de correspondances")
        return None

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)

    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 4)

    inliers = mask.ravel().tolist()

    # afficher inliers
    inlier_img = cv2.drawMatches(
        img1, kp1,
        img2, kp2,
        good,
        None,
        matchesMask=inliers
    )

    show("RANSAC Inliers", inlier_img)
    cv2.waitKey(0)

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    corners_img2 = np.float32([
        [0,0],
        [w2,0],
        [w2,h2],
        [0,h2]
    ]).reshape(-1,1,2)

    corners_trans = cv2.perspectiveTransform(corners_img2, H)

    corners_img1 = np.float32([
        [0,0],
        [w1,0],
        [w1,h1],
        [0,h1]
    ]).reshape(-1,1,2)

    all_corners = np.concatenate((corners_img1, corners_trans), axis=0)

    xmin, ymin = np.int32(all_corners.min(axis=0).ravel())
    xmax, ymax = np.int32(all_corners.max(axis=0).ravel())

    tx = -xmin
    ty = -ymin

    T = np.array([
        [1,0,tx],
        [0,1,ty],
        [0,0,1]
    ])

    result = cv2.warpPerspective(
        img2,
        T @ H,
        (xmax-xmin, ymax-ymin)
    )

    result[ty:ty+h1, tx:tx+w1] = img1

    show("Warp Result", result)
    cv2.waitKey(0)

    return result


# ---------------------------------------------------------
# CROP PANORAMA
# ---------------------------------------------------------

def crop_panorama(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(gray,1,255,cv2.THRESH_BINARY)

    contours,_ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return img

    c = max(contours, key=cv2.contourArea)

    x,y,w,h = cv2.boundingRect(c)

    return img[y:y+h, x:x+w]


# ---------------------------------------------------------
# STITCH MULTI IMAGES
# ---------------------------------------------------------

def stitch(images):

    panorama = images[0]

    for i in range(1, len(images)):

        print("Assemblage image", i+1)

        panorama = stitch_pair(panorama, images[i])

        if panorama is None:
            return None

    panorama = crop_panorama(panorama)

    return panorama


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    if len(sys.argv) < 4:
        print("Usage:")
        print("python stitching_tp_final.py img1 img2 img3 img4")
        return

    paths = sys.argv[1:]

    images = []

    for p in paths:

        img = cv2.imread(p)

        if img is None:
            print("Impossible de charger", p)
            return

        # redimensionner pour stabilité
        img = cv2.resize(img, None, fx=0.6, fy=0.6)

        images.append(img)

    panorama = stitch(images)

    if panorama is None:
        print("Stitching échoué")
        return

    show("Panorama Final", panorama)

    cv2.imwrite("panorama_final.jpg", panorama)

    cv2.waitKey(0)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()