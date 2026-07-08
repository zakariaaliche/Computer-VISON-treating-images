#!/usr/bin/env python

import cv2
import numpy as np
import glob
import os

# ----------------------------
# Paramètres damier
# ----------------------------

nx = 9
ny = 6
CHECKERBOARD = (nx, ny)

criteria = (cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001)

# ----------------------------
# Stockage des points
# ----------------------------

objpoints = []
imgpoints = []

# ----------------------------
# Coordonnées 3D damier
# ----------------------------

objp = np.zeros((nx*ny,3), np.float32)
objp[:,:2] = np.mgrid[0:nx,0:ny].T.reshape(-1,2)

# ----------------------------
# Charger images
# (dans la même route)
# ----------------------------

images = glob.glob("*.png") + glob.glob("*.jpg")

print("Images trouvées :", len(images))

# ----------------------------
# Lecture des images
# ----------------------------

for fname in images:

    print("Lecture :", fname)

    img = cv2.imread(fname)

    if img is None:
        continue

    # resize image
    img = cv2.resize(img, None, fx=0.6, fy=0.6)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    if ret:

        objpoints.append(objp)

        corners2 = cv2.cornerSubPix(
            gray,
            corners,
            (11,11),
            (-1,-1),
            criteria
        )

        imgpoints.append(corners2)

        img = cv2.drawChessboardCorners(
            img,
            CHECKERBOARD,
            corners2,
            ret
        )

    cv2.imshow("Detection Damier", img)
    cv2.waitKey(500)

cv2.destroyAllWindows()

# ----------------------------
# Calibration
# ----------------------------

ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    gray.shape[::-1],
    None,
    None
)

print("\nCamera matrix:\n", mtx)
print("\nDistortion:\n", dist)

# ----------------------------
# Sauvegarde paramètres
# ----------------------------

np.save("ret.npy", ret)
np.save("mtx.npy", mtx)
np.save("dist.npy", dist)
np.save("rvecs.npy", rvecs)
np.save("tvecs.npy", tvecs)

print("\nParamètres sauvegardés")

# ----------------------------
# Calcul erreur
# ----------------------------

total_error = 0

for i in range(len(objpoints)):

    imgpoints2, _ = cv2.projectPoints(
        objpoints[i],
        rvecs[i],
        tvecs[i],
        mtx,
        dist
    )

    error = cv2.norm(
        imgpoints[i],
        imgpoints2,
        cv2.NORM_L2
    ) / len(imgpoints2)

    total_error += error

print("\nErreur moyenne :", total_error / len(objpoints))

# ----------------------------
# Test correction distorsion
# ----------------------------

img = cv2.imread(images[0])
img = cv2.resize(img, None, fx=0.6, fy=0.6)

h, w = img.shape[:2]

newcameramtx, roi = cv2.getOptimalNewCameraMatrix(
    mtx,
    dist,
    (w,h),
    1,
    (w,h)
)

dst = cv2.undistort(img, mtx, dist, None, newcameramtx)

cv2.imshow("Original", img)
cv2.imshow("Undistorted", dst)

cv2.waitKey(0)
cv2.destroyAllWindows()

cv2.imwrite("result_undistorted.png", dst)

print("Image corrigée sauvegardée")