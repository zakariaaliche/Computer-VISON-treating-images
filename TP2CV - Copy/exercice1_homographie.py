"""
TP2 CV - Exercice 1 : Homographie (rectification perspective)
=============================================================
Rectifie une zone plane : vous cliquez 4 points sur l'image (quadrilatère),
le programme calcule l'homographie et affiche la zone redressée en rectangle.

Usage :
  python exercice1_homographie.py [image.jpg]
  (par défaut : image0.jpg ou book1.jpg)
"""

import cv2
import numpy as np
import sys

# Points source sélectionnés par l'utilisateur (ordre : haut-gauche, haut-droit, bas-droit, bas-gauche)
pts_src = np.empty((0, 2), dtype=np.float32)
im_temp = None


def mouse_handler(event, x, y, flags, param):
    global im_temp, pts_src
    if event == cv2.EVENT_LBUTTONDOWN and len(pts_src) < 4:
        pts_src = np.append(pts_src, [[x, y]], axis=0)
        cv2.circle(im_temp, (x, y), 5, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Image - Cliquez 4 points (HG, HD, BD, BG)", im_temp)
        if len(pts_src) == 4:
            cv2.polylines(im_temp, [pts_src.astype(np.int32)], True, (0, 255, 0), 2)
            cv2.imshow("Image - Cliquez 4 points (HG, HD, BD, BG)", im_temp)


def main():
    global im_temp, pts_src

    # Charger l'image
    if len(sys.argv) >= 2:
        path = sys.argv[1]
    else:
        path = "image0.jpg"
    im_src = cv2.imread(path)
    if im_src is None:
        im_src = cv2.imread("book1.jpg")
    if im_src is None:
        print("Erreur : fournissez une image (ex: python exercice1_homographie.py image0.jpg)")
        sys.exit(1)

    # Taille du rectangle de destination (zone redressée)
    height, width = 400, 600
    pts_dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    im_temp = im_src.copy()
    pts_src = np.empty((0, 2), dtype=np.float32)

    cv2.namedWindow("Image - Cliquez 4 points (HG, HD, BD, BG)", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Image - Cliquez 4 points (HG, HD, BD, BG)", mouse_handler)
    cv2.imshow("Image - Cliquez 4 points (HG, HD, BD, BG)", im_temp)
    print("Cliquez 4 points dans l'ordre : Haut-Gauche, Haut-Droit, Bas-Droit, Bas-Gauche.")
    print("Puis appuyez sur une touche pour lancer la rectification.")
    cv2.waitKey(0)

    if len(pts_src) != 4:
        print("Il faut exactement 4 points. Relancez le programme.")
        cv2.destroyAllWindows()
        sys.exit(1)

    # Calcul de l'homographie et rectification
    H, status = cv2.findHomography(pts_src.reshape(4, 1, 2), pts_dst.reshape(4, 1, 2), cv2.RANSAC)
    if H is None:
        print("Erreur : impossible de calculer l'homographie.")
        cv2.destroyAllWindows()
        sys.exit(1)

    im_rectified = cv2.warpPerspective(im_src, H, (width, height))
    cv2.imwrite("exercice1_rectified.png", im_rectified)
    print("Résultat sauvegardé : exercice1_rectified.png")

    cv2.imshow("Zone rectifiée", im_rectified)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
