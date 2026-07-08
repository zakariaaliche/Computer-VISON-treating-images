"""
TP2 CV - Placement de logo par homographie
==========================================
Place une image logo (par ex. kid.png) dans une zone choisie
à la souris sur une image de livre (par ex. book1.jpg).

Usage :
  python logo_in_book.py               # logo=kid.png, livre=book1.jpg
  python logo_in_book.py logo.png book1.jpg
"""

import cv2
import numpy as np
import sys


pts_dst = np.empty((0, 2), dtype=np.int32)
im_temp = None


def mouse_handler(event, x, y, flags, param):
    global im_temp, pts_dst

    if event == cv2.EVENT_LBUTTONDOWN and len(pts_dst) < 4:
        pts_dst = np.append(pts_dst, [(x, y)], axis=0)
        cv2.circle(im_temp, (x, y), 4, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Destination - cliquez 4 coins (HG, HD, BD, BG)", im_temp)
        if len(pts_dst) == 4:
            cv2.polylines(im_temp, [pts_dst.astype(np.int32)], True, (0, 255, 0), 2)
            cv2.imshow("Destination - cliquez 4 coins (HG, HD, BD, BG)", im_temp)


def main():
    global im_temp, pts_dst

    # Choix des fichiers : logo + fond (livre)
    if len(sys.argv) >= 3:
        logo_path = sys.argv[1]
        book_path = sys.argv[2]
    else:
        logo_path = "kid.png"
        book_path = "book1.jpg"

    im_logo = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
    if im_logo is None:
        print(f"[ERREUR] Impossible de charger le logo : {logo_path}")
        sys.exit(1)

    im_book = cv2.imread(book_path)
    if im_book is None:
        print(f"[ERREUR] Impossible de charger l'image de fond : {book_path}")
        sys.exit(1)

    print(f"[INFO] Logo   : {logo_path}  ({im_logo.shape[1]}x{im_logo.shape[0]})")
    print(f"[INFO] Livre  : {book_path}  ({im_book.shape[1]}x{im_book.shape[0]})")

    # Si le logo est RGBA, on ignore l'alpha ici (on pourrait l'utiliser comme masque)
    if im_logo.shape[2] == 4:
        im_logo = cv2.cvtColor(im_logo, cv2.COLOR_BGRA2BGR)

    h_logo, w_logo = im_logo.shape[:2]
    pts_src = np.array(
        [
            [0, 0],
            [w_logo - 1, 0],
            [w_logo - 1, h_logo - 1],
            [0, h_logo - 1],
        ],
        dtype=np.float32,
    )

    im_temp = im_book.copy()
    pts_dst = np.empty((0, 2), dtype=np.int32)

    cv2.namedWindow("Destination - cliquez 4 coins (HG, HD, BD, BG)", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Destination - cliquez 4 coins (HG, HD, BD, BG)", mouse_handler)
    cv2.imshow("Destination - cliquez 4 coins (HG, HD, BD, BG)", im_temp)
    print("Cliquez 4 points sur le livre dans l'ordre : Haut-Gauche, Haut-Droit, Bas-Droit, Bas-Gauche.")
    print("Ces 4 points définiront la zone où le logo sera placé.")
    print("Après les 4 clics, appuyez sur une touche pour continuer.")
    cv2.waitKey(0)

    if len(pts_dst) != 4:
        print("[ERREUR] Il faut exactement 4 points. Relancez le programme.")
        cv2.destroyAllWindows()
        sys.exit(1)

    pts_dst_f = pts_dst.astype(np.float32).reshape(4, 1, 2)
    pts_src_f = pts_src.reshape(4, 1, 2)

    H, status = cv2.findHomography(pts_src_f, pts_dst_f, cv2.RANSAC)
    if H is None:
        print("[ERREUR] Impossible de calculer l'homographie.")
        cv2.destroyAllWindows()
        sys.exit(1)

    h_book, w_book = im_book.shape[:2]
    warped_logo = cv2.warpPerspective(im_logo, H, (w_book, h_book))

    # Création d'un masque pour la zone du logo
    mask = np.zeros((h_book, w_book), dtype=np.uint8)
    cv2.fillConvexPoly(mask, pts_dst.astype(np.int32), 255, cv2.LINE_AA)

    # On efface la zone dans le livre, puis on ajoute le logo
    im_book_bg = im_book.copy()
    im_book_bg[mask == 255] = 0
    im_result = im_book_bg + warped_logo

    cv2.imwrite("logo_in_book.png", im_result)
    print("[INFO] Résultat sauvegardé : logo_in_book.png")

    cv2.imshow("Logo placé dans le livre", im_result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

