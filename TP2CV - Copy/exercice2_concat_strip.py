"""
TP2 CV - Exercice 2 (variante) : images une après l'autre
=========================================================
Construit une grande image en mettant les images les unes à côté des autres
horizontalement, sans homographie (juste concaténation).

Usage :
  python exercice2_concat_strip.py image0.jpg image1.jpg image2.jpg
"""

import cv2
import numpy as np
import sys


def main():
    if len(sys.argv) < 3:
        print("Usage : python exercice2_concat_strip.py img1.jpg img2.jpg [img3.jpg ...]")
        sys.exit(1)

    chemins = sys.argv[1:]
    images = []
    heights = []

    for chemin in chemins:
        img = cv2.imread(chemin)
        if img is None:
            print(f"[ERREUR] Impossible de charger : {chemin}")
            sys.exit(1)
        images.append(img)
        heights.append(img.shape[0])
        print(f"[INFO] Chargé : {chemin} ({img.shape[1]}x{img.shape[0]})")

    # On redimensionne toutes les images à la même hauteur (celle de la première)
    target_h = images[0].shape[0]
    resized = []
    total_width = 0
    for img in images:
        h, w = img.shape[:2]
        if h != target_h:
            scale = target_h / h
            new_w = int(w * scale)
            img = cv2.resize(img, (new_w, target_h))
        resized.append(img)
        total_width += img.shape[1]

    # Concaténation horizontale
    strip = np.zeros((target_h, total_width, 3), dtype=np.uint8)
    x = 0
    for img in resized:
        w = img.shape[1]
        strip[:, x : x + w] = img
        x += w

    cv2.imwrite("exercice2_strip.jpg", strip)
    print("[INFO] Bande d'images sauvegardée : exercice2_strip.jpg")
    cv2.imshow("Images une après l'autre", strip)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

