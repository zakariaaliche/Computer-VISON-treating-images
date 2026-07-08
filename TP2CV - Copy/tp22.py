"""
TP2 - Exercice 2 : Image Panoramique (stitch.py)
=================================================
Prof. Slimane Larabi, USTHB

Réalise une image panoramique à partir de deux images ou une séquence.

Usage :
  python tp_exercice2.py gauche.jpg droite.jpg
  python tp_exercice2.py img1.jpg img2.jpg img3.jpg img4.jpg
"""

import cv2
import numpy as np
import sys


# ────────────────────────────────────────────────────────────────────────────────
# Détection de points clés + mise en correspondance
# ────────────────────────────────────────────────────────────────────────────────

def detecter_correspondances(img1, img2, ratio=0.75):
    """
    Détecte les points clés (SIFT ou ORB) dans les deux images
    et retourne les paires de points correspondants.
    """
    # Essai avec SIFT (meilleure précision), sinon ORB
    try:
        detecteur = cv2.SIFT_create(nfeatures=3000)
        FLANN_INDEX_KDTREE = 1
        index_params  = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
        print("[INFO] Détecteur : SIFT + FLANN")
    except AttributeError:
        detecteur = cv2.ORB_create(nfeatures=3000)
        matcher   = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        print("[INFO] SIFT indisponible → ORB + BFMatcher")

    # Conversion en niveaux de gris
    gris1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gris2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Détection + description
    kp1, des1 = detecteur.detectAndCompute(gris1, None)
    kp2, des2 = detecteur.detectAndCompute(gris2, None)

    print(f"[INFO] Points clés : img1={len(kp1)}, img2={len(kp2)}")

    if des1 is None or des2 is None:
        return None, None, []

    # Conversion float32 pour FLANN
    des1 = des1.astype(np.float32)
    des2 = des2.astype(np.float32)

    # kNN matching (k=2) + test du ratio de Lowe
    matches_bruts = matcher.knnMatch(des1, des2, k=2)
    bons_matches  = []
    for paire in matches_bruts:
        if len(paire) == 2:
            m, n = paire
            if m.distance < ratio * n.distance:
                bons_matches.append(m)

    print(f"[INFO] Bons matches retenus : {len(bons_matches)}")
    return kp1, kp2, bons_matches


# ────────────────────────────────────────────────────────────────────────────────
# Assemblage de deux images
# ────────────────────────────────────────────────────────────────────────────────

def assembler_paire(img_gauche, img_droite, min_matches=10):
    """
    Assemble img_droite sur img_gauche par homographie.
    Retourne le panorama ou None si échec.
    """
    kp1, kp2, bons = detecter_correspondances(img_gauche, img_droite)

    if len(bons) < min_matches:
        print(f"[ERREUR] Pas assez de correspondances : {len(bons)} < {min_matches}")
        print("         Essayez des images avec plus de recouvrement.")
        return None

    # Points source (img_droite) et destination (img_gauche)
    pts_src = np.float32([kp2[m.trainIdx].pt  for m in bons]).reshape(-1,1,2)
    pts_dst = np.float32([kp1[m.queryIdx].pt  for m in bons]).reshape(-1,1,2)

    # Calcul de l'homographie avec RANSAC
    H, mask = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, 5.0)
    inliers = int(mask.sum()) if mask is not None else 0
    print(f"[INFO] Homographie calculée | Inliers RANSAC : {inliers}")

    # ── Calcul de la boîte englobante ─────────────────────────────────────────
    h1, w1 = img_gauche.shape[:2]
    h2, w2 = img_droite.shape[:2]

    # Coins de img_droite transformés dans le repère de img_gauche
    coins_droite = np.float32([
        [0,    0   ],
        [w2,   0   ],
        [w2,   h2  ],
        [0,    h2  ]
    ]).reshape(-1, 1, 2)
    coins_transformes = cv2.perspectiveTransform(coins_droite, H)

    # Tous les coins (gauche + droite transformée)
    tous_coins = np.concatenate([
        np.float32([[0,0],[w1,0],[w1,h1],[0,h1]]).reshape(-1,1,2),
        coins_transformes
    ], axis=0)

    x_min, y_min = np.int32(tous_coins.min(axis=0).ravel())
    x_max, y_max = np.int32(tous_coins.max(axis=0).ravel())

    # Translation pour rester dans les coordonnées positives
    tx, ty = -x_min, -y_min
    T = np.array([
        [1, 0, tx],
        [0, 1, ty],
        [0, 0, 1 ]
    ], dtype=np.float64)

    largeur_sortie  = x_max - x_min
    hauteur_sortie  = y_max - y_min

    # ── Warp de img_droite ───────────────────────────────────────────────────
    panorama = cv2.warpPerspective(img_droite, T @ H,
                                   (largeur_sortie, hauteur_sortie))

    # ── Placement de img_gauche ──────────────────────────────────────────────
    panorama[ty:ty+h1, tx:tx+w1] = img_gauche

    return panorama


# ────────────────────────────────────────────────────────────────────────────────
# Recadrage des bords noirs
# ────────────────────────────────────────────────────────────────────────────────

def recadrer(img):
    """Supprime les bords noirs introduits par le warp."""
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, seuil = cv2.threshold(gris, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(seuil, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return img[y:y+h, x:x+w]


# ────────────────────────────────────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 3:
        print("Usage : python tp_exercice2.py image1.jpg image2.jpg [image3.jpg ...]")
        sys.exit(1)

    chemins = sys.argv[1:]
    images  = []

    for chemin in chemins:
        img = cv2.imread(chemin)
        if img is None:
            print(f"[ERREUR] Impossible de charger : {chemin}")
            sys.exit(1)
        images.append(img)
        print(f"[INFO] Chargé : {chemin}  ({img.shape[1]}x{img.shape[0]})")

    print(f"\n[INFO] {len(images)} image(s) à assembler.\n")

    # Assemblage séquentiel : panorama = assemble(panorama, image_suivante)
    panorama = images[0]
    for i in range(1, len(images)):
        print(f"\n── Assemblage image {i+1}/{len(images)} ──")
        resultat = assembler_paire(panorama, images[i])
        if resultat is None:
            print(f"[ERREUR] Échec à l'image {i+1}. Arrêt.")
            break
        panorama = resultat
        print(f"[INFO] Panorama intermédiaire : {panorama.shape[1]}x{panorama.shape[0]}")

    panorama = recadrer(panorama)
    print(f"\n[INFO] Panorama final : {panorama.shape[1]}x{panorama.shape[0]}")

    cv2.imshow("Panorama Final", panorama)
    cv2.imwrite("stitch_result.jpg", panorama)
    print("[INFO] Sauvegardé : stitch_result.jpg")
    print("[INFO] Appuyez sur une touche pour fermer.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()