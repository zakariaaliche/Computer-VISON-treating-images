"""
TP2 CV - Stitching multi-images (3, 4 ou plus)
===============================================
Assemble 3, 4 ou plus d'images en un seul panorama.
Deux modes : manuel (SIFT/ORB + homographie séquentielle) ou OpenCV Stitcher.

Usage :
  python stitching_multi.py img1.jpg img2.jpg img3.jpg [img4.jpg ...]
  python stitching_multi.py image0.jpg image1.jpg image2.jpg image3.jpg
"""

import cv2
import numpy as np
import sys


# ---------- Mode manuel : détection + assemblage séquentiel ----------

def detecter_correspondances(img1, img2, ratio=0.75):
    """Points clés et bons matches entre deux images."""
    try:
        detecteur = cv2.SIFT_create(nfeatures=3000)
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=50)
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
    except (AttributeError, cv2.error):
        detecteur = cv2.ORB_create(nfeatures=3000)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    kp1, des1 = detecteur.detectAndCompute(g1, None)
    kp2, des2 = detecteur.detectAndCompute(g2, None)
    if des1 is None or des2 is None:
        return None, None, []
    des1 = np.float32(des1)
    des2 = np.float32(des2)
    matches = matcher.knnMatch(des1, des2, k=2)
    bons = [m[0] for m in matches if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    return kp1, kp2, bons


def assembler_paire(img_gauche, img_droite, min_matches=10):
    """Assemble img_droite sur img_gauche. Retourne panorama ou None."""
    kp1, kp2, bons = detecter_correspondances(img_gauche, img_droite)
    if len(bons) < min_matches:
        print(f"[ERREUR] Pas assez de correspondances : {len(bons)}")
        return None
    pts_dst = np.float32([kp1[m.queryIdx].pt for m in bons]).reshape(-1, 1, 2)
    pts_src = np.float32([kp2[m.trainIdx].pt for m in bons]).reshape(-1, 1, 2)
    # RANSAC avec seuil strict (3.0) pour un meilleur alignement, moins de décalage
    H, mask = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, 3.0)
    if H is None:
        return None
    # Raffiner H avec les inliers seulement → alignement plus précis
    if mask is not None and mask.ravel().sum() >= 4:
        inlier_src = pts_src[mask.ravel() == 1]
        inlier_dst = pts_dst[mask.ravel() == 1]
        H_refined = cv2.findHomography(inlier_src, inlier_dst, 0)  # 0 = moindres carrés
        if H_refined[0] is not None:
            H = H_refined[0]
    h1, w1 = img_gauche.shape[:2]
    h2, w2 = img_droite.shape[:2]
    coins = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
    coins_t = cv2.perspectiveTransform(coins, H)
    tous = np.concatenate([
        np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2),
        coins_t
    ], axis=0)
    x_min, y_min = np.int32(tous.min(axis=0).ravel())
    x_max, y_max = np.int32(tous.max(axis=0).ravel())
    tx, ty = -x_min, -y_min
    T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)
    W, H_out = x_max - x_min, y_max - y_min
    pano = cv2.warpPerspective(img_droite, T @ H, (W, H_out), flags=cv2.INTER_LINEAR)
    pano[ty : ty + h1, tx : tx + w1] = img_gauche
    return pano


def recadrer(img):
    """Enlève les bords noirs."""
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bin = cv2.threshold(gris, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return img[y : y + h, x : x + w]


def stitch_manuel(images):
    """Assemblage séquentiel : panorama = assemble(panorama, image_suivante)."""
    pano = images[0]
    for i in range(1, len(images)):
        print(f"  Assemblage image {i + 1}/{len(images)}...")
        pano = assembler_paire(pano, images[i])
        if pano is None:
            return None
    return recadrer(pano)


# ---------- Mode OpenCV Stitcher ----------

def stitch_opencv(images):
    """(Optionnel) Stitcher OpenCV, non utilisé dans la version TP."""
    stitcher = cv2.Stitcher_create()
    status, pano = stitcher.stitch(images)
    if status != cv2.Stitcher_OK:
        return None
    return recadrer(pano)


# Taille max (côté le plus long) pour éviter manque de mémoire avec beaucoup d'images
MAX_EDGE = 800


def main():
    if len(sys.argv) < 4:
        print("Usage : python stitching_multi.py image1.jpg image2.jpg image3.jpg [image4.jpg ...]")
        print("        (au moins 3 images)")
        sys.exit(1)

    paths = sys.argv[1:]
    images = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"[ERREUR] Impossible de charger : {p}")
            sys.exit(1)
        h, w = img.shape[:2]
        if max(h, w) > MAX_EDGE:
            scale = MAX_EDGE / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            print(f"[INFO] Chargé : {p}  (redimensionné {w}x{h} -> {new_w}x{new_h})")
        else:
            print(f"[INFO] Chargé : {p}  ({w}x{h})")
        images.append(img)

    print(f"\n[INFO] Stitching de {len(images)} images...\n")

    # 1) Essai d'abord avec OpenCV Stitcher (bundle adjustment, souvent bien meilleur pour 5+ images)
    print("--- Essai OpenCV Stitcher (recommandé pour 5+ images) ---")
    pano = stitch_opencv(images)
    if pano is not None:
        cv2.imwrite("stitching_multi_result.jpg", pano)
        print("[INFO] Résultat (OpenCV Stitcher) sauvegardé : stitching_multi_result.jpg")
        cv2.imshow("Panorama (OpenCV Stitcher)", pano)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # 2) Sinon assemblage manuel (séquentiel)
    print("OpenCV Stitcher a échoué. Passage à l'assemblage manuel.")
    print("--- Assemblage manuel séquentiel ---")
    pano = stitch_manuel(images)
    if pano is None:
        print("[ERREUR] Échec du stitching. Vérifiez le recouvrement entre images.")
        sys.exit(1)
    cv2.imwrite("stitching_multi_result.jpg", pano)
    print("[INFO] Résultat (manuel) sauvegardé : stitching_multi_result.jpg")
    cv2.imshow("Panorama (manuel)", pano)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
