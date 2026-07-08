"""
TP2 CV - Stitching multi-images
================================
Base : stitching_multi_flat.py (code original qui fonctionnait)
Ajouts uniquement :
  - Affichage keypoints SIFT de chaque image
  - Affichage des matches (vert=inliers, rouge=outliers)
  - Affichage du panorama intermediaire apres chaque etape
  - Affichage de chaque image source avant assemblage

Usage :
  python stitchingpano.py pano1.jpg pano2.jpg pano3.jpg ...
"""

import cv2
import numpy as np
import sys


# ─────────────────────────────────────────────
# UTILITAIRE AFFICHAGE (robuste Windows)
# ─────────────────────────────────────────────
def show(img, titre, attendre=True):
    h, w = img.shape[:2]
    MAX_W, MAX_H = 1400, 800
    if w > MAX_W:
        img = cv2.resize(img, (MAX_W, int(h * MAX_W / w)))
    h, w = img.shape[:2]
    if h > MAX_H:
        img = cv2.resize(img, (int(w * MAX_H / h), MAX_H))
    cv2.namedWindow(titre, cv2.WINDOW_NORMAL)
    cv2.imshow(titre, img)
    if attendre:
        print(f"   -> '{titre}' | appuie sur une touche...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ─────────────────────────────────────────────
# VISUALISATION : keypoints SIFT
# ─────────────────────────────────────────────
def show_keypoints(img, nom, idx):
    """
    Affiche les keypoints SIFT detectes sur l'image.
    - Cercle vert : point d'interet detecte
    - Taille du cercle : echelle de detection (grande echelle = grande structure)
    - Ligne radiale : orientation principale du gradient local
    """
    try:
        sift = cv2.SIFT_create(nfeatures=3000)
    except:
        sift = cv2.ORB_create(nfeatures=3000)

    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kp, _ = sift.detectAndCompute(gris, None)

    vis = cv2.drawKeypoints(img.copy(), kp, None,
                            color=(0, 255, 0),
                            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cv2.putText(vis, f"Img {idx} | {len(kp)} keypoints SIFT | {nom}",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    show(vis, f"SIFT img {idx}", attendre=True)
    print(f"   [SIFT] {nom} : {len(kp)} keypoints")


# ─────────────────────────────────────────────
# VISUALISATION : matches entre deux images
# ─────────────────────────────────────────────
def show_matches(img1, kp1, img2, kp2, bons, mask, idx1, idx2):
    """
    Affiche les correspondances SIFT entre deux images.
    VERT  = inliers  (valides par RANSAC, utilises pour H)
    ROUGE = outliers (rejetes par RANSAC, faux matches)
    """
    if mask is not None:
        f = mask.ravel()
        inliers  = [bons[i] for i in range(len(bons)) if f[i] == 1]
        outliers = [bons[i] for i in range(len(bons)) if f[i] == 0]
    else:
        inliers, outliers = bons, []

    vis = cv2.drawMatches(img1, kp1, img2, kp2, inliers, None,
                          matchColor=(0, 255, 0),
                          singlePointColor=(180, 180, 180),
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    if outliers:
        vis = cv2.drawMatches(img1, kp1, img2, kp2, outliers, vis,
                              matchColor=(0, 0, 255),
                              singlePointColor=(180, 180, 180),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS |
                                    cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG)
    cv2.putText(vis,
                f"Img{idx1}<->Img{idx2} | VERT={len(inliers)} inliers | ROUGE={len(outliers)} outliers",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
    show(vis, f"Matches {idx1} <-> {idx2}", attendre=True)


# ─────────────────────────────────────────────
# ORIGINAL : detecter_correspondances
# (code original intact, ratio=0.75)
# ─────────────────────────────────────────────
def detecter_correspondances(img_gauche, img_droite, ratio=0.75):
    try:
        detecteur = cv2.SIFT_create(nfeatures=3000)
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=50)
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
        print("[INFO] Detecteur : SIFT + FLANN")
    except (AttributeError, cv2.error):
        detecteur = cv2.ORB_create(nfeatures=3000)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        print("[INFO] SIFT indisponible -> ORB + BFMatcher")

    g1 = cv2.cvtColor(img_gauche, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img_droite, cv2.COLOR_BGR2GRAY)
    kp1, des1 = detecteur.detectAndCompute(g1, None)
    kp2, des2 = detecteur.detectAndCompute(g2, None)

    if des1 is None or des2 is None:
        return None, None, []

    des1 = np.float32(des1)
    des2 = np.float32(des2)
    matches = matcher.knnMatch(des1, des2, k=2)
    bons = [m[0] for m in matches if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    print(f"[INFO] Matches : {len(bons)} bons")
    return kp1, kp2, bons


# ─────────────────────────────────────────────
# ORIGINAL : trim_noir
# (code original intact)
# ─────────────────────────────────────────────
def trim_noir(frame):
    if frame.ndim == 3:
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gris = frame
    _, bin_img = cv2.threshold(gris, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return frame
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return frame[y : y + h, x : x + w]


# ─────────────────────────────────────────────
# ORIGINAL : assembler_flat
# (code original intact + affichage matches)
# ─────────────────────────────────────────────
def assembler_flat(pano, img_droite, idx_pano, idx_img, min_matches=10):
    h_p, w_p = pano.shape[:2]
    h_i, w_i = img_droite.shape[:2]

    # Redimensionner img_droite a la meme hauteur (CODE ORIGINAL)
    if h_i != h_p:
        scale = h_p / h_i
        w_i = int(w_i * scale)
        img_droite = cv2.resize(img_droite, (w_i, h_p))
        h_i = h_p

    kp1, kp2, bons = detecter_correspondances(pano, img_droite)

    if len(bons) < min_matches:
        print(f"[ERREUR] Pas assez de correspondances : {len(bons)} < {min_matches}")
        return None

    src_pts = np.float32([kp2[m.trainIdx].pt for m in bons]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp1[m.queryIdx].pt for m in bons]).reshape(-1, 1, 2)

    # RANSAC (CODE ORIGINAL)
    M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
    if M is None:
        print("[ERREUR] Impossible de calculer l'homographie.")
        return None

    # Raffinage sur inliers (CODE ORIGINAL)
    if mask is not None and mask.ravel().sum() >= 4:
        inlier_src = src_pts[mask.ravel() == 1]
        inlier_dst = dst_pts[mask.ravel() == 1]
        M_refined = cv2.findHomography(inlier_src, inlier_dst, 0)
        if M_refined[0] is not None:
            M = M_refined[0]

    # ── AJOUT : afficher les matches ──────────────────────
    show_matches(pano, kp1, img_droite, kp2, bons, mask, idx_pano, idx_img)

    # Canevas + warp (CODE ORIGINAL)
    largeur_sortie = w_p + w_i
    hauteur_sortie = h_p
    dst = cv2.warpPerspective(img_droite, M, (largeur_sortie, hauteur_sortie))
    dst[0:h_p, 0:w_p] = pano

    # trim_noir (CODE ORIGINAL)
    dst = trim_noir(dst)
    return dst


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    if len(sys.argv) < 3:
        print("Usage : python stitchingpano.py image0.jpg image1.jpg [image2.jpg ...]")
        sys.exit(1)

    chemins = sys.argv[1:]
    images = []

    # ── Chargement + affichage source + SIFT ──────────────
    print("\n=== CHARGEMENT DES IMAGES ===")
    for i, p in enumerate(chemins):
        img = cv2.imread(p)
        if img is None:
            print(f"[ERREUR] Impossible de charger : {p}")
            sys.exit(1)
        images.append(img)
        print(f"[INFO] {i+1}/{len(chemins)} : {p} ({img.shape[1]}x{img.shape[0]})")

        # Afficher l'image source
        show(img, f"Source {i+1} - {p}", attendre=True)

        # Afficher ses keypoints SIFT
        show_keypoints(img, p, i+1)

    print(f"\n[INFO] Stitching de {len(images)} images.\n")

    # ── Assemblage (CODE ORIGINAL + affichage intermediaire) ──
    print("=== ASSEMBLAGE ===")
    pano = images[0]

    for i in range(1, len(images)):
        print(f"\n-- Assemblage image {i+1}/{len(images)} --")
        resultat = assembler_flat(pano, images[i],
                                  idx_pano=i, idx_img=i+1)
        if resultat is None:
            print(f"[ERREUR] Echec a l'image {i+1}.")
            sys.exit(1)

        pano = resultat
        print(f"[INFO] Taille panorama : {pano.shape[1]}x{pano.shape[0]}")

        # ── AJOUT : afficher le panorama intermediaire ──
        show(pano, f"Panorama apres {i+1} images", attendre=True)

    # ── Sauvegarde + affichage final ──────────────────────
    cv2.imwrite("panorama_final.jpg", pano)
    print("\n[INFO] Sauvegarde : panorama_final.jpg")

    show(pano, "Panorama Final", attendre=False)
    print("Appuie sur une touche pour quitter.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()