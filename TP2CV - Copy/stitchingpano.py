"""
TP2 CV - Stitching multi-images
Code BASE : stitching_multi_flat.py (premier code = bon panorama)
Ajouts : affichage SIFT + matches + panorama intermediaire
"""

import cv2
import numpy as np
import sys


def show(img, titre, attendre=True):
    h, w = img.shape[:2]
    if w > 1400:
        img = cv2.resize(img, (1400, int(h * 1400 / w)))
    h, w = img.shape[:2]
    if h > 800:
        img = cv2.resize(img, (int(w * 800 / h), 800))
    cv2.namedWindow(titre, cv2.WINDOW_NORMAL)
    cv2.imshow(titre, img)
    if attendre:
        print(f"   -> '{titre}' | appuie sur une touche...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def show_keypoints(img, nom, idx):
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


def show_matches(img1, kp1, img2, kp2, bons, mask, idx1, idx2):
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


# ═══ CODE ORIGINAL ═══════════════════════════════════════

def detecter_correspondances(img_gauche, img_droite, ratio=0.85):
    try:
        # nfeatures=8000 + contrastThreshold bas = detecte plus de points sur images sombres
        detecteur = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.01)
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=100)
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
        print("[INFO] Detecteur : SIFT + FLANN")
    except (AttributeError, cv2.error):
        detecteur = cv2.ORB_create(nfeatures=8000)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        print("[INFO] SIFT indisponible -> ORB + BFMatcher")

    g1 = cv2.cvtColor(img_gauche, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img_droite, cv2.COLOR_BGR2GRAY)

    # CLAHE : ameliore le contraste local pour images de nuit
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    g1 = clahe.apply(g1)
    g2 = clahe.apply(g2)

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


def assembler_flat(pano, img_droite, idx_pano, idx_img, min_matches=10):
    h_p, w_p = pano.shape[:2]
    h_i, w_i = img_droite.shape[:2]

    if h_i != h_p:
        scale = h_p / h_i
        w_i = int(w_i * scale)
        img_droite = cv2.resize(img_droite, (w_i, h_p))
        h_i = h_p

    # Matcher uniquement sur la partie DROITE du panorama
    # (zone de recouvrement probable = derniers w_i pixels)
    # Cela evite les faux matches avec le reste du panorama
    overlap = min(w_i, w_p)
    pano_droite = pano[0:h_p, w_p - overlap : w_p]
    kp1_loc, kp2, bons_loc = detecter_correspondances(pano_droite, img_droite)

    # Recaler les coordonnees des keypoints du pano vers le repere global
    offset_x = w_p - overlap
    kp1 = [cv2.KeyPoint(k.pt[0] + offset_x, k.pt[1],
                        k.size, k.angle, k.response, k.octave, k.class_id)
           for k in kp1_loc] if kp1_loc else []
    bons = bons_loc

    if len(bons) < min_matches:
        print(f"[ERREUR] Pas assez de correspondances : {len(bons)} < {min_matches}")
        return None

    src_pts = np.float32([kp2[m.trainIdx].pt for m in bons]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp1[m.queryIdx].pt for m in bons]).reshape(-1, 1, 2)

    M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
    if M is None:
        print("[ERREUR] Impossible de calculer l'homographie.")
        return None

    if mask is not None and mask.ravel().sum() >= 4:
        inlier_src = src_pts[mask.ravel() == 1]
        inlier_dst = dst_pts[mask.ravel() == 1]
        M_refined = cv2.findHomography(inlier_src, inlier_dst, 0)
        if M_refined[0] is not None:
            M = M_refined[0]

    # AJOUT : afficher les matches ici
    show_matches(pano, kp1, img_droite, kp2, bons, mask, idx_pano, idx_img)

    largeur_sortie = w_p + w_i
    hauteur_sortie = h_p
    dst = cv2.warpPerspective(img_droite, M, (largeur_sortie, hauteur_sortie))

    # Trouver la zone de recouvrement entre pano et img warpee
    # pour faire un blending doux (eviter la coupure nette)
    zone_warp = dst[0:h_p, 0:w_p]  # partie warpee sous le pano
    masque_warp = (zone_warp.sum(axis=2) > 0).astype(np.uint8)  # pixels non noirs du warp

    # Trouver les colonnes de recouvrement (ou les deux images se superposent)
    cols_overlap = np.where(masque_warp.any(axis=0))[0]

    if len(cols_overlap) > 0:
        x_start = int(cols_overlap[0])
        x_end   = int(cols_overlap[-1]) + 1
        largeur_blend = x_end - x_start

        # Copier le pano d'abord
        dst[0:h_p, 0:w_p] = pano

        # Blending alpha lineaire dans la zone de recouvrement
        if largeur_blend > 1:
            for x in range(x_start, x_end):
                alpha = (x - x_start) / largeur_blend  # 0.0 -> 1.0
                col_pano = pano[0:h_p, x].astype(np.float32)
                col_warp = zone_warp[0:h_p, x].astype(np.float32)
                # Seulement blender la ou le warp a des pixels
                mask_col = masque_warp[0:h_p, x].astype(bool)
                blend = col_pano.copy()
                blend[mask_col] = ((1 - alpha) * col_pano[mask_col] +
                                   alpha * col_warp[mask_col])
                dst[0:h_p, x] = blend.astype(np.uint8)
    else:
        dst[0:h_p, 0:w_p] = pano

    dst = trim_noir(dst)
    return dst


def main():
    if len(sys.argv) < 3:
        print("Usage : python stitchingpano.py img1.jpg img2.jpg img3.jpg ...")
        sys.exit(1)

    chemins = sys.argv[1:]
    images  = []

    print(f"\n[INFO] Stitching de {len(chemins)} images.\n")
    for i, p in enumerate(chemins):
        img = cv2.imread(p)
        if img is None:
            print(f"[ERREUR] Impossible de charger : {p}")
            sys.exit(1)
        print(f"[INFO] Charge : {p} ({img.shape[1]}x{img.shape[0]})")
        images.append(img)
        show(img, f"Source {i+1} - {p}", attendre=True)
        show_keypoints(img, p, i+1)

    pano = images[0]

    for i in range(1, len(images)):
        print(f"\n── Assemblage image {i+1}/{len(images)} ──")
        resultat = assembler_flat(pano, images[i], idx_pano=i, idx_img=i+1)
        if resultat is None:
            print(f"[ERREUR] Echec a l'image {i+1}.")
            sys.exit(1)
        pano = resultat
        print(f"[INFO] Taille panorama : {pano.shape[1]}x{pano.shape[0]}")
        show(pano, f"Panorama apres {i+1} images", attendre=True)

    cv2.imwrite("panorama_final.jpg", pano)
    print("\n[INFO] Resultat sauvegarde : panorama_final.jpg")
    show(pano, "Panorama Final", attendre=False)
    print("Appuie sur une touche pour quitter.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()