import cv2
import numpy as np

# =========================
# EXERCICE 1 : Homographie
# =========================

# Charger l'image source
image = cv2.imread("image0.jpg")  

if image is None:
    print("Erreur : image0.jpg introuvable. Vérifiez le chemin.")
else:
    # Points source (à adapter selon votre image et votre zone)
    # Ici on suppose que vous voulez rectifier une zone centrale
    src_pts = np.array([
        [100, 100],  # haut-gauche
        [500, 100],  # haut-droit
        [500, 400],  # bas-droit
        [100, 400]   # bas-gauche
    ], dtype=np.float32)

    # Taille de sortie plus grande pour éviter les zones noires
    width, height = 800, 600
    dst_pts = np.array([
        [0, 0],
        [width, 0],
        [width, height],
        [0, height]
    ], dtype=np.float32)

    # Calcul de l'homographie avec RANSAC pour plus de robustesse
    H, status = cv2.findHomography(src_pts, dst_pts, method=cv2.RANSAC)

    if H is not None:
        rectified = cv2.warpPerspective(image, H, (width, height))
        cv2.imshow("Original", image)
        cv2.imshow("Rectified", rectified)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Erreur : impossible de calculer l'homographie.")

# =========================
# EXERCICE 2 : Panorama multi-images
# =========================

# Charger toutes les images pour le panorama
images = []
for i in range(6):  # image0.jpg à image5.jpg
    img = cv2.imread(f"image{i}.jpg")
    if img is None:
        print(f"Erreur : image{i}.jpg introuvable.")
        exit()
    images.append(img)

print(f"{len(images)} images chargées pour le panorama.")

# Créer le Stitcher
stitcher = cv2.Stitcher_create()

# Faire le panorama
status, pano = stitcher.stitch(images)

if status == cv2.Stitcher_OK:
    cv2.imshow("Panorama", pano)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print("Panorama créé avec succès !")
else:
    if status == cv2.Stitcher_ERR_NEED_MORE_IMGS:
        print("Erreur : trop peu d'images ou pas assez de recouvrement.")
    elif status == cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL:
        print("Erreur : estimation de l'homographie échouée.")
    elif status == cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL:
        print("Erreur : ajustement des paramètres caméra échoué.")
    else:
        print("Erreur inconnue lors du stitching, code :", status)