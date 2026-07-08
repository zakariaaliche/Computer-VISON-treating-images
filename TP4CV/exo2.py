import cv2
import numpy as np
import matplotlib.pyplot as plt

def drawlines(img1, img2, lines, pts1, pts2):
    ''' Fonction utilitaire pour dessiner les lignes épipolaires '''
    r, c = img1.shape
    img1_color = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    img2_color = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    
    for r, pt1, pt2 in zip(lines, pts1, pts2):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        x0, y0 = map(int, [0, -r[2]/r[1]])
        x1, y1 = map(int, [c, -(r[2]+r[0]*c)/r[1]])
        
        # Dessiner la ligne et le point sur l'image 1
        img1_color = cv2.line(img1_color, (x0, y0), (x1, y1), color, 1)
        img1_color = cv2.circle(img1_color, tuple(np.int32(pt1)), 5, color, -1)
        
        # Dessiner le point correspondant sur l'image 2
        img2_color = cv2.circle(img2_color, tuple(np.int32(pt2)), 5, color, -1)
        
    return img1_color, img2_color

# 1. Lire deux images stéréoscopiques (en niveaux de gris)
img1 = cv2.imread('left.jpg', 0)  # Remplacez par le nom de votre image 1
img2 = cv2.imread('right.jpg', 0) # Remplacez par le nom de votre image 2

if img1 is None or img2 is None:
    print("Erreur : Impossible de charger les images. Vérifiez les chemins.")
    exit()

# 2. Calculer les points SIFT et leurs descripteurs
sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)

# 3. Réaliser la mise en correspondance des points SIFT (avec FLANN)
FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict(checks=50)
flann = cv2.FlannBasedMatcher(index_params, search_params)
matches = flann.knnMatch(des1, des2, k=2)

# 4. Choisir les bons appariements (Ratio test de Lowe)
good_matches = []
pts1 = []
pts2 = []

# Vous pouvez modifier cette valeur (ex: 0.7 ou 0.8) pour changer le nombre d'appariements retenus comme demandé
ratio_seuil = 0.8 

for i, (m, n) in enumerate(matches):
    if m.distance < ratio_seuil * n.distance:
        good_matches.append(m)
        pts2.append(kp2[m.trainIdx].pt)
        pts1.append(kp1[m.queryIdx].pt)

pts1 = np.int32(pts1)
pts2 = np.int32(pts2)

print(f"Nombre de bons appariements trouvés : {len(good_matches)}")

# 5. Calculer la matrice fondamentale avec cv2.FM_LMEDS
F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_LMEDS)

# Ne garder que les points qui respectent la géométrie épipolaire (inliers)
pts1_inliers = pts1[mask.ravel() == 1]
pts2_inliers = pts2[mask.ravel() == 1]

# 6. Dessiner les lignes épipolaires

# Lignes épipolaires sur l'image 2 correspondant aux points de l'image 1
lines1 = cv2.computeCorrespondEpilines(pts2_inliers.reshape(-1, 1, 2), 2, F)
lines1 = lines1.reshape(-1, 3)
img5, img6 = drawlines(img1, img2, lines1, pts1_inliers, pts2_inliers)

# Lignes épipolaires sur l'image 1 correspondant aux points de l'image 2
lines2 = cv2.computeCorrespondEpilines(pts1_inliers.reshape(-1, 1, 2), 1, F)
lines2 = lines2.reshape(-1, 3)
img3, img4 = drawlines(img2, img1, lines2, pts2_inliers, pts1_inliers)

# Affichage des résultats
plt.figure(figsize=(15, 5))

plt.subplot(121)
plt.title("Lignes épipolaires sur l'Image 1")
plt.imshow(img5)
plt.axis('off')

plt.subplot(122)
plt.title("Lignes épipolaires sur l'Image 2")
plt.imshow(img3)
plt.axis('off')

plt.tight_layout()
plt.show()