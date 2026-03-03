import numpy as np
import os

# REMPLACE CECI PAR LE CHEMIN EXACT DU FICHIER QUE TU AS TROUVÉ
fichier_resultat = "./EXPERIMENTS/PROVE/DEFORESTATION_DETECTION_P/results/model_17_02_2026_10_18_53/predictions_sliding_windows_PA/20_07_2017_image_R225_62_PA.npy"

if os.path.exists(fichier_resultat):
    data = np.load(fichier_resultat)
    
    print(f"--- Vérification de {fichier_resultat} ---")
    print(f"Forme (Shape) : {data.shape}")
    print(f"Type de données : {data.dtype}")
    print(f"Valeurs uniques trouvées : {np.unique(data)}")
    
    # Vérification logique pour le prof
    if len(data.shape) == 2:
        print("✅ Le format est bon (2D : Hauteur x Largeur).")
    else:
        print("⚠️ Attention : Le format n'est pas 2D (peut-être (1, H, W) ?).")

    unique_vals = np.unique(data)
    if 0 in unique_vals and 1 in unique_vals:
        print("✅ Le fichier contient bien une segmentation (Fond + Déforestation).")
    elif 0 in unique_vals and len(unique_vals) == 1:
        print("⚠️ Attention : Le modèle n'a prédit QUE du fond (pas de déforestation détectée).")
    else:
        print("❓ Valeurs étranges, vérifie ton modèle.")
else:
    print("❌ Fichier introuvable. Vérifie le chemin.")