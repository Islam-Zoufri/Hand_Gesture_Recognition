
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from skimage.feature import hog


# ==========================================
# 1. CHEMINS ET PARAMETRES
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_FILE = os.path.join(
    BASE_DIR, "dataset", "features_dataset.npz"
)

MODELS_DIR = os.path.join(BASE_DIR, "models")

RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_NAMES = [
    "M1_pixels_KNN",
    "M2_pixels_SVM",
    "M3_HOG_KNN",
    "M4_HOG_SVM"
]

# Paramètres HOG identiques à features.py
HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys"
}


# ==========================================
# 2. EXTRACTION HOG
# ==========================================

def extract_hog(image):
    """
    Calcule le descripteur HOG d'une image 64x64.
    """

    features = hog(
        image,
        orientations=HOG_PARAMS["orientations"],
        pixels_per_cell=HOG_PARAMS["pixels_per_cell"],
        cells_per_block=HOG_PARAMS["cells_per_block"],
        block_norm=HOG_PARAMS["block_norm"],
        visualize=False
    )

    return features.astype(np.float32)


# ==========================================
# 3. CHARGEMENT DU DATASET
# ==========================================

print("\n===== CHARGEMENT DU DATASET =====")

data = np.load(DATASET_FILE, allow_pickle=True)

X_pixels = data["X_pixels"]
X_hog = data["X_hog"]
y = data["y"]
participants = data["participants"]

# Sélection du participant 03 uniquement
test_indices = participants == "participant_03"

X_pixels_test = X_pixels[test_indices]
X_hog_test = X_hog[test_indices]
y_test = y[test_indices]

print("Images de test :", len(y_test))
print("Classes :", np.unique(y_test))


# ==========================================
# 4. PREPARATION DES IMAGES
# ==========================================

# On récupère les chemins des images de test
image_paths = data["image_paths"][test_indices]

# Vérification de la présence des images
test_images = []

for path in image_paths:

    image = plt.imread(str(path))

    # Conversion en niveaux de gris si nécessaire
    if image.ndim == 3:
        image = image[:, :, 0]

    # Vérifier la taille
    if image.shape != (64, 64):
        raise ValueError(
            f"Image incorrecte : {path}, taille {image.shape}"
        )

    # Les images enregistrées sont des silhouettes
    # en niveaux de gris
    if image.max() <= 1:
        image = image * 255

    image = image.astype(np.uint8)

    test_images.append(image)

print("Images originales chargées :", len(test_images))


# ==========================================
# 5. EVALUATION DES MODELES
# ==========================================

print("\n===== EVALUATION DES MODELES =====")

results = []

class_names = np.unique(y_test)

for model_name in MODEL_NAMES:

    print("\n--------------------------------")
    print("Modèle :", model_name)

    model_path = os.path.join(
        MODELS_DIR,
        model_name + ".joblib"
    )

    # Charger le modèle
    bundle = joblib.load(model_path)

    model = bundle["model"]
    feature_type = bundle["feature_type"]

    predictions = []

    total_time = 0

    # Traiter chaque image individuellement
    for i, image in enumerate(test_images):

        start_time = time.perf_counter()

        if feature_type == "pixels":

            features = image.astype(
                np.float32
            ).flatten() / 255.0

        elif feature_type == "HOG":

            features = extract_hog(image)

        else:
            raise ValueError(
                "Type de caractéristiques inconnu."
            )

        # Prédiction
        prediction = model.predict(
            features.reshape(1, -1)
        )[0]

        end_time = time.perf_counter()

        total_time += end_time - start_time

        predictions.append(prediction)

    predictions = np.array(predictions)

    # Calcul des métriques
    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    average_time_ms = (
        total_time / len(test_images)
    ) * 1000

    # Affichage
    print("Accuracy  :", round(accuracy, 4))
    print("Precision :", round(precision, 4))
    print("Recall    :", round(recall, 4))
    print("F1-score  :", round(f1, 4))
    print(
        "Temps moyen :",
        round(average_time_ms, 4),
        "ms/image"
    )

    print("\nRapport de classification :")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Enregistrer les résultats
    results.append({
        "Modele": model_name,
        "Features": feature_type,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_score": f1,
        "Temps_moyen_ms": average_time_ms
    })

    # ======================================
    # 6. MATRICE DE CONFUSION
    # ======================================

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=class_names
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title("Matrice de confusion - " + model_name)
    plt.xticks(rotation=45)
    plt.tight_layout()

    figure_path = os.path.join(
        RESULTS_DIR,
        model_name + "_confusion_matrix.png"
    )

    plt.savefig(figure_path)
    plt.show()
    plt.close()

    print("Matrice sauvegardée :", figure_path)


# ==========================================
# 7. TABLEAU COMPARATIF
# ==========================================

print("\n===== COMPARAISON FINALE =====")

df = pd.DataFrame(results)

print(
    df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1_score": "{:.4f}".format,
            "Temps_moyen_ms": "{:.4f}".format
        }
    )
)

# Sauvegarder les résultats en CSV
csv_path = os.path.join(
    RESULTS_DIR,
    "comparaison_modeles.csv"
)

df.to_csv(
    csv_path,
    index=False
)

print("\nRésultats sauvegardés :", csv_path)

# Identifier le meilleur modèle selon F1-score
best_model = df.loc[df["F1_score"].idxmax()]

print("\n===== MEILLEUR MODELE SELON F1-SCORE =====")
print("Modèle :", best_model["Modele"])
print("F1-score :", round(best_model["F1_score"], 4))
print("Accuracy :", round(best_model["Accuracy"], 4))

print("\nEvaluation terminée avec succès !")
