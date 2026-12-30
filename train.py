
import os
import numpy as np
import joblib

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


# ==========================================
# 1. CHEMINS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "features_dataset.npz"
)

MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODELS_DIR, exist_ok=True)


# ==========================================
# 2. CHARGEMENT DES CARACTERISTIQUES
# ==========================================

print("\n===== CHARGEMENT DU DATASET =====")

if not os.path.exists(DATASET_FILE):
    raise FileNotFoundError(
        "Fichier features_dataset.npz introuvable. "
        "Lance d'abord features.py."
    )

data = np.load(DATASET_FILE, allow_pickle=True)

X_pixels = data["X_pixels"]
X_hog = data["X_hog"]
y = data["y"]
participants = data["participants"]

print("Nombre total d'images :", len(y))
print("Dimensions Pixels :", X_pixels.shape)
print("Dimensions HOG :", X_hog.shape)


# ==========================================
# 3. SEPARATION TRAIN / TEST
# ==========================================

print("\n===== SEPARATION DES DONNEES =====")

# Participants 01 et 02 pour l'entraînement
train_indices = np.isin(
    participants,
    ["participant_01", "participant_02"]
)

# Participant 03 pour le test
test_indices = participants == "participant_03"

X_pixels_train = X_pixels[train_indices]
X_hog_train = X_hog[train_indices]
y_train = y[train_indices]

X_pixels_test = X_pixels[test_indices]
X_hog_test = X_hog[test_indices]
y_test = y[test_indices]

print("Images d'entraînement :", len(y_train))
print("Images de test :", len(y_test))

print("Participants entraînement : 01 et 02")
print("Participant test : 03")

if len(y_train) == 0 or len(y_test) == 0:
    raise ValueError("La séparation train/test est incorrecte.")

# Vérifier que toutes les classes sont présentes
classes_train = np.unique(y_train)
classes_test = np.unique(y_test)

print("\nClasses d'entraînement :", classes_train)
print("Classes de test :", classes_test)

if len(classes_train) != 5 or len(classes_test) != 5:
    raise ValueError(
        "Une ou plusieurs classes sont absentes du train ou du test."
    )


# ==========================================
# 4. DEFINITION DES 4 MODELES
# ==========================================

models = {

    "M1_pixels_KNN": {
        "model": KNeighborsClassifier(n_neighbors=5),
        "features": X_pixels_train,
        "feature_type": "pixels"
    },

    "M2_pixels_SVM": {
        "model": SVC(
            kernel="rbf",
            C=10,
            gamma="scale"
        ),
        "features": X_pixels_train,
        "feature_type": "pixels"
    },

    "M3_HOG_KNN": {
        "model": KNeighborsClassifier(n_neighbors=5),
        "features": X_hog_train,
        "feature_type": "HOG"
    },

    "M4_HOG_SVM": {
        "model": SVC(
            kernel="rbf",
            C=10,
            gamma="scale"
        ),
        "features": X_hog_train,
        "feature_type": "HOG"
    }

}


# ==========================================
# 5. ENTRAINEMENT ET SAUVEGARDE
# ==========================================

print("\n===== ENTRAINEMENT DES MODELES =====")

for model_name, information in models.items():

    print("\n--------------------------------")
    print("Modèle :", model_name)

    model = information["model"]
    X_train = information["features"]

    # Entraînement
    model.fit(X_train, y_train)

    print("Entraînement terminé.")

    # Préparation des informations à sauvegarder
    model_bundle = {
        "model": model,
        "model_name": model_name,
        "feature_type": information["feature_type"],
        "class_names": classes_train.tolist()
    }

    # Sauvegarde
    model_path = os.path.join(
        MODELS_DIR,
        model_name + ".joblib"
    )

    joblib.dump(model_bundle, model_path)

    print("Modèle sauvegardé :", model_path)


# ==========================================
# 6. RESUME
# ==========================================

print("\n===== RESUME FINAL =====")

print("Nombre de modèles entraînés :", len(models))
print("Dossier de sauvegarde :", MODELS_DIR)

print("\nModèles disponibles :")

for model_name in models:
    print("-", model_name)

print("\nEntraînement terminé avec succès !")
