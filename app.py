import cv2
import numpy as np
import joblib
import os
import time

from collections import deque, Counter
from skimage.feature import hog

from preprocessing import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    extract_roi,
    process_roi,
    calibrate_background
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "M4_HOG_SVM.joblib"
)

IMAGE_SIZE = 64

HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

PREDICTION_HISTORY = 5
MIN_STABLE_PREDICTIONS = 3

GESTURE_COMMANDS = {
    "fist": "PAUSE",
    "one_finger": "SELECTION",
    "two_fingers": "SUIVANT",
    "open_hand": "LECTURE",
    "thumbs_up": "VALIDATION"
}


# ============================================================
# 2. CHARGEMENT DU MODELE
# ============================================================

def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Modele introuvable : {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    feature_type = bundle["feature_type"]

    if feature_type != "HOG":
        raise ValueError(
            "Ce programme attend un modele entraine avec HOG."
        )

    print("Modele charge avec succes.")
    print("Modele utilise :", bundle["model_name"])
    print("Type de caracteristiques :", feature_type)

    return model


# ============================================================
# 3. EXTRACTION DES CARACTERISTIQUES HOG
# ============================================================

def extract_hog_features(normalized_image):

    features = hog(
        normalized_image,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        visualize=False
    )

    # Meme type de donnees que les caracteristiques
    # utilisees pendant l'entrainement.
    features = features.astype(np.float32)

    return features.reshape(1, -1)


# ============================================================
# 4. STABILISATION DES PREDICTIONS
# ============================================================

def get_stable_prediction(predictions):

    if len(predictions) < PREDICTION_HISTORY:
        return None

    counts = Counter(predictions)

    gesture, frequency = counts.most_common(1)[0]

    if frequency >= MIN_STABLE_PREDICTIONS:
        return gesture

    return None


# ============================================================
# 5. PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("\n====================================")
    print("   HAND GESTURE RECOGNITION")
    print("====================================\n")

    # Chargement du modele
    model = load_model()

    # Ouverture de la webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    print("\nWebcam ouverte.")
    print("Commandes :")
    print("  B : calibrer le fond")
    print("  Q : quitter")
    print("\nCalibrez le fond avant de commencer.\n")

    # Variables de calibration
    background = None
    coordinates = None

    # Historique des predictions
    predictions = deque(maxlen=PREDICTION_HISTORY)

    # Dernier geste ayant declenche une commande
    last_triggered_gesture = None

    previous_time = time.time()

    try:

        while True:

            # ------------------------------------------------
            # A. CAPTURE DE L'IMAGE
            # ------------------------------------------------

            ret, frame = cap.read()

            if not ret:
                print("Erreur de lecture de la webcam.")
                break

            # Inversion horizontale pour obtenir un effet miroir
            frame = cv2.flip(frame, 1)

            # Extraction de la region d'interet
            roi, coordinates = extract_roi(frame)

            display_frame = frame.copy()

            x, y, w, h = coordinates

            cv2.rectangle(
                display_frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # ------------------------------------------------
            # B. CALIBRATION DU FOND
            # ------------------------------------------------

            if background is None:

                cv2.putText(
                    display_frame,
                    "Appuyez sur B pour calibrer le fond",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

            # ------------------------------------------------
            # C. TRAITEMENT DE LA MAIN
            # ------------------------------------------------

            gesture = None
            command = None

            if background is not None:

                results = process_roi(roi, background)

                # --------------------------------------------
                # Cas 1 : aucune main detectee
                # --------------------------------------------

                if not results["present"]:

                    predictions.clear()

                    last_triggered_gesture = None

                    cv2.putText(
                        display_frame,
                        "Aucune main detectee",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                    cv2.imshow(
                        "Masque binaire",
                        results["cleaned_mask"]
                    )

                    cv2.imshow(
                        "Silhouette normalisee",
                        np.zeros((320, 320), dtype=np.uint8)
                    )

                    cv2.imshow(
                        "ROI",
                        roi
                    )

                # --------------------------------------------
                # Cas 2 : main detectee
                # --------------------------------------------

                else:

                    normalized = results["normalized"]

                    # Extraction HOG
                    features = extract_hog_features(normalized)

                    # Verification de la dimension
                    if features.shape[1] != 1764:
                        raise ValueError(
                            "Dimension HOG incorrecte : "
                            f"{features.shape[1]} au lieu de 1764."
                        )

                    # Prediction du modele
                    prediction = model.predict(features)[0]

                    predictions.append(prediction)

                    # Prediction stable
                    gesture = get_stable_prediction(predictions)

                    # Dessiner le contour sur la ROI
                    contour_display = roi.copy()

                    cv2.drawContours(
                        contour_display,
                        [results["contour"]],
                        -1,
                        (0, 255, 0),
                        2
                    )

                    # Affichage des images intermediaires
                    cv2.imshow(
                        "ROI",
                        contour_display
                    )

                    cv2.imshow(
                        "Masque binaire",
                        results["cleaned_mask"]
                    )

                    normalized_display = cv2.resize(
                        normalized,
                        (320, 320),
                        interpolation=cv2.INTER_NEAREST
                    )

                    cv2.imshow(
                        "Silhouette normalisee",
                        normalized_display
                    )

                    # Affichage du geste stable
                    if gesture is not None:

                        command = GESTURE_COMMANDS.get(
                            gesture,
                            "COMMANDE INCONNUE"
                        )

                        cv2.putText(
                            display_frame,
                            f"Geste : {gesture}",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2
                        )

                        cv2.putText(
                            display_frame,
                            f"Commande : {command}",
                            (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 0),
                            2
                        )

                        # Ne declencher qu'une seule fois
                        # tant que le meme geste est maintenu.
                        if gesture != last_triggered_gesture:

                            print(
                                f"Geste reconnu : {gesture} "
                                f"-> Commande : {command}"
                            )

                            last_triggered_gesture = gesture

                    else:

                        cv2.putText(
                            display_frame,
                            "Analyse du geste...",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 255),
                            2
                        )

            else:

                # Avant calibration, afficher les images ROI
                cv2.imshow("ROI", roi)

                cv2.imshow(
                    "Masque binaire",
                    np.zeros((300, 300), dtype=np.uint8)
                )

                cv2.imshow(
                    "Silhouette normalisee",
                    np.zeros((320, 320), dtype=np.uint8)
                )

            # ------------------------------------------------
            # D. CALCUL DU FPS
            # ------------------------------------------------

            current_time = time.time()

            elapsed_time = current_time - previous_time

            fps = 1.0 / elapsed_time if elapsed_time > 0 else 0

            previous_time = current_time

            cv2.putText(
                display_frame,
                f"FPS : {fps:.1f}",
                (10, CAMERA_HEIGHT - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # Affichage principal
            cv2.imshow(
                "Hand Gesture Recognition",
                display_frame
            )

            # ------------------------------------------------
            # E. GESTION DES TOUCHES
            # ------------------------------------------------

            key = cv2.waitKey(1) & 0xFF

            # B : calibration
            if key == ord("b"):

                print("\nCalibration du fond en cours...")
                print("Gardez la ROI vide pendant la calibration.")

                new_background = calibrate_background(
                    cap,
                    coordinates
                )

                if new_background is not None:

                    background = new_background

                    predictions.clear()
                    last_triggered_gesture = None

                    print("Calibration terminee avec succes.\n")

                else:

                    print(
                        "Echec de calibration. "
                        "Reessayez avec la touche B.\n"
                    )

            # Q : quitter
            elif key == ord("q"):

                print("\nFermeture du programme...")
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("Webcam fermee.")
        print("Programme termine.")


# ============================================================
# 6. POINT D'ENTREE
# ============================================================

if __name__ == "__main__":
    main()