
import cv2
import os
import re
import numpy as np

from preprocessing import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    IMAGE_SIZE,
    extract_roi,
    calibrate_background,
    process_roi
)


# ============================================================
# 1. PARAMETRES DU DATASET
# ============================================================

DATASET_DIR = "dataset"

PARTICIPANTS = [
    "participant_01",
    "participant_02",
    "participant_03"
]

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]


# ============================================================
# 2. CHOIX DU PARTICIPANT, DU GESTE ET DE LA SESSION
# ============================================================

print("\n======================================")
print("       COLLECTE DU DATASET")
print("======================================")

print("\nParticipants disponibles :")

for i, participant_name in enumerate(PARTICIPANTS, start=1):
    print(f"{i} : {participant_name}")

while True:

    try:
        participant_choice = int(
            input("\nChoisissez le participant (1, 2 ou 3) : ")
        )

        if participant_choice in [1, 2, 3]:
            break

        print("Choisissez 1, 2 ou 3.")

    except ValueError:
        print("Veuillez saisir un nombre.")


participant = PARTICIPANTS[participant_choice - 1]


print("\nGestes disponibles :")

for i, gesture_name in enumerate(GESTURES, start=1):
    print(f"{i} : {gesture_name}")

while True:

    try:
        gesture_choice = int(
            input("\nChoisissez le geste (1 a 5) : ")
        )

        if 1 <= gesture_choice <= 5:
            break

        print("Choisissez un nombre entre 1 et 5.")

    except ValueError:
        print("Veuillez saisir un nombre.")


gesture = GESTURES[gesture_choice - 1]


while True:

    session = input(
        "\nNumero de session (1 ou 2) : "
    ).strip()

    if session in ["1", "2"]:
        break

    print("Saisissez 1 ou 2.")


# ============================================================
# 3. CREATION DU DOSSIER DE SAUVEGARDE
# ============================================================

save_dir = os.path.join(
    DATASET_DIR,
    participant,
    gesture
)

os.makedirs(
    save_dir,
    exist_ok=True
)


# ============================================================
# 4. DETERMINER LE PROCHAIN NOM DE FICHIER
# ============================================================

pattern = re.compile(
    rf"session{session}_(\d+)\.png$"
)

existing_numbers = []

for filename in os.listdir(save_dir):

    match = pattern.match(filename)

    if match:
        existing_numbers.append(
            int(match.group(1))
        )

if existing_numbers:
    next_number = max(existing_numbers) + 1
else:
    next_number = 1

image_count = 0


# ============================================================
# 5. OUVERTURE DE LA WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la webcam.")
    raise SystemExit

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    CAMERA_WIDTH
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    CAMERA_HEIGHT
)


# ============================================================
# 6. VARIABLES DE TRAVAIL
# ============================================================

background = None

results = None
hand_detected = False
normalized = None

print("\n======================================")
print("INSTRUCTIONS :")
print("b : calibrer le fond (ROI vide)")
print("s : sauvegarder une silhouette")
print("q : quitter")
print("======================================")

print("\nRetirez votre main avant la calibration.")


# ============================================================
# 7. BOUCLE PRINCIPALE
# ============================================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Erreur de lecture de la webcam.")
            break

        frame = cv2.flip(frame, 1)

        roi, coordinates = extract_roi(frame)

        x1, y1, x2, y2 = coordinates

        display = frame.copy()

        # Affichage des informations
        cv2.putText(
            display,
            f"Participant : {participant}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            f"Geste : {gesture}",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            f"Session : {session}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            f"Images sauvegardees : {image_count}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        hand_detected = False
        normalized = None
        results = None

        # ----------------------------------------------------
        # TRAITEMENT DE LA ROI
        # ----------------------------------------------------

        if background is None:

            status = "Appuyez sur B pour calibrer"

        else:

            results = process_roi(
                roi,
                background
            )

            hand_detected = results["present"]

            normalized = results["normalized"]

            # Afficher les images intermediaires
            cv2.imshow(
                "Difference",
                results["difference"]
            )

            cv2.imshow(
                "Masque avant morphologie",
                results["mask"]
            )

            cv2.imshow(
                "Masque apres morphologie",
                results["cleaned_mask"]
            )

            # Afficher la silhouette normalisee
            if normalized is not None:

                normalized_display = cv2.resize(
                    normalized,
                    (320, 320),
                    interpolation=cv2.INTER_NEAREST
                )

                cv2.imshow(
                    "Silhouette normalisee",
                    normalized_display
                )

            else:

                cv2.imshow(
                    "Silhouette normalisee",
                    np.zeros((320, 320), dtype=np.uint8)
                )

            if hand_detected:
                status = "Main detectee - appuyez sur S"

            else:
                status = "Aucune main detectee"

        # ----------------------------------------------------
        # AFFICHAGE DE LA ROI ET DE LA WEBCAM
        # ----------------------------------------------------

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            status,
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0) if hand_detected else (0, 0, 255),
            2
        )

        cv2.imshow(
            "Collecte des gestes",
            display
        )

        cv2.imshow(
            "ROI",
            roi
        )

        # ----------------------------------------------------
        # LECTURE DU CLAVIER
        # ----------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        # ----------------------------------------------------
        # CALIBRATION DU FOND
        # ----------------------------------------------------

        if key == ord("b"):

            background = calibrate_background(
                cap,
                coordinates
            )

        # ----------------------------------------------------
        # SAUVEGARDE D'UNE SILHOUETTE
        # ----------------------------------------------------

        elif key == ord("s"):

            if background is None:

                print(
                    "Erreur : calibrez d'abord le fond avec B."
                )

            elif not hand_detected:

                print(
                    "Aucune main detectee. Image non sauvegardee."
                )

            elif normalized is None:

                print(
                    "Erreur : silhouette normalisee introuvable."
                )

            else:

                normalized = np.asarray(
                    normalized,
                    dtype=np.uint8
                )

                # Verifier la dimension
                if normalized.shape != (
                    IMAGE_SIZE,
                    IMAGE_SIZE
                ):

                    print(
                        "Erreur : dimension incorrecte :",
                        normalized.shape
                    )

                # Verifier que la silhouette n'est pas vide
                elif np.count_nonzero(normalized) == 0:

                    print(
                        "Silhouette vide. Image non sauvegardee."
                    )

                else:

                    filename = (
                        f"session{session}_"
                        f"{next_number:03d}.png"
                    )

                    filepath = os.path.join(
                        save_dir,
                        filename
                    )

                    success = cv2.imwrite(
                        filepath,
                        normalized
                    )

                    if success:

                        print(
                            "\nImage sauvegardee :",
                            filepath
                        )

                        image_count += 1
                        next_number += 1

                    else:

                        print(
                            "Erreur pendant la sauvegarde."
                        )

        # ----------------------------------------------------
        # QUITTER
        # ----------------------------------------------------

        elif key == ord("q"):

            print("\nFin de la collecte.")
            break


# ============================================================
# 8. LIBERATION DES RESSOURCES
# ============================================================

finally:

    cap.release()

    cv2.destroyAllWindows()

    print("\nWebcam liberee.")

    print(
        "Total d'images enregistrees dans cette session :",
        image_count
    )

    print("Collecte terminee.")
