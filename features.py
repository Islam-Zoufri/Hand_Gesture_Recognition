
import cv2
import numpy as np

from pathlib import Path
from skimage.feature import hog


# ============================================================
# 1. PARAMETRES DU PROJET
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"

OUTPUT_DIR = BASE_DIR / "dataset"

IMAGE_SIZE = 64

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]

PARTICIPANTS = [
    "participant_01",
    "participant_02",
    "participant_03"
]

# Parametres HOG imposes par le sujet
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"


# ============================================================
# 2. EXTRACTION DES PIXELS BRUTS
# ============================================================

def extract_pixels(image):
    """
    Transforme une image 64x64 en vecteur de 4096 valeurs.

    Chaque pixel est normalise entre 0 et 1.
    """

    image = image.astype(np.float32)

    image = image / 255.0

    features = image.flatten()

    return features


# ============================================================
# 3. EXTRACTION DES CARACTERISTIQUES HOG
# ============================================================

def extract_hog(image, visualize=False):
    """
    Extrait les caracteristiques HOG d'une image.

    Parametres :
        image : image grayscale 64x64
        visualize : permet d'obtenir l'image HOG

    Retour :
        vecteur HOG
        image HOG si visualize=True
    """

    image = image.astype(np.uint8)

    if visualize:

        features, hog_image = hog(
            image,
            orientations=HOG_ORIENTATIONS,
            pixels_per_cell=HOG_PIXELS_PER_CELL,
            cells_per_block=HOG_CELLS_PER_BLOCK,
            block_norm=HOG_BLOCK_NORM,
            visualize=True,
            feature_vector=True
        )

        return features, hog_image

    else:

        features = hog(
            image,
            orientations=HOG_ORIENTATIONS,
            pixels_per_cell=HOG_PIXELS_PER_CELL,
            cells_per_block=HOG_CELLS_PER_BLOCK,
            block_norm=HOG_BLOCK_NORM,
            visualize=False,
            feature_vector=True
        )

        return features


# ============================================================
# 4. CHARGEMENT DU DATASET
# ============================================================

def load_dataset():

    X_pixels = []
    X_hog = []

    y = []
    participants = []
    image_paths = []

    total_images = 0
    skipped_images = 0

    print("\n======================================")
    print("       CHARGEMENT DU DATASET")
    print("======================================")

    if not DATASET_DIR.exists():

        raise FileNotFoundError(
            f"Le dossier dataset est introuvable : {DATASET_DIR}"
        )

    # Parcourir les participants
    for participant in PARTICIPANTS:

        participant_dir = DATASET_DIR / participant

        if not participant_dir.exists():

            print(
                f"\nAttention : dossier absent : {participant}"
            )

            continue

        print(f"\nParticipant : {participant}")

        # Parcourir les cinq gestes
        for gesture in GESTURES:

            gesture_dir = participant_dir / gesture

            if not gesture_dir.exists():

                print(
                    f"  {gesture} : dossier absent"
                )

                continue

            image_files = sorted(
                list(gesture_dir.glob("*.png"))
                + list(gesture_dir.glob("*.jpg"))
                + list(gesture_dir.glob("*.jpeg"))
            )

            valid_count = 0

            for image_path in image_files:

                # Lire l'image en niveaux de gris
                image = cv2.imread(
                    str(image_path),
                    cv2.IMREAD_GRAYSCALE
                )

                if image is None:

                    print(
                        f"  Image illisible : {image_path.name}"
                    )

                    skipped_images += 1
                    continue

                # Verifier la dimension 64x64
                if image.shape != (IMAGE_SIZE, IMAGE_SIZE):

                    print(
                        f"  Dimension incorrecte : "
                        f"{image_path.name} - {image.shape}"
                    )

                    skipped_images += 1
                    continue

                # --------------------------------------------
                # Extraction des pixels bruts
                # --------------------------------------------

                pixel_features = extract_pixels(image)

                # --------------------------------------------
                # Extraction HOG
                # --------------------------------------------

                hog_features = extract_hog(image)

                # Verifier les dimensions
                if len(pixel_features) != 4096:

                    print("Erreur : dimension pixels incorrecte.")
                    skipped_images += 1
                    continue

                if len(hog_features) != 1764:

                    print("Erreur : dimension HOG incorrecte.")
                    skipped_images += 1
                    continue

                # Ajouter les caracteristiques
                X_pixels.append(pixel_features)

                X_hog.append(hog_features)

                # Ajouter le label du geste
                y.append(gesture)

                # Ajouter le participant
                participants.append(participant)

                # Conserver le chemin de l'image
                image_paths.append(str(image_path))

                valid_count += 1
                total_images += 1

            print(
                f"  {gesture} : {valid_count} images valides"
            )

    if total_images == 0:

        raise ValueError(
            "Aucune image valide trouvee. "
            "Verifiez l'organisation du dossier dataset."
        )

    # Convertir les listes en tableaux NumPy
    X_pixels = np.asarray(
        X_pixels,
        dtype=np.float32
    )

    X_hog = np.asarray(
        X_hog,
        dtype=np.float32
    )

    y = np.asarray(y)

    participants = np.asarray(participants)

    image_paths = np.asarray(image_paths)

    return (
        X_pixels,
        X_hog,
        y,
        participants,
        image_paths,
        skipped_images
    )


# ============================================================
# 5. AFFICHAGE D'UN EXEMPLE HOG
# ============================================================

def show_hog_example():

    example_path = None

    # Chercher une premiere image disponible
    for participant in PARTICIPANTS:

        for gesture in GESTURES:

            folder = DATASET_DIR / participant / gesture

            if folder.exists():

                images = sorted(folder.glob("*.png"))

                if images:

                    example_path = images[0]
                    break

        if example_path is not None:
            break

    if example_path is None:

        print("Aucune image disponible pour la visualisation.")
        return

    image = cv2.imread(
        str(example_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        return

    if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
        print("Image incorrecte pour la visualisation HOG.")
        return

    features, hog_image = extract_hog(
        image,
        visualize=True
    )

    print("\nExemple de visualisation HOG :")
    print("Image originale :", image.shape)
    print("Vecteur HOG :", features.shape)

    # Normaliser l'image HOG pour l'affichage
    hog_display = cv2.normalize(
        hog_image,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    hog_display = hog_display.astype(np.uint8)

    cv2.imshow(
        "Image originale",
        cv2.resize(image, (320, 320))
    )

    cv2.imshow(
        "Caracteristiques HOG",
        cv2.resize(
            hog_display,
            (320, 320)
        )
    )

    print("\nAppuyez sur une touche pour fermer les fenetres.")

    cv2.waitKey(0)

    cv2.destroyAllWindows()


# ============================================================
# 6. SAUVEGARDE DES CARACTERISTIQUES
# ============================================================

def save_features(
    X_pixels,
    X_hog,
    y,
    participants,
    image_paths
):

    output_file = OUTPUT_DIR / "features_dataset.npz"

    np.savez_compressed(
        output_file,
        X_pixels=X_pixels,
        X_hog=X_hog,
        y=y,
        participants=participants,
        image_paths=image_paths
    )

    print("\nFichier sauvegarde :")
    print(output_file)


# ============================================================
# 7. PROGRAMME PRINCIPAL
# ============================================================

def main():

    (
        X_pixels,
        X_hog,
        y,
        participants,
        image_paths,
        skipped_images
    ) = load_dataset()

    print("\n======================================")
    print("       RESULTATS DE L'EXTRACTION")
    print("======================================")

    print("\nNombre total d'images valides :", len(y))

    print("Images ignorees :", skipped_images)

    print("\nDimensions des donnees :")

    print(
        "X_pixels :",
        X_pixels.shape
    )

    print(
        "X_hog :",
        X_hog.shape
    )

    print(
        "y :",
        y.shape
    )

    print(
        "participants :",
        participants.shape
    )

    print("\nClasses trouvees :")

    for gesture in GESTURES:

        count = np.sum(y == gesture)

        print(
            f"{gesture} : {count} images"
        )

    print("\nImages par participant :")

    for participant in PARTICIPANTS:

        count = np.sum(
            participants == participant
        )

        print(
            f"{participant} : {count} images"
        )

    # Sauvegarder les donnees
    save_features(
        X_pixels,
        X_hog,
        y,
        participants,
        image_paths
    )

    # Visualiser un exemple HOG
    show_hog_example()

    print("\nExtraction des caracteristiques terminee !")


if __name__ == "__main__":

    main()
