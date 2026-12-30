
import cv2
import numpy as np

# ============================================================
# 1. PARAMETRES GENERAUX
# ============================================================

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

ROI_WIDTH = 300
ROI_HEIGHT = 300

IMAGE_SIZE = 64

THRESHOLD_VALUE = 30
MIN_CONTOUR_AREA = 1500

GAUSSIAN_SIZE = (5, 5)
KERNEL_SIZE = (3, 3)

BACKGROUND_FRAMES = 20


# ============================================================
# 2. CALCUL DE LA ROI
# ============================================================

def get_roi_coordinates(frame):
    """
    Calcule une ROI centree de 300 x 300 pixels.
    Les dimensions sont adaptees a la taille reelle de la webcam.
    """

    height, width = frame.shape[:2]

    roi_width = min(ROI_WIDTH, width)
    roi_height = min(ROI_HEIGHT, height)

    x1 = (width - roi_width) // 2
    y1 = (height - roi_height) // 2

    x2 = x1 + roi_width
    y2 = y1 + roi_height

    return x1, y1, x2, y2


def extract_roi(frame):
    """
    Extrait la ROI centrale de l'image.
    """

    x1, y1, x2, y2 = get_roi_coordinates(frame)

    roi = frame[y1:y2, x1:x2].copy()

    return roi, (x1, y1, x2, y2)


# ============================================================
# 3. PRETRAITEMENT
# ============================================================

def preprocess_image(image):
    """
    Conversion en niveaux de gris,
    puis application du filtre gaussien.
    """

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        GAUSSIAN_SIZE,
        0
    )

    return blurred


# ============================================================
# 4. CALIBRATION DU FOND
# ============================================================

def calibrate_background(cap, coordinates, number_of_frames=BACKGROUND_FRAMES):
    """
    Capture plusieurs images de la ROI vide.
    Calcule leur moyenne pour obtenir le fond de reference.

    IMPORTANT :
    La main doit etre retiree pendant la calibration.
    """

    x1, y1, x2, y2 = coordinates

    images = []

    print("\nCalibration du fond...")
    print("Retirez votre main de la ROI.")
    print("Ne bougez pas la camera.")

    for i in range(number_of_frames):

        ret, frame = cap.read()

        if not ret:
            print("Erreur pendant la calibration.")
            return None

        frame = cv2.flip(frame, 1)

        roi = frame[y1:y2, x1:x2].copy()

        if roi.size == 0:
            print("Erreur : ROI vide.")
            return None

        processed = preprocess_image(roi)

        images.append(processed)

        cv2.imshow(
            "Calibration du fond",
            roi
        )

        cv2.waitKey(30)

    background = np.mean(
        images,
        axis=0
    ).astype(np.uint8)

    cv2.destroyWindow("Calibration du fond")

    print("Calibration terminee !")
    print("Vous pouvez placer votre main.")

    return background


# ============================================================
# 5. SEGMENTATION PAR SOUSTRACTION DU FOND
# ============================================================

def segment_hand(current_image, background):
    """
    Compare l'image actuelle avec le fond de reference.

    Retourne :
    - difference : difference absolue
    - mask : masque binaire
    """

    current_gray = preprocess_image(current_image)

    difference = cv2.absdiff(
        current_gray,
        background
    )

    _, mask = cv2.threshold(
        difference,
        THRESHOLD_VALUE,
        255,
        cv2.THRESH_BINARY
    )

    return difference, mask


# ============================================================
# 6. MORPHOLOGIE MATHEMATIQUE
# ============================================================

def clean_mask(mask):
    """
    Ouverture : suppression des petits bruits.
    Fermeture : reduction des petites interruptions.
    """

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        KERNEL_SIZE
    )

    opening = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    closing = cv2.morphologyEx(
        opening,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    return closing


# ============================================================
# 7. EXTRACTION DE LA MAIN
# ============================================================

def extract_hand(cleaned_mask):
    """
    Detecte les contours externes.
    Selectionne le contour de plus grande aire.
    Extrait uniquement la silhouette correspondante.
    """

    contours, _ = cv2.findContours(
        cleaned_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None, None, None, 0

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    area = cv2.contourArea(largest_contour)

    if area < MIN_CONTOUR_AREA:
        return None, None, None, 0

    x, y, w, h = cv2.boundingRect(
        largest_contour
    )

    silhouette = np.zeros_like(cleaned_mask)

    cv2.drawContours(
        silhouette,
        [largest_contour],
        -1,
        255,
        thickness=cv2.FILLED
    )

    hand = silhouette[y:y + h, x:x + w].copy()

    bbox = (x, y, w, h)

    return hand, largest_contour, bbox, area


# ============================================================
# 8. NORMALISATION 64 x 64
# ============================================================

def normalize_hand(hand):
    """
    Conserve le rapport largeur/hauteur.
    Redimensionne la silhouette.
    Centre la silhouette sur une image noire de 64 x 64.
    """

    if hand is None or hand.size == 0:
        return None

    height, width = hand.shape

    scale = min(
        IMAGE_SIZE / width,
        IMAGE_SIZE / height
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        hand,
        (new_width, new_height),
        interpolation=cv2.INTER_NEAREST
    )

    normalized = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.uint8
    )

    x_offset = (IMAGE_SIZE - new_width) // 2
    y_offset = (IMAGE_SIZE - new_height) // 2

    normalized[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return normalized


# ============================================================
# 9. CHAINE COMPLETE DE TRAITEMENT
# ============================================================

def process_roi(roi, background):
    """
    Applique toute la chaine de traitement :

    1. Segmentation
    2. Morphologie
    3. Extraction
    4. Normalisation
    """

    difference, mask = segment_hand(
        roi,
        background
    )

    cleaned_mask = clean_mask(mask)

    hand, contour, bbox, area = extract_hand(
        cleaned_mask
    )

    if hand is None:

        return {
            "present": False,
            "difference": difference,
            "mask": mask,
            "cleaned_mask": cleaned_mask,
            "hand": None,
            "contour": None,
            "bbox": None,
            "area": 0,
            "normalized": None
        }

    normalized = normalize_hand(hand)

    return {
        "present": True,
        "difference": difference,
        "mask": mask,
        "cleaned_mask": cleaned_mask,
        "hand": hand,
        "contour": contour,
        "bbox": bbox,
        "area": area,
        "normalized": normalized
    }


# ============================================================
# 10. PROGRAMME PRINCIPAL
# ============================================================

def main():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la webcam.")
        return

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    background = None

    print("\n======================================")
    print("       PREPROCESSING DE LA MAIN")
    print("======================================")
    print("b : calibrer le fond (ROI vide)")
    print("q : quitter")
    print("======================================")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Erreur de lecture de la webcam.")
                break

            frame = cv2.flip(frame, 1)

            roi, coordinates = extract_roi(frame)

            x1, y1, x2, y2 = coordinates

            if roi.size == 0:
                print("Erreur : ROI vide.")
                break

            display = frame.copy()
            contour_display = roi.copy()

            status = "Appuyez sur B pour calibrer"

            if background is not None:

                results = process_roi(
                    roi,
                    background
                )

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

                if results["present"]:

                    cv2.drawContours(
                        contour_display,
                        [results["contour"]],
                        -1,
                        (0, 255, 0),
                        2
                    )

                    x, y, w, h = results["bbox"]

                    cv2.rectangle(
                        contour_display,
                        (x, y),
                        (x + w, y + h),
                        (255, 0, 0),
                        2
                    )

                    cv2.imshow(
                        "Silhouette extraite",
                        results["hand"]
                    )

                    # Agrandissement uniquement pour l'affichage
                    normalized_display = cv2.resize(
                        results["normalized"],
                        (320, 320),
                        interpolation=cv2.INTER_NEAREST
                    )

                    cv2.imshow(
                        "Silhouette normalisee",
                        normalized_display
                    )

                    status = "Main detectee"

                else:

                    status = "Aucune main detectee"

                    cv2.imshow(
                        "Silhouette extraite",
                        np.zeros((100, 100), dtype=np.uint8)
                    )

                    cv2.imshow(
                        "Silhouette normalisee",
                        np.zeros((320, 320), dtype=np.uint8)
                    )

                cv2.imshow(
                    "Contour de la main",
                    contour_display
                )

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
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("Webcam", display)
            cv2.imshow("ROI", roi)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("b"):

                background = calibrate_background(
                    cap,
                    coordinates
                )

            elif key == ord("q"):
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("\nWebcam liberee.")
        print("Fin du preprocessing.")


if __name__ == "__main__":
    main()
