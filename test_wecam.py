
import cv2

# Ouvrir la webcam
cap = cv2.VideoCapture(0)

# Vérifier l'ouverture
if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la webcam")
    exit()

print("Webcam ouverte avec succès !")

while True:

    # Lire une image
    ret, frame = cap.read()

    if not ret:
        print("Erreur de lecture")
        break

    # Afficher l'image
    cv2.imshow("Test Webcam", frame)

    # Quitter avec q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Libérer la webcam
cap.release()
cv2.destroyAllWindows()
