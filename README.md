
# Hand Gesture Recognition

## 1. Présentation du projet

Ce projet consiste à développer un système de reconnaissance automatique de cinq gestes de la main en temps réel à partir d'une webcam.

La solution utilise des techniques classiques de vision par ordinateur et de Machine Learning, sans utiliser de réseaux de neurones, YOLO ou MediaPipe.

## 2. Gestes reconnus

Le système reconnaît les cinq gestes suivants :

- fist : poing fermé
- one_finger : un doigt levé
- two_fingers : deux doigts levés
- open_hand : main ouverte
- thumbs_up : pouce levé

Le système doit également gérer l'absence de main dans la région d'intérêt.

## 3. Architecture du projet

Le projet est organisé en plusieurs modules :

- preprocessing.py : prétraitement et segmentation de la main.
- collect_data.py : collecte des images des différents gestes.
- features.py : extraction des caractéristiques Pixels et HOG.
- train.py : entraînement des modèles KNN et SVM.
- evaluate.py : évaluation et comparaison des modèles.
- app.py : reconnaissance des gestes en temps réel.

## 4. Technologies utilisées

- Python
- OpenCV
- NumPy
- Scikit-image
- Scikit-learn
- Joblib
- Matplotlib
- Pandas

## 5. Installation

### Création de l'environnement virtuel

```bash
python -m venv venv
```

### Activation sous Windows PowerShell

```powershell
.\venv\Scripts\Activate.ps1
```

### Installation des dépendances

```bash
python -m pip install -r requirements.txt
```

## 6. Exécution du projet

Les scripts doivent être exécutés dans l'ordre suivant.

### Étape 1 : Prétraitement

```bash
python preprocessing.py
```

Cette étape permet de tester la webcam, définir la région d'intérêt (ROI), calibrer le fond et visualiser la segmentation.

### Étape 2 : Collecte des données

```bash
python collect_data.py
```

Cette étape permet de collecter les images des cinq gestes pour chaque participant.

### Étape 3 : Extraction des caractéristiques

```bash
python features.py
```

Les caractéristiques Pixels et HOG sont extraites et sauvegardées dans :

```text
dataset/features_dataset.npz
```

### Étape 4 : Entraînement des modèles

```bash
python train.py
```

Quatre modèles sont entraînés :

- M1 : Pixels + KNN
- M2 : Pixels + SVM
- M3 : HOG + KNN
- M4 : HOG + SVM

Les modèles sont sauvegardés dans le dossier models/.

### Étape 5 : Évaluation

```bash
python evaluate.py
```

Cette étape calcule :

- Accuracy
- Precision
- Recall
- F1-score
- Temps moyen de prédiction
- Matrices de confusion

Les résultats sont sauvegardés dans le dossier results/.

### Étape 6 : Reconnaissance en temps réel

```bash
python app.py
```

Cette application utilise la webcam pour détecter et reconnaître les gestes.

## 7. Résultats expérimentaux

Les résultats obtenus lors de l'expérience sont :

| Modèle | Accuracy |
|---|---:|
| Pixels + KNN | 64.40 % |
| Pixels + SVM | 73.60 % |
| HOG + KNN | 70.40 % |
| HOG + SVM | 85.60 % |

Le meilleur modèle obtenu est HOG + SVM avec une accuracy de 85.60 %.

La séparation des données utilisée est :

- Participants 01 et 02 : entraînement.
- Participant 03 : test.

## 8. Paramètres du prétraitement

- Résolution webcam : 640 × 480.
- Taille ROI : 300 × 300 pixels.
- Taille normalisée : 64 × 64 pixels.
- Seuil de segmentation : 30.
- Aire minimale du contour : 1500 pixels.
- Filtre gaussien : 5 × 5.
- Noyau morphologique : 3 × 3.



