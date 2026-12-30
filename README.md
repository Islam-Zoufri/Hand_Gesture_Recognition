# Hand Gesture Recognition

## 1. Présentation du projet

Ce projet consiste à développer un système de reconnaissance automatique de cinq gestes de la main en temps réel à partir d'une webcam.

La solution repose sur des techniques classiques de vision par ordinateur et de Machine Learning, sans utiliser de réseaux de neurones, YOLO ou MediaPipe.

## 2. Gestes reconnus

Le système reconnaît cinq gestes :

| Classe | Description |
|---|---|
| `fist` | Poing fermé |
| `one_finger` | Un doigt levé |
| `two_fingers` | Deux doigts levés |
| `open_hand` | Main ouverte |
| `thumbs_up` | Pouce levé |

Le système doit également gérer l'absence de main dans la région d'intérêt.

## 3. Architecture du projet

Le projet est organisé en plusieurs modules :

- `preprocessing.py` : prétraitement et segmentation de la main.
- `collect_data.py` : collecte des images des différents gestes.
- `features.py` : extraction des caractéristiques Pixels et HOG.
- `train.py` : entraînement des modèles KNN et SVM.
- `evaluate.py` : évaluation et comparaison des modèles.
- `app.py` : reconnaissance des gestes en temps réel.

## 4. Technologies utilisées

- Python 3.12
- OpenCV 5.1.0
- NumPy
- Scikit-image
- Scikit-learn
- Joblib
- Matplotlib
- Pandas

## 5. Installation

### 5.1. Cloner le dépôt

```cmd
git clone https://github.com/Islam-Zoufri/Hand_Gesture_Recognition.git
cd Hand_Gesture_Recognition
```

### 5.2. Créer un environnement virtuel

```cmd
py -3.12 -m venv venv
```

### 5.3. Activer l'environnement virtuel sous Windows CMD

```cmd
venv\Scripts\activate
```

### 5.4. Installer les dépendances

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Exécution du projet

Les scripts sont utilisés dans l'ordre suivant :

### Étape 1 : Prétraitement

```cmd
python preprocessing.py
```

Cette étape permet de tester la webcam, de définir la région d'intérêt (ROI), de calibrer le fond et de visualiser la segmentation.

### Étape 2 : Collecte des données

```cmd
python collect_data.py
```

Cette étape permet de collecter les images des cinq gestes.

### Étape 3 : Extraction des caractéristiques

```cmd
python features.py
```

Deux représentations sont utilisées :

- Pixels bruts : vecteur de 4096 caractéristiques.
- HOG : descripteurs de forme et de contours.

Les caractéristiques extraites sont sauvegardées dans le dossier `dataset/`.

### Étape 4 : Entraînement des modèles

```cmd
python train.py
```

Quatre configurations sont comparées :

- M1 : Pixels + KNN
- M2 : Pixels + SVM
- M3 : HOG + KNN
- M4 : HOG + SVM

Les modèles entraînés sont sauvegardés dans `models/`.

### Étape 5 : Évaluation

```cmd
python evaluate.py
```

L'évaluation comprend :

- Accuracy
- Precision
- Recall
- F1-score
- Temps moyen de prédiction
- Matrices de confusion

Les résultats sont sauvegardés dans `results/`.

### Étape 6 : Reconnaissance en temps réel

```cmd
python app.py
```

Cette application utilise la webcam pour segmenter la main et reconnaître le geste en temps réel.

## 7. Résultats expérimentaux

Les résultats obtenus lors de l'expérience sont :

| Modèle | Accuracy |
|---|---:|
| Pixels + KNN | 64.40 % |
| Pixels + SVM | 73.60 % |
| HOG + KNN | 70.40 % |
| HOG + SVM | 85.60 % |

Le meilleur résultat est obtenu avec la configuration HOG + SVM, avec une accuracy de 85.60 %.

La séparation des données utilisée est :

- Participants 01 et 02 : entraînement.
- Participant 03 : test.

Les matrices de confusion et le tableau comparatif sont disponibles dans le dossier `results/`.

## 8. Paramètres du prétraitement

- Résolution webcam : 640 × 480 pixels.
- Taille de la ROI : 300 × 300 pixels.
- Taille normalisée : 64 × 64 pixels.
- Seuil de segmentation : 30.
- Aire minimale du contour : 1500 pixels.
- Filtre gaussien : 5 × 5.
- Noyau morphologique : 3 × 3.

## 9. Dépôt GitHub

Code source et résultats expérimentaux :

https://github.com/Islam-Zoufri/Hand_Gesture_Recognition