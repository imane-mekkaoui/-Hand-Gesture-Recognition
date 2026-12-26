# Hand Gesture Recognition

Mini-projet de reconnaissance de gestes de la main à partir d'une image ou d'une capture webcam.

Le système détecte les mains avec MediaPipe, calcule des caractéristiques géométriques, puis prédit le geste avec un SVM linéaire (modèle principal) ou un Random Forest (modèle de comparaison).

## Installation

Cloner le dépôt, puis récupérer le modèle Random Forest suivi par Git LFS :

```powershell
git lfs install
git clone https://github.com/imane-mekkaoui/-Hand-Gesture-Recognition.git
cd -- -Hand-Gesture-Recognition
git lfs pull
```

Les images brutes ne sont pas dans ce dépôt. L'application de démonstration utilise les modèles déjà enregistrés dans `models/` et le fichier `datasets/prepared/classes.json`.

## Datasets

Les images restent hors de GitHub. Elles se téléchargent depuis les sources officielles :

- ASL-HG : [https://huggingface.co/datasets/juanjodurillo/asl-hg](https://huggingface.co/datasets/juanjodurillo/asl-hg)
- LeapGestRecog : [https://www.kaggle.com/datasets/gti-upm/leapgestrecog](https://www.kaggle.com/datasets/gti-upm/leapgestrecog)
- HaGRID : [https://github.com/hukenovs/hagrid](https://github.com/hukenovs/hagrid)

Après téléchargement, placer les fichiers dans :

```text
datasets/raw/asl_hg_hf/
datasets/raw/leapGestRecog/
datasets/raw/hagrid_v2_512px/
```

Avec uv installé, créer un environnement Python 3.13 neuf. Si .venv313 contient déjà les dépendances, passer directement au lancement. Les modèles exigent scikit-learn 1.10.0.

```powershell
uv venv --python 3.13 --seed .venv313
.\.venv313\Scripts\python.exe -m pip install -r requirements.txt
```

## Lancement

```powershell
.\.venv313\Scripts\python.exe -m streamlit run app.py
```

L'application s'ouvre ensuite dans le navigateur. Le premier chargement peut prendre quelques secondes, surtout pour le Random Forest.

## Utilisation

1. Choisir une photo, ou utiliser la caméra.
2. Pour une photo, présenter la main clairement puis cliquer sur **Reconnaître la lettre** ou **Reconnaître le geste**.
3. Pour la caméra, cliquer sur **Démarrer**, vérifier l'aperçu en direct, puis cliquer sur **Commencer la reconnaissance**.
4. Pour J et Z, maintenir la position initiale puis effectuer le mouvement.
5. Cliquer sur **Arrêter** pour fermer la caméra.
6. Lire la lettre ou le geste reconnu.

Si le geste n'est pas reconnu, l'application l'indique simplement et propose de réessayer.

## Modèles

Les modèles de référence sont déjà sauvegardés :

- `models/svm_linear_reference.joblib`
- `models/random_forest_reference.joblib`

L'application ne réentraîne jamais ces modèles.

Le document technique du projet est dans `docs/document_technique.pdf`.

## Performances déjà validées

Sur les images du test où MediaPipe a détecté au moins une main :

| Modèle | Accuracy | Macro-F1 |
|---|---:|---:|
| Random Forest | 72,1 % | 72,9 % |
| SVM linéaire | 86,7 % | 84,0 % |

## Limites

- MediaPipe peut rater certains détails de la main.
- ASL-HG est plus difficile que HaGRID.
- Le chiffre ASL `0` reste très mal reconnu.
- Les gestes à deux mains restent plus fragiles, car le modèle de référence utilise surtout la première main retenue.

## Évaluer les prétraitements

Les commandes suivantes utilisent PowerShell à la racine du dépôt. Le test ASL-HG téléchargé localement est ignoré par Git. Sur une autre machine, récupérer le fichier public avant la première exécution.

~~~powershell
$dir = "datasets/raw/asl_hg_hf/data"
New-Item -ItemType Directory -Force -Path $dir
curl.exe -fL https://huggingface.co/datasets/juanjodurillo/asl-hg/resolve/main/data/test-00000-of-00001.parquet -o "$dir/test-00000-of-00001.parquet"
~~~

~~~powershell
$python = ".\.venv313\Scripts\python.exe"
& $python -m unittest test_preprocess
& $python -m src.evaluate --n 4 --out reports/reproduction
~~~

Le script contrôle chaque empreinte, puis compare les quatre variantes sur quatre exemples par sujet et par classe (216 images, graine 22). Le SVM compare les 60 classes sans marge de recadrage. Les échecs comptent dans l’exactitude. Les métriques macro portent sur les classes vraies. Le temps inclut la première passe caméra et le classement éventuel, hors décodage et interface. Les fichiers de référence sont dans reports/preprocessing (metrics.csv, predictions.csv, comparison.png et examples.png).

Pour toutes les images ASL-HG, utiliser --n 0. Pour les 8 605 images, fournir aussi datasets/raw/hagrid_v2_512px/test/test-00000-of-00001.parquet conforme au catalogue, puis lancer la commande suivante.

~~~powershell
& $python -m src.evaluate --all-sources --n 0 --out reports/full
~~~

Dans Streamlit, ouvrir « Prétraitements avant détection » avant de démarrer la caméra. Les deux cases sont indépendantes. Landweber précède CLAHE et utilise par défaut un flou horizontal de sept pixels. Les réglages sont communs aux photos et au direct. Les deux filtres sont désactivés par défaut.

## Reconstruire les données et entraîner les modèles

Ces commandes demandent les trois corpus complets, y compris les annotations HaGRID par partition. Le fichier de test seul suffit pour la comparaison précédente. Utiliser une copie de travail pour régénérer les tables et rapports. Le dernier script sélectionne les paramètres sur la validation et évalue les deux modèles sur le test. Il écrit reports/classical_train_results.json et conserve les modèles Joblib livrés.

~~~powershell
$python = ".\.venv313\Scripts\python.exe"
$env:MPLBACKEND = "Agg"
& $python src/data/exploration.py
& $python src/data/prepare.py
& $python src/features/mediapipe_probe.py extract-hagrid
& $python src/features/mediapipe_probe.py extract-asl
& $python src/features/geometric_features.py
& $python src/models/classical_train.py
~~~
