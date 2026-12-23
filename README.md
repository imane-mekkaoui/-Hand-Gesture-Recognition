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

Dans le dossier du projet :

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Lancement

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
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
