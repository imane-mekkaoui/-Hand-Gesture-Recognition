# PROJECT STATUS

Date : 22 décembre 2026  
Référence : `CAHIER_DES_CHARGES.md`  
Phase actuelle : extraction MediaPipe HaGRID terminée. ASL-HG conservé pour classification directe des images.

## Fait

- Datasets de base dans `datasets/raw` : ASL-HG, HaGRIDv2 512 px, LeapGestRecog.
- LeapGestRecog = dataset Kaggle Hand Gesture Recognition Database, déjà présent.
- Analyse en lecture seule des 145 064 images : `reports/DATA_ANALYSIS.md`.
- Catalogue des 80 labels bruts : `datasets/metadata/class_catalog.json`.
- 0 image illisible.
- Paquets d’analyse installés dans `.venv` : numpy, pandas, pillow, pyarrow, matplotlib.

## Points relevés

- ASL-HG : participants et hashes séparés entre train et test ; copies exactes P5/P6 pour `I` et `V`.
- HaGRID : utilisateurs séparés entre splits ; 1 image `no_gesture` identique entre train et test ; landmarks 2D parfois incomplets.
- LeapGestRecog : 388 groupes de frames identiques ; 142 hashes communs entre `02/08_palm_moved` et `05/08_palm_moved`.
- Aucun hash commun entre les trois datasets. Aucune fusion de classes.
- Modèle principal : 60 classes préfixées, 33 HaGRID + ASL `0` et `A`–`Z`.
- Références préparées dans `datasets/prepared/` : 113 934 images, sans copie des bruts.
- Splits : HaGRID officiels ; ASL train P1–P6, val P7–P8, test P9–P10.
- Déduplication sur les références seulement : 516 copies retirées. Aucun hash commun entre train, val et test.
- Sonde MediaPipe 1.5.0 (`src/features/mediapipe_probe.py`) sur 493 images préparées : HaGRID 304, ASL-HG 189. Images brutes inchangées. Aucun entraînement.
- Extraction HaGRID : `datasets/landmarks/hagrid_mediapipe.parquet`, 87 435 images, config originale / `num_hands=2` / seuil 0,5 / sans padding. 81 593 succès, 5 842 échecs. ASL-HG non extrait.

## Non commencé

- Random Forest et SVM
- Modèles complémentaires éventuels
- Application Streamlit
- Documentation et rapport final

## Prochaine étape

Validation de l’extraction HaGRID, puis entraînement Random Forest et SVM. ASL-HG reste en classification directe des images.
