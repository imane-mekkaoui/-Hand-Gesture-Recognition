# Audit P0 — Hand Gesture Recognition

Date : 22 décembre 2026  
Dossier projet : `C:\Users\dell\Documents\projet_computerVision`  
Périmètre : inventaire du projet, des datasets déjà présents, du matériel et de l’environnement. Aucun prétraitement. Aucun entraînement.

## 1. État du dossier projet

Le workspace contient aujourd’hui :

- `.venv` — Python 3.13.5, presque vide (`datasets` présent, pas de NumPy / OpenCV / MediaPipe / PyTorch / Streamlit)
- `datasets/raw/asl_hg_hf`
- `datasets/raw/hagrid_v2_512px`
- `datasets/raw/leapGestRecog`
- `datasets/metadata`
- `reports`

Absents : `src/`, `notebooks/`, `app/`, `models/`, `tests/`, `configs/`, `requirements.txt`, `README.md`, dépôt Git.

Deux anciens projets restent hors du workspace et n’ont pas été déplacés :

- `C:\Users\dell\Documents\computer_vision_projet` — données ASL-HG, HaGRID, ISL, LSWH100, rapports d’étude
- `C:\Users\dell\Documents\computer-vision\projet` — code, HaGRID extrait, LeapGestRecog, LSF, sous-ensemble 512 px

## 2. Matériel et contraintes

| Élément | Constat |
|---|---|
| CPU | Intel Core i7-8650U, 4 cœurs / 8 threads |
| RAM | 31,88 Go |
| GPU | Intel UHD Graphics 620, pas de GPU NVIDIA, `nvidia-smi` absent |
| Webcam | Integrated Webcam, statut OK |
| Disque | C: 475,78 Go, **16,45 Go libres** |

Conséquences :

- HaGRIDv2 Full HD (~1,5 To) ne tient pas.
- La release officielle 512 px (~119,4 Go) ne tient pas.
- L’entraînement devra se faire sur CPU, sauf usage ultérieur d’un accélérateur externe.

## 3. Datasets déjà dans le projet

### 3.1 ASL-HG (Hugging Face)

- Chemin : `datasets/raw/asl_hg_hf`
- Source : `juanjodurillo/asl-hg`, images traitées, licence CC BY 4.0
- Origine : Mendeley `10.17632/j4y5w2c8w9.1`
- 36 000 images, 36 classes (`0`–`9`, `A`–`Z`), 10 participants
- Split participant-disjoint : train P1–P8 = 28 800 ; test P9–P10 = 7 200
- SHA256 des deux Parquet revérifiés le 22 décembre 2026 : conformes à `split_audit.json`
- Les images restent dans les Parquet

### 3.2 HaGRIDv2 512 px — sous-ensemble local

- Chemin : `datasets/raw/hagrid_v2_512px`
- Copie depuis `computer-vision\projet\Data\_telechargement`, originaux conservés
- 22 Parquet, 89 064 images, 34 labels
- train 83 964 / val 1 700 / test 3 400
- SHA256 des Parquet et de `annotations_v2.zip` : identiques à la source
- Annotations officielles : 34 JSON par split ; 13 fichiers `.ipynb_checkpoints` viennent de l’archive d’origine
- Ce n’est **pas** le corpus Full HD de 1 086 158 images, ni la release 512 px complète
- Licence : variante HaGRID de CC BY-SA 4.0, le PDF local précise que ce n’est pas une licence Creative Commons standard. L’article arXiv:2412.01508 indique un usage de recherche non commercial.

### 3.3 LeapGestRecog

- Chemin : `datasets/raw/leapGestRecog`
- Copie depuis `computer-vision\projet\Data\leapGestRecog`, originaux conservés
- 20 000 PNG infrarouges, 640×240, mode L, 0 image illisible
- 10 sujets (`00`–`09`) × 10 gestes × 200 images
- SHA256 : 20 000 / 20 000 identiques à la source
- Source officielle : Kaggle `gti-upm/leapgestrecog`, licence CC BY-NC-SA 4.0
- Les 200 images d’un couple sujet/geste sont des frames d’un même enregistrement

## 4. Données encore hors du projet

| Source | Emplacement | Contenu observé | Copie dans le projet |
|---|---|---|---|
| ASL-HG brut | `computer_vision_projet\data\raw` | ZIP 36 000 images + extraction | Non. Le projet utilise déjà la version HF traitée |
| HaGRID extrait | `computer-vision\projet\Data\hagrid` | 14 850 images | Non. Le sous-ensemble 512 px est déjà dans le projet |
| ISL Mendeley | `computer_vision_projet\data\raw\isl_mendeley` | 14 347 images, 26 lettres | Non |
| LSWH100 | `computer_vision_projet\data\raw\lswh100` | 12 000 images, 100 classes, données synthétiques | Non |
| LSF | `computer-vision\projet\Data\lsf` | 802 images, alphabet LSF | Non |

Ces copies n’ont pas été faites : l’espace disque est limité, et P0 n’autorise pas à élargir l’acquisition sans validation.

## 5. Classes disponibles sans fusion

Les labels restent séparés. Aucune fusion n’a été faite.

| Dataset | Labels | Images dans le projet |
|---|---:|---:|
| HaGRIDv2 512 px | 34 | 89 064 |
| ASL-HG | 36 | 36 000 |
| LeapGestRecog | 10 | 20 000 |
| **Total brut** | **80** | **145 064** |

Le cahier demande 50 à 60 classes. Les 80 labels bruts dépassent déjà cette fourchette. Une réduction éventuelle devra être justifiée sémantiquement, dataset par dataset. Des noms proches existent (`palm` / `01_palm`, `fist` / `03_fist`, `ok` / `07_ok`, lettres ASL / LSF / ISL) : ils ne sont pas fusionnés ici.

Gestes bimanuels HaGRID déjà identifiés dans l’étude précédente : `hand_heart`, `hand_heart2`, `thumb_index2`, `timeout`, `holy`, `take_picture`, `xsign`.  
ASL-HG décrit le chiffre `0` comme un signe à deux mains.  
LeapGestRecog est monomanuel, infrarouge, fond contrôlé.

Séquences temporelles locales : les frames LeapGestRecog. Aucune vidéo Jester n’est présente.

## 6. Environnement logiciel

| Interpréteur | Python | Paquets utiles observés |
|---|---|---|
| `.venv` du projet | 3.13.5 | presque aucun ; `datasets` seulement |
| `computer_vision_projet\.venv` | 3.10.20 | NumPy, Pandas, OpenCV, MediaPipe, scikit-learn, Streamlit, PyArrow ; pas de PyTorch |
| Anaconda système | 3.13.5 | non retenu comme environnement du projet |

PyTorch / TensorFlow ne sont pas installés dans le venv du projet. Ils seront nécessaires plus tard, pas en P0.

## 7. Points bloquants

1. Espace disque : 16,45 Go libres.
2. Pas de GPU CUDA.
3. Environnement du projet non installé.
4. Architecture logicielle du cahier pas encore créée.
5. HaGRID Full HD et 512 px complet impossibles localement.
6. L’ancien projet `computer-vision\projet\src\collecte.py` collecte des landmarks webcam. Le cahier actuel interdit toute collecte manuelle : ce code ne doit pas être repris tel quel.

## 8. Décision demandée

P0 est prêt pour validation. La suite possible, après accord :

1. Clôturer P0 et n’installer l’environnement qu’ensuite.
2. Copier d’autres datasets déjà locaux (ISL, LSF, LSWH100), seulement si l’espace disque le permet.
3. Passer à P2 sur les trois datasets déjà dans `datasets/raw`, sans entraînement.

Aucun téléchargement supplémentaire n’est nécessaire pour commencer l’exploration des données déjà présentes.
