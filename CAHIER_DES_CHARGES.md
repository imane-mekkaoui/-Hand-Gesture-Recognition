# CAHIER DES CHARGES
## Hand Gesture Recognition – Reconnaissance intelligente des gestes de la main

### 1. Présentation du projet

Le projet consiste à concevoir et développer un système intelligent capable de reconnaître automatiquement des gestes de la main à partir d'images et, lorsque les données le permettent, de séquences vidéo.

Le système exploitera des techniques de vision par ordinateur et de Machine Learning afin d'identifier les gestes, d'extraire leurs caractéristiques visuelles et de prédire la classe correspondante.

L'objectif est de développer une solution fonctionnelle, précise et suffisamment rapide pour permettre la reconnaissance des gestes en temps réel à partir d'une webcam, sur un ordinateur utilisant principalement le CPU.

Le projet s'appuiera exclusivement sur des datasets publics existants. Aucune collecte manuelle auprès de participants ne sera réalisée.

### 2. Objectifs principaux

Le système devra permettre de :

- Reconnaître un ensemble diversifié de gestes de la main.
- Prendre en charge les gestes réalisés avec une seule main et avec deux mains.
- Reconnaître des gestes statiques et étudier les gestes dynamiques lorsque des données temporelles adaptées sont disponibles.
- Exploiter des techniques de détection et de suivi des mains.
- Extraire les caractéristiques géométriques des mains à l'aide de MediaPipe.
- Développer et comparer plusieurs modèles de Machine Learning.
- Évaluer objectivement les performances des modèles.
- Effectuer des prédictions sur des images et en temps réel avec une webcam.
- Fournir une interface permettant de visualiser les résultats de reconnaissance.

### 3. Périmètre fonctionnel

#### 3.1 Types de gestes

Le système devra couvrir plusieurs catégories :

**Gestes statiques à une main**
- Main ouverte.
- Poing fermé.
- Pouce levé et pouce baissé.
- Signe de victoire.
- Pointage.
- Gestes directionnels.
- Gestes de communication et symboliques.

**Gestes statiques à deux mains**
- Gestes nécessitant la coordination des deux mains.
- Configurations particulières des deux mains.
- Gestes dont la signification dépend de la position relative des mains.

**Gestes dynamiques**

Lorsque des datasets vidéo ou séquentiels adaptés seront disponibles, le projet étudiera également les gestes nécessitant un mouvement dans le temps.

L'analyse dynamique pourra exploiter l'évolution des positions des mains, des trajectoires et des caractéristiques entre plusieurs images.

Les gestes sensibles présents dans les datasets pourront être conservés, sans exclusion arbitraire, sous réserve du respect des licences et des conditions d'utilisation des données.

#### 3.2 Nombre de classes

L'objectif est de viser environ **50 à 60 classes de gestes distinctes**, voire davantage si les datasets permettent de les identifier et de les valider correctement.

Ce nombre représente un objectif et non une quantité à atteindre artificiellement.

Chaque classe devra :
- Correspondre à un geste identifiable.
- Posséder une définition claire.
- Être suffisamment représentée.
- Être distinguable des autres classes.
- Être compatible avec les méthodes de reconnaissance retenues.

Les classes provenant de plusieurs datasets ne devront pas être fusionnées uniquement parce que leurs noms se ressemblent.

### 4. Sources de données

Le projet utilisera des jeux de données publics.

**Datasets déjà disponibles dans le projet :**

| Dataset | Contenu | Volume annoncé |
|---|---|---:|
| ASL-HG | Images de gestes, 36 classes | 36 000 images |
| HaGRIDv2 512 px | Gestes variés, une ou deux mains | 89 064 images |
| LeapGestRecog | Gestes réalisés par plusieurs sujets | 20 000 images |

Ces datasets constituent la base de travail actuelle.

Les autres sources publiques pourront être étudiées uniquement si elles apportent une réelle valeur au projet, notamment pour augmenter la diversité des gestes ou apporter des données temporelles.

Le dataset Kaggle Hand Gesture Recognition Dataset devra également être pris en compte dans l'étude des sources demandées par le professeur.

**Contraintes sur les données :**
- Conserver les datasets originaux intacts.
- Ne pas télécharger des données déjà présentes.
- Vérifier les annotations, les classes et les licences.
- Identifier les doublons et les images inutilisables.
- Vérifier les différences entre les sources.
- Éviter les fuites de données entre entraînement et test.
- Conserver la provenance de chaque image.

### 5. Préparation et traitement des images

Les données devront être analysées avant leur utilisation.

Le traitement pourra comprendre :

- Vérification de l'intégrité des images.
- Détection des fichiers corrompus.
- Identification des doublons.
- Vérification de la qualité et de la résolution.
- Harmonisation des formats.
- Redimensionnement lorsque nécessaire.
- Normalisation des valeurs.
- Augmentation de données pour améliorer la robustesse.

Les transformations devront être justifiées par les besoins des modèles.

Les images brutes ne devront jamais être modifiées directement.

### 6. Détection et extraction des caractéristiques avec MediaPipe

MediaPipe Hands constituera une méthode centrale du projet.

Il devra permettre de détecter les mains et d'extraire leurs 21 points caractéristiques (*landmarks*).

Chaque point contient trois coordonnées :

- X : position horizontale.
- Y : position verticale.
- Z : profondeur relative.

**Dimensions des caractéristiques :**

| Configuration | Nombre de caractéristiques |
|---|---:|
| Une main | 21 × 3 = 63 |
| Deux mains | 42 × 3 = 126 |

Les coordonnées devront être normalisées afin de réduire leur dépendance à la position et à la taille de la main dans l'image.

Des caractéristiques supplémentaires pourront être étudiées :
- Distances entre les articulations.
- Angles entre les doigts.
- Distances entre les doigts et la paume.
- Relations spatiales entre les deux mains.
- Orientation de la main.
- Trajectoires temporelles pour les gestes dynamiques.

La gestion des cas où une ou deux mains ne sont pas détectées devra être prévue.

### 7. Développement des modèles d'intelligence artificielle

Le projet devra développer et comparer plusieurs approches.

#### 7.1 Modèles classiques de Machine Learning

Les deux modèles principaux imposés par le professeur seront :

**Random Forest**
- Classification à partir des landmarks.
- Combinaison de plusieurs arbres de décision.
- Analyse de l'importance des caractéristiques.
- Optimisation des hyperparamètres.

**Support Vector Machine (SVM)**
- Classification des gestes à partir des caractéristiques extraites.
- Étude de différents noyaux, notamment linéaire et RBF.
- Optimisation des hyperparamètres.

Les deux modèles seront développés avec Scikit-learn.

#### 7.2 Approches complémentaires de Deep Learning

Pour enrichir le projet, des approches complémentaires pourront être expérimentées :

- CNN pour apprendre directement des caractéristiques visuelles à partir des images.
- Transfer Learning avec un modèle préentraîné adapté à la classification d'images.
- Comparaison entre classification sur images et classification sur landmarks.
- Fusion des caractéristiques visuelles et géométriques si elle apporte une amélioration mesurable.

Ces approches complémentaires ne devront pas remplacer les modèles SVM et Random Forest demandés par le professeur.

#### 7.3 Reconnaissance dynamique

Pour les données réellement séquentielles, le projet pourra étudier :
- LSTM ou GRU.
- Modèles temporels adaptés aux séquences.
- Analyse des trajectoires des landmarks.
- Classification de séquences de mouvements.

Une séquence temporelle ne devra pas être simulée à partir d'images indépendantes.

### 8. Entraînement et validation

Les données devront être séparées en trois ensembles :

- Entraînement : apprentissage des modèles.
- Validation : réglage et sélection des modèles.
- Test : évaluation finale indépendante.

Le découpage devra tenir compte des sujets lorsque les annotations le permettent, afin d'éviter qu'un même sujet soit présent dans plusieurs ensembles.

Les données provenant de différentes sources devront être suivies séparément pour identifier les éventuels biais liés aux datasets.

L'entraînement devra comprendre :
- Recherche des hyperparamètres.
- Validation des performances.
- Comparaison des configurations.
- Sauvegarde du meilleur modèle.
- Reproductibilité des expériences.

### 9. Évaluation des performances

Les modèles seront évalués à l'aide de métriques adaptées à la classification multiclasse.

| Métrique | Objectif |
|---|---|
| Accuracy | Mesurer le taux global de bonnes prédictions |
| Precision | Mesurer la fiabilité des prédictions |
| Recall | Mesurer la capacité à retrouver les gestes |
| F1-score | Équilibrer précision et rappel |
| Macro-F1 | Évaluer équitablement les différentes classes |
| Confusion Matrix | Identifier les confusions entre gestes |
| Latency | Mesurer le temps nécessaire à une prédiction |
| FPS | Mesurer la fluidité de la reconnaissance |

L'évaluation devra également examiner :
- Les performances par classe.
- Les gestes difficiles à reconnaître.
- Les erreurs de détection des mains.
- La robustesse aux changements d'éclairage.
- Les variations de position et d'orientation.
- La généralisation à des sujets ou sources non utilisés pendant l'entraînement.
- La performance des gestes à une main et à deux mains.

Les résultats des modèles devront être comparés dans un tableau synthétique.

### 10. Application de reconnaissance

Une application interactive sera développée avec Python et Streamlit.

Elle devra proposer les fonctionnalités suivantes :

**Mode image**
- Importer une image.
- Afficher l'image.
- Détecter les mains.
- Visualiser les landmarks.
- Afficher le geste prédit.
- Afficher le score de confiance lorsque le modèle le fournit.

**Mode webcam**
- Activer la webcam.
- Détecter les mains en temps réel.
- Reconnaître le geste.
- Afficher le résultat directement sur l'image.
- Afficher les informations de performance, notamment les FPS et la latence.

**Interface**
- Présentation du projet.
- Sélection du modèle disponible.
- Visualisation de la prédiction.
- Affichage des informations de reconnaissance.
- Gestion des erreurs et de l'absence de détection.

L'application devra fonctionner sur CPU sans nécessiter de GPU dédié.

### 11. Technologies utilisées

| Domaine | Technologies |
|---|---|
| Langage | Python |
| Vision par ordinateur | OpenCV |
| Détection des mains | MediaPipe Hands |
| Manipulation des données | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Deep Learning complémentaire | PyTorch ou TensorFlow/Keras |
| Visualisation | Matplotlib, Seaborn |
| Application | Streamlit |
| Sauvegarde des modèles | Joblib |
| Environnement | Python, venv |

Les bibliothèques seront installées uniquement lorsqu'elles seront nécessaires.

### 12. Contraintes techniques

- Fonctionnement principal sur CPU.
- Reconnaissance en temps réel.
- Utilisation exclusive de données publiques existantes.
- Respect des licences des datasets.
- Conservation des données brutes.
- Absence de fuite entre les ensembles de données.
- Code réutilisable et organisé.
- Résultats reproductibles.
- Gestion des erreurs et des cas de détection impossible.
- Limitation des fichiers et des dépendances inutiles.

### 13. Livrables attendus

Le projet devra aboutir aux résultats concrets suivants :

1. Un ensemble de datasets publics vérifiés et documentés.
2. Un catalogue des classes retenues et de leur provenance.
3. Un dataset préparé pour l'apprentissage.
4. Une méthode de détection et d'extraction des landmarks.
5. Un modèle Random Forest entraîné.
6. Un modèle SVM entraîné.
7. Des modèles complémentaires si leur intérêt est démontré.
8. Un rapport comparatif des performances.
9. Une application fonctionnelle de reconnaissance sur image et webcam.
10. Une documentation technique expliquant les choix et le fonctionnement du système.
11. Un rapport final présentant la méthodologie, les expériences, les résultats et les limites.

### 14. Critères de réussite

Le projet sera considéré comme réussi si :

- Les datasets sont exploités correctement et leurs classes sont documentées.
- La reconnaissance des gestes fonctionne sur des images indépendantes.
- Les modèles SVM et Random Forest sont entraînés et comparés.
- Les performances sont mesurées avec plusieurs métriques.
- Les gestes à une main et à deux mains sont pris en charge lorsque les données le permettent.
- Les limites de reconnaissance sont identifiées et analysées.
- L'application permet de tester une image et d'utiliser une webcam.
- La reconnaissance fonctionne sur CPU avec une fluidité mesurée.
- Les résultats peuvent être reproduits à partir du code et de la documentation.

### 15. Résultat final attendu

À la fin du projet, nous disposerons d'un système intelligent de reconnaissance des gestes de la main capable d'identifier plusieurs dizaines de gestes à partir d'images et, selon les données disponibles, de séquences temporelles.

Le projet combinera la vision par ordinateur, l'extraction de caractéristiques avec MediaPipe et plusieurs algorithmes d'intelligence artificielle.

La solution finale devra être évaluée scientifiquement, présentée à travers une application interactive et accompagnée d'une documentation technique complète.
