# Analyse des données

Date : 22 décembre 2026  
Périmètre : ASL-HG, HaGRIDv2 512 px, LeapGestRecog.  
Méthode : lecture seule via `src/data/exploration.py`. Aucune image brute n’a été modifiée. Aucun entraînement.

## 1. Totaux

| Dataset | Images lues | Images illisibles | Labels |
|---|---:|---:|---:|
| ASL-HG | 36 000 | 0 | 36 |
| HaGRIDv2 512 px | 89 064 | 0 | 34 |
| LeapGestRecog | 20 000 | 0 | 10 |
| **Total** | **145 064** | **0** | **80 labels bruts, non fusionnés** |

## 2. ASL-HG

- Format : JPEG RGB dans deux Parquet.
- Train : 28 800 images, P1–P8, 800 images par classe.
- Test : 7 200 images, P9–P10, 200 images par classe.
- 36 classes parfaitement équilibrées : `0`–`9`, `A`–`Z`.
- Aucun participant commun entre train et test.
- Aucune image identique entre train et test.
- Dimensions variables : 7 707 tailles distinctes en train, 2 089 en test. Les images sont déjà recadrées, souvent autour de 120×210.
- Doublons exacts internes : 459 groupes, 596 copies supplémentaires. Exemples : `P1_0_29.jpg` et `P1_0_30.jpg`.
- `J` et `Z` sont des signes de mouvement capturés en pose fixe.

ASL-HG apporte l’alphabet et les chiffres. Ce n’est pas le même domaine visuel que HaGRID : fond souvent nettoyé, main déjà segmentée.

## 3. HaGRIDv2 512 px

- Format : JPEG RGB, côté minimum 512 px pour les 89 064 images.
- Train 83 964 / val 1 700 / test 3 400.
- 33 classes à 2 500 / 50 / 100 images. `no_gesture` : 1 464 / 50 / 100.
- Les 89 064 UUID du sous-ensemble sont tous présents dans les annotations.
- Aucun écart entre le label Parquet et les labels d’annotation.
- Landmarks 2D présents pour les 89 064 images.
- Utilisateurs distincts : train 16 909, val 526, test 1 567.
- Aucun `user_id` commun entre train, val et test.
- 476 images train sans `user_id`.
- Images avec deux boîtes : train 32 818, val 718, test 1 311. Une seconde boîte n’implique pas toujours un geste bimanuel : la deuxième main peut être au repos.
- Classes bimanuelles du sous-ensemble : 17 500 train, 350 val, 700 test.
- Doublons exacts : 16 groupes, 18 copies supplémentaires.
- Fuite train/test : 1 image `no_gesture` identique  
  `train/no_gesture/d8c3b959-b4c6-4afd-ada6-7585753214fb.jpg`  
  `test/no_gesture/624c039b-989a-4352-90d6-b47394ecd328.jpg`

HaGRID est la source principale pour les gestes de communication, une main et deux mains, avec arrière-plans variés.

## 4. LeapGestRecog

Le dataset Kaggle **Hand Gesture Recognition Database** (`gti-upm/leapgestrecog`) est déjà dans le projet. Il n’a pas été retéléchargé.

- 20 000 PNG infrarouges, 640×240, mode L.
- 10 sujets × 10 gestes × 200 frames.
- 0 image illisible.
- Doublons exacts : 388 groupes, 392 copies supplémentaires.
- 246 frames identiques à la frame précédente du même dossier.
- Sujet `02` / `08_palm_moved` : 142 hashes communs avec le sujet `05` / `08_palm_moved`, soit 71,7 % des hashes uniques du dossier `02`.

LeapGestRecog est un domaine différent : infrarouge, fond contrôlé, une main. Les 200 frames d’un dossier sont un enregistrement continu d’une pose tenue, pas 200 images indépendantes. Un split aléatoire par frame fuiterait le sujet et la séquence.

## 5. Différences entre sources

| Critère | ASL-HG | HaGRIDv2 512 px | LeapGestRecog |
|---|---|---|---|
| Couleur | RGB | RGB | Infrarouge, niveaux de gris |
| Résolution | petite, variable | min 512 px | 640×240 |
| Sujets | P1–P10 | `user_id` HaGRID | 00–09 |
| Mains | surtout une main ; `0` décrit comme bimanuel | une et deux mains | une main |
| Fond | souvent traité | scènes réelles | fond capteur |
| Split actuel | participants séparés | utilisateurs séparés, 1 doublon train/test | aucun split officiel |

Les classes ne sont pas fusionnées. `palm` HaGRID, `01_palm` Leap et certaines lettres ASL peuvent se ressembler visuellement sans être la même classe.

## 6. Conséquences pour la suite

1. Conserver les 80 labels bruts dans le catalogue. La cible 50–60 n’autorise pas une fusion automatique.
2. Pour LeapGestRecog, séparer par sujet, pas par frame.
3. Retirer ou isoler le doublon HaGRID train/test avant l’évaluation finale.
4. Traiter les frames Leap identiques et le dossier `02/08_palm_moved` avant tout split.
5. ASL-HG n’a pas de split validation : il faudra en créer un à partir des participants train, sans toucher P9–P10.
6. MediaPipe devra être testé séparément sur RGB HaGRID/ASL et sur l’infrarouge Leap.

Les images brutes restent intactes. La préparation du dataset d’apprentissage n’a pas commencé.

## 7. Classes exploitables

Les 80 labels bruts sont tous représentés et lisibles. Aucune fusion n’a été faite.

| Source | Classes exploitables | Remarque |
|---|---|---|
| HaGRIDv2 512 px | 33 gestes + `no_gesture` | `no_gesture` est une classe négative, pas un geste |
| ASL-HG | 36 (`0`–`9`, `A`–`Z`) | Alphabet ASL, autre langue des signes |
| LeapGestRecog | 10 | Infrarouge, une main, séquences de pose tenue |

Sans fusion, le vocabulaire geste compte 79 labels, plus `no_gesture`. La cible 50–60 est atteignable en choisissant un vocabulaire, pas en fusionnant des noms.

Variantes HaGRID à conserver séparées : `three` / `three2` / `three3`, `hand_heart` / `hand_heart2`, `peace` / `peace_inverted`, `stop` / `stop_inverted`, `two_up` / `two_up_inverted`, `thumb_index` / `thumb_index2`. Les échantillons inspectés montrent des configurations différentes.

## 8. Chevauchements entre datasets

Aucun hash SHA-256 commun entre Leap, ASL-HG et HaGRID.

Ressemblances visuelles, sans identité de classe :

- HaGRID `palm` / `stop`, Leap `01_palm`, ASL `5` / `B` : main ouverte, domaines différents.
- HaGRID `fist`, Leap `03_fist`, ASL `A` / `S` : poing, pouce placé différemment.
- HaGRID `ok`, Leap `07_ok`, ASL `F` : cercle pouce-index, doigts restants différents.
- HaGRID `like`, Leap `05_thumb` : pouce levé. ASL `A` n’est pas un like.
- HaGRID `one` / `point`, Leap `06_index`, ASL `1` / `D` : index levé, pouce et autres doigts différents.
- HaGRID `peace`, Leap n’a pas d’équivalent exact, ASL `2` / `V` : deux doigts, écartement différent.
- HaGRID `call`, ASL `Y` : pouce + auriculaire. Significations distinctes.
- HaGRID `three`, ASL `3` / `W` : trois doigts, configurations distinctes.
- Leap `02_l`, ASL `L` : forme en L, modalités différentes.
- Leap `09_c`, ASL `C` : forme en C, modalités différentes.

Ces paires ne doivent pas être fusionnées sur le nom ou la ressemblance seule.

## 9. Qualité

- 0 image illisible.
- ASL-HG : JPEG RGB déjà recadrés, côté minimum 62–221 px, médiane 134. 3 images < 64 px, 412 < 100 px, 14 489 < 128 px.
- HaGRID : côté minimum 512 px, scènes réelles, mains parfois petites dans le cadre.
- Leap : 640×240, niveaux de gris, fond noir.
- ASL doublons exacts : 459 groupes, 596 copies. 260 groupes intra-participant. 199 groupes P5/P6 uniquement : `I` 99 hashes partagés sur 100 images, `V` 100/100. `P5_I_401.jpg` et `P6_I_501.jpg` sont identiques octet pour octet. Les classes `A` de P5 et P6 montrent des mains différentes : ce n’est pas le même participant recopié en entier.
- HaGRID doublons exacts : 16 groupes, 18 copies.
- Leap doublons exacts : 388 groupes, 392 copies, surtout des frames consécutives.
- HaGRID landmarks : 2D seulement. Sur le sous-ensemble, 77 185 images ont 21 points complets par main annotée ; 7 010 sont partielles ; 4 869 n’ont aucune main complète. Les classes bimanuelles `timeout`, `holy`, `hand_heart2`, `xsign`, `take_picture` concentrent une grande partie des landmarks incomplets.

## 10. Fuites

- ASL-HG : participants et hashes séparés entre train et test. Les copies P5/P6 restent dans le train.
- HaGRID : aucun `user_id` commun entre splits. 1 image `no_gesture` identique train/test, UUID et `user_id` différents, photo d’un homme tenant une tasse.
- Leap : pas de split officiel. Un split aléatoire par frame fuiterait le sujet et la séquence. 142 hashes identiques entre `02/08_palm_moved` et `05/08_palm_moved`.
- Un modèle unique entraîné sur les trois sources sans séparer les sujets mélangerait des domaines et des identités.

## 11. Une main et deux mains

- HaGRID : 7 classes bimanuelles, 18 550 images, toutes avec 2 boîtes. 16 297 images de classes unimanuelles ont aussi 2 boîtes, souvent parce que l’autre main est visible au repos.
- ASL-HG : `0` est bimanuel sur les échantillons inspectés. Les autres classes inspectées sont à une main.
- LeapGestRecog : une main uniquement.

Le potentiel deux mains repose surtout sur HaGRID, plus ASL `0`.

## 12. Gestes dynamiques

Aucun des trois datasets ne fournit de vidéos de gestes dynamiques annotées comme telles.

- ASL `J` et `Z` sont des lettres de mouvement capturées en pose fixe.
- Leap `04_fist_moved` et `08_palm_moved` sont des poses tenues sous un autre angle, filmées en frames très proches. Ce ne sont pas des trajectoires de geste à classer comme vidéos indépendantes.
- Les 200 frames d’un dossier Leap sont un enregistrement continu.

La reconnaissance dynamique ne peut pas être entraînée sérieusement avec ces seules données.

## 13. Décisions avant préparation

1. Définir le vocabulaire : HaGRID seul, HaGRID + ASL, ou les trois sources avec labels préfixés.
2. Décider si LeapGestRecog entre dans le modèle principal, vu le domaine infrarouge.
3. Garder `no_gesture` comme classe de rejet, ou l’exclure du vocabulaire geste.
4. Conserver les splits officiels HaGRID et ASL test P9–P10. Créer une validation ASL à partir des participants train.
5. Pour Leap, séparer par sujet, pas par frame.
6. Sur les données préparées seulement : retirer le doublon HaGRID train/test, dédupliquer les copies exactes, isoler `02/08_palm_moved` ou `05/08_palm_moved`, et traiter les copies P5/P6 de `I` et `V`.
7. Ne pas fusionner de classes avant une comparaison visuelle classe par classe, au-delà des échantillons déjà vus.
8. Mesurer ensuite le taux de détection MediaPipe séparément sur RGB HaGRID/ASL et sur l’infrarouge Leap.
