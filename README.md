# Hand Gesture Recognition

Reconnaissance de gestes de la main à partir d’images, puis d’une webcam.

## Données

Les images ne sont pas dans ce dépôt. Le jeu utilisé est **Hand Gesture Recognition Database**, aussi nommé `leapGestRecog`.

- Page : https://www.kaggle.com/datasets/gti-upm/leapgestrecog
- Identifiant Kaggle : `gti-upm/leapgestrecog`
- Taille : 1,14 Go, 20 000 images PNG
- Contenu : 10 sujets (`00` à `09`) et 10 gestes par sujet
- Licence : [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

### Téléchargement

1. Ouvrir https://www.kaggle.com/datasets/gti-upm/leapgestrecog
2. Se connecter à un compte Kaggle. Sans compte, Kaggle ne propose pas le bouton de téléchargement.
3. Cliquer sur **Download**. L’archive obtenue est `leapgestrecog.zip`.
4. Décompresser l’archive. Elle contient le dossier `leapGestRecog`.
5. Placer ce dossier dans le projet, à cet emplacement exact :

```text
projet/
  Data/
    leapGestRecog/
      00/
        01_palm/
        02_l/
        03_fist/
        04_fist_moved/
        05_thumb/
        06_index/
        07_ok/
        08_palm_moved/
        09_c/
        10_down/
      01/
      ...
      09/
```

Le chemin d’une image doit ressembler à :

```text
Data/leapGestRecog/00/01_palm/frame_00_01_0001.png
```

Si l’archive crée un dossier intermédiaire, par exemple `leapGestRecog/leapGestRecog/00`, remonter le dossier intérieur `leapGestRecog` directement sous `Data/`.

Téléchargement en ligne de commande, une fois le jeton Kaggle configuré :

```powershell
kaggle datasets download -d gti-upm/leapgestrecog
```

Citation : T. Mantecón, C. R. del Blanco, F. Jaureguizar, N. García, « Hand Gesture Recognition using Infrared Imagery Provided by Leap Motion Controller », ACIVS 2016.

## Environnement

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Exploration

Ouvrir `notebooks/data_exploration.ipynb` avec le noyau `.venv`, ou lancer :

```powershell
.\.venv\Scripts\python.exe donnees.py
```
