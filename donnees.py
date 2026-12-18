"""
Projet — Reconnaissance de gestes de la main
Étape 2 : index du jeu leapGestRecog (sujet, geste, chemin).
"""

import csv
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parent
DOSSIER_DATA = RACINE / "Data" / "leapGestRecog"
DOSSIER_SORTIES = RACINE / "sorties"
DOSSIER_RESULTATS = RACINE / "resultats"
INDEX_CSV = DOSSIER_SORTIES / "index_gestes.csv"


def est_sujet(nom):
    return len(nom) == 2 and nom.isdigit()


def parser_geste(nom):
    """'03_fist' -> (3, 'fist'). None si le dossier n'est pas une classe."""
    code, separateur, libelle = nom.partition("_")
    if not separateur or not code.isdigit() or not libelle:
        return None
    return int(code), libelle


def lister_images():
    if not DOSSIER_DATA.is_dir():
        raise FileNotFoundError(f"Jeu introuvable : {DOSSIER_DATA}")

    lignes = []
    sujets = sorted(p for p in DOSSIER_DATA.iterdir() if p.is_dir() and est_sujet(p.name))
    for sujet_dir in sujets:
        gestes = sorted(p for p in sujet_dir.iterdir() if p.is_dir())
        for geste_dir in gestes:
            info = parser_geste(geste_dir.name)
            if info is None:
                continue
            geste_id, geste = info
            for image in sorted(geste_dir.glob("*.png")):
                lignes.append(
                    {
                        "sujet": sujet_dir.name,
                        "geste_id": geste_id,
                        "geste": geste,
                        "fichier": image.name,
                        "chemin": image.relative_to(RACINE).as_posix(),
                    }
                )
    return lignes


def ecrire_index(lignes):
    DOSSIER_SORTIES.mkdir(parents=True, exist_ok=True)
    champs = ["sujet", "geste_id", "geste", "fichier", "chemin"]
    with INDEX_CSV.open("w", newline="", encoding="utf-8") as fichier:
        writer = csv.DictWriter(fichier, fieldnames=champs)
        writer.writeheader()
        writer.writerows(lignes)


def afficher_bilan(lignes):
    par_geste = Counter((ligne["geste_id"], ligne["geste"]) for ligne in lignes)
    par_sujet = Counter(ligne["sujet"] for ligne in lignes)

    print(f"Images indexees : {len(lignes)}")
    print(f"Sujets          : {len(par_sujet)}")
    print(f"Gestes          : {len(par_geste)}")
    print()
    print("Par geste")
    for (geste_id, geste), nombre in sorted(par_geste.items()):
        print(f"  {geste_id:02d}_{geste:<12} {nombre}")
    print()
    print("Par sujet")
    for sujet, nombre in sorted(par_sujet.items()):
        print(f"  {sujet}  {nombre}")

    exemple = RACINE / lignes[0]["chemin"]
    image = cv2.imread(str(exemple), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Impossible de lire {exemple}")
    print()
    print(f"Exemple : {lignes[0]['chemin']}")
    print(f"Taille  : {image.shape[1]} x {image.shape[0]}  (largeur x hauteur)")
    print(f"Canaux  : {1 if image.ndim == 2 else image.shape[2]}")


def apercu(lignes):
    """Une image du sujet 00 pour chaque geste."""
    sujets = [ligne for ligne in lignes if ligne["sujet"] == "00"]
    vus = {}
    for ligne in sujets:
        vus.setdefault(ligne["geste_id"], ligne)

    choix = [vus[cle] for cle in sorted(vus)]
    colonnes = 5
    lignes_grille = (len(choix) + colonnes - 1) // colonnes
    fig, axes = plt.subplots(lignes_grille, colonnes, figsize=(3.2 * colonnes, 2.4 * lignes_grille))
    axes = axes.ravel()

    for axe, ligne in zip(axes, choix):
        image = cv2.imread(str(RACINE / ligne["chemin"]), cv2.IMREAD_UNCHANGED)
        axe.imshow(image, cmap="gray", vmin=0, vmax=255)
        axe.set_title(f"{ligne['geste_id']:02d} {ligne['geste']}")
        axe.axis("off")
    for axe in axes[len(choix) :]:
        axe.axis("off")

    DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)
    fig.suptitle("leapGestRecog — un exemple par geste (sujet 00)")
    fig.tight_layout()
    sortie = DOSSIER_RESULTATS / "apercu_gestes.png"
    fig.savefig(sortie, dpi=120)
    plt.close(fig)
    print(f"Apercu  : {sortie.relative_to(RACINE).as_posix()}")


def main():
    lignes = lister_images()
    if not lignes:
        raise RuntimeError("Aucune image .png trouvee dans leapGestRecog.")
    ecrire_index(lignes)
    afficher_bilan(lignes)
    apercu(lignes)
    print(f"Index   : {INDEX_CSV.relative_to(RACINE).as_posix()}")


if __name__ == "__main__":
    main()
