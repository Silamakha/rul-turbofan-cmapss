"""exploration du jeu C-MAPSS (FD001) et classement des capteurs.

Lancement depuis n'importe où (CMD Windows) :
    .venv\\Scripts\\activate
    python src\\exploration_cmapss.py

Prérequis : avoir lancé chargement_cmapss.py
L'exploration porte uniquement sur l'ensemble d'apprentissage (train_FD001_app.csv),
la validation reste intacte pour éviter toute fuite d'information.

Sorties :
    results\\figures\\durees_de_vie_FD001.png
    results\\figures\\capteurs_vs_rul_FD001.png
    results\\figures\\correlation_capteurs_FD001.png
    results\\tables\\classement_capteurs_FD001.csv
    data\\processed\\capteurs_retenus_FD001.json
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SOUS_JEU = "FD001"
FENETRE_LISSAGE = 10        # taille de la moyenne glissante (cycles)
SEUIL_CORRELATION = 0.7     # |corrélation de Spearman| minimale 
SEUIL_MONOTONIE = 0.10       # monotonie moyenne minimale 

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_DONNEES = RACINE / "data" / "processed"
DOSSIER_FIGURES = RACINE / "results" / "figures"
DOSSIER_TABLEAUX = RACINE / "results" / "tables"


def monotonie(valeurs: np.ndarray) -> float:
    """Monotonie d'une série : |nb de hausses - nb de baisses| / (n - 1), entre 0 et 1."""
    if len(valeurs) < 2:
        return 0.0
    differences = np.diff(valeurs)
    return abs((differences > 0).sum() - (differences < 0).sum()) / (len(valeurs) - 1)


def lisser(donnees: pd.DataFrame, capteurs: list) -> pd.DataFrame:
    """Moyenne glissante calculée moteur par moteur (sans mélanger les moteurs)."""
    return donnees.groupby("unite")[capteurs].transform(
        lambda s: s.rolling(FENETRE_LISSAGE, min_periods=1).mean()
    )


def figure_durees_de_vie(donnees: pd.DataFrame) -> None:
    durees = donnees.groupby("unite")["cycle"].max()
    print("Durées de vie (cycles) :")
    print(durees.describe().round(1).to_string())

    fig, axe = plt.subplots(figsize=(7, 4))
    axe.hist(durees, bins=15, edgecolor="black")
    axe.axvline(durees.median(), color="red", linestyle="--", label=f"médiane = {durees.median():.0f}")
    axe.set_xlabel("Durée de vie (cycles)")
    axe.set_ylabel("Nombre de moteurs")
    axe.set_title(f"Distribution des durées de vie ({SOUS_JEU}, apprentissage)")
    axe.legend()
    axe.grid(True)
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / f"durees_de_vie_{SOUS_JEU}.png", dpi=200)
    plt.close(fig)


def figure_capteurs_vs_rul(donnees: pd.DataFrame, capteurs: list) -> None:
    """Moyenne et dispersion de chaque capteur en fonction de la RUL (tous moteurs)."""
    colonnes = 4
    lignes = int(np.ceil(len(capteurs) / colonnes))
    fig, axes = plt.subplots(lignes, colonnes, figsize=(15, 3.2 * lignes))
    for axe, capteur in zip(axes.ravel(), capteurs):
        stats = donnees.groupby("RUL")[capteur].agg(["mean", "std"])
        axe.plot(stats.index, stats["mean"])
        axe.fill_between(stats.index, stats["mean"] - stats["std"],
                         stats["mean"] + stats["std"], alpha=0.25)
        axe.invert_xaxis()  # le temps s'écoule vers la panne (RUL = 0 à droite)
        axe.set_title(capteur)
        axe.set_xlabel("RUL (cycles)")
        axe.grid(True)
    for axe in axes.ravel()[len(capteurs):]:
        axe.axis("off")
    fig.suptitle(f"Capteurs en fonction de la RUL : moyenne et ± 1 écart-type ({SOUS_JEU})")
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / f"capteurs_vs_rul_{SOUS_JEU}.png", dpi=200)
    plt.close(fig)


def classer_capteurs(donnees: pd.DataFrame, lisses: pd.DataFrame, capteurs: list) -> pd.DataFrame:
    """Calcule la corrélation de Spearman avec la RUL et la monotonie moyenne par moteur."""
    lignes = []
    for capteur in capteurs:
        rho = spearmanr(lisses[capteur], donnees["RULplafonnee"])[0]
        mono = (
            lisses[capteur]
            .groupby(donnees["unite"])
            .apply(lambda s: monotonie(s.to_numpy()))
            .mean()
        )
        lignes.append({"capteur": capteur, "spearman": rho, "monotonie": mono})
    tableau = pd.DataFrame(lignes)
    tableau["score"] = (tableau["spearman"].abs() + tableau["monotonie"]) / 2
    tableau["retenu"] = (
        (tableau["spearman"].abs() >= SEUIL_CORRELATION)
        & (tableau["monotonie"] >= SEUIL_MONOTONIE)
    )
    return tableau.sort_values("score", ascending=False).reset_index(drop=True)


def figure_correlation(lisses: pd.DataFrame, capteurs: list) -> None:
    """Matrice de corrélation entre capteurs (repère les capteurs redondants)."""
    matrice = lisses[capteurs].corr()
    fig, axe = plt.subplots(figsize=(7, 6))
    image = axe.imshow(matrice, vmin=-1, vmax=1, cmap="coolwarm")
    axe.set_xticks(range(len(capteurs)))
    axe.set_xticklabels(capteurs, rotation=90)
    axe.set_yticks(range(len(capteurs)))
    axe.set_yticklabels(capteurs)
    fig.colorbar(image, ax=axe, label="Corrélation")
    axe.set_title(f"Corrélation entre capteurs lissés ({SOUS_JEU})")
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / f"correlation_capteurs_{SOUS_JEU}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    DOSSIER_TABLEAUX.mkdir(parents=True, exist_ok=True)

    fichier = DOSSIER_DONNEES / f"train_{SOUS_JEU}_app.csv"
    fichier_capteurs = DOSSIER_DONNEES / f"capteurs_utiles_{SOUS_JEU}.json"
    if not fichier.exists() or not fichier_capteurs.exists():
        raise FileNotFoundError("Lancez d'abord src\\chargement_cmapss.py (semaine 1).")

    donnees = pd.read_csv(fichier)
    with open(fichier_capteurs, encoding="utf-8") as f:
        capteurs = json.load(f)
    print(f"Apprentissage : {donnees['unite'].nunique()} moteurs, {len(capteurs)} capteurs non constants")

    # 1. Durées de vie
    figure_durees_de_vie(donnees)

    # 2. Capteurs alignés sur la RUL
    figure_capteurs_vs_rul(donnees, capteurs)

    # 3. Classement des capteurs (après lissage)
    lisses = lisser(donnees, capteurs)
    tableau = classer_capteurs(donnees, lisses, capteurs)
    print("\nClassement des capteurs :")
    print(tableau.round(3).to_string(index=False))
    tableau.to_csv(DOSSIER_TABLEAUX / f"classement_capteurs_{SOUS_JEU}.csv", index=False)

    # 4. Redondance entre capteurs
    figure_correlation(lisses, capteurs)

    # 5. Capteurs retenus
    retenus = tableau.loc[tableau["retenu"], "capteur"].tolist()
    print(f"\nCapteurs retenus ({len(retenus)}) : {', '.join(retenus)}")
    with open(DOSSIER_DONNEES / f"capteurs_retenus_{SOUS_JEU}.json", "w", encoding="utf-8") as f:
        json.dump(retenus, f, ensure_ascii=False, indent=2)
    print("Semaine 2 terminée : figures, tableau et liste de capteurs enregistrés.")


if __name__ == "__main__":
    main()
