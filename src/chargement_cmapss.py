"""Semaine 1 : chargement et premier contrôle du jeu NASA C-MAPSS.

Lancement depuis n'importe où (CMD Windows) :
    .venv\\Scripts\\activate
    python src\\chargement_cmapss.py

Prérequis : train_FD001.txt placé dans data\\raw
Sorties compatibles avec le tableau de bord app.py :
    data\\processed\\train_FD001_app.csv
    data\\processed\\train_FD001_val.csv
    data\\processed\\capteurs_utiles_FD001.json
    results\\figures\\trajectoires_FD001.png
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SOUS_JEU = "FD001"
PLAFOND_RUL = 125          # plafonnement usuel de la RUL (cycles)
GRAINE = 42                # reproductibilité

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_BRUT = RACINE / "data" / "raw"
DOSSIER_SORTIE = RACINE / "data" / "processed"
DOSSIER_FIGURES = RACINE / "results" / "figures"

COLONNES_CAPTEURS = [f"s{i}" for i in range(1, 22)]
NOMS_COLONNES = ["unite", "cycle", "reglage1", "reglage2", "reglage3"] + COLONNES_CAPTEURS


def charger(sous_jeu: str) -> pd.DataFrame:
    """Charge le fichier d'apprentissage (26 colonnes, séparées par des espaces)."""
    fichier = DOSSIER_BRUT / f"train_{sous_jeu}.txt"
    if not fichier.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {fichier}. "
            "Copiez train_FD001.txt directement dans data\\raw (pas dans un sous-dossier)."
        )
    donnees = pd.read_csv(fichier, sep=r"\s+", header=None, names=NOMS_COLONNES)
    assert donnees.shape[1] == 26, f"Nombre de colonnes inattendu : {donnees.shape[1]}"
    return donnees


def ajouter_rul(donnees: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la RUL (cycles restants avant la panne) et sa version plafonnée."""
    cycle_max = donnees.groupby("unite")["cycle"].transform("max")
    donnees["RUL"] = cycle_max - donnees["cycle"]
    donnees["RULplafonnee"] = donnees["RUL"].clip(upper=PLAFOND_RUL)
    return donnees


def tracer_trajectoires(donnees: pd.DataFrame, chemin: Path) -> None:
    """Trace quelques capteurs pour quelques moteurs."""
    unites = [1, 20, 50, 80, 100]
    capteurs = ["s2", "s7", "s11", "s12"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=False)
    for axe, capteur in zip(axes.ravel(), capteurs):
        for unite in unites:
            moteur = donnees[donnees["unite"] == unite]
            axe.plot(moteur["cycle"], moteur[capteur], label=f"moteur {unite}")
        axe.set_title(capteur)
        axe.set_xlabel("Cycle")
        axe.grid(True)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Capteurs en fonction du cycle ({SOUS_JEU})")
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)


def main() -> None:
    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. Chargement
    donnees = ajouter_rul(charger(SOUS_JEU))
    print(f"Sous-jeu {SOUS_JEU} : {len(donnees)} lignes, {donnees['unite'].nunique()} moteurs")

    # 2. Durées de vie
    durees = donnees.groupby("unite")["cycle"].max()
    print(f"Durée de vie : min {durees.min()}, médiane {int(durees.median())}, max {durees.max()} cycles")

    # 3. Capteurs constants (peu informatifs)
    ecarts = donnees[COLONNES_CAPTEURS].std()
    constants = ecarts[ecarts < 1e-6].index.tolist()
    capteurs_utiles = [c for c in COLONNES_CAPTEURS if c not in constants]
    print(f"Capteurs constants (à écarter) : {', '.join(constants)}")

    # 4. Figure
    tracer_trajectoires(donnees, DOSSIER_FIGURES / f"trajectoires_{SOUS_JEU}.png")

    # 5. Découpage apprentissage / validation PAR MOTEUR (évite la fuite de données)
    decoupage = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=GRAINE)
    idx_app, idx_val = next(decoupage.split(donnees, groups=donnees["unite"]))
    donnees_app = donnees.iloc[idx_app]
    donnees_val = donnees.iloc[idx_val]
    print(f"Apprentissage : {donnees_app['unite'].nunique()} moteurs | "
          f"Validation : {donnees_val['unite'].nunique()} moteurs")

    # 6. Sauvegarde
    donnees_app.to_csv(DOSSIER_SORTIE / f"train_{SOUS_JEU}_app.csv", index=False)
    donnees_val.to_csv(DOSSIER_SORTIE / f"train_{SOUS_JEU}_val.csv", index=False)
    with open(DOSSIER_SORTIE / f"capteurs_utiles_{SOUS_JEU}.json", "w", encoding="utf-8") as f:
        json.dump(capteurs_utiles, f, ensure_ascii=False, indent=2)
    print("Semaine 1 terminée : données préparées et figure enregistrée.")


if __name__ == "__main__":
    main()
