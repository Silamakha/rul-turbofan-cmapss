"""Semaine 4 : modèles de référence pour prédire la RUL (C-MAPSS FD001).

Lancement depuis n'importe où (CMD Windows) :
    .venv\\Scripts\\activate
    python src\\modeles_reference.py

Prérequis : pretraitement_cmapss.py (semaine 3) fonctionnel, avec le jeu A retenu.

Cinq modèles, du plus simple au plus riche, tous ajustés sur l'apprentissage
(80 moteurs) et évalués sur la validation (20 moteurs) :
    1. Médiane constante               : la référence minimale à battre
    2. Médiane par cycle               : n'utilise que l'âge du moteur, aucun capteur
    3. Isotonique sur indice de santé  : RUL = f(indice), f décroissante (modèle de dégradation)
    4. Similarité (kNN sur indice)     : compare la trajectoire récente de l'indice à celles
                                         des moteurs d'apprentissage
    5. Gradient boosting               : capteurs prétraités, variation récente, cycle, indice

La taille du lissage est traitée comme un hyperparamètre (FENETRES_LISSAGE).
Le test officiel (test_FD001) n'est PAS utilisé ici : il sera utilisé une seule fois,
à la fin du projet, avec le modèle retenu.

Sorties :
    results\\tables\\comparaison_modeles_FD001.csv
    results\\tables\\erreur_par_phase_FD001.csv
    results\\figures\\predictions_vs_rul_FD001.png
    results\\figures\\erreur_par_phase_FD001.png
    results\\predictions_val.csv   (modèle le plus précis, pour le tableau de bord)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import KNeighborsRegressor

from pretraitement_cmapss import (
    IndiceSante,
    Pretraitement,
    charger_jeux_capteurs,
    creer_fenetres,
)

try:
    from pretraitement_cmapss import CONFIG_RETENUE
except ImportError:
    CONFIG_RETENUE = {"jeu": "A", "normalisation": "globale", "fenetre": 30}

SOUS_JEU = "FD001"
PLAFOND_RUL = 125
FENETRES_LISSAGE = [10, 30]          # hyperparamètre à comparer
GRAINE = 42

# Décision d'évaluation (à reporter dans docs\cadrage.md, section 4) :
# True  : on compare les prédictions à la RUL plafonnée à 125 cycles (cohérent avec l'entraînement)
# False : on compare à la RUL réelle non plafonnée
EVALUER_SUR_RUL_PLAFONNEE = True

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_DONNEES = RACINE / "data" / "processed"
DOSSIER_FIGURES = RACINE / "results" / "figures"
DOSSIER_TABLEAUX = RACINE / "results" / "tables"
DOSSIER_RESULTATS = RACINE / "results"


# ------------------------------------------------------------------ Métriques
def rmse(vrai, predit):
    return float(np.sqrt(np.mean((predit - vrai) ** 2)))


def mae(vrai, predit):
    return float(np.mean(np.abs(predit - vrai)))


def score_nasa_moyen(vrai, predit):
    """Score asymétrique de la NASA, moyenné par prédiction (d = prédit - vrai).

    exp(-d/13) - 1 si d < 0 (trop prudent) ; exp(d/10) - 1 si d >= 0 (trop optimiste).
    """
    ecart = predit - vrai
    score = np.where(ecart < 0, np.exp(-ecart / 13) - 1, np.exp(ecart / 10) - 1)
    return float(np.mean(score))

def intervalle_bootstrap(unites, vrai, predit, n=1000):
    """Intervalle à 95 % du RMSE, en rééchantillonnant les moteurs avec remise."""
    rng = np.random.default_rng(GRAINE)
    liste = np.unique(unites)
    indices = {u: np.where(unites == u)[0] for u in liste}
    valeurs = []
    for _ in range(n):
        tirage = rng.choice(liste, size=len(liste), replace=True)
        selection = np.concatenate([indices[u] for u in tirage])
        valeurs.append(rmse(vrai[selection], predit[selection]))
    return np.percentile(valeurs, [2.5, 97.5])


# ------------------------------------------------------------------ Entrées des modèles
def trajectoire_indice(donnees_p):
    """Fenêtre glissante de l'indice de santé (n, longueur)."""
    fenetres, _, _ = creer_fenetres(donnees_p, ["HI"])
    return fenetres[:, :, 0]


def caracteristiques(donnees_p, capteurs):
    """Capteurs actuels, variation sur 10 cycles, cycle et indice de santé."""
    fenetres, _, _ = creer_fenetres(donnees_p, capteurs)
    actuel = fenetres[:, -1, :]
    variation = fenetres[:, -1, :] - fenetres[:, -10, :]
    supplements = donnees_p[["cycle", "HI"]].to_numpy(dtype=np.float32)
    return np.hstack([actuel, variation, supplements])


def predire_tous(app_p, val_p, capteurs):
    """Ajuste les cinq modèles sur l'apprentissage et prédit sur la validation."""
    cible = app_p["RULplafonnee"].to_numpy()
    predictions = {}

    # 1. Médiane constante
    predictions["1. Médiane constante"] = np.full(len(val_p), np.median(cible))

    # 2. Médiane par cycle (âge du moteur seulement)
    mediane_cycle = app_p.groupby("cycle")["RULplafonnee"].median()
    cycle_max = int(max(app_p["cycle"].max(), val_p["cycle"].max()))
    table = mediane_cycle.reindex(range(1, cycle_max + 1)).ffill().bfill()
    predictions["2. Médiane par cycle"] = table.loc[val_p["cycle"]].to_numpy()

    # 3. Isotonique : RUL = f(indice), fonction décroissante
    isotonique = IsotonicRegression(increasing=False, out_of_bounds="clip")
    isotonique.fit(app_p["HI"], cible)
    predictions["3. Isotonique sur indice"] = isotonique.predict(val_p["HI"])

    # 4. Similarité : plus proches trajectoires d'indice dans l'apprentissage
    similarite = KNeighborsRegressor(n_neighbors=10)
    similarite.fit(trajectoire_indice(app_p), cible)
    predictions["4. Similarité (kNN sur indice)"] = similarite.predict(trajectoire_indice(val_p))

    # 5. Gradient boosting
    boosting = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, l2_regularization=1.0,
        early_stopping=False, random_state=GRAINE,
    )
    boosting.fit(caracteristiques(app_p, capteurs), cible)
    predictions["5. Gradient boosting"] = boosting.predict(caracteristiques(val_p, capteurs))

    return {nom: np.clip(valeurs, 0, PLAFOND_RUL) for nom, valeurs in predictions.items()}


# ------------------------------------------------------------------ Figures
def figure_predictions(val_p, vrai, predictions, noms, chemin):
    rng = np.random.default_rng(GRAINE)
    unites = rng.choice(val_p["unite"].unique(), size=4, replace=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for axe, unite in zip(axes.ravel(), unites):
        masque = (val_p["unite"] == unite).to_numpy()
        axe.plot(val_p.loc[masque, "cycle"], vrai[masque], "k", linewidth=2, label="RUL vraie")
        for nom in noms:
            axe.plot(val_p.loc[masque, "cycle"], predictions[nom][masque], label=nom, alpha=0.85)
        axe.set_title(f"Moteur {unite} (validation)")
        axe.set_xlabel("Cycle")
        axe.set_ylabel("RUL (cycles)")
        axe.grid(True)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)


def figure_phases(tableau_phase, chemin):
    axe = tableau_phase.plot(kind="bar", figsize=(9, 5), rot=0)
    axe.set_ylabel("RMSE (cycles)")
    axe.set_xlabel("Phase de vie (RUL vraie)")
    axe.set_title("Erreur de prédiction selon la phase de vie (validation)")
    axe.grid(True, axis="y")
    axe.legend(fontsize=7)
    axe.figure.tight_layout()
    axe.figure.savefig(chemin, dpi=200)
    plt.close(axe.figure)


# ------------------------------------------------------------------ Programme principal
def main():
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    DOSSIER_TABLEAUX.mkdir(parents=True, exist_ok=True)

    app = pd.read_csv(DOSSIER_DONNEES / f"train_{SOUS_JEU}_app.csv")
    val = pd.read_csv(DOSSIER_DONNEES / f"train_{SOUS_JEU}_val.csv")
    capteurs = charger_jeux_capteurs()[CONFIG_RETENUE["jeu"]]
    mode = CONFIG_RETENUE["normalisation"]
    cible_eval = "RULplafonnee" if EVALUER_SUR_RUL_PLAFONNEE else "RUL"
    print(f"Jeu {CONFIG_RETENUE['jeu']} ({len(capteurs)} capteurs), normalisation {mode}")
    print(f"Évaluation sur : {cible_eval} | Validation : {val['unite'].nunique()} moteurs")

    lignes, stockage = [], {}
    for fenetre in FENETRES_LISSAGE:
        pretraitement = Pretraitement(capteurs, mode, fenetre).fit(app)
        app_p = pretraitement.transform(app)
        val_p = pretraitement.transform(val)
        indice = IndiceSante(capteurs).fit(app_p)
        app_p["HI"] = indice.transform(app_p)
        val_p["HI"] = indice.transform(val_p)

        vrai = val_p[cible_eval].to_numpy()
        predictions = predire_tous(app_p, val_p, capteurs)
        stockage[fenetre] = (val_p, vrai, predictions)
        for nom, predit in predictions.items():
            lignes.append({
                "lissage": fenetre, "modele": nom,
                "rmse": rmse(vrai, predit), "mae": mae(vrai, predit),
                "score_nasa_moyen": score_nasa_moyen(vrai, predit),
            })
        print(f"Lissage {fenetre} : modèles évalués")

    tableau = pd.DataFrame(lignes)
    reference = tableau[tableau["modele"] == "1. Médiane constante"].set_index("lissage")["rmse"]
    tableau["gain_rmse_vs_mediane_%"] = 100 * (1 - tableau["rmse"] / tableau["lissage"].map(reference))
    tableau = tableau.sort_values("rmse").reset_index(drop=True)
    tableau.to_csv(DOSSIER_TABLEAUX / f"comparaison_modeles_{SOUS_JEU}.csv", index=False)
    print("\nComparaison des modèles sur la validation (triés par RMSE) :")
    print(tableau.round(3).to_string(index=False))

    # Meilleur couple (lissage, modèle)
    meilleur = tableau.iloc[0]
    fenetre_opt = int(meilleur["lissage"])
    print(f"\nMeilleur : {meilleur['modele']} avec lissage {fenetre_opt} "
          f"(RMSE {meilleur['rmse']:.2f} cycles)")

    val_p, vrai, predictions = stockage[fenetre_opt]

    # Erreur par phase de vie (lissage optimal)
    phases = pd.cut(vrai, bins=[-0.5, 30, 80, np.inf], labels=["RUL 0-30", "RUL 31-80", "RUL > 80"])
    tableau_phase = pd.DataFrame({
        nom: {phase: rmse(vrai[phases == phase], predit[phases == phase])
              for phase in phases.categories}
        for nom, predit in predictions.items()
    })
    tableau_phase.to_csv(DOSSIER_TABLEAUX / f"erreur_par_phase_{SOUS_JEU}.csv")
    print(f"\nRMSE par phase de vie (lissage {fenetre_opt}) :")
    print(tableau_phase.round(2).to_string())

    unites = val_p["unite"].to_numpy()
    print(f"\nIntervalles de confiance à 95 % du RMSE (lissage {fenetre_opt}) :")
    for nom, predit in predictions.items():
        bas, haut = intervalle_bootstrap(unites, vrai, predit)
        print(f"{nom} : {rmse(vrai, predit):.2f} [{bas:.2f} ; {haut:.2f}]")
    

    # Figures
    noms_figure = ["3. Isotonique sur indice", meilleur["modele"]]
    noms_figure = list(dict.fromkeys(noms_figure))
    figure_predictions(val_p, vrai, predictions, noms_figure,
                       DOSSIER_FIGURES / f"predictions_vs_rul_{SOUS_JEU}.png")
    figure_phases(tableau_phase, DOSSIER_FIGURES / f"erreur_par_phase_{SOUS_JEU}.png")

    # Prédictions du meilleur modèle, au format attendu par le tableau de bord (app.py)
    sortie = val_p[["unite", "cycle"]].copy()
    sortie["RUL_pred"] = predictions[meilleur["modele"]]
    sortie.to_csv(DOSSIER_RESULTATS / "predictions_val.csv", index=False)
    print("\nSemaine 4 terminée : tableaux, figures et predictions_val.csv enregistrés.")


if __name__ == "__main__":
    main()
