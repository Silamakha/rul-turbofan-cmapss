"""Semaine 3 : prétraitement, indice de santé (ACP) et fenêtres glissantes.

Lancement depuis n'importe où (CMD Windows) :
    .venv\\Scripts\\activate
    python src\\pretraitement_cmapss.py

Prérequis : chargement_cmapss.py (semaine 1) et exploration_cmapss.py (semaine 2)

Ce fichier est aussi un module réutilisable par les scripts suivants :
    from pretraitement_cmapss import Pretraitement, IndiceSante, creer_fenetres
Tous les paramètres (moyennes, écarts-types, ACP) sont estimés sur l'apprentissage
uniquement (fit), puis appliqués tels quels à la validation et au test (transform).

Sorties :
    results\\tables\\comparaison_indices_FD001.csv
    results\\figures\\acp_variance_FD001.png
    results\\figures\\indice_sante_FD001.png
    data\\processed\\indice_sante_FD001_app.csv et _val.csv
    data\\processed\\fenetres_FD001.npz
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

SOUS_JEU = "FD001"
LONGUEUR_FENETRE = 30       # nombre de cycles par fenêtre (modèles de deep learning)
N_BASE = 20                 # cycles servant de référence pour la normalisation par moteur
N_DEBUT = 20                # premiers cycles pour caler l'indice de santé à 0
N_FIN = 10                  # derniers cycles pour caler l'indice de santé à 1
MODES = ["globale", "par_moteur"]
FENETRES_LISSAGE = [10, 30]
GRAINE = 42
# Configuration retenue après lecture du tableau (écart de score non significatif entre A et B)
CONFIG_RETENUE = {"jeu": "A", "normalisation": "globale", "fenetre": 30}

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_DONNEES = RACINE / "data" / "processed"
DOSSIER_FIGURES = RACINE / "results" / "figures"
DOSSIER_TABLEAUX = RACINE / "results" / "tables"


# ------------------------------------------------------------------ Prétraitement
class Pretraitement:
    """Normalisation puis lissage causal (moyenne glissante sur les cycles passés).

    mode "globale"    : (x - moyenne de l'apprentissage) / écart-type
    mode "par_moteur" : (x - moyenne des N_BASE premiers cycles du moteur) / écart-type
    Le lissage n'utilise que le passé de chaque moteur : aucune information future.
    """

    def __init__(self, capteurs, mode="globale", fenetre=10, n_base=N_BASE):
        self.capteurs = list(capteurs)
        self.mode = mode
        self.fenetre = fenetre
        self.n_base = n_base

    def _centrer(self, donnees):
        valeurs = donnees[self.capteurs].to_numpy(dtype=float)
        if self.mode == "globale":
            return valeurs - self.moyenne_
        base = (donnees[donnees["cycle"] <= self.n_base]
                .groupby("unite")[self.capteurs].mean())
        return valeurs - base.loc[donnees["unite"]].to_numpy()

    def fit(self, donnees):
        donnees = donnees.sort_values(["unite", "cycle"]).reset_index(drop=True)
        if self.mode == "globale":
            self.moyenne_ = donnees[self.capteurs].mean().to_numpy()
        ecart = self._centrer(donnees).std(axis=0, ddof=1)
        self.ecart_ = np.where(ecart < 1e-12, 1.0, ecart)
        return self

    def transform(self, donnees):
        sortie = donnees.sort_values(["unite", "cycle"]).reset_index(drop=True)
        sortie[self.capteurs] = self._centrer(sortie) / self.ecart_
        sortie[self.capteurs] = sortie.groupby("unite")[self.capteurs].transform(
            lambda s: s.rolling(self.fenetre, min_periods=1).mean()
        )
        return sortie


# ------------------------------------------------------------------ Indice de santé
class IndiceSante:
    """Première composante principale, orientée et calée entre 0 (début) et 1 (panne)."""

    def __init__(self, capteurs, n_debut=N_DEBUT, n_fin=N_FIN):
        self.capteurs = list(capteurs)
        self.n_debut = n_debut
        self.n_fin = n_fin

    def fit(self, donnees):
        self.acp_ = PCA(n_components=1).fit(donnees[self.capteurs])
        self.variance_pc1_ = float(self.acp_.explained_variance_ratio_[0])
        brut = self.acp_.transform(donnees[self.capteurs])[:, 0]
        # l'indice doit croître quand la RUL diminue
        correlation = np.corrcoef(brut, donnees["RULplafonnee"])[0, 1]
        self.signe_ = -1.0 if correlation > 0 else 1.0
        brut = self.signe_ * brut
        self.debut_ = brut[(donnees["cycle"] <= self.n_debut).to_numpy()].mean()
        self.fin_ = brut[(donnees["RUL"] < self.n_fin).to_numpy()].mean()
        return self

    def transform(self, donnees):
        brut = self.signe_ * self.acp_.transform(donnees[self.capteurs])[:, 0]
        return (brut - self.debut_) / (self.fin_ - self.debut_)


def metriques_indice(donnees, colonne="HI"):
    """Qualité d'un indice de santé (moyennes sur les moteurs).

    monotonie        : |hausses - baisses| / (n - 1), entre 0 et 1 (1 = monotone)
    tendance         : médiane de la corrélation de Spearman entre l'indice et le cycle
    pronosticabilite : exp(-écart-type des valeurs finales / amplitude moyenne début-fin)
    """
    monotonies, tendances, debuts, fins = [], [], [], []
    for _, groupe in donnees.groupby("unite"):
        groupe = groupe.sort_values("cycle")
        valeurs = groupe[colonne].to_numpy()
        monotonies.append(abs(np.sign(np.diff(valeurs)).sum()) / (len(valeurs) - 1))
        tendances.append(spearmanr(groupe["cycle"], valeurs)[0])
        debuts.append(valeurs[0])
        fins.append(valeurs[-1])
    debuts, fins = np.array(debuts), np.array(fins)
    return {
        "monotonie": float(np.mean(monotonies)),
        "tendance": float(np.median(tendances)),
        "pronosticabilite": float(np.exp(-fins.std() / np.mean(np.abs(fins - debuts)))),
    }


# ------------------------------------------------------------------ Fenêtres glissantes
def creer_fenetres(donnees, colonnes, longueur=LONGUEUR_FENETRE, cible="RULplafonnee"):
    """Fenêtres de `longueur` cycles se terminant à chaque cycle, moteur par moteur.

    Pour les premiers cycles, la fenêtre est complétée en répétant la première ligne.
    Retourne X (n, longueur, nb_capteurs), y (n,) et unites (n,).
    """
    entrees, cibles, unites = [], [], []
    for unite, groupe in donnees.sort_values(["unite", "cycle"]).groupby("unite"):
        valeurs = groupe[colonnes].to_numpy(dtype=np.float32)
        rul = groupe[cible].to_numpy(dtype=np.float32)
        remplissage = np.repeat(valeurs[:1], longueur - 1, axis=0)
        etendu = np.vstack([remplissage, valeurs])
        for i in range(len(valeurs)):
            entrees.append(etendu[i:i + longueur])
            cibles.append(rul[i])
            unites.append(unite)
    return np.stack(entrees), np.array(cibles), np.array(unites)


# ------------------------------------------------------------------ Outils
def charger_jeux_capteurs():
    """Jeu A (capteurs retenus en semaine 2) et jeu B (A + s8, s9, s13, s14)."""
    chemin = DOSSIER_DONNEES / f"capteurs_retenus_{SOUS_JEU}.json"
    with open(chemin, encoding="utf-8") as f:
        jeu_a = json.load(f)
    if not jeu_a:
        raise ValueError(
            "Le jeu A est vide : mettez SEUIL_CORRELATION = 0.7 dans exploration_cmapss.py "
            "et relancez-le."
        )
    jeu_b = jeu_a + [c for c in ["s8", "s9", "s13", "s14"] if c not in jeu_a]
    return {"A": jeu_a, "B": jeu_b}


def comparer_configurations(app, val, jeux):
    """Compare jeu de capteurs, normalisation et lissage sur la qualité de l'indice."""
    lignes = []
    for nom_jeu, capteurs in jeux.items():
        for mode in MODES:
            for fenetre in FENETRES_LISSAGE:
                pretraitement = Pretraitement(capteurs, mode, fenetre).fit(app)
                app_p = pretraitement.transform(app)
                val_p = pretraitement.transform(val)
                indice = IndiceSante(capteurs).fit(app_p)
                app_p["HI"] = indice.transform(app_p)
                val_p["HI"] = indice.transform(val_p)
                m_app = metriques_indice(app_p)
                m_val = metriques_indice(val_p)
                ligne = {"jeu": nom_jeu, "normalisation": mode, "fenetre": fenetre,
                         "variance_pc1": indice.variance_pc1_}
                ligne.update({f"{k}_app": v for k, v in m_app.items()})
                ligne.update({f"{k}_val": v for k, v in m_val.items()})
                ligne["score_app"] = float(np.mean(list(m_app.values())))
                lignes.append(ligne)
    return pd.DataFrame(lignes).sort_values("score_app", ascending=False).reset_index(drop=True)


def figure_acp(app_pretraite, capteurs, chemin):
    acp = PCA(n_components=min(8, len(capteurs))).fit(app_pretraite[capteurs])
    variance = acp.explained_variance_ratio_
    fig, axe = plt.subplots(figsize=(6.5, 4))
    axe.bar(range(1, len(variance) + 1), variance, label="Par composante")
    axe.plot(range(1, len(variance) + 1), np.cumsum(variance), "o-", color="red", label="Cumulée")
    axe.set_xlabel("Composante principale")
    axe.set_ylabel("Part de variance expliquée")
    axe.set_title("ACP des capteurs prétraités (apprentissage)")
    axe.legend()
    axe.grid(True)
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)


def figure_indice(app_pretraite, chemin, nombre=10):
    rng = np.random.default_rng(GRAINE)
    unites = rng.choice(app_pretraite["unite"].unique(), size=nombre, replace=False)
    fig, axe = plt.subplots(figsize=(8, 4.5))
    for unite in unites:
        moteur = app_pretraite[app_pretraite["unite"] == unite]
        axe.plot(moteur["RUL"], moteur["HI"], alpha=0.8)
    axe.axhline(0, color="gray", linestyle="--")
    axe.axhline(1, color="gray", linestyle="--")
    axe.invert_xaxis()  # le temps s'écoule vers la panne (RUL = 0 à droite)
    axe.set_xlabel("RUL (cycles)")
    axe.set_ylabel("Indice de santé")
    axe.set_title(f"Indice de santé de {nombre} moteurs d'apprentissage")
    axe.grid(True)
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ Programme principal
def main():
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    DOSSIER_TABLEAUX.mkdir(parents=True, exist_ok=True)

    app = pd.read_csv(DOSSIER_DONNEES / f"train_{SOUS_JEU}_app.csv")
    val = pd.read_csv(DOSSIER_DONNEES / f"train_{SOUS_JEU}_val.csv")
    jeux = charger_jeux_capteurs()
    print(f"Jeu A : {len(jeux['A'])} capteurs | Jeu B : {len(jeux['B'])} capteurs")
    print(f"Apprentissage : {app['unite'].nunique()} moteurs | Validation : {val['unite'].nunique()} moteurs")

    # 1. Comparaison des configurations (choix fait sur l'apprentissage uniquement)
    tableau = comparer_configurations(app, val, jeux)
    tableau.to_csv(DOSSIER_TABLEAUX / f"comparaison_indices_{SOUS_JEU}.csv", index=False)
    print("\nComparaison des configurations (triées par score sur l'apprentissage) :")
    print(tableau.round(3).to_string(index=False))

    meilleure = tableau[
    (tableau["jeu"] == CONFIG_RETENUE["jeu"])
    & (tableau["normalisation"] == CONFIG_RETENUE["normalisation"])
    & (tableau["fenetre"] == CONFIG_RETENUE["fenetre"])
    ].iloc[0]
    capteurs = jeux[meilleure["jeu"]]
    print(f"\nConfiguration retenue : jeu {meilleure['jeu']}, normalisation "
          f"{meilleure['normalisation']}, lissage {int(meilleure['fenetre'])} cycles")

    # 2. Chaîne finale avec la configuration retenue
    pretraitement = Pretraitement(capteurs, meilleure["normalisation"], int(meilleure["fenetre"])).fit(app)
    app_p = pretraitement.transform(app)
    val_p = pretraitement.transform(val)
    indice = IndiceSante(capteurs).fit(app_p)
    app_p["HI"] = indice.transform(app_p)
    val_p["HI"] = indice.transform(val_p)
    print(f"Part de variance de la 1re composante : {indice.variance_pc1_:.1%}")

    # 3. Figures
    figure_acp(app_p, capteurs, DOSSIER_FIGURES / f"acp_variance_{SOUS_JEU}.png")
    figure_indice(app_p, DOSSIER_FIGURES / f"indice_sante_{SOUS_JEU}.png")

    # 4. Sauvegardes : indice de santé et fenêtres glissantes
    colonnes_indice = ["unite", "cycle", "RUL", "RULplafonnee", "HI"]
    app_p[colonnes_indice].to_csv(DOSSIER_DONNEES / f"indice_sante_{SOUS_JEU}_app.csv", index=False)
    val_p[colonnes_indice].to_csv(DOSSIER_DONNEES / f"indice_sante_{SOUS_JEU}_val.csv", index=False)

    x_app, y_app, u_app = creer_fenetres(app_p, capteurs)
    x_val, y_val, u_val = creer_fenetres(val_p, capteurs)
    np.savez_compressed(
        DOSSIER_DONNEES / f"fenetres_{SOUS_JEU}.npz",
        x_app=x_app, y_app=y_app, u_app=u_app,
        x_val=x_val, y_val=y_val, u_val=u_val,
        capteurs=np.array(capteurs), longueur=LONGUEUR_FENETRE,
    )
    print(f"Fenêtres : apprentissage {x_app.shape}, validation {x_val.shape}")
    print("Semaine 3 terminée : tableau, figures, indice de santé et fenêtres enregistrés.")


if __name__ == "__main__":
    main()
