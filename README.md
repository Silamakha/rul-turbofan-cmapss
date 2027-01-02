# Pronostic de durée de vie restante (RUL) de turbofans, NASA C-MAPSS

Projet personnel de maintenance prédictive appliquée à l'aéronautique : prédire la durée de vie restante de moteurs d'avion à partir de leurs capteurs, quantifier l'incertitude, puis en déduire une règle de décision de maintenance optimisée selon un critère de coût.

**Statut : en cours** (semaines 1 à 4 sur 8 terminées).

## Objectifs

- Prédire la RUL de moteurs à partir de l'historique de leurs capteurs.
- Comparer un modèle de référence et un modèle de deep learning (LSTM ou CNN 1D).
- Quantifier l'incertitude des prédictions (intervalles de prédiction).
- Déterminer un seuil de maintenance optimal selon un coût de panne et un coût préventif.
- Restituer le tout dans un tableau de bord interactif (Streamlit).

Le détail du cadrage (métriques, protocole de validation, hypothèses) est dans [`docs/cadrage.md`](docs/cadrage.md).

## Données

Jeu **NASA C-MAPSS** (Turbofan Engine Degradation Simulation Data Set), sous-jeu **FD001** : 100 moteurs d'apprentissage suivis jusqu'à la panne, 100 moteurs de test tronqués. Données **simulées**.

Les données ne sont pas versionnées. Téléchargement et décompression (Windows CMD, depuis la racine du projet) :

```
mkdir data\raw
curl -L -o data\raw\CMAPSSData.zip https://data.nasa.gov/docs/legacy/CMAPSSData.zip
tar -xf data\raw\CMAPSSData.zip -C data\raw
```

Les fichiers `train_FD001.txt`, `test_FD001.txt` et `RUL_FD001.txt` doivent se trouver directement dans `data\raw`.

## Installation

Prérequis : Python 3.10 ou plus récent.

```
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy scipy scikit-learn matplotlib plotly streamlit
```

## Utilisation

Depuis la racine du projet, avec l'environnement virtuel activé :

```
python src\chargement_cmapss.py
python src\exploration_cmapss.py
python src\pretraitement_cmapss.py
python src\modeles_reference.py
```

| Script | Rôle |
|---|---|
| `src\chargement_cmapss.py` | Charge FD001, calcule la RUL, repère les capteurs constants, découpe apprentissage et validation par moteur |
| `src\exploration_cmapss.py` | Statistiques de durées de vie, capteurs en fonction de la RUL, classement des capteurs |
| `src\pretraitement_cmapss.py` | Normalisation, lissage causal, indice de santé par ACP, comparaison de configurations, fenêtres glissantes |
| `src\modeles_reference.py` | Cinq modèles de référence pour la RUL, métriques, intervalles de confiance par bootstrap, erreur par phase de vie |

## Structure du dépôt

```
data/        données brutes et préparées (non versionnées)
docs/        note de cadrage, compte rendu d'exploration, figures
results/     figures et tableaux générés (régénérables)
src/         scripts Python
```

## Avancement

| Semaine | Thème | État |
|---|---|---|
| 1 | Cadrage et données | Terminée |
| 2 | Exploration et choix des capteurs | Terminée |
| 3 | Indicateurs de santé | Terminée |
| 4 | Modèle de référence | Terminée |
| 5 | Modèle avancé (LSTM ou CNN 1D) | À venir |
| 6 | Incertitude et analyse d'erreurs | À venir |
| 7 | Décision de maintenance | À venir |
| 8 | Finalisation, tableau de bord, export du modèle | À venir |

## Résultats préliminaires

L'exploration (détails dans [`docs/exploration.md`](docs/exploration.md)) montre que dix capteurs portent un signal net de dégradation, qu'ils forment deux blocs fortement corrélés (un facteur de dégradation dominant probable) et que la dérive devient visible environ 100 à 150 cycles avant la panne.

![Capteurs en fonction de la RUL](docs/figures/capteurs_vs_rul_FD001.png)

Un **indice de santé** construit par ACP sur les dix capteurs retenus (détails dans [`docs/indice_sante.md`](docs/indice_sante.md)) résume la dégradation : sa première composante explique 97 % de la variance. L'indice reste presque plat pendant la majeure partie de la vie du moteur, puis augmente rapidement sur les 50 à 100 derniers cycles.

![Indice de santé](docs/figures/indice_sante_FD001.png)

Cinq modèles de référence sont comparés sur 20 moteurs de validation (détails dans [`docs/modeles_reference.md`](docs/modeles_reference.md)). Un gradient boosting atteint une erreur quadratique moyenne (RMSE) de 11,5 cycles (intervalle de confiance à 95 % : 9,9 à 13,0), contre 27,9 cycles pour une référence qui n'utilise que l'âge du moteur : les capteurs apportent un signal de dégradation net. La similarité de trajectoires donne un résultat équivalent (12,2 cycles). En fin de vie (RUL de 0 à 30 cycles), l'erreur est d'environ 5 cycles.

![Prédictions de RUL sur des moteurs de validation](docs/figures/predictions_vs_rul_FD001.png)

## Référence

A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", International Conference on Prognostics and Health Management (PHM), 2008.

## Auteur

Silamakha Drame, étudiant en formation Signaux, données et décisions pour la smart industrie, Télécom Saint-Étienne.
