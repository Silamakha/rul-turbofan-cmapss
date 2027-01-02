# Note de cadrage : pronostic de durée de vie restante (RUL) de turbofans

## 1. Contexte et objectif

En aéronautique, la maintenance conditionnelle cherche à intervenir au bon moment : ni trop tôt (cycles de vie gaspillés, coûts inutiles), ni trop tard (panne en service, risque pour la sécurité). Le pronostic de la **durée de vie restante (RUL, Remaining Useful Life)** à partir des mesures de capteurs est une brique centrale de cette approche.

**Objectif du projet** : prédire la RUL de moteurs d'avion à partir de l'historique de leurs capteurs, quantifier l'incertitude de la prédiction, puis en déduire une **règle de décision de maintenance** optimisée selon un critère de coût.

**Livrables** : dépôt GitHub reproductible, tableau de bord Streamlit, rapport de 2 pages.

## 2. Problème posé

Pour un moteur observé jusqu'au cycle *t*, estimer le nombre de cycles restants avant la panne, à partir des mesures des capteurs sur ses cycles passés.

## 3. Données

- Jeu **NASA C-MAPSS** (Turbofan Engine Degradation Simulation Data Set), sous-jeu **FD001** : un seul régime de vol, un seul mode de défaillance.
- Apprentissage : 100 moteurs suivis **jusqu'à la panne**. Test : 100 moteurs **tronqués avant la panne**, avec la RUL réelle fournie dans `RUL_FD001.txt`.
- Chaque ligne : numéro de moteur, cycle, 3 réglages opératoires, 21 capteurs.
- Données **simulées** : pas de bruit de maintenance ni de conditions réelles de vol.
- Les données ne sont pas versionnées dans le dépôt (voir le `README.md` pour le téléchargement).

Les sous-jeux FD002 à FD004 (plusieurs régimes de vol et modes de défaillance) sont une extension possible en fin de projet.

## 4. Définition de la cible

- RUL d'un moteur d'apprentissage au cycle *t* : cycle de panne moins *t*.
- **Plafonnement à 125 cycles** pour l'apprentissage : en début de vie, la dégradation n'est pas détectable, et prédire une RUL très élevée n'a pas de sens.
- **Décision d'évaluation (prise en semaine 4, avant toute évaluation sur le test)** : les modèles sont évalués sur la **RUL plafonnée à 125 cycles**. Les prédictions sont bornées entre 0 et 125, et la RUL réelle fournie pour le test sera plafonnée de la même façon. Raison : cohérence avec la cible d'entraînement, un modèle entraîné sur une cible plafonnée ne pouvant pas prédire au-delà.

## 5. Métriques d'évaluation

- **RMSE** sur la RUL (en cycles).
- **Score asymétrique de la NASA** : avec d = RUL prédite - RUL réelle, chaque moteur contribue par exp(-d/13) - 1 si d < 0 (prédiction trop prudente), et par exp(d/10) - 1 si d >= 0 (prédiction trop optimiste). Une prédiction optimiste est plus pénalisée, car une panne imprévue coûte plus cher qu'une maintenance précoce. Sur la validation, le score est moyenné sur toutes les prédictions (tous les cycles) ; sur le test, il sera calculé sur le dernier cycle observé de chaque moteur, comme dans la littérature. Les deux valeurs ne sont pas comparables.
- **Critère de décision** (semaine 7) : coût total de maintenance selon le seuil de RUL prédite déclenchant l'intervention.

## 6. Protocole de validation

1. **Découpage par moteur** (jamais par ligne, pour éviter la fuite d'information) : 80 moteurs d'apprentissage, 20 de validation, graine 42.
2. **Normalisation** calculée sur l'apprentissage uniquement, puis appliquée à la validation et au test.
3. **Références à battre** : RUL médiane constante, médiane par cycle (âge du moteur seul, sans capteur), puis des modèles simples fondés sur l'indice de santé (régression isotonique, similarité de trajectoires).
4. **Comparaison de modèles** sur les mêmes données et les mêmes métriques : modèle de référence, puis modèle avancé (LSTM ou CNN 1D sur fenêtres glissantes).
5. **Test officiel** (`test_FD001` et `RUL_FD001`) utilisé **une seule fois**, à la fin, avec le modèle retenu sur la validation.
6. Choix des capteurs fait sur l'apprentissage uniquement (voir `exploration.md`).

## 7. Méthode envisagée

| Étape | Contenu |
|---|---|
| Exploration | Statistiques, capteurs informatifs, redondances |
| Indicateurs de santé | Normalisation, lissage, fenêtres glissantes, ACP |
| Modèle de référence | Similarité ou régression de dégradation, gradient boosting |
| Modèle avancé | LSTM ou CNN 1D |
| Incertitude | Intervalles de prédiction (quantiles des résidus, ensemble) |
| Décision | Seuil de RUL optimal, analyse de sensibilité aux coûts |
| Restitution | Tableau de bord Streamlit, rapport, export ONNX du modèle |

**Outils** : Python (pandas, scikit-learn, PyTorch, Streamlit) pour l'essentiel. MATLAB uniquement en cas de besoin, par exemple pour un contrôle croisé des indicateurs de santé.

## 8. Hypothèses et limites

- La dégradation est supposée progressive et visible dans les capteurs (confirmé visuellement sur FD001).
- Données simulées, un seul mode de défaillance : les résultats ne se transfèrent pas directement à des moteurs réels.
- Peu de moteurs de longue durée de vie : les prédictions pour les moteurs atypiques seront moins fiables.
- Le plafonnement à 125 cycles est une convention de la littérature, pas une propriété physique.
- Une certification aéronautique exigerait une validation, une traçabilité et une gestion des risques qui dépassent le cadre de ce projet.

## 9. Planning

8 semaines à 4 h par semaine, plus une semaine tampon :

| Semaine | Thème |
|---|---|
| 1 | Cadrage et données |
| 2 | Exploration |
| 3 | Indicateurs de santé |
| 4 | Modèle de référence |
| 5 | Modèle avancé |
| 6 | Incertitude et analyse d'erreurs |
| 7 | Décision de maintenance |
| 8 | Finalisation |
| 9 | Tampon |

## 10. Référence

A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", International Conference on Prognostics and Health Management (PHM), 2008.
