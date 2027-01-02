# Modèles de référence pour la prédiction de la RUL (semaine 4)

## 1. Objectif

Établir des références chiffrées avant d'entraîner un modèle de deep learning (semaine 5). Le but est double : savoir **ce que les capteurs apportent** par rapport à des prédictions triviales, et fixer le **niveau d'erreur à battre**.

## 2. Protocole

- **Données** : C-MAPSS FD001, 80 moteurs d'apprentissage et 20 moteurs de validation (découpage par moteur, graine 42).
- **Capteurs** : jeu A (10 capteurs), normalisation globale, lissage causal (voir `indice_sante.md`). Deux tailles de lissage comparées : 10 et 30 cycles.
- **Cible** : RUL plafonnée à 125 cycles. Les prédictions sont bornées entre 0 et 125. Ce choix d'évaluation a été fixé avant toute évaluation (voir `cadrage.md`, section 4).
- **Ajustement sur l'apprentissage uniquement** (normalisation, ACP, indice de santé, modèles). La validation sert à comparer les modèles.
- **Le test officiel n'est pas utilisé** : il sera utilisé une seule fois, en fin de projet, avec le modèle retenu.
- **Métriques** : RMSE et MAE en cycles, calculés sur tous les cycles des 20 moteurs de validation. Intervalle de confiance à 95 % du RMSE par bootstrap sur les moteurs (1 000 tirages de 20 moteurs avec remise). Le score asymétrique de la NASA est calculé dans `results/tables/comparaison_modeles_FD001.csv` mais n'est pas interprété ici : il le sera à l'évaluation finale sur le test, où il est comparable à la littérature.

## 3. Les cinq modèles

| # | Modèle | Principe |
|---|---|---|
| 1 | Médiane constante | Prédit toujours la RUL médiane de l'apprentissage. Plancher à battre. |
| 2 | Médiane par cycle | Prédit la RUL médiane des moteurs d'apprentissage au même cycle. N'utilise que l'âge du moteur, aucun capteur. |
| 3 | Isotonique sur l'indice | RUL = f(indice de santé), avec f décroissante ajustée sur l'apprentissage. Modèle de dégradation simple. |
| 4 | Similarité (kNN sur l'indice) | Compare les 30 derniers cycles de l'indice de santé à ceux des moteurs d'apprentissage ; moyenne de la RUL des 10 plus proches. |
| 5 | Gradient boosting | Gradient boosting d'arbres (`HistGradientBoostingRegressor`, 200 itérations, taux d'apprentissage 0,05, sans arrêt anticipé) sur 22 variables : 10 capteurs prétraités, leur variation sur 10 cycles, le cycle et l'indice de santé. |

Un ajustement de courbe exponentielle sur l'indice, cycle par cycle, avait été envisagé. Il a été écarté car instable en début de vie, quand la courbe est plate. La régression isotonique et la similarité expriment la même idée de façon plus robuste.

## 4. Résultats sur la validation

### 4.1 Comparaison globale (triée par RMSE)

| Lissage | Modèle | RMSE | MAE | Gain de RMSE vs médiane constante |
|---|---|---|---|---|
| 30 | 5. Gradient boosting | 11,48 | 7,62 | 74,4 % |
| 30 | 4. Similarité (kNN sur indice) | 12,25 | 8,26 | 72,7 % |
| 10 | 4. Similarité (kNN sur indice) | 13,98 | 9,29 | 68,9 % |
| 10 | 5. Gradient boosting | 14,68 | 9,79 | 67,3 % |
| 10 | 3. Isotonique sur indice | 20,11 | 15,11 | 55,3 % |
| 30 | 3. Isotonique sur indice | 22,57 | 17,40 | 49,8 % |
| 30 ou 10 | 2. Médiane par cycle | 27,93 | 20,13 | 37,8 % |
| 30 ou 10 | 1. Médiane constante | 44,93 | 35,94 | 0 % |

Les modèles 1 et 2 ne dépendent pas du lissage : leurs valeurs sont identiques aux deux tailles.

### 4.2 Intervalles de confiance à 95 % du RMSE (lissage 30)

| Modèle | RMSE | Intervalle à 95 % |
|---|---|---|
| 1. Médiane constante | 44,93 | [43,57 ; 46,60] |
| 2. Médiane par cycle | 27,93 | [23,51 ; 31,99] |
| 3. Isotonique sur indice | 22,57 | [19,32 ; 25,89] |
| 4. Similarité (kNN sur indice) | 12,25 | [10,81 ; 13,76] |
| 5. Gradient boosting | 11,48 | [9,88 ; 13,03] |

### 4.3 Erreur par phase de vie (RMSE, lissage 30)

| Phase (RUL vraie) | 1. Médiane const. | 2. Médiane par cycle | 3. Isotonique | 4. Similarité | 5. Boosting |
|---|---|---|---|---|---|
| 0 à 30 cycles | 88,45 | 32,84 | 15,01 | **4,93** | 5,18 |
| 31 à 80 cycles | 49,64 | 31,93 | 30,79 | 14,18 | **13,50** |
| Plus de 80 cycles | 19,19 | 24,63 | 20,06 | 12,69 | **11,74** |

![Erreur par phase de vie](figures/erreur_par_phase_FD001.png)

![Prédictions sur quatre moteurs de validation](figures/predictions_vs_rul_FD001.png)

## 5. Lecture des résultats

1. **Les capteurs apportent un signal net.** Le boosting (11,5 cycles) réduit de 59 % l'erreur de la médiane par cycle (27,9), qui n'utilise que l'âge du moteur. Les intervalles de confiance sont disjoints ([9,9 ; 13,0] contre [23,5 ; 32,0]) : ce résultat est établi sur ces données.
2. **Gradient boosting et similarité sont équivalents.** Les intervalles de confiance (11,5 et 12,3 cycles) se recouvrent largement : aucune différence n'est établie avec 20 moteurs de validation. Le classement du tableau ne doit pas être interprété comme une supériorité du boosting.
3. **Le modèle isotonique n'est pas établi comme meilleur que l'âge seul.** Son intervalle [19,3 ; 25,9] recoupe celui de la médiane par cycle [23,5 ; 32,0]. Il reste nettement moins bon que les modèles 4 et 5. Les figures montrent deux causes : un **retard** en fin de vie (la prédiction reste trop optimiste) et un **décalage initial** pour certains moteurs (par exemple les moteurs 34 et 71, dont le plateau est vers 100 à 105 au lieu de 125). Ce décalage vient de la dispersion des niveaux initiaux de l'indice de santé, observée en semaine 3 : un modèle qui ne regarde que la valeur de l'indice en hérite.
4. **Le lissage est bien un hyperparamètre dépendant du modèle.** Passer de 10 à 30 cycles améliore le boosting (14,7 à 11,5) et la similarité (14,0 à 12,2), mais dégrade le modèle isotonique (20,1 à 22,6), ce qui est cohérent avec le retard qu'introduit un lissage long.
5. **L'erreur est la plus faible en fin de vie**, là où la décision de maintenance est la plus sensible : environ 5 cycles pour les modèles 4 et 5 quand la RUL est inférieure à 30. La phase intermédiaire (RUL de 31 à 80) est la plus difficile, à environ 13 à 14 cycles. Pour une RUL supérieure à 80, l'erreur reste d'environ 12 cycles pour les modèles 4 et 5, et la médiane constante (19,2) fait même mieux que la médiane par cycle (24,6) et que le modèle isotonique (20,1) : dans cette phase, la dégradation est peu visible et les modèles simples n'apportent rien.
6. **Les prédictions du boosting sont bruitées et non monotones.** Elles oscillent d'environ plus ou moins 20 cycles autour de la vérité dans la phase intermédiaire (moteurs 5 et 54 en particulier), alors qu'une RUL ne peut que décroître.

## 6. Limites

- **Seulement 20 moteurs de validation** : les intervalles de confiance sont larges, et les petites différences ne sont pas interprétables.
- **Sélection du lissage sur la validation** : elle introduit un léger biais optimiste sur les résultats présentés. Une validation croisée par moteur sur les 100 moteurs pourra le corriger.
- **Intervalles de confiance non appariés** : ils comparent chaque modèle séparément. Un bootstrap de la différence de RMSE entre deux modèles, sur les mêmes moteurs, serait plus précis, notamment pour départager le boosting et la similarité.
- **RMSE calculé sur tous les cycles** : il est avantagé par les nombreux cycles faciles du début de vie (RUL = 125), d'où l'intérêt de l'analyse par phase. Ces valeurs ne sont pas comparables à celles de la littérature, qui évaluent le dernier cycle de 100 moteurs de test.
- **Modèles non optimisés** : hyperparamètres choisis a priori, sans recherche systématique.
- **Pas encore d'incertitude** sur les prédictions individuelles (semaine 6).
- Données simulées, un seul régime de vol.

## 7. Suite

- **Semaine 5** : LSTM ou CNN 1D sur les fenêtres de 30 cycles. Niveau à battre : **11,5 à 12,2 cycles** de RMSE. Comparer plusieurs niveaux de lissage (1, 5, 10 cycles), car un réseau peut apprendre son propre filtre. Un réseau qui ne fait pas mieux est un résultat à documenter, pas un échec.
- **Semaine 6** : stabilisation des prédictions (prédiction décroissante, lissage causal de la RUL prédite), intervalles de prédiction, analyse d'erreurs.
