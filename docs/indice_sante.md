# Prétraitement et indice de santé (semaine 3)

## 1. Objectif

Transformer les mesures brutes des capteurs en grandeurs exploitables par les modèles de pronostic :

1. un **prétraitement** commun (normalisation et lissage) ;
2. un **indice de santé** : une courbe unique par moteur qui résume la dégradation, de 0 (moteur sain) à 1 (panne) ;
3. des **fenêtres glissantes** pour les modèles de deep learning (semaine 5).

Tout ce qui est estimé (moyennes, écarts-types, ACP, calage de l'indice) l'est sur les **80 moteurs d'apprentissage uniquement**, puis appliqué tel quel aux 20 moteurs de validation. Le code est dans `src/pretraitement_cmapss.py`.

## 2. Prétraitement

**Normalisation** (deux variantes comparées) :

- *globale* : (x - moyenne de l'apprentissage) / écart-type de l'apprentissage ;
- *par moteur* : (x - moyenne des 20 premiers cycles du moteur) / écart-type, pour corriger les niveaux initiaux propres à chaque moteur.

**Lissage causal** : moyenne glissante sur les *n* derniers cycles, calculée moteur par moteur. Elle n'utilise que le passé du moteur, jamais les cycles futurs, ce qui est la seule option réaliste en exploitation. Deux tailles ont été comparées : 10 et 30 cycles.

## 3. Indice de santé

1. **ACP** sur les capteurs prétraités, ajustée sur l'apprentissage ; on conserve la première composante principale.
2. **Orientation** : le signe est choisi pour que l'indice augmente quand la RUL diminue.
3. **Calage** : 0 correspond à la moyenne de l'indice sur les 20 premiers cycles, 1 à sa moyenne sur les 10 derniers cycles avant la panne (valeurs estimées sur l'apprentissage).

## 4. Métriques de qualité de l'indice

Calculées par moteur puis moyennées :

- **Monotonie** : |nombre de hausses - nombre de baisses| / (n - 1). Vaut 1 si l'indice évolue toujours dans le même sens.
- **Tendance** : médiane, sur les moteurs, de la corrélation de Spearman entre l'indice et le cycle.
- **Pronosticabilité** : exp(-écart-type des valeurs finales / amplitude moyenne entre valeur initiale et finale). Elle est proche de 1 quand tous les moteurs atteignent des valeurs finales voisines.
- **Score** : moyenne des trois métriques sur l'apprentissage (critère de comparaison, arbitraire).

## 5. Comparaison des configurations

Huit configurations : jeu de capteurs (A : 10 capteurs, B : 14 capteurs) x normalisation (globale, par moteur) x lissage (10, 30 cycles). Triées par score sur l'apprentissage.

| Jeu | Normalisation | Lissage | Variance 1re comp. | Monotonie app. | Tendance app. | Pronostic. app. | Monotonie val. | Tendance val. | Pronostic. val. | Score app. |
|---|---|---|---|---|---|---|---|---|---|---|
| B | globale | 30 | 0,814 | 0,588 | 0,991 | 0,896 | 0,580 | 0,988 | 0,919 | 0,825 |
| A | globale | 30 | 0,972 | 0,568 | 0,989 | 0,909 | 0,569 | 0,988 | 0,937 | 0,822 |
| B | par moteur | 30 | 0,800 | 0,598 | 0,992 | 0,843 | 0,591 | 0,988 | 0,802 | 0,811 |
| A | par moteur | 30 | 0,940 | 0,568 | 0,989 | 0,840 | 0,572 | 0,987 | 0,800 | 0,799 |
| B | globale | 10 | 0,787 | 0,367 | 0,984 | 0,961 | 0,378 | 0,981 | 0,959 | 0,771 |
| A | globale | 10 | 0,954 | 0,343 | 0,982 | 0,958 | 0,340 | 0,977 | 0,968 | 0,761 |
| B | par moteur | 10 | 0,779 | 0,374 | 0,985 | 0,850 | 0,384 | 0,981 | 0,822 | 0,737 |
| A | par moteur | 10 | 0,926 | 0,342 | 0,983 | 0,851 | 0,341 | 0,978 | 0,820 | 0,725 |

## 6. Lecture des résultats et configuration retenue

**Configuration retenue : jeu A, normalisation globale, lissage de 30 cycles.**

- **Jeu A contre jeu B.** Le jeu B arrive en tête du classement, mais avec 0,825 contre 0,822 : l'écart est négligeable. À performance équivalente, le jeu A est préférable : il est plus simple (10 capteurs) et plus homogène. Sa première composante explique 97,2 % de la variance, contre 81,4 % pour le jeu B, dont les capteurs supplémentaires introduisent une seconde source de variation (voir `exploration.md`, section 7).
- **Normalisation par moteur.** Elle n'apporte aucun gain : la monotonie est équivalente et la pronosticabilité sur la validation est nettement moins bonne (environ 0,80, contre 0,92 à 0,97 en normalisation globale). Elle est écartée.
- **Lissage.** Le lissage sur 30 cycles augmente fortement la monotonie (environ 0,57 contre 0,34), mais cet effet est en grande partie **mécanique** : plus on lisse, plus la courbe est monotone, sans que la prédiction s'améliore pour autant. À l'inverse, la pronosticabilité est meilleure avec 10 cycles (environ 0,96) qu'avec 30 (environ 0,91). Un lissage causal long introduit aussi un **retard** de détection d'un changement. La taille de la fenêtre n'est donc pas tranchée par ces métriques : elle est traitée comme un **hyperparamètre** et sera réévaluée aux semaines 4 et 5 sur l'erreur de prédiction de la RUL en validation. La valeur de 30 cycles sert de point de départ.
- **Tendance.** Quasi identique partout (0,98 à 0,99), elle ne départage aucune configuration.
- **Généralisation.** Les métriques sur la validation sont très proches de celles sur l'apprentissage pour chaque configuration (par exemple monotonie 0,568 et 0,569 pour la configuration retenue) : le prétraitement ne surapprend pas.

Le choix a été fait sur l'apprentissage ; la validation a servi de contrôle, pas de critère.

## 7. Observations sur l'indice de santé

![Variance expliquée par composante](figures/acp_variance_FD001.png)

![Indice de santé de 10 moteurs d'apprentissage](figures/indice_sante_FD001.png)

*Les observations ci-dessous ont été faites sur la figure du jeu B ; à confirmer sur les figures régénérées avec la configuration retenue (jeu A).*

- **Forme convexe** : l'indice reste presque plat pendant la majeure partie de la vie, puis monte brusquement sur les 50 à 100 derniers cycles. La dégradation est de type exponentiel, ce qui oriente vers des modèles non linéaires à la semaine 4 plutôt qu'une régression linéaire sur l'indice.
- **Niveaux initiaux dispersés** : à RUL = 200, les moteurs s'étalent entre environ -0,35 et +0,25, car le calage est global et non propre à chaque moteur.
- **Valeurs finales dispersées** : à la panne, l'indice vaut entre 0,8 et 1,3 environ. Un seuil unique sur l'indice ne suffit donc pas à décider de la maintenance.
- **Effet de bord au début des courbes** : le lissage causal dispose de très peu de points aux premiers cycles, d'où des sauts ou des chutes brutales. C'est un artefact attendu, qu'il faut garder à l'esprit lors de l'entraînement des modèles.

## 8. Fenêtres glissantes

Pour les modèles de deep learning, chaque instant est représenté par une fenêtre de **30 cycles** de capteurs prétraités se terminant à ce cycle. Pour les 29 premiers cycles, la fenêtre est complétée en répétant la première mesure. La cible est la RUL plafonnée à 125 cycles.

- Apprentissage : 16 561 fenêtres (80 moteurs).
- Validation : 4 070 fenêtres (20 moteurs).
- Dimensions : (nombre de fenêtres, 30 cycles, nombre de capteurs), soit 10 capteurs pour le jeu A.

Le tout est sauvegardé dans `data/processed/fenetres_FD001.npz`.

## 9. Limites

- Un indice à **une seule composante linéaire** ne capte pas les interactions non linéaires entre capteurs.
- **Dispersion des valeurs finales** : l'indice n'atteint pas la même valeur à la panne pour tous les moteurs.
- **Effet de bord du lissage** aux premiers cycles, et **retard** introduit par un lissage long.
- Le score moyen des trois métriques est un critère arbitraire, et la monotonie est favorisée mécaniquement par le lissage.
- Données simulées, un seul régime de vol : les conclusions ne se transfèrent pas telles quelles à FD002 et FD004.

## 10. Suite (semaine 4)

Modèle de référence : prédiction triviale par la RUL médiane, modèle de dégradation (ajustement d'une courbe exponentielle sur l'indice de santé) et gradient boosting. Réévaluation de la taille de la fenêtre de lissage sur l'erreur de prédiction de la RUL en validation.
