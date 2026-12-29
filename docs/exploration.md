# Exploration des données 

## 1. Objectif

Comprendre le comportement des capteurs de C-MAPSS FD001 au fil de la dégradation et choisir les capteurs utiles pour prédire la durée de vie restante (RUL).

## 2. Périmètre des données

- Sous-jeu **FD001** : un seul régime de vol, un seul mode de défaillance, 100 moteurs d'apprentissage.
- Découpage **par moteur** (graine 42) : 80 moteurs d'apprentissage et 20 moteurs de validation.
- L'exploration porte **uniquement sur les 80 moteurs d'apprentissage**. La validation n'a pas été regardée, pour éviter toute fuite d'information.
- 21 capteurs au départ. **6 sont constants** et écartés (s1, s5, s10, s16, s18, s19), il en reste **15**.
- RUL plafonnée à **125 cycles** pour le calcul des corrélations (pratique usuelle dans la littérature : la dégradation n'est pas détectable en début de vie).

## 3. Durées de vie

| Statistique | Valeur (cycles) |
|---|---|
| Nombre de moteurs | 80 |
| Moyenne | 207 |
| Écart-type | 47,5 |
| Minimum | 128 |
| Médiane | 199 |
| Maximum | 362 |

Quelques moteurs très longs (jusqu'à 362 cycles) étirent la distribution. Au-delà de 300 cycles, très peu de moteurs sont observés : les courbes de cette zone sont peu fiables.

![Distribution des durées de vie](figures/durees_de_vie_FD001.png)

## 4. Méthode de classement des capteurs

1. **Lissage** de chaque capteur par moyenne glissante de 10 cycles, calculée **moteur par moteur**.
2. **Corrélation de Spearman** entre le capteur lissé et la RUL plafonnée (signe négatif : le capteur augmente quand la RUL diminue ; signe positif : il diminue).
3. **Monotonie moyenne** par moteur : |nombre de hausses - nombre de baisses| / (n - 1), entre 0 et 1.
4. Matrice de corrélation entre capteurs pour repérer les redondances.

## 5. Résultats

| Capteur | Spearman | Monotonie |
|---|---|---|
| s11 | -0,740 | 0,198 |
| s4 | -0,744 | 0,164 |
| s12 | 0,718 | 0,175 |
| s7 | 0,723 | 0,158 |
| s20 | 0,744 | 0,135 |
| s15 | -0,743 | 0,130 |
| s21 | 0,744 | 0,128 |
| s2 | -0,735 | 0,119 |
| s17 | -0,748 | 0,106 |
| s3 | -0,744 | 0,106 |
| s13 | -0,584 | 0,146 |
| s8 | -0,588 | 0,136 |
| s9 | -0,335 | 0,208 |
| s14 | -0,222 | 0,235 |
| s6 | -0,288 | 0,008 |

Trois groupes se distinguent nettement :

- **Signal fort** (|ρ| de 0,72 à 0,75) : s2, s3, s4, s7, s11, s12, s15, s17, s20, s21.
- **Signal intermédiaire** (|ρ| environ 0,58) : s8, s13.
- **Signal faible** (|ρ| inférieur à 0,34) : s6, s9, s14.

La monotonie est faible pour tous les capteurs (0,1 à 0,2) car le bruit crée de nombreux petits retours en arrière même après lissage. Elle sert donc de garde-fou et non de critère principal.

*Test de robustesse (à compléter) : avec une fenêtre de lissage de 30 cycles, le classement est [stable / modifié : préciser] et la monotonie passe de [...] à [...].*

## 6. Observations sur les courbes

![Capteurs en fonction de la RUL](figures/capteurs_vs_rul_FD001.png)

- La dégradation devient visible vers RUL = 100 à 150 cycles, puis s'accélère : cela justifie le plafonnement de la RUL.
- s2, s3, s4, s8, s11, s13, s15, s17 augmentent vers la panne ; s7, s12, s20, s21 diminuent.
- **s6** est quasi constant (valeurs discrétisées autour de 21,61) : écarté.
- **s9 et s14** : la moyenne dérive, mais la dispersion entre moteurs explose en fin de vie (certains moteurs dérivent fortement, d'autres peu), d'où une corrélation faible.
- Le bruit d'un cycle à l'autre est du même ordre que la dérive pendant la majeure partie de la vie : un lissage est indispensable.

## 7. Redondance entre capteurs

![Corrélation entre capteurs lissés](figures/correlation_capteurs_FD001.png)

Les capteurs forment **deux blocs** très corrélés entre eux et opposés l'un à l'autre : un bloc qui augmente (s2, s3, s4, s8, s11, s13, s15, s17) et un bloc qui diminue (s7, s12, s20, s21). Les capteurs s9 et s14 sont très proches l'un de l'autre.

**Hypothèse testée en semaine 3** : un seul facteur de dégradation dominant explique l'essentiel de la variation. Test par ACP sur les capteurs normalisés (normalisation globale) et lissés (30 cycles), apprentissage uniquement :

| Jeu de capteurs | Variance expliquée par la 1re composante |
|---|---|
| Jeu A (10 capteurs) | **97,2 %** |
| Jeu B (14 capteurs) | **81,4 %** (une 2e composante d'environ 17 % apparaît) |

- Pour le **jeu A**, l'hypothèse est **confirmée** : un seul facteur de dégradation résume presque toute l'information.
- Pour le **jeu B**, les capteurs ajoutés (s8, s9, s13, s14) introduisent une variation qui n'est pas portée par le facteur dominant. Hypothèse à vérifier (coefficients de la 2e composante) : elle vient surtout de s9 et s14, dont la dispersion entre moteurs augmente fortement en fin de vie.

Le détail de la construction de l'indice de santé est dans [`indice_sante.md`](indice_sante.md).

## 8. Capteurs retenus

| Jeu | Capteurs | Justification |
|---|---|---|
| **A** (10 capteurs) | s2, s3, s4, s7, s11, s12, s15, s17, s20, s21 | Groupe à signal fort (seuil de Spearman : 0,7) |
| **B** (14 capteurs) | jeu A + s8, s9, s13, s14 | Teste si les capteurs à signal plus faible apportent de l'information |
| Écartés | s1, s5, s10, s16, s18, s19 (constants), s6 (quasi constant) | Aucune information utile |

Les deux jeux seront comparés aux semaines 4 et 5 sur l'ensemble de validation.

## 9. Limites

- Exploration faite sur 80 moteurs seulement.
- Peu de moteurs au-delà de 300 cycles, courbes peu fiables dans cette zone.
- Données simulées : pas de bruit de maintenance ni de conditions réelles de vol.
- FD001 n'a qu'un seul régime de vol : les conclusions ne se transfèrent pas telles quelles à FD002 et FD004.

## 10. Suite (semaine 3)

Normalisation (calculée sur l'apprentissage uniquement), lissage, fenêtres glissantes, ACP et construction d'un indice de santé à partir des jeux A et B.
