# Évaluation des modèles de régimes

Généré par `src/evaluation/evaluate_models.py`. Les choix (k, fenêtre, fréquence de
ré-estimation, pénalité de PELT, seuil des anomalies, poids) ont été faits sur la
validation ; les chiffres du test ne servent qu'au constat final.

## Synthèse

- Crises (test) : meilleure AUC des modèles 0.915 (HMM_2) contre 0.915 pour la seule volatilité sur 21 jours ; meilleur F1 0.610 (HMM_3).
- Diebold–Mariano (validation, QLIKE, 5 %) : significativement meilleurs que la variance glissante : aucun ; significativement moins bons : aucun.
- Diebold–Mariano (test, QLIKE, 5 %) : significativement meilleurs que la variance glissante : aucun ; significativement moins bons : KMEANS_2, KMEANS_4, ANOMALY_2.
- Variable dominante (importance par permutation) : HMM_3 (actuel) → Vol_21d (Yield_Slope : 0.001) ; GMM_3 (actuel) → Vol_21d (Yield_Slope : -0.002) ; GMM_3 (avant correction, commit 6b4f696) → Yield_Slope (Yield_Slope : 0.338) ; HMM_2 (actuel) → Vol_21d (Yield_Slope : -0.002) ; PELT_3 (actuel) → Vol_21d (Yield_Slope : -0.001) ; HMM_3 (avant correction, commit 6b4f696) → Yield_Slope (Yield_Slope : 0.143) ; KMEANS_3 (actuel) → HML_21d (Yield_Slope : -0.001) ; KMEANS_2 (actuel) → Vol_21d (Yield_Slope : -0.000).
- k retenus sur la validation : KMEANS = 2, GMM = 3, HMM = 2.
- Stratégie figée PELT_3 (Proba Fixe) : 0 jour(s) dans le régime le plus volatil sur la validation, 60 sur le test : la règle n'a donc jamais été confrontée à ce régime pendant la sélection (section 7).
- Ordre des régimes : 32 cas monotones sur 36 ; non monotones : GMM_3 (validation), GMM_4 (validation), KMEANS_4 (validation), KMEANS_4 (test) ; dont modèle(s) à k retenu : GMM_3 (validation).

## 0. Hyperparamètres choisis sur la validation

```json
{
  "KMEANS": {
    "k": 2,
    "window": null,
    "refit_every": 126
  },
  "GMM": {
    "k": 3,
    "window": null,
    "refit_every": 252
  },
  "HMM": {
    "k": 2,
    "window": 2520,
    "refit_every": 126
  },
  "PELT": {
    "pen": 2.0
  },
  "_protocol": {
    "data": "train pour l'estimation, validation pour le choix ; test jamais chargé",
    "k_rule": "rang moyen : silhouette (max), Davies-Bouldin (min), QLIKE (min), log-vraisemblance de validation (max, GMM/HMM) ; k parmi 2-4",
    "window_rule": "QLIKE de validation minimale ; fenêtre glissante = 2520 jours",
    "pelt_rule": "QLIKE de validation minimale",
    "quick": false
  }
}
```

Détail : `k_selection_validation.csv` (et `.png`), `window_selection_validation.csv`,
`pelt_pen_selection_validation.csv`.

## 1. Métriques internes des régimes walk-forward

Silhouette et Calinski–Harabasz : à maximiser ; Davies–Bouldin : à minimiser.
Calinski–Harabasz favorise les k élevés (cours). Les régimes du HMM reposent sur des
variables quotidiennes bruitées et sur la dynamique : leurs métriques géométriques sont
logiquement plus faibles que celles des méthodes sur variables lissées.

| family | k | split | n_clusters_present | silhouette | silhouette_course | davies_bouldin | calinski_harabasz | inertia |
|---|---|---|---|---|---|---|---|---|
| KMEANS | 2 | validation | 2 | 0.345 | 0.397 | 1.036 | 140.026 | 4.34e+03 |
| KMEANS | 2 | test | 2 | 0.246 | 0.164 | 2.121 | 310.940 | 1.38e+04 |
| KMEANS | 3 | validation | 2 | 0.298 | 0.206 | 1.897 | 242.331 | 4.11e+03 |
| KMEANS | 3 | test | 3 | 0.143 | 0.141 | 1.843 | 279.788 | 1.23e+04 |
| KMEANS | 4 | validation | 3 | 0.242 | 0.138 | 2.757 | 152.466 | 3.98e+03 |
| KMEANS | 4 | test | 4 | 0.116 | 0.254 | 1.697 | 251.249 | 1.13e+04 |
| GMM | 2 | validation | 2 | 0.347 | 0.221 | 2.020 | 183.032 | 3.45e+03 |
| GMM | 2 | test | 2 | 0.264 | 0.139 | 2.998 | 156.316 | 1.08e+04 |
| GMM | 3 | validation | 3 | 0.191 | 0.102 | 2.749 | 125.407 | 3.33e+03 |
| GMM | 3 | test | 3 | 0.031 | 0.001 | 3.625 | 108.118 | 1.05e+04 |
| GMM | 4 | validation | 4 | 0.148 | 0.296 | 2.295 | 113.329 | 3.19e+03 |
| GMM | 4 | test | 4 | -0.002 | -0.033 | 3.997 | 102.889 | 1e+04 |
| HMM | 2 | validation | 2 | 0.281 | 0.139 | 2.703 | 139.683 | 4.25e+03 |
| HMM | 2 | test | 2 | 0.113 | 0.093 | 3.498 | 101.265 | 1.35e+04 |
| HMM | 3 | validation | 3 | 0.097 | 0.015 | 4.064 | 97.126 | 4.13e+03 |
| HMM | 3 | test | 3 | -0.029 | -0.047 | 5.651 | 66.553 | 1.33e+04 |
| HMM | 4 | validation | 4 | 0.051 | -0.023 | 6.249 | 65.158 | 4.12e+03 |
| HMM | 4 | test | 4 | -0.068 | -0.064 | 6.032 | 54.581 | 1.31e+04 |

## 2. Détection des crises (fenêtres connues = vérité terrain)

Score = probabilité du régime le plus volatil ; décision = régime le plus volatil.
Les scores continus (Vol_21d, part du 1er facteur, anomalies) ont un seuil choisi sur la validation.
Attention : pour les modèles à régimes durs (`score_type` = binaire : K-means, seuil de
volatilité, PELT), le score vaut 0 ou 1 ; leur AUC se réduit à (rappel + spécificité) / 2
et ne se compare pas directement à celle des modèles à probabilités (GMM, HMM).

| model | split | score_type | n_days | crisis_days | flagged_days | precision | recall | f1 | auc |
|---|---|---|---|---|---|---|---|---|---|
| score : Vol_21d | test | continu | 1708 | 259 | 589 | 0.409 | 0.931 | 0.568 | 0.915 |
| HMM_2 | test | probabilité | 1708 | 259 | 791 | 0.326 | 0.996 | 0.491 | 0.915 |
| HMM_3 | test | probabilité | 1708 | 259 | 466 | 0.474 | 0.853 | 0.610 | 0.910 |
| HMM_4 | test | probabilité | 1708 | 259 | 283 | 0.558 | 0.610 | 0.583 | 0.892 |
| GMM_2 | test | probabilité | 1708 | 259 | 514 | 0.436 | 0.865 | 0.580 | 0.891 |
| GMM_3 | test | probabilité | 1708 | 259 | 212 | 0.547 | 0.448 | 0.493 | 0.859 |
| GMM_4 | test | probabilité | 1708 | 259 | 119 | 0.521 | 0.239 | 0.328 | 0.851 |
| KMEANS_2 | test | binaire | 1708 | 259 | 578 | 0.413 | 0.923 | 0.571 | 0.844 |
| VOLTHRESH_3 | test | binaire | 1708 | 259 | 728 | 0.350 | 0.985 | 0.517 | 0.829 |
| ANOMALY_2 | test | continu | 1708 | 259 | 890 | 0.240 | 0.826 | 0.372 | 0.772 |
| score : part CP1 (ACP 25 portefeuilles) | test | continu | 1708 | 259 | 296 | 0.341 | 0.390 | 0.364 | 0.728 |
| PELT_3 | test | binaire | 1708 | 259 | 60 | 0.583 | 0.135 | 0.219 | 0.559 |
| KMEANS_4 | test | binaire | 1708 | 259 | 25 | 1.000 | 0.097 | 0.176 | 0.548 |
| KMEANS_3 | test | binaire | 1708 | 259 | 35 | 0.714 | 0.097 | 0.170 | 0.545 |
| score : Vol_21d | validation | continu | 1707 | 188 | 281 | 0.452 | 0.676 | 0.542 | 0.869 |
| HMM_3 | validation | probabilité | 1707 | 188 | 144 | 0.451 | 0.346 | 0.392 | 0.857 |
| GMM_4 | validation | probabilité | 1707 | 188 | 5 | 0.000 | 0.000 | 0.000 | 0.821 |
| GMM_3 | validation | probabilité | 1707 | 188 | 39 | 0.436 | 0.090 | 0.150 | 0.818 |
| HMM_2 | validation | probabilité | 1707 | 188 | 259 | 0.402 | 0.553 | 0.465 | 0.815 |
| GMM_2 | validation | probabilité | 1707 | 188 | 167 | 0.461 | 0.410 | 0.434 | 0.813 |
| VOLTHRESH_3 | validation | binaire | 1707 | 188 | 377 | 0.374 | 0.750 | 0.499 | 0.797 |
| HMM_4 | validation | probabilité | 1707 | 188 | 53 | 0.358 | 0.101 | 0.158 | 0.779 |
| ANOMALY_2 | validation | continu | 1707 | 188 | 327 | 0.294 | 0.511 | 0.373 | 0.725 |
| KMEANS_2 | validation | binaire | 1707 | 188 | 50 | 0.860 | 0.229 | 0.361 | 0.612 |
| score : part CP1 (ACP 25 portefeuilles) | validation | continu | 1707 | 188 | 696 | 0.158 | 0.585 | 0.249 | 0.573 |
| KMEANS_3 | validation | binaire | 1707 | 188 | 0 | 0.000 | 0.000 | 0.000 | 0.500 |
| KMEANS_4 | validation | binaire | 1707 | 188 | 0 | 0.000 | 0.000 | 0.000 | 0.500 |
| PELT_3 | validation | binaire | 1707 | 188 | 0 | 0.000 | 0.000 | 0.000 | 0.500 |

Courbes ROC du test : `crisis_roc_test.png`.

### Données synthétiques : régime « crise » seul (test)

| model | n_days | crisis_days | flagged_days | precision | recall | f1 | auc |
|---|---|---|---|---|---|---|---|
| HMM_3 (filtrage walk-forward) | 1500 | 163 | 161 | 0.882 | 0.871 | 0.877 | 0.991 |
| GMM_3 (estimé sur le train) | 1500 | 163 | 191 | 0.592 | 0.693 | 0.638 | 0.915 |
| Seuil de volatilité | 1500 | 163 | 659 | 0.217 | 0.877 | 0.348 | 0.877 |
| K-means fenêtres | 1500 | 163 | 144 | 0.424 | 0.374 | 0.397 | 0.656 |
| PELT | 1500 | 163 | 138 | 0.616 | 0.521 | 0.565 | 0.806 |
| Anomalies gaussiennes (seuil choisi sur le train) | 1500 | 163 | 152 | 0.645 | 0.601 | 0.622 | 0.913 |

## 3. Prévision de la variance du lendemain

Cible r²(t+1). Référence : moyenne des carrés des 21 derniers rendements.

| model | split | MSE | MAE | QLIKE |
|---|---|---|---|---|
| Variance glissante 21 j (référence) | validation | 2.42e-08 | 7.71e-05 | -8.620 |
| GMM_2 | validation | 2.61e-08 | 9.32e-05 | -8.615 |
| GMM_3 | validation | 2.51e-08 | 8.94e-05 | -8.660 |
| GMM_4 | validation | 2.52e-08 | 8.72e-05 | -8.663 |
| HMM_2 | validation | 2.49e-08 | 8.79e-05 | -8.664 |
| HMM_3 | validation | 2.7e-08 | 9.03e-05 | -8.673 |
| HMM_4 | validation | 2.5e-08 | 7.92e-05 | -8.679 |
| KMEANS_2 | validation | 2.48e-08 | 8.76e-05 | -8.602 |
| KMEANS_3 | validation | 2.44e-08 | 8.34e-05 | -8.611 |
| KMEANS_4 | validation | 2.44e-08 | 8.53e-05 | -8.646 |
| VOLTHRESH_3 | validation | 2.58e-08 | 9.01e-05 | -8.674 |
| PELT_3 | validation | 2.69e-08 | 9.33e-05 | -8.590 |
| ANOMALY_2 | validation | 2.8e-08 | 0.000102 | -8.567 |
| Variance glissante 21 j (référence) | test | 3.82e-07 | 0.000187 | -8.031 |
| GMM_2 | test | 4.1e-07 | 0.000189 | -7.966 |
| GMM_3 | test | 4.02e-07 | 0.000188 | -8.002 |
| GMM_4 | test | 3.92e-07 | 0.000197 | -8.010 |
| HMM_2 | test | 4.15e-07 | 0.000194 | -7.956 |
| HMM_3 | test | 4.08e-07 | 0.000192 | -7.987 |
| HMM_4 | test | 4.03e-07 | 0.000179 | -8.007 |
| KMEANS_2 | test | 4.17e-07 | 0.00022 | -7.911 |
| KMEANS_3 | test | 4.02e-07 | 0.000178 | -7.927 |
| KMEANS_4 | test | 3.71e-07 | 0.000197 | -7.922 |
| VOLTHRESH_3 | test | 4.16e-07 | 0.000185 | -7.940 |
| PELT_3 | test | 3.93e-07 | 0.000191 | -7.978 |
| ANOMALY_2 | test | 4.23e-07 | 0.000209 | -7.775 |

### Test de Diebold–Mariano contre la référence (perte QLIKE)

DM < 0 : le modèle prévoit mieux que la référence. `p_value` : formule du cours (h = 1) ;
`p_value_hac` : variance de Newey–West (écarts de perte autocorrélés). MSE et MAE dans
`diebold_mariano.csv`.

| model | split | mean_loss_diff | dm | p_value | dm_hac | p_value_hac |
|---|---|---|---|---|---|---|
| GMM_2 | validation | 0.006 | 0.103 | 0.918 | 0.100 | 0.921 |
| GMM_3 | validation | -0.040 | -0.770 | 0.441 | -0.729 | 0.466 |
| GMM_4 | validation | -0.043 | -0.874 | 0.382 | -0.835 | 0.404 |
| HMM_2 | validation | -0.044 | -0.843 | 0.399 | -0.809 | 0.419 |
| HMM_3 | validation | -0.053 | -1.158 | 0.247 | -1.124 | 0.261 |
| HMM_4 | validation | -0.058 | -1.323 | 0.186 | -1.304 | 0.192 |
| KMEANS_2 | validation | 0.018 | 0.315 | 0.753 | 0.309 | 0.757 |
| KMEANS_3 | validation | 0.010 | 0.171 | 0.864 | 0.167 | 0.868 |
| KMEANS_4 | validation | -0.025 | -0.430 | 0.667 | -0.415 | 0.678 |
| VOLTHRESH_3 | validation | -0.054 | -1.252 | 0.211 | -1.227 | 0.220 |
| PELT_3 | validation | 0.030 | 0.545 | 0.586 | 0.535 | 0.592 |
| ANOMALY_2 | validation | 0.053 | 0.871 | 0.384 | 0.846 | 0.398 |
| GMM_2 | test | 0.065 | 1.447 | 0.148 | 1.008 | 0.314 |
| GMM_3 | test | 0.029 | 0.802 | 0.423 | 0.635 | 0.526 |
| GMM_4 | test | 0.021 | 0.661 | 0.509 | 0.607 | 0.544 |
| HMM_2 | test | 0.075 | 1.530 | 0.126 | 0.969 | 0.333 |
| HMM_3 | test | 0.043 | 1.209 | 0.227 | 0.851 | 0.395 |
| HMM_4 | test | 0.024 | 0.694 | 0.488 | 0.499 | 0.618 |
| KMEANS_2 | test | 0.119 | 2.707 | 0.007 | 2.045 | 0.041 |
| KMEANS_3 | test | 0.104 | 1.929 | 0.054 | 1.304 | 0.192 |
| KMEANS_4 | test | 0.108 | 2.496 | 0.013 | 2.061 | 0.039 |
| VOLTHRESH_3 | test | 0.091 | 1.840 | 0.066 | 1.070 | 0.285 |
| PELT_3 | test | 0.053 | 1.350 | 0.177 | 1.126 | 0.260 |
| ANOMALY_2 | test | 0.255 | 4.378 | 1.2e-05 | 2.908 | 0.004 |

## 4. ACP des 25 portefeuilles Fama–French

KMO = 0.986 (≥ 0,6 : ACP pertinente) ; Bartlett : χ² = 444540, ddl = 300, p = 0.

| composante | valeur_propre | part_variance | part_cumulee |
|---|---|---|---|
| CP1 | 21.148 | 0.846 | 0.846 |
| CP2 | 1.234 | 0.049 | 0.895 |
| CP3 | 0.748 | 0.030 | 0.925 |
| CP4 | 0.311 | 0.012 | 0.938 |
| CP5 | 0.225 | 0.009 | 0.947 |

Part du 1er facteur sur fenêtre glissante de 63 jours : `pc1_share.png`. Moyenne par régime (%) :

| model | split | regime_0 | regime_1 | regime_2 |
|---|---|---|---|---|
| HMM_2 | validation | 83.600 | 87.400 |  |
| HMM_2 | test | 77.600 | 83.400 |  |
| HMM_3 | validation | 82.000 | 87.500 | 87.300 |
| HMM_3 | test | 78.000 | 79.900 | 84.100 |
| GMM_3 | validation | 82.600 | 86.900 | 88.300 |
| GMM_3 | test | 77.000 | 81.000 | 87.300 |
| KMEANS_2 | validation | 84.100 | 86.600 |  |
| KMEANS_2 | test | 78.600 | 83.500 |  |
| KMEANS_3 | validation | 84.000 | 85.200 |  |
| KMEANS_3 | test | 78.200 | 81.900 | 88.500 |
| PELT_3 | validation | 83.500 | 88.600 |  |
| PELT_3 | test | 78.000 | 86.100 | 94.100 |

### Multicolinéarité des variables des modèles (train)

VIF > 5-10 ou conditionnement > 30 signalent une redondance ; un KMO faible indique au
contraire des variables peu redondantes.

| variables | VIF_max | VIF_par_variable | corr_abs_max | conditionnement | KMO |
|---|---|---|---|---|---|
| HMM / PELT | 1.051 | Mkt-RF=1.05; SMB=1.04; HML=1.04; Vol_21d=1.00; Slope_Chg_21d=1.00 | 0.150 | 1.261 | 0.441 |
| GMM | 1.245 | Mkt-RF_21d=1.25; SMB_21d=1.16; HML_21d=1.14; Vol_21d=1.16; Slope_Chg_21d=1.03 | 0.328 | 1.702 | 0.557 |
| K-means | 4.799 | Mkt-RF_mean=1.28; Mkt-RF_std=4.80; SMB_mean=1.20; SMB_std=2.81; HML_mean=1.27; HML_std=2.51; Slope_Chg_1d_mean=1.06; Slope_Chg_1d_std=1.19 | 0.797 | 4.563 | 0.643 |

## 5. Différences entre régimes : ANOVA, Kruskal–Wallis, Levene

Rendement excédentaire du lendemain (régime connu en t-1). ANOVA de Welch : variances
inégales. Levene (médiane) et Kruskal sur |r| : différences de volatilité. Post-hoc dans
`regime_posthoc.csv` (Tukey HSD ; Mann–Whitney sur |r| avec correction de Holm).

Ces tests supposent des jours indépendants ; la volatilité des rendements est persistante,
donc leurs p-values sont trop optimistes. `hac_mean_p` et `hac_absret_p` refont le test par
régression sur les indicatrices de régime avec une variance de Newey–West (21 retards) :
ce sont les p-values à retenir.

| model | split | n_regimes | welch_p | kruskal_p | hac_mean_p | levene_p | kruskal_absret_p | hac_absret_p |
|---|---|---|---|---|---|---|---|---|
| GMM_2 | validation | 2 | 0.145 | 0.070 | 0.092 | 1.29e-13 | 8.98e-10 | 2.66e-05 |
| GMM_2 | test | 2 | 0.437 | 0.264 | 0.298 | 1.82e-38 | 2.03e-29 | 5.06e-05 |
| GMM_3 | validation | 3 | 0.194 | 0.034 | 0.108 | 1.11e-19 | 3.15e-14 | 1.58e-07 |
| GMM_3 | test | 3 | 0.204 | 0.105 | 0.133 | 6.37e-41 | 5.26e-29 | 4.86e-11 |
| GMM_4 | validation | 4 | 0.124 | 0.082 | 4.44e-14 | 3.95e-17 | 1.23e-12 | 5.03e-11 |
| GMM_4 | test | 4 | 0.533 | 0.555 | 0.338 | 1.4e-48 | 4.94e-29 | 7.99e-12 |
| HMM_2 | validation | 2 | 0.139 | 0.019 | 0.016 | 3.17e-28 | 6.91e-17 | 7.77e-11 |
| HMM_2 | test | 2 | 0.834 | 0.372 | 0.812 | 7.87e-35 | 1.06e-30 | 8.89e-07 |
| HMM_3 | validation | 3 | 0.205 | 0.014 | 0.018 | 3.2e-26 | 1.28e-18 | 2.24e-10 |
| HMM_3 | test | 3 | 0.387 | 0.246 | 0.346 | 1.08e-45 | 3.03e-35 | 3.91e-07 |
| HMM_4 | validation | 4 | 0.352 | 0.022 | 0.085 | 2.76e-26 | 2.55e-19 | 1.02e-09 |
| HMM_4 | test | 4 | 0.267 | 0.281 | 0.203 | 5.11e-50 | 4.42e-34 | 3.82e-10 |
| KMEANS_2 | validation | 2 | 0.231 | 0.101 | 0.095 | 2.41e-16 | 2.88e-08 | 1.78e-10 |
| KMEANS_2 | test | 2 | 0.732 | 0.357 | 0.658 | 1.8e-36 | 4.24e-32 | 3.91e-06 |
| KMEANS_3 | validation | 2 | 0.631 | 0.926 | 0.512 | 2.31e-11 | 1.53e-05 | 0.001 |
| KMEANS_3 | test | 3 | 0.534 | 0.164 | 0.124 | 4.13e-50 | 8.42e-22 | 5.04e-08 |
| KMEANS_4 | validation | 3 | 0.981 | 0.753 | 0.967 | 2.51e-20 | 2.46e-11 | 9.42e-07 |
| KMEANS_4 | test | 4 | 0.742 | 0.386 | 0.130 | 3.23e-68 | 4.05e-25 | 2.61e-26 |
| VOLTHRESH_3 | validation | 3 | 0.092 | 0.008 | 0.054 | 8.22e-34 | 2.71e-24 | 6.71e-14 |
| VOLTHRESH_3 | test | 3 | 0.195 | 0.355 | 0.161 | 5.02e-37 | 8.99e-33 | 1.06e-06 |
| PELT_3 | validation | 2 | 0.380 | 0.176 | 0.311 | 5.56e-15 | 6.05e-09 | 1.38e-05 |
| PELT_3 | test | 3 | 0.614 | 0.232 | 0.021 | 2.28e-54 | 1.6e-28 | 5.09e-06 |
| ANOMALY_2 | validation | 2 | 0.544 | 0.166 | 0.522 | 1.51e-11 | 5.27e-08 | 7.26e-05 |
| ANOMALY_2 | test | 2 | 0.109 | 0.039 | 0.076 | 1.21e-12 | 3.24e-11 | 0.000941 |

Statistiques complètes (F, H, W) dans `regime_tests.csv`.

## 6. Interprétabilité : régression logistique softmax

Prédit le régime à partir des variables (normalisées sur le train). Importance =
baisse d'exactitude sur la validation quand la variable est permutée. Odds-ratios
(par écart-type, régime j contre régime 0) dans `interpretability_logit.csv`.

| analyse | accuracy_train | accuracy_validation | n_classes |
|---|---|---|---|
| HMM_2 (actuel) | 0.931 | 0.919 | 2 |
| HMM_3 (actuel) | 0.916 | 0.897 | 3 |
| GMM_3 (actuel) | 0.854 | 0.889 | 3 |
| KMEANS_2 (actuel) | 0.961 | 0.970 | 2 |
| KMEANS_3 (actuel) | 0.916 | 0.871 | 3 |
| PELT_3 (actuel) | 0.949 | 0.937 | 3 |
| HMM_3 (avant correction, commit 6b4f696) | 0.929 | 0.623 | 3 |
| GMM_3 (avant correction, commit 6b4f696) | 0.896 | 0.819 | 3 |

Les 3 variables les plus importantes par analyse :

| analyse | variable | importance_permutation | importance_ecart_type |
|---|---|---|---|
| HMM_2 (actuel) | Vol_21d | 0.191 | 0.006 |
| HMM_2 (actuel) | Mkt-RF | 0.000879 | 0.000797 |
| HMM_2 (actuel) | HML | 0.000234 | 0.000795 |
| HMM_3 (actuel) | Vol_21d | 0.414 | 0.007 |
| HMM_3 (actuel) | HML_21d | 0.003 | 0.002 |
| HMM_3 (actuel) | HML | 0.002 | 0.000989 |
| GMM_3 (actuel) | Vol_21d | 0.341 | 0.009 |
| GMM_3 (actuel) | HML_21d | 0.017 | 0.003 |
| GMM_3 (actuel) | Mkt-RF_21d | 0.001 | 0.001 |
| KMEANS_2 (actuel) | Vol_21d | 0.033 | 0.003 |
| KMEANS_2 (actuel) | HML_21d | 0.016 | 0.003 |
| KMEANS_2 (actuel) | HML | 0.000586 | 0.000741 |
| KMEANS_3 (actuel) | HML_21d | 0.046 | 0.007 |
| KMEANS_3 (actuel) | Vol_21d | 0.039 | 0.006 |
| KMEANS_3 (actuel) | Mkt-RF_21d | 0.019 | 0.004 |
| PELT_3 (actuel) | Vol_21d | 0.149 | 0.005 |
| PELT_3 (actuel) | Mkt-RF_21d | 0.006 | 0.001 |
| PELT_3 (actuel) | HML_21d | 0.002 | 0.000937 |
| HMM_3 (avant correction, commit 6b4f696) | Yield_Slope | 0.143 | 0.011 |
| HMM_3 (avant correction, commit 6b4f696) | Vol_21d | 0.141 | 0.006 |
| HMM_3 (avant correction, commit 6b4f696) | SMB | -0.000351 | 0.002 |
| GMM_3 (avant correction, commit 6b4f696) | Yield_Slope | 0.338 | 0.008 |
| GMM_3 (avant correction, commit 6b4f696) | Vol_21d | 0.113 | 0.007 |
| GMM_3 (avant correction, commit 6b4f696) | Mkt-RF | 0.005 | 0.002 |

## 7. Points de vigilance

### Stratégie figée sur la validation

Stratégie : `PELT_3 (Proba Fixe)`. Part des jours par régime (le dernier régime est le plus volatil) :

| model | split | part_regime_0_pct | part_regime_1_pct | part_regime_2_pct | jours_regime_crise |
|---|---|---|---|---|---|
| PELT_3 | validation | 86.900 | 13.100 | 0.000 | 0 |
| PELT_3 | test | 75.000 | 21.500 | 3.500 | 60 |

Si le régime le plus volatil n'apparaît pas sur la validation, la règle s'y comporte comme
une allocation fixe : la sélection n'a pas pu juger sa réaction aux crises. La règle de
sélection (Sharpe maximal) a été fixée avant les résultats ; elle n'est pas modifiée après
coup, ce qui serait un ajustement sur le test.

### Ordre des régimes hors échantillon

Les régimes sont triés par volatilité réalisée sur la période d'estimation ; hors échantillon,
l'ordre peut s'inverser. Cas non monotones (volatilité annualisée du lendemain, %) :

| model | split | vol_by_regime_pct | monotone | k_retenu_sur_validation |
|---|---|---|---|---|
| GMM_3 | validation | 10.8 < 16.8 < 16.3 | False | True |
| GMM_4 | validation | 10.9 < 16.0 < 17.8 < 7.3 | False | False |
| KMEANS_4 | validation | 11.6 < 19.6 < 17.3 | False | False |
| KMEANS_4 | test | 13.5 < 30.6 < 21.4 < 77.1 | False | False |

32 cas monotones sur 36 (`reports/regimes/regime_order_check.csv`).
Pour un modèle non monotone, le « régime de crise » (k-1) n'est pas le plus volatil sur la
période : les règles à poids fixes y réduisent l'exposition au mauvais moment. La règle
`Vol Cible` n'en dépend pas.
