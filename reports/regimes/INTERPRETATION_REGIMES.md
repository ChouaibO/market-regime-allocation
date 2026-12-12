# Interprétation des régimes de marché

Ce rapport synthétise les caractéristiques économiques (rendement moyen, volatilité,
pente des taux, durée des épisodes et corrélations) des régimes détectés sans étiquettes
par chaque famille de modèles : **GMM**, **HMM** (filtrage walk-forward),
**Clustering** (seuil de volatilité et K-means sur fenêtres glissantes) et **PELT** (`ruptures`).

## 1. Sélection du nombre d'états (BIC sur TRAIN)

### GMM

| n_components | BIC_train | AIC_train | validation_log_likelihood | converged | n_iter |
| --- | --- | --- | --- | --- | --- |
| 4 | 93663.16 | 93083.77 | -5.96 | True | 16 |
| 3 | 95990.47 | 95557.67 | -6.05 | True | 9 |
| 2 | 96818.09 | 96531.88 | -5.96 | True | 11 |

### HMM

| n_states | log_likelihood_train | BIC_train | avg_duration_train |
| --- | --- | --- | --- |
| 4 | -38888.19 | 78629.55 | {0: 60.6, 1: 39.6, 2: 18.6, 3: 17.0} |
| 3 | -41737.29 | 84085.28 | {0: 52.2, 1: 45.3, 2: 14.6} |
| 2 | -45773.7 | 91933.57 | {0: 44.6, 1: 18.5} |

## 2. Profils des régimes — VALIDATION

| model | regime | share_pct | avg_duration_days | ann_mkt_rf_pct | ann_vol_pct | excess_sharpe | mean_yield_slope | corr_mkt_slope | corr_mkt_vol21d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GMM_2 | 0 | 82.84 | 9.1 | 25.7 | 9.42 | 2.726 | 1.571 | -0.015 | 0.11 |
| GMM_2 | 1 | 17.16 | 1.9 | -47.49 | 24.03 | -1.977 | 1.269 | -0.025 | 0.111 |
| GMM_3 | 0 | 39.78 | 8.8 | 15.68 | 10.76 | 1.457 | 2.318 | 0.06 | 0.136 |
| GMM_3 | 1 | 43.76 | 4.9 | 30.74 | 8.61 | 3.57 | 0.935 | 0.042 | 0.071 |
| GMM_3 | 2 | 16.46 | 2.0 | -39.84 | 24.0 | -1.66 | 1.144 | -0.045 | 0.107 |
| GMM_4 | 0 | 30.58 | 5.6 | 12.3 | 8.76 | 1.404 | 2.392 | 0.108 | 0.065 |
| GMM_4 | 1 | 37.49 | 3.6 | 31.82 | 7.47 | 4.262 | 1.029 | 0.054 | 0.087 |
| GMM_4 | 2 | 31.93 | 2.6 | -8.01 | 20.19 | -0.397 | 1.26 | -0.008 | 0.088 |
| HMM_2 | 0 | 76.57 | 32.7 | 17.19 | 9.83 | 1.748 | 1.614 | -0.01 | 0.037 |
| HMM_2 | 1 | 23.43 | 10.3 | -0.12 | 20.8 | -0.006 | 1.21 | 0.001 | 0.123 |
| HMM_3 | 0 | 64.44 | 45.8 | 13.27 | 10.34 | 1.283 | 1.754 | -0.019 | -0.008 |
| HMM_3 | 1 | 21.15 | 11.6 | 22.26 | 12.46 | 1.787 | 1.068 | -0.0 | 0.09 |
| HMM_3 | 2 | 14.41 | 7.5 | -0.88 | 22.63 | -0.039 | 1.134 | 0.053 | 0.135 |
| HMM_4 | 0 | 34.04 | 30.6 | 14.08 | 9.33 | 1.51 | 1.816 | -0.072 | -0.046 |
| HMM_4 | 1 | 33.68 | 23.0 | 18.01 | 10.26 | 1.755 | 1.463 | 0.001 | 0.113 |
| HMM_4 | 2 | 24.43 | 13.9 | 22.23 | 16.04 | 1.386 | 1.355 | -0.005 | 0.078 |
| HMM_4 | 3 | 7.85 | 7.1 | -40.21 | 24.47 | -1.643 | 0.989 | 0.019 | 0.218 |
| KMEANS_3 | 0 | 57.94 | 41.2 | 17.6 | 12.19 | 1.443 | 0.993 | 0.037 | 0.002 |
| KMEANS_3 | 1 | 39.48 | 32.1 | 3.89 | 13.41 | 0.29 | 2.327 | 0.086 | 0.007 |
| KMEANS_3 | 2 | 2.58 | 7.3 | 54.35 | 26.73 | 2.034 | 0.98 | 0.0 | 0.376 |
| VOLTHRESH_3 | 0 | 48.33 | 19.2 | 13.17 | 8.34 | 1.579 | 1.522 | -0.032 | -0.014 |
| VOLTHRESH_3 | 1 | 29.58 | 8.7 | 9.0 | 12.93 | 0.696 | 1.629 | 0.036 | 0.042 |
| VOLTHRESH_3 | 2 | 22.09 | 22.2 | 18.59 | 20.47 | 0.908 | 1.368 | 0.004 | 0.06 |
| PELT_3 | 0 | 88.34 | 301.6 | 13.28 | 12.53 | 1.06 | 1.582 | 0.002 | 0.032 |
| PELT_3 | 1 | 11.66 | 49.8 | 12.04 | 17.8 | 0.676 | 1.049 | -0.002 | 0.023 |

## 2. Profils des régimes — TEST

| model | regime | share_pct | avg_duration_days | ann_mkt_rf_pct | ann_vol_pct | excess_sharpe | mean_yield_slope | corr_mkt_slope | corr_mkt_vol21d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HMM_2 | 0 | 29.45 | 6.4 | 4.64 | 10.7 | 0.434 | 0.289 | 0.04 | -0.011 |
| HMM_2 | 1 | 70.55 | 15.4 | 16.3 | 23.68 | 0.688 | 0.123 | -0.024 | 0.032 |
| HMM_3 | 0 | 11.94 | 7.6 | 14.56 | 9.6 | 1.516 | -0.23 | -0.012 | -0.042 |
| HMM_3 | 1 | 47.54 | 9.9 | 10.78 | 13.31 | 0.81 | -0.008 | 0.011 | 0.018 |
| HMM_3 | 2 | 40.52 | 10.0 | 14.81 | 28.73 | 0.515 | 0.501 | -0.036 | 0.042 |
| HMM_4 | 0 | 6.56 | 5.3 | 16.4 | 9.48 | 1.731 | 0.338 | -0.047 | -0.157 |
| HMM_4 | 1 | 13.93 | 8.8 | 4.87 | 10.68 | 0.456 | 0.473 | 0.025 | 0.06 |
| HMM_4 | 2 | 48.01 | 13.4 | 14.79 | 14.78 | 1.001 | -0.124 | 0.021 | 0.029 |
| HMM_4 | 3 | 31.5 | 9.6 | 12.73 | 31.02 | 0.41 | 0.456 | -0.049 | 0.044 |
| KMEANS_3 | 0 | 69.44 | 39.5 | 17.57 | 14.03 | 1.252 | -0.148 | -0.016 | 0.046 |
| KMEANS_3 | 1 | 1.81 | 6.2 | 52.27 | 12.86 | 4.066 | 1.55 | 0.055 | 0.204 |
| KMEANS_3 | 2 | 28.75 | 17.5 | -0.99 | 31.75 | -0.031 | 0.859 | -0.002 | 0.066 |
| VOLTHRESH_3 | 0 | 17.33 | 9.2 | 24.37 | 8.88 | 2.746 | 0.016 | -0.022 | 0.002 |
| VOLTHRESH_3 | 1 | 40.05 | 14.2 | 4.06 | 13.26 | 0.306 | -0.033 | -0.028 | 0.022 |
| VOLTHRESH_3 | 2 | 42.62 | 42.8 | 16.46 | 28.46 | 0.578 | 0.428 | -0.018 | 0.043 |
| PELT_3 | 0 | 70.78 | 302.2 | 11.28 | 14.45 | 0.781 | 0.043 | -0.018 | 0.019 |
| PELT_3 | 1 | 24.59 | 70.0 | 5.68 | 25.68 | 0.221 | 0.477 | -0.037 | -0.027 |
| PELT_3 | 2 | 4.63 | 26.3 | 75.19 | 51.02 | 1.474 | 0.528 | 0.04 | 0.049 |
| GMM_2 | 0 | 54.74 | 3.5 | 27.95 | 10.74 | 2.602 | -0.032 | -0.024 | 0.075 |
| GMM_2 | 1 | 45.26 | 2.9 | -5.39 | 28.41 | -0.19 | 0.419 | 0.002 | 0.061 |
| GMM_3 | 0 | 0.59 | 1.0 | 19.4 | 12.62 | 1.538 | 1.625 | -0.06 | 0.423 |
| GMM_3 | 1 | 50.7 | 3.0 | 26.17 | 10.67 | 2.453 | 0.02 | -0.016 | 0.027 |
| GMM_3 | 2 | 48.71 | 2.8 | -1.07 | 27.57 | -0.039 | 0.313 | -0.01 | 0.058 |
| GMM_4 | 0 | 0.18 | 1.0 | -78.96 | 9.07 | -8.708 | 1.59 | -0.537 | -0.747 |
| GMM_4 | 1 | 33.37 | 2.3 | 37.13 | 8.45 | 4.392 | 0.036 | 0.004 | 0.057 |
| GMM_4 | 2 | 63.35 | 3.9 | -0.53 | 20.84 | -0.026 | 0.206 | -0.018 | 0.056 |
| GMM_4 | 3 | 3.1 | 2.2 | 30.57 | 65.06 | 0.47 | 0.864 | -0.013 | 0.061 |

## 3. Cohérence avec les crises historiques connues

| model | split | crisis | n_days | n_states | crisis_regime_pct | stress_or_crisis_pct |
| --- | --- | --- | --- | --- | --- | --- |
| GMM_2 | train | 2008 GFC (sept.-déc.) | 85 | 2 | 97.6 | 97.6 |
| GMM_2 | train | 2011 Dette/US (août-oct.) | 65 | 2 | 96.9 | 96.9 |
| GMM_3 | train | 2008 GFC (sept.-déc.) | 85 | 3 | 97.6 | 97.6 |
| GMM_3 | train | 2011 Dette/US (août-oct.) | 65 | 3 | 96.9 | 96.9 |
| GMM_4 | train | 2008 GFC (sept.-déc.) | 85 | 4 | 90.6 | 100.0 |
| GMM_4 | train | 2011 Dette/US (août-oct.) | 65 | 4 | 52.3 | 96.9 |
| HMM_2 | train | 2008 GFC (sept.-déc.) | 85 | 2 | 100.0 | 100.0 |
| HMM_2 | train | 2011 Dette/US (août-oct.) | 65 | 2 | 98.5 | 98.5 |
| HMM_3 | train | 2008 GFC (sept.-déc.) | 85 | 3 | 100.0 | 100.0 |
| HMM_3 | train | 2011 Dette/US (août-oct.) | 65 | 3 | 95.4 | 95.4 |
| HMM_4 | train | 2008 GFC (sept.-déc.) | 85 | 4 | 97.6 | 100.0 |
| HMM_4 | train | 2011 Dette/US (août-oct.) | 65 | 4 | 95.4 | 100.0 |
| KMEANS_3 | train | 2008 GFC (sept.-déc.) | 85 | 3 | 96.5 | 100.0 |
| KMEANS_3 | train | 2011 Dette/US (août-oct.) | 65 | 3 | 87.7 | 95.4 |
| VOLTHRESH_3 | train | 2008 GFC (sept.-déc.) | 85 | 3 | 100.0 | 100.0 |
| VOLTHRESH_3 | train | 2011 Dette/US (août-oct.) | 65 | 3 | 100.0 | 100.0 |
| PELT_3 | train | 2008 GFC (sept.-déc.) | 85 | 3 | 63.5 | 100.0 |
| PELT_3 | train | 2011 Dette/US (août-oct.) | 65 | 3 | 18.5 | 87.7 |
| GMM_2 | validation | 2015-2016 Selloff | 125 | 2 | 49.6 | 49.6 |
| GMM_2 | validation | T4 2018 Selloff | 63 | 2 | 63.5 | 63.5 |
| GMM_3 | validation | 2015-2016 Selloff | 125 | 3 | 47.2 | 60.0 |
| GMM_3 | validation | T4 2018 Selloff | 63 | 3 | 60.3 | 100.0 |
| GMM_4 | validation | 2015-2016 Selloff | 125 | 4 | 0.0 | 84.0 |
| GMM_4 | validation | T4 2018 Selloff | 63 | 4 | 0.0 | 100.0 |
| HMM_2 | validation | 2015-2016 Selloff | 125 | 2 | 74.4 | 74.4 |
| HMM_2 | validation | T4 2018 Selloff | 63 | 2 | 92.1 | 92.1 |
| HMM_3 | validation | 2015-2016 Selloff | 125 | 3 | 48.0 | 48.0 |
| HMM_3 | validation | T4 2018 Selloff | 63 | 3 | 71.4 | 90.5 |
| HMM_4 | validation | 2015-2016 Selloff | 125 | 4 | 33.6 | 91.2 |
| HMM_4 | validation | T4 2018 Selloff | 63 | 4 | 58.7 | 100.0 |
| KMEANS_3 | validation | 2015-2016 Selloff | 125 | 3 | 12.0 | 88.8 |
| KMEANS_3 | validation | T4 2018 Selloff | 63 | 3 | 34.9 | 34.9 |
| VOLTHRESH_3 | validation | 2015-2016 Selloff | 125 | 3 | 71.2 | 100.0 |
| VOLTHRESH_3 | validation | T4 2018 Selloff | 63 | 3 | 82.5 | 88.9 |
| PELT_3 | validation | 2015-2016 Selloff | 125 | 3 | 0.0 | 40.0 |
| PELT_3 | validation | T4 2018 Selloff | 63 | 3 | 0.0 | 61.9 |
| HMM_2 | test | 2020 COVID Crash | 50 | 2 | 96.0 | 96.0 |
| HMM_2 | test | 2022 Marché baissier | 251 | 2 | 100.0 | 100.0 |
| HMM_3 | test | 2020 COVID Crash | 50 | 3 | 94.0 | 100.0 |
| HMM_3 | test | 2022 Marché baissier | 251 | 3 | 91.2 | 100.0 |
| HMM_4 | test | 2020 COVID Crash | 50 | 4 | 94.0 | 100.0 |
| HMM_4 | test | 2022 Marché baissier | 251 | 4 | 69.7 | 100.0 |
| KMEANS_3 | test | 2020 COVID Crash | 50 | 3 | 78.0 | 78.0 |
| KMEANS_3 | test | 2022 Marché baissier | 251 | 3 | 81.3 | 81.3 |
| VOLTHRESH_3 | test | 2020 COVID Crash | 50 | 3 | 96.0 | 100.0 |
| VOLTHRESH_3 | test | 2022 Marché baissier | 251 | 3 | 99.2 | 100.0 |
| PELT_3 | test | 2020 COVID Crash | 50 | 3 | 70.0 | 80.0 |
| PELT_3 | test | 2022 Marché baissier | 251 | 3 | 0.0 | 86.5 |
| GMM_2 | test | 2020 COVID Crash | 50 | 2 | 96.0 | 96.0 |
| GMM_2 | test | 2022 Marché baissier | 251 | 2 | 84.9 | 84.9 |
| GMM_3 | test | 2020 COVID Crash | 50 | 3 | 96.0 | 100.0 |
| GMM_3 | test | 2022 Marché baissier | 251 | 3 | 84.5 | 99.2 |
| GMM_4 | test | 2020 COVID Crash | 50 | 4 | 60.0 | 100.0 |
| GMM_4 | test | 2022 Marché baissier | 251 | 4 | 2.8 | 100.0 |

## 4. Lecture économique des régimes

- **Régime 0 (Calme)** : volatilité faible, rendement excédentaire positif et ratio rendement/risque élevé, durée moyenne généralement longue pour les modèles à persistance (HMM, K-means, PELT).
- **Régime intermédiaire (Stress / Transition)** : volatilité modérée à élevée, rendement comprimé ou incertain, souvent associé aux phases d'ajustement macroéconomique ou de retournement.
- **Régime supérieur (`k-1`, Crise)** : forte volatilité réalisée, rendements moyens négatifs ou très bruités, corrélation négative marquée entre rendement du marché (`Mkt-RF`) et volatilité (`Vol_21d`).