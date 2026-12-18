# Interprétation des régimes de marché

Ce rapport synthétise les caractéristiques économiques (rendement moyen, volatilité,
pente des taux, durée des épisodes et corrélations) des régimes détectés sans étiquettes
par chaque famille de modèles : **GMM** et **HMM** (ré-estimés en walk-forward),
**Clustering** (seuil de volatilité et K-means sur fenêtres glissantes) et **PELT** (`ruptures`).

Les profils utilisent le régime connu à la clôture de t-1 et les données de t (rendement,
volatilité, corrélations du lendemain de la détection), comme le backtest. Avec le régime du
même jour, le rendement par régime serait mécanique.

## 1. Nombre d'états : BIC (TRAIN) et log-vraisemblance (VALIDATION)

Le BIC décroît jusqu'à k = 6 : il ne discrimine pas (observations dépendantes, variables glissantes). La log-vraisemblance moyenne de la validation, hors échantillon, sert de second critère. Les modèles produits restent à 2-4 états.

### GMM

| n_components | BIC_train | AIC_train | validation_log_likelihood | converged | avg_duration_validation | selected_on_validation |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 97628.04 | 97341.84 | -5.23 | True | {0: 73.3, 1: 8.4} | False |
| 3 | 95576.62 | 95143.82 | -5.08 | True | {0: 29.9, 1: 13.7, 2: 7.8} | True |
| 4 | 94585.68 | 94006.3 | -5.09 | True | {0: 28.8, 1: 11.7, 2: 7.8, 3: 2.5} | False |
| 5 | 94075.91 | 93349.94 | -5.08 | True | nan | False |
| 6 | 93682.47 | 92809.9 | -5.08 | True | nan | False |

### HMM

| n_states | log_likelihood_train | BIC_train | validation_log_likelihood | avg_duration_train | selected_on_validation |
| --- | --- | --- | --- | --- | --- |
| 2 | -45104.5 | 90595.17 | -5.36 | {0: 38.9, 1: 15.6} | True |
| 3 | -41088.68 | 82788.04 | -5.07 | {0: 36.6, 1: 18.4, 2: 16.6} | False |
| 4 | -39104.63 | 79062.4 | -4.77 | {0: 23.6, 1: 14.7, 2: 18.4, 3: 15.2} | False |
| 5 | -37460.65 | 76034.88 | -4.55 | nan | False |
| 6 | -36357.59 | 74107.16 | -4.44 | nan | False |

## 2. Profils des régimes — VALIDATION

| model | regime | share_pct | avg_duration_days | ann_mkt_rf_pct | ann_vol_pct | excess_sharpe | mean_yield_slope | corr_mkt_slope_chg | corr_mkt_vol21d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GMM_2 | 0 | 90.22 | 73.3 | 9.65 | 12.39 | 0.779 | 1.561 | 0.039 | -0.021 |
| GMM_2 | 1 | 9.78 | 8.4 | 45.25 | 19.36 | 2.338 | 1.14 | 0.064 | 0.049 |
| GMM_3 | 0 | 64.73 | 29.9 | 8.6 | 10.84 | 0.793 | 1.564 | 0.008 | -0.052 |
| GMM_3 | 1 | 32.98 | 13.7 | 17.36 | 16.79 | 1.034 | 1.454 | 0.073 | 0.016 |
| GMM_3 | 2 | 2.28 | 7.8 | 80.64 | 16.3 | 4.946 | 1.212 | -0.115 | 0.023 |
| GMM_4 | 0 | 60.75 | 28.8 | 6.86 | 10.89 | 0.631 | 1.578 | 0.016 | -0.082 |
| GMM_4 | 1 | 33.51 | 11.7 | 20.75 | 16.02 | 1.296 | 1.459 | 0.055 | 0.03 |
| GMM_4 | 2 | 5.45 | 7.8 | 29.97 | 17.77 | 1.686 | 1.222 | 0.062 | 0.088 |
| GMM_4 | 3 | 0.29 | 2.5 | 128.52 | 7.31 | 17.571 | 1.89 | -0.311 | -0.444 |
| HMM_2 | 0 | 84.83 | 60.3 | 8.53 | 11.58 | 0.737 | 1.616 | 0.05 | -0.04 |
| HMM_2 | 1 | 15.17 | 11.3 | 38.85 | 20.13 | 1.93 | 0.977 | 0.057 | 0.036 |
| HMM_3 | 0 | 61.28 | 41.8 | 6.32 | 10.49 | 0.603 | 1.534 | 0.032 | -0.086 |
| HMM_3 | 1 | 30.29 | 14.4 | 16.12 | 15.43 | 1.045 | 1.598 | 0.094 | -0.058 |
| HMM_3 | 2 | 8.44 | 7.2 | 51.87 | 20.53 | 2.527 | 1.134 | 0.002 | 0.065 |
| HMM_4 | 0 | 56.77 | 34.6 | 5.8 | 10.35 | 0.561 | 1.644 | 0.026 | -0.094 |
| HMM_4 | 1 | 24.96 | 12.2 | 15.84 | 14.02 | 1.129 | 1.656 | 0.069 | -0.048 |
| HMM_4 | 2 | 15.17 | 11.3 | 24.21 | 18.47 | 1.311 | 1.093 | 0.091 | -0.05 |
| HMM_4 | 3 | 3.1 | 5.9 | 71.32 | 21.0 | 3.397 | 0.227 | -0.039 | 0.257 |
| KMEANS_2 | 0 | 97.07 | 138.1 | 11.06 | 12.66 | 0.873 | 1.535 | 0.049 | -0.012 |
| KMEANS_2 | 1 | 2.93 | 4.5 | 81.95 | 25.93 | 3.161 | 1.009 | 0.047 | 0.317 |
| KMEANS_3 | 0 | 87.23 | 74.4 | 11.87 | 12.28 | 0.966 | 1.566 | 0.05 | -0.005 |
| KMEANS_3 | 1 | 12.77 | 11.5 | 21.77 | 18.55 | 1.173 | 1.203 | -0.008 | 0.09 |
| KMEANS_4 | 0 | 81.72 | 35.8 | 12.6 | 11.55 | 1.091 | 1.596 | 0.038 | 0.007 |
| KMEANS_4 | 1 | 14.53 | 6.0 | 14.78 | 19.56 | 0.756 | 1.102 | 0.06 | 0.075 |
| KMEANS_4 | 2 | 3.75 | 5.8 | 18.43 | 17.32 | 1.064 | 1.464 | -0.085 | -0.023 |
| VOLTHRESH_3 | 0 | 48.33 | 19.2 | 1.92 | 10.13 | 0.189 | 1.522 | 0.019 | -0.176 |
| VOLTHRESH_3 | 1 | 29.58 | 8.7 | 20.67 | 12.42 | 1.665 | 1.629 | 0.049 | -0.064 |
| VOLTHRESH_3 | 2 | 22.09 | 22.2 | 27.58 | 19.03 | 1.45 | 1.367 | 0.076 | 0.031 |
| PELT_3 | 0 | 86.94 | 212.0 | 10.76 | 12.18 | 0.883 | 1.585 | 0.026 | -0.001 |
| PELT_3 | 1 | 13.06 | 37.2 | 28.94 | 18.85 | 1.535 | 1.082 | 0.129 | 0.038 |
| ANOMALY_2 | 0 | 80.84 | 6.5 | 11.24 | 11.98 | 0.938 | 1.564 | 0.053 | -0.004 |
| ANOMALY_2 | 1 | 19.16 | 1.5 | 21.14 | 17.62 | 1.2 | 1.33 | 0.009 | 0.067 |

## 2. Profils des régimes — TEST

| model | regime | share_pct | avg_duration_days | ann_mkt_rf_pct | ann_vol_pct | excess_sharpe | mean_yield_slope | corr_mkt_slope_chg | corr_mkt_vol21d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GMM_2 | 0 | 69.91 | 23.0 | 7.59 | 14.37 | 0.528 | -0.006 | -0.016 | -0.047 |
| GMM_2 | 1 | 30.09 | 10.1 | 25.12 | 30.78 | 0.816 | 0.585 | -0.028 | 0.044 |
| GMM_3 | 0 | 37.06 | 10.9 | 0.86 | 12.38 | 0.07 | -0.019 | -0.015 | -0.085 |
| GMM_3 | 1 | 50.53 | 10.9 | 24.2 | 19.47 | 1.243 | 0.179 | -0.003 | 0.028 |
| GMM_3 | 2 | 12.41 | 9.6 | 2.56 | 38.23 | 0.067 | 0.713 | -0.063 | 0.07 |
| GMM_4 | 0 | 29.74 | 8.3 | 0.91 | 12.57 | 0.073 | 0.024 | -0.014 | -0.117 |
| GMM_4 | 1 | 42.15 | 8.3 | 13.82 | 16.14 | 0.857 | -0.065 | 0.014 | -0.047 |
| GMM_4 | 2 | 21.14 | 6.8 | 30.61 | 24.54 | 1.247 | 0.685 | -0.082 | 0.035 |
| GMM_4 | 3 | 6.97 | 7.0 | 4.24 | 45.84 | 0.092 | 0.686 | 0.004 | 0.086 |
| HMM_2 | 0 | 53.69 | 18.0 | 11.23 | 12.58 | 0.893 | 0.013 | -0.039 | 0.01 |
| HMM_2 | 1 | 46.31 | 15.8 | 14.75 | 27.28 | 0.541 | 0.356 | -0.023 | 0.041 |
| HMM_3 | 0 | 38.88 | 17.9 | 2.84 | 12.5 | 0.227 | -0.181 | -0.053 | -0.075 |
| HMM_3 | 1 | 33.84 | 12.3 | 20.4 | 16.27 | 1.254 | 0.049 | -0.04 | 0.009 |
| HMM_3 | 2 | 27.28 | 15.0 | 17.8 | 32.0 | 0.556 | 0.827 | -0.011 | 0.044 |
| HMM_4 | 0 | 12.94 | 10.0 | -13.43 | 12.51 | -1.074 | 0.007 | -0.122 | -0.393 |
| HMM_4 | 1 | 42.21 | 18.0 | 14.0 | 12.74 | 1.099 | -0.065 | -0.024 | 0.011 |
| HMM_4 | 2 | 28.28 | 12.1 | 21.09 | 20.18 | 1.045 | 0.226 | -0.012 | -0.046 |
| HMM_4 | 3 | 16.57 | 10.1 | 16.46 | 36.92 | 0.446 | 0.812 | -0.026 | 0.063 |
| KMEANS_2 | 0 | 66.16 | 43.5 | 10.47 | 14.32 | 0.731 | -0.038 | -0.014 | 0.002 |
| KMEANS_2 | 1 | 33.84 | 23.1 | 17.53 | 29.47 | 0.595 | 0.583 | -0.035 | 0.044 |
| KMEANS_3 | 0 | 46.66 | 23.4 | 3.89 | 13.22 | 0.294 | -0.068 | -0.035 | -0.04 |
| KMEANS_3 | 1 | 51.29 | 25.8 | 16.18 | 22.59 | 0.716 | 0.36 | -0.045 | -0.042 |
| KMEANS_3 | 2 | 2.05 | 17.5 | 134.21 | 65.25 | 2.057 | 0.926 | 0.015 | 0.085 |
| KMEANS_4 | 0 | 45.08 | 23.3 | 9.02 | 13.47 | 0.67 | -0.105 | -0.04 | -0.01 |
| KMEANS_4 | 1 | 3.57 | 10.2 | -37.51 | 30.63 | -1.225 | 1.117 | -0.24 | 0.083 |
| KMEANS_4 | 2 | 49.88 | 21.8 | 15.0 | 21.43 | 0.7 | 0.341 | -0.03 | -0.033 |
| KMEANS_4 | 3 | 1.46 | 25.0 | 181.04 | 77.12 | 2.348 | 0.661 | -0.027 | 0.053 |
| VOLTHRESH_3 | 0 | 17.39 | 9.3 | -6.21 | 12.3 | -0.505 | 0.017 | -0.085 | -0.348 |
| VOLTHRESH_3 | 1 | 39.99 | 14.2 | 18.49 | 13.01 | 1.421 | -0.032 | -0.001 | 0.014 |
| VOLTHRESH_3 | 2 | 42.62 | 42.8 | 15.37 | 28.05 | 0.548 | 0.427 | -0.03 | 0.045 |
| PELT_3 | 0 | 75.0 | 80.1 | 10.59 | 14.59 | 0.726 | 0.055 | -0.009 | -0.006 |
| PELT_3 | 1 | 21.49 | 20.4 | 4.24 | 28.24 | 0.15 | 0.531 | -0.099 | -0.095 |
| PELT_3 | 2 | 3.51 | 20.0 | 114.24 | 53.04 | 2.154 | 0.467 | 0.031 | 0.073 |
| ANOMALY_2 | 0 | 47.95 | 2.6 | -0.18 | 14.95 | -0.012 | 0.022 | 0.024 | -0.031 |
| ANOMALY_2 | 1 | 52.05 | 2.8 | 24.88 | 24.86 | 1.001 | 0.31 | -0.041 | 0.033 |

## 3. Ordre des régimes : la volatilité croît-elle avec le numéro ?

Les états sont triés à chaque estimation par volatilité réalisée sur le passé. Hors échantillon, l'ordre n'est pas garanti : les règles 100/50/0 % le supposent, la règle de ciblage de volatilité non.

| model | split | vol_by_regime_pct | monotone |
| --- | --- | --- | --- |
| GMM_2 | validation | 12.4 < 19.4 | True |
| GMM_3 | validation | 10.8 < 16.8 < 16.3 | False |
| GMM_4 | validation | 10.9 < 16.0 < 17.8 < 7.3 | False |
| HMM_2 | validation | 11.6 < 20.1 | True |
| HMM_3 | validation | 10.5 < 15.4 < 20.5 | True |
| HMM_4 | validation | 10.3 < 14.0 < 18.5 < 21.0 | True |
| KMEANS_2 | validation | 12.7 < 25.9 | True |
| KMEANS_3 | validation | 12.3 < 18.6 | True |
| KMEANS_4 | validation | 11.6 < 19.6 < 17.3 | False |
| VOLTHRESH_3 | validation | 10.1 < 12.4 < 19.0 | True |
| PELT_3 | validation | 12.2 < 18.9 | True |
| ANOMALY_2 | validation | 12.0 < 17.6 | True |
| GMM_2 | test | 14.4 < 30.8 | True |
| GMM_3 | test | 12.4 < 19.5 < 38.2 | True |
| GMM_4 | test | 12.6 < 16.1 < 24.5 < 45.8 | True |
| HMM_2 | test | 12.6 < 27.3 | True |
| HMM_3 | test | 12.5 < 16.3 < 32.0 | True |
| HMM_4 | test | 12.5 < 12.7 < 20.2 < 36.9 | True |
| KMEANS_2 | test | 14.3 < 29.5 | True |
| KMEANS_3 | test | 13.2 < 22.6 < 65.2 | True |
| KMEANS_4 | test | 13.5 < 30.6 < 21.4 < 77.1 | False |
| VOLTHRESH_3 | test | 12.3 < 13.0 < 28.1 | True |
| PELT_3 | test | 14.6 < 28.2 < 53.0 | True |
| ANOMALY_2 | test | 14.9 < 24.9 | True |

## 4. Cohérence avec les crises historiques connues

| model | split | crisis | n_days | n_states | crisis_regime_pct | stress_or_crisis_pct |
| --- | --- | --- | --- | --- | --- | --- |
| GMM_2 | train | 1987 Krach d'octobre | 64 | 2 | 82.8 | 82.8 |
| GMM_2 | train | 2001 Attentats / bulle internet | 38 | 2 | 81.6 | 81.6 |
| GMM_2 | train | 2002 Marché baissier | 107 | 2 | 89.7 | 89.7 |
| GMM_2 | train | 2008 Crise financière | 146 | 2 | 99.3 | 99.3 |
| GMM_2 | train | 2010 Flash crash / dette européenne | 63 | 2 | 81.0 | 81.0 |
| GMM_2 | train | 2011 Dette américaine | 65 | 2 | 96.9 | 96.9 |
| GMM_3 | train | 1987 Krach d'octobre | 64 | 3 | 45.3 | 95.3 |
| GMM_3 | train | 2001 Attentats / bulle internet | 38 | 3 | 55.3 | 100.0 |
| GMM_3 | train | 2002 Marché baissier | 107 | 3 | 60.7 | 100.0 |
| GMM_3 | train | 2008 Crise financière | 146 | 3 | 93.2 | 100.0 |
| GMM_3 | train | 2010 Flash crash / dette européenne | 63 | 3 | 27.0 | 100.0 |
| GMM_3 | train | 2011 Dette américaine | 65 | 3 | 72.3 | 100.0 |
| GMM_4 | train | 1987 Krach d'octobre | 64 | 4 | 40.6 | 100.0 |
| GMM_4 | train | 2001 Attentats / bulle internet | 38 | 4 | 5.3 | 100.0 |
| GMM_4 | train | 2002 Marché baissier | 107 | 4 | 33.6 | 100.0 |
| GMM_4 | train | 2008 Crise financière | 146 | 4 | 88.4 | 100.0 |
| GMM_4 | train | 2010 Flash crash / dette européenne | 63 | 4 | 17.5 | 100.0 |
| GMM_4 | train | 2011 Dette américaine | 65 | 4 | 35.4 | 100.0 |
| HMM_2 | train | 1987 Krach d'octobre | 64 | 2 | 85.9 | 85.9 |
| HMM_2 | train | 2001 Attentats / bulle internet | 38 | 2 | 86.8 | 86.8 |
| HMM_2 | train | 2002 Marché baissier | 107 | 2 | 100.0 | 100.0 |
| HMM_2 | train | 2008 Crise financière | 146 | 2 | 100.0 | 100.0 |
| HMM_2 | train | 2010 Flash crash / dette européenne | 63 | 2 | 100.0 | 100.0 |
| HMM_2 | train | 2011 Dette américaine | 65 | 2 | 98.5 | 98.5 |
| HMM_3 | train | 1987 Krach d'octobre | 64 | 3 | 82.8 | 100.0 |
| HMM_3 | train | 2001 Attentats / bulle internet | 38 | 3 | 68.4 | 100.0 |
| HMM_3 | train | 2002 Marché baissier | 107 | 3 | 82.2 | 100.0 |
| HMM_3 | train | 2008 Crise financière | 146 | 3 | 99.3 | 100.0 |
| HMM_3 | train | 2010 Flash crash / dette européenne | 63 | 3 | 95.2 | 100.0 |
| HMM_3 | train | 2011 Dette américaine | 65 | 3 | 95.4 | 100.0 |
| HMM_4 | train | 1987 Krach d'octobre | 64 | 4 | 82.8 | 100.0 |
| HMM_4 | train | 2001 Attentats / bulle internet | 38 | 4 | 68.4 | 100.0 |
| HMM_4 | train | 2002 Marché baissier | 107 | 4 | 79.4 | 100.0 |
| HMM_4 | train | 2008 Crise financière | 146 | 4 | 98.6 | 100.0 |
| HMM_4 | train | 2010 Flash crash / dette européenne | 63 | 4 | 93.7 | 100.0 |
| HMM_4 | train | 2011 Dette américaine | 65 | 4 | 95.4 | 100.0 |
| KMEANS_2 | train | 1987 Krach d'octobre | 64 | 2 | 79.7 | 79.7 |
| KMEANS_2 | train | 2001 Attentats / bulle internet | 38 | 2 | 52.6 | 52.6 |
| KMEANS_2 | train | 2002 Marché baissier | 107 | 2 | 58.9 | 58.9 |
| KMEANS_2 | train | 2008 Crise financière | 146 | 2 | 100.0 | 100.0 |
| KMEANS_2 | train | 2010 Flash crash / dette européenne | 63 | 2 | 44.4 | 44.4 |
| KMEANS_2 | train | 2011 Dette américaine | 65 | 2 | 89.2 | 89.2 |
| KMEANS_3 | train | 1987 Krach d'octobre | 64 | 3 | 57.8 | 92.2 |
| KMEANS_3 | train | 2001 Attentats / bulle internet | 38 | 3 | 0.0 | 68.4 |
| KMEANS_3 | train | 2002 Marché baissier | 107 | 3 | 31.8 | 97.2 |
| KMEANS_3 | train | 2008 Crise financière | 146 | 3 | 92.5 | 100.0 |
| KMEANS_3 | train | 2010 Flash crash / dette européenne | 63 | 3 | 6.3 | 69.8 |
| KMEANS_3 | train | 2011 Dette américaine | 65 | 3 | 63.1 | 92.3 |
| KMEANS_4 | train | 1987 Krach d'octobre | 64 | 4 | 35.9 | 95.3 |
| KMEANS_4 | train | 2001 Attentats / bulle internet | 38 | 4 | 0.0 | 73.7 |
| KMEANS_4 | train | 2002 Marché baissier | 107 | 4 | 0.0 | 100.0 |
| KMEANS_4 | train | 2008 Crise financière | 146 | 4 | 37.0 | 100.0 |
| KMEANS_4 | train | 2010 Flash crash / dette européenne | 63 | 4 | 0.0 | 81.0 |
| KMEANS_4 | train | 2011 Dette américaine | 65 | 4 | 0.0 | 98.5 |
| VOLTHRESH_3 | train | 1987 Krach d'octobre | 64 | 3 | 95.3 | 100.0 |
| VOLTHRESH_3 | train | 2001 Attentats / bulle internet | 38 | 3 | 94.7 | 100.0 |
| VOLTHRESH_3 | train | 2002 Marché baissier | 107 | 3 | 98.1 | 100.0 |
| VOLTHRESH_3 | train | 2008 Crise financière | 146 | 3 | 100.0 | 100.0 |
| VOLTHRESH_3 | train | 2010 Flash crash / dette européenne | 63 | 3 | 100.0 | 100.0 |
| VOLTHRESH_3 | train | 2011 Dette américaine | 65 | 3 | 100.0 | 100.0 |
| PELT_3 | train | 1987 Krach d'octobre | 64 | 3 | 64.1 | 82.8 |
| PELT_3 | train | 2001 Attentats / bulle internet | 38 | 3 | 0.0 | 73.7 |
| PELT_3 | train | 2002 Marché baissier | 107 | 3 | 0.0 | 96.3 |
| PELT_3 | train | 2008 Crise financière | 146 | 3 | 45.2 | 100.0 |
| PELT_3 | train | 2010 Flash crash / dette européenne | 63 | 3 | 0.0 | 87.3 |
| PELT_3 | train | 2011 Dette américaine | 65 | 3 | 16.9 | 95.4 |
| ANOMALY_2 | train | 1987 Krach d'octobre | 64 | 2 | 81.2 | 81.2 |
| ANOMALY_2 | train | 2001 Attentats / bulle internet | 38 | 2 | 76.3 | 76.3 |
| ANOMALY_2 | train | 2002 Marché baissier | 107 | 2 | 81.3 | 81.3 |
| ANOMALY_2 | train | 2008 Crise financière | 146 | 2 | 97.9 | 97.9 |
| ANOMALY_2 | train | 2010 Flash crash / dette européenne | 63 | 2 | 73.0 | 73.0 |
| ANOMALY_2 | train | 2011 Dette américaine | 65 | 2 | 96.9 | 96.9 |
| GMM_2 | validation | 2015-2016 Chine / pétrole | 125 | 2 | 36.8 | 36.8 |
| GMM_2 | validation | T4 2018 | 63 | 2 | 49.2 | 49.2 |
| GMM_3 | validation | 2015-2016 Chine / pétrole | 125 | 3 | 10.4 | 79.2 |
| GMM_3 | validation | T4 2018 | 63 | 3 | 6.3 | 88.9 |
| GMM_4 | validation | 2015-2016 Chine / pétrole | 125 | 4 | 0.0 | 81.6 |
| GMM_4 | validation | T4 2018 | 63 | 4 | 0.0 | 88.9 |
| HMM_2 | validation | 2015-2016 Chine / pétrole | 125 | 2 | 44.0 | 44.0 |
| HMM_2 | validation | T4 2018 | 63 | 2 | 77.8 | 77.8 |
| HMM_3 | validation | 2015-2016 Chine / pétrole | 125 | 3 | 36.8 | 92.0 |
| HMM_3 | validation | T4 2018 | 63 | 3 | 30.2 | 88.9 |
| HMM_4 | validation | 2015-2016 Chine / pétrole | 125 | 4 | 0.8 | 88.8 |
| HMM_4 | validation | T4 2018 | 63 | 4 | 28.6 | 88.9 |
| KMEANS_2 | validation | 2015-2016 Chine / pétrole | 125 | 2 | 13.6 | 13.6 |
| KMEANS_2 | validation | T4 2018 | 63 | 2 | 41.3 | 41.3 |
| KMEANS_3 | validation | 2015-2016 Chine / pétrole | 125 | 3 | 0.0 | 44.8 |
| KMEANS_3 | validation | T4 2018 | 63 | 3 | 0.0 | 85.7 |
| KMEANS_4 | validation | 2015-2016 Chine / pétrole | 125 | 4 | 0.0 | 50.4 |
| KMEANS_4 | validation | T4 2018 | 63 | 4 | 0.0 | 87.3 |
| VOLTHRESH_3 | validation | 2015-2016 Chine / pétrole | 125 | 3 | 71.2 | 100.0 |
| VOLTHRESH_3 | validation | T4 2018 | 63 | 3 | 82.5 | 88.9 |
| PELT_3 | validation | 2015-2016 Chine / pétrole | 125 | 3 | 0.0 | 42.4 |
| PELT_3 | validation | T4 2018 | 63 | 3 | 0.0 | 68.3 |
| ANOMALY_2 | validation | 2015-2016 Chine / pétrole | 125 | 2 | 44.0 | 44.0 |
| ANOMALY_2 | validation | T4 2018 | 63 | 2 | 65.1 | 65.1 |
| GMM_2 | test | 2020 Covid | 50 | 2 | 94.0 | 94.0 |
| GMM_2 | test | 2022 Marché baissier | 209 | 2 | 84.7 | 84.7 |
| GMM_3 | test | 2020 Covid | 50 | 3 | 82.0 | 96.0 |
| GMM_3 | test | 2022 Marché baissier | 209 | 3 | 35.9 | 100.0 |
| GMM_4 | test | 2020 Covid | 50 | 4 | 80.0 | 98.0 |
| GMM_4 | test | 2022 Marché baissier | 209 | 4 | 10.5 | 100.0 |
| HMM_2 | test | 2020 Covid | 50 | 2 | 100.0 | 100.0 |
| HMM_2 | test | 2022 Marché baissier | 209 | 2 | 99.5 | 99.5 |
| HMM_3 | test | 2020 Covid | 50 | 3 | 94.0 | 100.0 |
| HMM_3 | test | 2022 Marché baissier | 209 | 3 | 83.3 | 100.0 |
| HMM_4 | test | 2020 Covid | 50 | 4 | 94.0 | 100.0 |
| HMM_4 | test | 2022 Marché baissier | 209 | 4 | 53.1 | 100.0 |
| KMEANS_2 | test | 2020 Covid | 50 | 2 | 82.0 | 82.0 |
| KMEANS_2 | test | 2022 Marché baissier | 209 | 2 | 94.7 | 94.7 |
| KMEANS_3 | test | 2020 Covid | 50 | 3 | 50.0 | 90.0 |
| KMEANS_3 | test | 2022 Marché baissier | 209 | 3 | 0.0 | 100.0 |
| KMEANS_4 | test | 2020 Covid | 50 | 4 | 50.0 | 90.0 |
| KMEANS_4 | test | 2022 Marché baissier | 209 | 4 | 0.0 | 100.0 |
| VOLTHRESH_3 | test | 2020 Covid | 50 | 3 | 96.0 | 100.0 |
| VOLTHRESH_3 | test | 2022 Marché baissier | 209 | 3 | 99.0 | 100.0 |
| PELT_3 | test | 2020 Covid | 50 | 3 | 70.0 | 92.0 |
| PELT_3 | test | 2022 Marché baissier | 209 | 3 | 0.0 | 86.6 |
| ANOMALY_2 | test | 2020 Covid | 50 | 2 | 96.0 | 96.0 |
| ANOMALY_2 | test | 2022 Marché baissier | 209 | 2 | 79.4 | 79.4 |

## 5. Lecture économique des régimes

- **Régime 0 (Calme)** : volatilité faible, rendement excédentaire positif et ratio rendement/risque élevé, durée moyenne généralement longue pour les modèles à persistance (HMM, K-means, PELT).
- **Régime intermédiaire (Stress / Transition)** : volatilité modérée à élevée, rendement comprimé ou incertain, souvent associé aux phases d'ajustement macroéconomique ou de retournement.
- **Régime supérieur (`k-1`, Crise)** : forte volatilité réalisée le lendemain. Le rendement moyen y est très bruité et peut être positif (rebonds après les krachs) : c'est pourquoi une règle qui coupe les actions en crise coûte cher, alors qu'une règle qui réduit l'exposition en proportion de la volatilité attendue reste cohérente.