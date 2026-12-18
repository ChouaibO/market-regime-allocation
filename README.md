# market-regime-allocation

Détection non supervisée de régimes de marché (calme, stress, crise) et allocation conditionnelle entre actions et actif sans risque.


## Objectif

Identifier sans étiquettes des régimes de marché à partir de données financières, puis adapter l'allocation entre actions et actif sans risque au régime détecté. La stratégie est comparée à un portefeuille 60/40 statique (rendement, volatilité, Sharpe, drawdown maximal).

## Données

| Source | Contenu |
|---|---|
| Kenneth R. French Data Library | Facteurs et portefeuilles Fama–French |
| FRED | Taux du Trésor (DGS10, DGS3MO), pente de la courbe = DGS10 − DGS3MO |
| Données synthétiques | Modèle à changement de régime markovien, séquence des régimes connue |

Les données brutes ne sont pas versionnées (`data/raw/` est ignoré par Git). Elles se téléchargent avec :

```bash
python src/data/download.py          # télécharge les fichiers absents
python src/data/download.py --force  # retélécharge tout
```

Fichiers attendus (noms exacts, lus par `src/data/preprocessing.py`) :

| Fichier | Source |
|---|---|
| `data/raw/fama_french/F-F_Research_Data_Factors_daily_CSV.zip` | [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), *Fama/French 3 Factors [Daily]* |
| `data/raw/fama_french/25_Portfolios_5x5_Daily_CSV.zip` | idem, *25 Portfolios Formed on Size and Book-to-Market (5 x 5) [Daily]* |
| `data/raw/fred/DGS10.csv` | [FRED, série DGS10](https://fred.stlouisfed.org/series/DGS10) (bouton *Download*, CSV) |
| `data/raw/fred/DGS3MO.csv` | [FRED, série DGS3MO](https://fred.stlouisfed.org/series/DGS3MO) (bouton *Download*, CSV) |

Si le téléchargement automatique échoue (réseau, site indisponible), téléchargez ces fichiers à la main et placez-les à ces emplacements. Les séries FRED et Fama-French sont mises à jour régulièrement : l'échantillon est donc borné par `END_DATE = "2026-10-30"` dans `src/data/build_datasets.py`, ce qui fige les frontières de `train`, `validation` et `test` (découpage 70 / 15 / 15 %). Les fournisseurs révisent parfois l'historique : pour des résultats identiques entre collègues, partagez les mêmes fichiers `data/raw/`.

## Méthodes

- Baselines : seuil de volatilité, K-means sur fenêtres glissantes (2 à 4 groupes, ré-estimé en walk-forward) et détection d'anomalies par gaussienne multivariée (crise = p(x) < ε, ε choisi sur la validation)
- Modèles de mélange gaussien (GMM), 2 à 4 composantes, ré-estimés en walk-forward
- Modèles de Markov cachés (HMM), 2 à 4 états, filtrage forward, ré-estimés en walk-forward
- Détection de ruptures (PELT, bibliothèque `ruptures`), causale sur fenêtre glissante
- Nombre d'états : métriques internes (silhouette, Davies–Bouldin ; Calinski–Harabasz et coude à titre indicatif), prévision de variance et log-vraisemblance sur la validation (k = 2 à 6 en diagnostic, BIC rapporté)
- Fenêtre d'estimation : expansive ou glissante (10 ans), ré-estimation tous les 63, 126 ou 252 jours, choisie sur la validation
- Évaluation (`src/evaluation/`) : détection des crises connues (précision, rappel, F1, AUC, ROC), prévision de la variance du lendemain et test de Diebold–Mariano, ACP des 25 portefeuilles (KMO, Bartlett, part du 1er facteur), multicolinéarité (VIF), ANOVA / Kruskal–Wallis / post-hoc, régression logistique softmax et importance par permutation
- Interprétation : profils des régimes (rendement, volatilité, corrélations du lendemain), ordre des régimes, cohérence avec les crises connues

Principe anti-fuite : séparation chronologique train / validation / test avant tout prétraitement, et régimes estimés par filtrage (information disponible à la date de décision uniquement), en walk-forward.

Protocole d'évaluation (three-way holdout) : les modèles sont estimés sur le train ; tous les choix sont faits sur la validation, sans jamais charger le test :

1. `src/models/model_selection.py` choisit k (K-means, GMM, HMM), la fenêtre et la fréquence de ré-estimation, et la pénalité de PELT → `models/model_selection.json`, lu ensuite par les scripts des modèles ;
2. `src/models/anomaly.py` choisit le seuil ε des anomalies (meilleur F1 face aux crises de validation) ;
3. `run_backtest.py --split validation` choisit les poids des règles fixes de chaque modèle et fige la meilleure stratégie parmi les modèles retenus (`reports/backtest/selection.json`) ;
4. le test n'est lancé qu'ensuite, une fois.

Le test avait déjà été consulté lors de versions antérieures du projet : ce protocole fige les choix, mais ne peut pas effacer cette connaissance.


## Installation

```bash
git clone https://github.com/ChouaibO/market-regime-allocation.git
cd market-regime-allocation
python -m venv .venv
source .venv/Scripts/activate      
pip install -r requirements.txt
```

## Exécution du pipeline complet

À lancer depuis la racine du projet, dans cet ordre :

```bash
# 1. Données et préparation (une fois)
python src/data/download.py           # téléchargement des données brutes
python src/data/preprocessing.py      # fusion Fama-French + FRED -> market_dataset_daily.csv
python src/data/build_datasets.py     # variantes du dataset (dont market_dataset_macro.csv)
python src/data/splitting.py          # découpage chronologique train / validation / test
python src/data/prepare_gmm.py        # variables + normalisation (scaler ajusté sur train)

# 2. Choix des hyperparamètres sur la validation (le test n'est pas chargé)
python src/models/model_selection.py  # k, fenêtre, fréquence de ré-estimation, pénalité PELT

# 3. Détection de régimes sur données réelles (2 à 4 états)
python src/models/gmm_model.py        # GMM (2, 3, 4 composantes), walk-forward
python src/models/hmm_real.py         # HMM (2, 3, 4 états), filtrage walk-forward
python src/models/clustering_real.py  # Baselines : seuil de volatilité et K-means walk-forward
python src/models/pelt_model.py       # Détection causale de ruptures (PELT, ruptures)
python src/models/anomaly.py          # Anomalies gaussiennes (seuil ε choisi sur la validation)

# 4. Interprétation des régimes et cohérence avec les crises
python src/models/analyze_gmm.py      # analyse détaillée du meilleur GMM
python src/models/interpret_regimes.py  # profils, corrélations, crises et graphiques -> reports/regimes/

# 5. Backtest causal comparé au 60/40 statique
python src/backtest/run_backtest.py --split validation   # poids des règles fixes + stratégie figée
python src/backtest/run_backtest.py --split test         # une seule fois, ensuite

# 6. Évaluation : métriques internes, crises, Diebold–Mariano, ACP, ANOVA,
#    interprétabilité -> reports/evaluation/EVALUATION.md
python src/evaluation/evaluate_models.py

# 7. Tests unitaires (backtest : anti-fuite, arithmétique, métriques, règles
#    d'allocation, bootstrap ; tri des régimes ; simulation ; évaluation)
pytest tests -v

# 8. Application
streamlit run app/streamlit_app.py
```

Variables (définies dans `src/data/features.py`, fenêtres de 21 jours, passé uniquement) :

| Modèles | Variables |
|---|---|
| HMM, PELT | `Mkt-RF`, `SMB`, `HML` (quotidiens), `Vol_21d` (écart-type glissant de `Mkt-RF`), `Slope_Chg_21d` (variation de la pente des taux sur 21 jours) |
| GMM | moyennes glissantes `Mkt-RF_21d`, `SMB_21d`, `HML_21d`, puis `Vol_21d` et `Slope_Chg_21d` |
| K-means | moyenne et écart-type glissants de `Mkt-RF`, `SMB`, `HML` et de la variation quotidienne de la pente |

- Le niveau de la pente (`Yield_Slope`) n'est plus une variable de modèle : la pente inversée de 2023-2024 était presque absente du train (1981-2013) et décalait les régimes du test. Sa variation est stationnaire. Le niveau reste dans les profils, à titre descriptif.
- Le niveau du taux `DGS10` est exclu pour la même raison : c'est une tendance de long terme qui ferait détecter des « ères de taux » plutôt que des régimes de stress.
- Le GMM n'a pas de dynamique : avec le rendement du jour, il classait surtout les jours selon leur rendement (épisodes de 2-3 jours). Il reçoit donc des moyennes glissantes ; le HMM tire sa persistance de sa matrice de transition.

Format commun des sorties de régimes (`models/<famille>/*_regimes_<modele>.csv`) : colonne `regime` et colonnes `proba_0`, `proba_1`, … Les régimes sont **triés par volatilité réalisée croissante** du lendemain (`0` = le plus calme, `k-1` = le plus volatil), recalculée à chaque estimation sur le passé. Hors échantillon, l'ordre n'est pas garanti : `reports/regimes/regime_order_check.csv` le vérifie.

## Stratégies d'allocation et backtest (`src/backtest/`)

- **Règle anti-fuite** : les probabilités et régimes observés à la clôture de $t-1$ déterminent le poids en actions de la séance $t$ (`shift(1)`). L'exécution au cours de clôture qui sert aussi à calculer le régime est légèrement optimiste : la colonne `sharpe_lag2` refait le backtest avec un jour d'exécution en plus.
- **Actifs** : actions (`Mkt-RF + RF`) et actif sans risque (`RF`), avec suivi exact du poids dérivé et frais de transaction (`cost_bps = 5.0` par défaut).
- **Règles évaluées** :
  - `Vol Cible` : ciblage de volatilité, poids = volatilité cible / volatilité du lendemain attendue dans le régime (estimée en fenêtre croissante, passé uniquement), plafonné à 100 %. La cible est la volatilité du 60/40 sur le train. Ne dépend pas de l'ordre des régimes.
  - `Proba Fixe` : moyenne des poids par régime pondérée par les probabilités. Les poids par régime (par exemple `100 % / 50 % / 0 %` ou `100 % / 70 % / 30 %` pour 3 états) sont choisis pour chaque modèle dans une petite grille, au meilleur Sharpe de validation, puis réutilisés tels quels sur le test (colonne `fixed_weights`).
  - `Dur Fixe` : poids du régime majoritaire (`argmax`).
  - `MV Causal` : poids moyenne-variance par régime ré-estimés en fenêtre croissante. Souvent plafonné à 100 % : proche du 100 % actions.
- **Benchmarks** : `60/40` = 60 % actions et 40 % **actif sans risque** (RF, bons du Trésor à 1 mois), pas des obligations, rebalancé chaque mois ou chaque jour ; et `100 % Actions`. Le 60/40 et le 100 % actions ont le même Sharpe : la comparaison se fait donc aussi à volatilité égale (`cagr_static_same_vol`, `excess_cagr_vs_same_vol`).
- **Incertitude** : écart de Sharpe avec le 60/40 et intervalle de confiance à 95 % par bootstrap circulaire par blocs de 21 jours (`sharpe_diff_ci_low`, `sharpe_diff_ci_high`).
- **Sorties** : tableaux comparatifs (`reports/backtest/comparison_*.csv`, colonne `role` : principale / exploratoire / benchmark), poids décidés chaque jour (`weights_*.csv`, lus par l'application), stratégie figée (`selection.json`) et courbes de richesse / drawdown (`reports/backtest/*.png`).

## Évaluation (`src/evaluation/`, `reports/evaluation/EVALUATION.md`)

| Question | Méthode | Fichiers |
|---|---|---|
| Combien d'états ? | silhouette (moyenne de scikit-learn et moyenne par groupe du cours), Davies–Bouldin, Calinski–Harabasz, coude ; modèles estimés sur le train, mesurés sur la validation | `k_selection_validation.csv/.png`, `cluster_metrics_walkforward.csv` |
| Fenêtre expansive ou glissante ? | walk-forward sur la validation, fenêtre expansive ou glissante de 10 ans, ré-estimation tous les 63, 126 ou 252 jours | `window_selection_validation.csv` |
| Les crises sont-elles détectées ? | fenêtres de crise connues comme vérité terrain (`src/evaluation/crisis.py`), score = proba du régime le plus volatil : précision, rappel, F1, AUC, ROC ; même chose sur données synthétiques pour le seul régime « crise » | `crisis_detection*.csv`, `crisis_roc_test.png` |
| Le régime prévoit-il le risque ? | variance du lendemain prévue par la variance du régime, pertes MSE, MAE et QLIKE, test de Diebold–Mariano contre la variance glissante sur 21 jours | `variance_forecast_losses.csv`, `diebold_mariano.csv` |
| Un facteur commun en crise ? | ACP des 25 portefeuilles (KMO, Bartlett), part du 1er facteur sur 63 jours comme indicateur de stress ; VIF et conditionnement des variables des modèles | `pca_*.csv`, `pc1_share*.csv/.png`, `multicollinearity.csv` |
| Les régimes diffèrent-ils vraiment ? | ANOVA (classique et de Welch), Kruskal–Wallis, Levene, Tukey HSD, Mann–Whitney sur \|r\| avec correction de Holm ; p-values robustes à l'autocorrélation (régression sur les indicatrices de régime, variance de Newey–West) | `regime_tests.csv`, `regime_posthoc.csv` |
| Points de vigilance | régimes de la stratégie figée sur la validation et le test ; ordre des régimes hors échantillon | `frozen_strategy_regimes.csv`, section 7 du rapport |
| Qu'est-ce qui définit un régime ? | régression logistique softmax (odds-ratios) et importance par permutation, avant et après le retrait du niveau de la pente | `interpretability_*.csv` |

## Données synthétiques

`src/synthetic/simulate.py` fournit `simulate(n, transition_matrix, means, covariances, seed)`, qui retourne la série simulée et les vrais régimes cachés :

```python
from src.synthetic.simulate import simulate

series, true_regimes = simulate(n=5000, seed=42)
```

Les paramètres par défaut imitent un marché d'actions : environ 58 % de jours calmes, 31 % de stress et 11 % de crise, un rendement moyen d'environ +6 %/an et une volatilité d'environ 18 %/an.

Validation sur données synthétiques (ARI et précision après appariement optimal) :
- `src/models/synthetic_validation.py` : évaluation du GMM.
- `src/models/Hmm.py` : comparaison filtrage figé, filtrage walk-forward et lissage.
- `src/models/Clustering.py` : seuil de volatilité et K-means sur fenêtres glissantes.
- `src/models/pelt_model.py` : PELT causal sur fenêtre glissante arrière.


## Partager le projet

Pour une archive sans environnement virtuel ni caches (`.venv`, `__pycache__`, `.pytest_cache`), partez des fichiers versionnés :

```bash
git archive --format=zip -o market-regime-allocation.zip HEAD
```
