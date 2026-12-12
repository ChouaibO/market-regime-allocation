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

Si le téléchargement automatique échoue (réseau, site indisponible), téléchargez ces fichiers à la main et placez-les à ces emplacements. Les séries FRED et Fama-French sont mises à jour régulièrement : les dates de fin de `train`, `validation` et `test` (découpage 70 / 15 / 15 %) changent donc avec la date de téléchargement. Pour comparer des résultats entre collègues, partagez les mêmes fichiers `data/raw/`.

## Méthodes

- Baseline : clustering de fenêtres glissantes
- Modèles de mélange gaussien (GMM), 2 à 4 composantes, sélection par BIC
- Modèles de Markov cachés (HMM), 2 à 4 états
- Détection de ruptures (PELT, bibliothèque `ruptures`)
- Interprétabilité : importance par permutation et analyse des erreurs

Principe anti-fuite : séparation chronologique train / validation / test avant tout prétraitement, et régimes estimés par filtrage (information disponible à la date de décision uniquement), en walk-forward.


## Installation

```bash
git clone https://github.com/ChouaibO/market-regime-allocation.git
cd market-regime-allocation
python -m venv .venv
source .venv/Scripts/activate      
pip install -r requirements.txt
```

## Exécution du pipeline GMM

À lancer depuis la racine du projet, dans cet ordre :

```bash
python src/data/download.py          # données brutes (une fois)
python src/data/preprocessing.py     # fusion Fama-French + FRED -> market_dataset_daily.csv
python src/data/build_datasets.py    # variantes du dataset (dont market_dataset_macro.csv)
python src/data/splitting.py         # découpage chronologique train / validation / test
python src/data/prepare_gmm.py       # variables + normalisation (scaler ajusté sur train)
python src/models/gmm_model.py       # GMM à 2, 3, 4 composantes, choix par BIC
python src/models/analyze_gmm.py     # interprétation des régimes
```

Variables du GMM : `Mkt-RF`, `SMB`, `HML`, `Yield_Slope` et `Vol_21d` (écart-type glissant de `Mkt-RF` sur 21 jours, calculé avec le passé uniquement). Le niveau du taux `DGS10` est volontairement exclu : c'est une tendance de long terme qui ferait détecter des « ères de taux » plutôt que des régimes de stress.

Format commun des sorties de régimes (`models/gmm/*_regimes_gmm_k.csv`) : colonne `regime`, **triée par volatilité croissante** (0 = régime le plus calme, k-1 = le plus volatil), et colonnes `proba_0`, `proba_1`, … (probabilités a posteriori, `predict_proba`).

## Données synthétiques

`src/synthetic/simulate.py` fournit `simulate(n, transition_matrix, means, covariances, seed)`, qui retourne la série simulée et les vrais régimes cachés :

```python
from src.synthetic.simulate import simulate

series, true_regimes = simulate(n=5000, seed=42)
```

`src/models/synthetic_validation.py` utilise cette fonction pour évaluer le GMM avec l'ARI.
