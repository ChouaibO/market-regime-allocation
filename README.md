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

Les données brutes ne sont pas versionnées. Elles se téléchargent avec les scripts du dossier `src/data/`.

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
