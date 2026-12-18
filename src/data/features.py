"""Définition unique des variables utilisées par les modèles de régimes.

Toutes les fenêtres sont arrière : la valeur à la date t n'utilise que les
observations de t-20 à t (aucune donnée future).

- `Yield_Slope` (niveau de la pente DGS10 - DGS3MO) n'est plus une variable de
  modèle : son niveau dérive sur des décennies (pente inversée en 2023-2024,
  situation presque absente du train 1981-2013), ce qui décalait les régimes
  du test. On utilise sa variation sur 21 jours, stationnaire. Le niveau est
  conservé uniquement pour l'interprétation.
- Le HMM et PELT reçoivent les variables quotidiennes : la persistance des
  régimes vient de la matrice de transition (HMM) ou des segments (PELT).
- Le GMM n'a aucune dynamique : avec le rendement du jour comme variable, il
  classait surtout les jours selon leur rendement (épisodes de 2-3 jours). Il
  reçoit donc des moyennes glissantes sur 21 jours.
"""

import pandas as pd

WINDOW = 21

VOL_FEATURE = f"Vol_{WINDOW}d"
SLOPE_CHG_FEATURE = f"Slope_Chg_{WINDOW}d"

# Variables quotidiennes : HMM et PELT
HMM_FEATURES = ["Mkt-RF", "SMB", "HML", VOL_FEATURE, SLOPE_CHG_FEATURE]

# Variables lissées : GMM
GMM_FEATURES = [
    f"Mkt-RF_{WINDOW}d",
    f"SMB_{WINDOW}d",
    f"HML_{WINDOW}d",
    VOL_FEATURE,
    SLOPE_CHG_FEATURE,
]

# Conservée pour décrire les régimes, jamais utilisée pour les estimer
INTERPRETATION_ONLY = ["Yield_Slope"]

ALL_FEATURE_COLUMNS = list(
    dict.fromkeys(HMM_FEATURES + GMM_FEATURES + INTERPRETATION_ONLY)
)


def build_features(full: pd.DataFrame) -> pd.DataFrame:
    """Construit toutes les variables à partir de la série chronologique complète.

    `full` doit contenir `Mkt-RF`, `SMB`, `HML` et `Yield_Slope`, triés par date.
    Le calcul sur la série complète donne à la validation et au test leur
    historique dès le premier jour, sans fuite : la valeur en t ne dépend
    jamais de t+1 ou après.
    """
    if not full.index.is_monotonic_increasing:
        raise ValueError("La série doit être triée par date.")

    out = pd.DataFrame(index=full.index)
    for col in ("Mkt-RF", "SMB", "HML"):
        out[col] = full[col]
        out[f"{col}_{WINDOW}d"] = full[col].rolling(WINDOW).mean()
    out[VOL_FEATURE] = full["Mkt-RF"].rolling(WINDOW).std()
    out[SLOPE_CHG_FEATURE] = full["Yield_Slope"].diff(WINDOW)
    out["Yield_Slope"] = full["Yield_Slope"]
    return out[ALL_FEATURE_COLUMNS]
