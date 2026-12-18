"""Choix des hyperparamètres sur la VALIDATION uniquement (three-way holdout).

Le test n'est jamais chargé ici. Les choix sont écrits dans
models/model_selection.json, que lisent ensuite gmm_model.py, hmm_real.py,
clustering_real.py et pelt_model.py.

1. Nombre d'états k (K-means, GMM, HMM ; k = 2..6 en diagnostic, choix parmi
   2..4) : modèle estimé sur le train, appliqué à la validation. Critère figé
   avant calcul : rang moyen de la silhouette (max), de Davies–Bouldin (min),
   de la perte QLIKE de prévision de la variance du lendemain (min) et, pour
   GMM et HMM, de la log-vraisemblance de validation (max). Ex aequo : plus
   petit k. Calinski–Harabasz et l'inertie (coude) sont rapportés, pas
   utilisés : Calinski–Harabasz favorise les k élevés (cours, p. 277).
2. Fenêtre d'estimation (cours, p. 210-218) au k retenu : expansive ou
   glissante de 10 ans, ré-estimation tous les 63, 126 ou 252 jours. Critère :
   QLIKE de validation.
3. Pénalité de PELT : pen ∈ {2, 3, 4, 6, 8}, critère QLIKE de validation.

Usage : python src/models/model_selection.py [--quick]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.features import GMM_FEATURES, HMM_FEATURES
from src.evaluation.cluster_metrics import internal_metrics
from src.evaluation.forecast import forecast_losses, realized_target, regime_variance_forecast
from src.models.Clustering import fit_sorted_kmeans, rolling_features, walk_forward_kmeans
from src.models.clustering_real import COLUMNS as KMEANS_COLUMNS
from src.models.Common import ROOT, to_regime_frame
from src.models.gmm_model import fit_sorted_gmm, walk_forward_gmm
from src.models.Hmm import fit_hmm, forward_filter, walk_forward_filter
from src.models.pelt_model import causal_pelt_segment_volatility, classify_segment_volatilities

DATA_DIR = ROOT / "data" / "processed" / "gmm"
SPLITS_DIR = ROOT / "data" / "processed" / "splits"
REPORT_DIR = ROOT / "reports" / "evaluation"
SELECTION_FILE = ROOT / "models" / "model_selection.json"

K_CANDIDATES = (2, 3, 4)
SLIDING_WINDOW = 2520  # 10 ans de bourse


# ------------------------------------------------------------------
# Données (train et validation seulement)
# ------------------------------------------------------------------
def load_families() -> tuple[dict[str, dict], pd.Series]:
    feats = {
        s: pd.read_csv(DATA_DIR / f"{s}_features.csv", index_col=0, parse_dates=True).sort_index()
        for s in ("train", "validation")
    }
    raw = pd.concat(
        [pd.read_csv(SPLITS_DIR / f"{s}_raw.csv", index_col=0, parse_dates=True) for s in ("train", "validation")]
    ).sort_index()
    excess = raw["Mkt-RF"]

    raw["Slope_Chg_1d"] = raw["Yield_Slope"].diff()
    km_all = rolling_features(raw, KMEANS_COLUMNS, window=21)
    train_end = feats["train"].index[-1]

    families = {
        "KMEANS": {"train": km_all.loc[:train_end], "validation": km_all.loc[feats["validation"].index]},
        "GMM": {s: feats[s][GMM_FEATURES] for s in feats},
        "HMM": {s: feats[s][HMM_FEATURES] for s in feats},
    }
    for fam in families.values():
        fam["ret_train"] = excess.reindex(fam["train"].index).to_numpy()
        fam["ret_all"] = excess.reindex(pd.concat([fam["train"], fam["validation"]]).index).to_numpy()
    return families, excess


def variance_losses(train_frame, val_frame, excess) -> dict[str, float]:
    """Pertes moyennes de la prévision de variance du lendemain sur la validation."""
    forecast = regime_variance_forecast(train_frame, val_frame, excess)
    losses = forecast_losses(realized_target(excess), forecast)
    return losses.mean().to_dict()


# ------------------------------------------------------------------
# 1. Nombre d'états : modèle estimé sur le train
# ------------------------------------------------------------------
def fit_on_train(name: str, fam: dict, k: int) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, float]:
    """Retourne (régimes train, régimes validation, variables normalisées de
    validation, log-vraisemblance de validation par observation)."""
    Xtr, Xval = fam["train"], fam["validation"]
    if name == "KMEANS":
        scaler, km, rank = fit_sorted_kmeans(Xtr, fam["ret_train"], k)
        Zval = scaler.transform(Xval)
        tr = to_regime_frame(np.eye(k)[rank[km.labels_]], Xtr.index)
        va = to_regime_frame(np.eye(k)[rank[km.predict(Zval)]], Xval.index)
        return tr, va, Zval, np.nan
    if name == "GMM":
        scaler, gmm = fit_sorted_gmm(Xtr, fam["ret_train"], k)
        Ztr, Zval = scaler.transform(Xtr), scaler.transform(Xval)
        tr = to_regime_frame(gmm.predict_proba(Ztr), Xtr.index)
        va = to_regime_frame(gmm.predict_proba(Zval), Xval.index)
        return tr, va, Zval, float(gmm.score(Zval))
    scaler = StandardScaler().fit(Xtr)
    Ztr = scaler.transform(Xtr)
    Zall = scaler.transform(pd.concat([Xtr, Xval]))
    params, ll_train, model = fit_hmm(Ztr, k, n_init=5, returns=fam["ret_train"])
    proba = forward_filter(Zall, params)
    n = len(Xtr)
    tr = to_regime_frame(proba[:n], Xtr.index)
    va = to_regime_frame(proba[n:], Xval.index)
    val_ll = (model.score(Zall) - ll_train) / len(Xval)
    return tr, va, Zall[n:], float(val_ll)


def choose_k(table: pd.DataFrame, candidates=K_CANDIDATES) -> tuple[int, pd.Series]:
    """Rang moyen des critères sur les k candidats ; ex aequo : plus petit k.
    Retourne (k retenu, rang moyen par k)."""
    sub = table[table["k"].isin(candidates)].set_index("k")
    ranks = pd.DataFrame(
        {
            "silhouette": sub["silhouette"].rank(ascending=False),
            "davies_bouldin": sub["davies_bouldin"].rank(ascending=True),
            "QLIKE": sub["QLIKE"].rank(ascending=True),
        }
    )
    if sub["validation_log_likelihood"].notna().all():
        ranks["validation_log_likelihood"] = sub["validation_log_likelihood"].rank(ascending=False)
    mean_rank = ranks.mean(axis=1).sort_index()
    return int(mean_rank.idxmin()), mean_rank


# ------------------------------------------------------------------
# 2. Fenêtre d'estimation au k retenu
# ------------------------------------------------------------------
def walk_forward_validation(name: str, fam: dict, k: int, refit: int, window: int | None) -> pd.DataFrame:
    X_all = pd.concat([fam["train"], fam["validation"]])
    n_train = len(fam["train"])
    if name == "KMEANS":
        labels = walk_forward_kmeans(X_all, fam["ret_all"], k, n_train, refit, window)
        proba = np.eye(k)[labels[n_train:]]
    elif name == "GMM":
        proba = walk_forward_gmm(X_all, fam["ret_all"], k, n_train, refit, n_init=5, window=window)[n_train:]
    else:
        proba = walk_forward_filter(X_all, k, n_train, refit, n_init=3, returns=fam["ret_all"], window=window)[n_train:]
    return to_regime_frame(proba, fam["validation"].index)


# ------------------------------------------------------------------
# 3. Pénalité de PELT
# ------------------------------------------------------------------
def pelt_validation(fam: dict, pen: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    Xtr, Xval = fam["train"], fam["validation"]
    Z = StandardScaler().fit(Xtr).transform(pd.concat([Xtr, Xval]))
    seg_vol, _ = causal_pelt_segment_volatility(Z, fam["ret_all"], window=252, pen=pen, min_size=21, jump=5, step=5)
    n = len(Xtr)
    labels = classify_segment_volatilities(seg_vol[:n], seg_vol, n_regimes=3)
    proba = np.eye(3)[labels]
    return to_regime_frame(proba[:n], Xtr.index), to_regime_frame(proba[n:], Xval.index)


def plot_k_metrics(table: pd.DataFrame, out: Path) -> None:
    metrics = [("silhouette", "Silhouette (max)"), ("davies_bouldin", "Davies–Bouldin (min)"),
               ("calinski_harabasz", "Calinski–Harabasz (max, biaisé vers k élevé)"),
               ("inertia", "Inertie W_k (coude)"), ("QLIKE", "QLIKE prévision de variance (min)")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(20, 3.8))
    for ax, (col, title) in zip(axes, metrics):
        for fam, grp in table.groupby("family"):
            ax.plot(grp["k"], grp[col], marker="o", label=fam)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("k")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Choix du nombre d'états - VALIDATION (modèles estimés sur le train)")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main(quick: bool = False) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    families, excess = load_families()
    k_diag = (2, 3) if quick else (2, 3, 4, 5, 6)
    refits = (252,) if quick else (63, 126, 252)
    windows = (None, SLIDING_WINDOW)
    pens = (4.0,) if quick else (2.0, 3.0, 4.0, 6.0, 8.0)
    k_candidates = tuple(k for k in K_CANDIDATES if k in k_diag)

    selection: dict[str, dict] = {}
    k_rows, scheme_rows = [], []
    train_frames: dict[tuple[str, int], pd.DataFrame] = {}

    for name, fam in families.items():
        print(f"\n=== {name} : nombre d'états ===")
        for k in k_diag:
            tr, va, Zval, val_ll = fit_on_train(name, fam, k)
            train_frames[(name, k)] = tr
            row = {"family": name, "k": k, **internal_metrics(Zval, va["regime"].to_numpy()),
                   "validation_log_likelihood": val_ll, **variance_losses(tr, va, excess)}
            k_rows.append(row)
            print(f"k={k} | silhouette={row['silhouette']:.3f} | DB={row['davies_bouldin']:.3f} | "
                  f"CH={row['calinski_harabasz']:.0f} | LL val={val_ll:.4f} | QLIKE={row['QLIKE']:.4f}")
        fam_table = pd.DataFrame([r for r in k_rows if r["family"] == name])
        k_star, mean_rank = choose_k(fam_table, k_candidates)
        for r in k_rows:
            if r["family"] == name:
                r["mean_rank"] = mean_rank.get(r["k"], np.nan)
        print(f"k retenu pour {name} : {k_star}")

        print(f"=== {name} : fenêtre d'estimation (k={k_star}) ===")
        best = None
        for window in windows:
            for refit in refits:
                va = walk_forward_validation(name, fam, k_star, refit, window)
                losses = variance_losses(train_frames[(name, k_star)], va, excess)
                scheme = "expansive" if window is None else f"glissante {window} j"
                scheme_rows.append({"family": name, "k": k_star, "window": scheme,
                                    "refit_every": refit, **losses})
                print(f"  {scheme:18s} refit={refit:3d} | QLIKE={losses['QLIKE']:.4f} | MSE={losses['MSE']:.3e}")
                if best is None or losses["QLIKE"] < best[0]:
                    best = (losses["QLIKE"], window, refit)
        selection[name] = {"k": k_star, "window": best[1], "refit_every": best[2]}

    print("\n=== PELT : pénalité ===")
    pelt_rows = []
    for pen in pens:
        tr, va = pelt_validation(families["HMM"], pen)
        losses = variance_losses(tr, va, excess)
        pelt_rows.append({"pen": pen, **losses, "n_regimes_validation": int(va["regime"].nunique())})
        print(f"  pen={pen:4.1f} | QLIKE={losses['QLIKE']:.4f}")
    pelt_df = pd.DataFrame(pelt_rows)
    selection["PELT"] = {"pen": float(pelt_df.loc[pelt_df["QLIKE"].idxmin(), "pen"])}

    k_table = pd.DataFrame(k_rows)
    k_table.to_csv(REPORT_DIR / "k_selection_validation.csv", index=False)
    pd.DataFrame(scheme_rows).to_csv(REPORT_DIR / "window_selection_validation.csv", index=False)
    pelt_df.to_csv(REPORT_DIR / "pelt_pen_selection_validation.csv", index=False)
    plot_k_metrics(k_table, REPORT_DIR / "k_selection_validation.png")

    selection["_protocol"] = {
        "data": "train pour l'estimation, validation pour le choix ; test jamais chargé",
        "k_rule": "rang moyen : silhouette (max), Davies-Bouldin (min), QLIKE (min), log-vraisemblance de validation (max, GMM/HMM) ; k parmi 2-4",
        "window_rule": "QLIKE de validation minimale ; fenêtre glissante = 2520 jours",
        "pelt_rule": "QLIKE de validation minimale",
        "quick": quick,
    }
    if not quick:
        SELECTION_FILE.write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Choix figés ===")
    print(json.dumps(selection, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sélection des hyperparamètres sur la validation.")
    parser.add_argument("--quick", action="store_true", help="Grille réduite (test rapide, rien n'est écrit).")
    main(quick=parser.parse_args().quick)
