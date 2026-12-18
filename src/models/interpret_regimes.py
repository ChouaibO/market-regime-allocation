"""Interprétation complète des régimes détectés :
  - Statistiques par régime (rendement moyen annualisé, volatilité, Sharpe,
    pente des taux moyenne, durée moyenne des épisodes). Elles sont calculées
    avec le régime connu à la clôture de t-1 et les données de t, comme dans
    le backtest : avec le régime du même jour, le rendement par régime serait
    mécanique (un jour de forte baisse est classé « crise » à cause de cette
    baisse).
  - Vérification de l'ordre : la volatilité réalisée croît-elle avec le
    numéro de régime ?
  - Matrices de corrélations intra-régime.
  - Cohérence avec les crises historiques connues (2008, 2011, 2015-2016,
    T4 2018, COVID-19 2020, marché baissier 2022).
  - Graphiques et rapport Markdown générés dans `reports/regimes/`.

Usage :
    python src/models/interpret_regimes.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.evaluation.crisis import CRISIS_WINDOWS
from src.models.Common import ROOT, regime_durations

DATA_DIR = ROOT / "data" / "processed" / "gmm"
MODELS_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "regimes"

FEATURES = ["Mkt-RF", "SMB", "HML", "Yield_Slope", "Vol_21d", "Slope_Chg_21d"]
SPLITS = ("train", "validation", "test")



def load_all_regimes() -> dict[str, pd.DataFrame]:
    """Charge, pour chaque modèle, ses régimes de train, validation et test
    concaténés dans l'ordre du temps (pour décaler d'un jour sans perdre le
    premier jour de chaque ensemble)."""
    found: dict[str, pd.DataFrame] = {}
    for family in ("gmm", "hmm", "clustering", "pelt", "anomaly"):
        folder = MODELS_DIR / family
        if not folder.exists():
            continue
        tags = sorted({f.stem.split("_regimes_", 1)[1] for f in folder.glob("*_regimes_*.csv")})
        for tag in tags:
            frames = [
                pd.read_csv(folder / f"{split}_regimes_{tag}.csv", index_col=0, parse_dates=True)
                for split in SPLITS
                if (folder / f"{split}_regimes_{tag}.csv").exists()
            ]
            reg = pd.concat(frames).sort_index()
            found[tag.upper()] = reg[~reg.index.duplicated(keep="last")]
    return found


def interpret_model_split(
    features_df: pd.DataFrame,
    regime_prev: pd.Series,
    model_name: str,
    split_name: str,
) -> pd.DataFrame:
    """Rendement, volatilité, Sharpe, durées et corrélations par régime.

    `regime_prev` est le régime connu à la clôture de t-1, aligné sur les
    données de t : chaque statistique décrit le jour qui suit la détection.
    """
    aligned = features_df.join(regime_prev.rename("regime"), how="inner").dropna()
    durations = regime_durations(aligned["regime"])
    rows = []
    for reg, grp in aligned.groupby("regime"):
        reg_int = int(reg)
        ann_ret = float(grp["Mkt-RF"].mean() * 252.0)
        ann_vol = float(grp["Mkt-RF"].std(ddof=1) * np.sqrt(252.0)) if len(grp) > 1 else 0.0
        sharpe_ex = float(ann_ret / ann_vol) if ann_vol > 0 else np.nan
        rows.append(
            {
                "model": model_name,
                "split": split_name,
                "regime": reg_int,
                "n_days": len(grp),
                "share_pct": round(len(grp) / len(aligned) * 100.0, 2),
                "avg_duration_days": durations.get(reg_int, np.nan),
                "ann_mkt_rf_pct": round(ann_ret * 100.0, 2),
                "ann_vol_pct": round(ann_vol * 100.0, 2),
                "excess_sharpe": round(sharpe_ex, 3) if np.isfinite(sharpe_ex) else np.nan,
                "mean_yield_slope": round(float(grp["Yield_Slope"].mean()), 3),
                "mean_vol21d_ann_pct": round(float(grp["Vol_21d"].mean() * np.sqrt(252.0) * 100.0), 2),
                "corr_mkt_slope_chg": round(float(grp["Mkt-RF"].corr(grp["Slope_Chg_21d"])), 3),
                "corr_mkt_vol21d": round(float(grp["Mkt-RF"].corr(grp["Vol_21d"])), 3),
                "corr_mkt_smb": round(float(grp["Mkt-RF"].corr(grp["SMB"])), 3),
                "corr_mkt_hml": round(float(grp["Mkt-RF"].corr(grp["HML"])), 3),
            }
        )
    return pd.DataFrame(rows)


def check_volatility_order(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Indique, par modèle et ensemble, si la volatilité réalisée du lendemain
    croît strictement avec le numéro de régime (hypothèse des règles 100/50/0)."""
    rows = []
    for (model, split), grp in summary_df.groupby(["model", "split"], sort=False):
        vols = grp.sort_values("regime")["ann_vol_pct"].to_numpy()
        rows.append(
            {
                "model": model,
                "split": split,
                "vol_by_regime_pct": " < ".join(f"{v:.1f}" for v in vols),
                "monotone": bool(np.all(np.diff(vols) > 0)),
            }
        )
    return pd.DataFrame(rows)


def evaluate_crises(
    regimes_df: pd.DataFrame, model_name: str, split_name: str
) -> list[dict]:
    """Mesure la proportion de jours classés en stress/crise durant les crises connues."""
    windows = CRISIS_WINDOWS.get(split_name, [])
    if not windows or regimes_df.empty:
        return []
    proba_cols = [c for c in regimes_df.columns if c.startswith("proba_")]
    k = len(proba_cols) if proba_cols else int(regimes_df["regime"].max()) + 1
    top = k - 1
    rows = []
    for label, start, end in windows:
        sub = regimes_df.loc[start:end, "regime"]
        if sub.empty:
            continue
        shares = sub.value_counts(normalize=True).reindex(range(k), fill_value=0.0).mul(100.0)
        elevated = float(shares.loc[1:].sum()) if k >= 2 else float(shares.loc[top])
        rows.append(
            {
                "model": model_name,
                "split": split_name,
                "crisis": label,
                "n_days": len(sub),
                "n_states": k,
                "crisis_regime_pct": round(float(shares.loc[top]), 1),
                "stress_or_crisis_pct": round(elevated, 1),
            }
        )
    return rows


def plot_profiles(summary_df: pd.DataFrame, split: str, out_dir: Path) -> None:
    """Graphique rendement annualisé vs volatilité annualisée par régime (modèles à 3 états)."""
    sub = summary_df[summary_df["split"] == split].copy()
    models_3 = [m for m in ("GMM_3", "HMM_3", "KMEANS_3", "VOLTHRESH_3", "PELT_3") if m in sub["model"].unique()]
    if not models_3:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x_labels = []
    ret_vals = []
    vol_vals = []
    colors = []
    palette = {0: "#2ca02c", 1: "#ff7f0e", 2: "#d62728"}

    for m in models_3:
        m_df = sub[sub["model"] == m].sort_values("regime")
        for _, r in m_df.iterrows():
            reg = int(r["regime"])
            x_labels.append(f"{m}\nR{reg}")
            ret_vals.append(r["ann_mkt_rf_pct"])
            vol_vals.append(r["ann_vol_pct"])
            colors.append(palette.get(reg, "#1f77b4"))

    idx = np.arange(len(x_labels))
    axes[0].bar(idx, ret_vals, color=colors, alpha=0.85)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels(x_labels, fontsize=7.5, rotation=30, ha="right")
    axes[0].set_ylabel("Mkt-RF annualisé (%)")
    axes[0].set_title(f"Rendement excédentaire du lendemain par régime ({split.upper()})")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(idx, vol_vals, color=colors, alpha=0.85)
    axes[1].set_xticks(idx)
    axes[1].set_xticklabels(x_labels, fontsize=7.5, rotation=30, ha="right")
    axes[1].set_ylabel("Volatilité annualisée (%)")
    axes[1].set_title(f"Volatilité du lendemain par régime ({split.upper()})")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / f"regime_profiles_{split}.png", dpi=150)
    plt.close(fig)


def plot_timeline(feats_test: pd.DataFrame, models_test: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Visualise la volatilité du marché (2020-2026) colorée selon les régimes détectés."""
    chosen = [m for m in ("HMM_3", "GMM_3", "KMEANS_3", "PELT_3") if m in models_test]
    if not chosen:
        return

    vol_ann = feats_test["Vol_21d"] * np.sqrt(252.0) * 100.0
    fig, axes = plt.subplots(len(chosen), 1, figsize=(12, 2.7 * len(chosen)), sharex=True)
    if len(chosen) == 1:
        axes = [axes]

    palette = {0: "#2ca02c", 1: "#ff7f0e", 2: "#d62728", 3: "#9467bd"}
    for ax, m in zip(axes, chosen):
        reg_s = models_test[m]["regime"].reindex(vol_ann.index)
        ax.plot(vol_ann.index, vol_ann.values, color="#1f2937", linewidth=1.0, label="Vol 21j annualisée (%)")
        for r in sorted(reg_s.dropna().unique()):
            mask = reg_s == r
            ax.fill_between(
                vol_ann.index,
                0,
                vol_ann.max() * 1.05,
                where=mask.values,
                color=palette.get(int(r), "#1f77b4"),
                alpha=0.25,
                label=f"Régime {int(r)}",
            )
        ax.set_ylabel("Vol (%)")
        ax.set_title(f"Régimes détectés sur TEST (2020-2026) — {m}")
        ax.legend(loc="upper right", ncol=4, fontsize=8)
        ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "regime_timeline_test.png", dpi=150)
    plt.close(fig)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Formate un DataFrame en table Markdown sans dépendance externe (`tabulate`)."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [str(row[c]) for c in df.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_markdown_report(
    summary_df: pd.DataFrame, crisis_df: pd.DataFrame, order_df: pd.DataFrame, out_dir: Path
) -> None:
    """Génère un rapport Markdown synthétique d'interprétation des régimes."""
    lines = [
        "# Interprétation des régimes de marché",
        "",
        "Ce rapport synthétise les caractéristiques économiques (rendement moyen, volatilité,",
        "pente des taux, durée des épisodes et corrélations) des régimes détectés sans étiquettes",
        "par chaque famille de modèles : **GMM** et **HMM** (ré-estimés en walk-forward),",
        "**Clustering** (seuil de volatilité et K-means sur fenêtres glissantes) et **PELT** (`ruptures`).",
        "",
        "Les profils utilisent le régime connu à la clôture de t-1 et les données de t (rendement,",
        "volatilité, corrélations du lendemain de la détection), comme le backtest. Avec le régime du",
        "même jour, le rendement par régime serait mécanique.",
        "",
    ]

    # Critère BIC (GMM vs HMM)
    bic_blocks = []
    for name, path in [
        ("GMM", MODELS_DIR / "gmm" / "gmm_comparison.csv"),
        ("HMM", MODELS_DIR / "hmm" / "hmm_comparison.csv"),
    ]:
        if path.exists():
            bic_blocks.append((name, pd.read_csv(path)))
    if bic_blocks:
        lines.append("## 1. Nombre d'états : BIC (TRAIN) et log-vraisemblance (VALIDATION)")
        lines.append("")
        lines.append(
            "Le BIC décroît jusqu'à k = 6 : il ne discrimine pas (observations dépendantes, "
            "variables glissantes). La log-vraisemblance moyenne de la validation, hors "
            "échantillon, sert de second critère. Les modèles produits restent à 2-4 états."
        )
        lines.append("")
        for name, bdf in bic_blocks:
            lines.append(f"### {name}")
            lines.append("")
            lines.append(_df_to_markdown(bdf.round(2)))
            lines.append("")

    for split in ("validation", "test"):
        sub = summary_df[summary_df["split"] == split]
        if sub.empty:
            continue
        lines.append(f"## 2. Profils des régimes — {split.upper()}")
        lines.append("")
        cols = [
            "model",
            "regime",
            "share_pct",
            "avg_duration_days",
            "ann_mkt_rf_pct",
            "ann_vol_pct",
            "excess_sharpe",
            "mean_yield_slope",
            "corr_mkt_slope_chg",
            "corr_mkt_vol21d",
        ]
        lines.append(_df_to_markdown(sub[cols]))
        lines.append("")

    if not order_df.empty:
        lines.append("## 3. Ordre des régimes : la volatilité croît-elle avec le numéro ?")
        lines.append("")
        lines.append(
            "Les états sont triés à chaque estimation par volatilité réalisée sur le passé. "
            "Hors échantillon, l'ordre n'est pas garanti : les règles 100/50/0 % le supposent, "
            "la règle de ciblage de volatilité non."
        )
        lines.append("")
        lines.append(_df_to_markdown(order_df[order_df["split"] != "train"]))
        lines.append("")

    if not crisis_df.empty:
        lines.append("## 4. Cohérence avec les crises historiques connues")
        lines.append("")
        lines.append(_df_to_markdown(crisis_df))
        lines.append("")

    lines.extend(
        [
            "## 5. Lecture économique des régimes",
            "",
            "- **Régime 0 (Calme)** : volatilité faible, rendement excédentaire positif et ratio rendement/risque élevé, durée moyenne généralement longue pour les modèles à persistance (HMM, K-means, PELT).",
            "- **Régime intermédiaire (Stress / Transition)** : volatilité modérée à élevée, rendement comprimé ou incertain, souvent associé aux phases d'ajustement macroéconomique ou de retournement.",
            "- **Régime supérieur (`k-1`, Crise)** : forte volatilité réalisée le lendemain. Le rendement moyen y est très bruité et peut être positif (rebonds après les krachs) : c'est pourquoi une règle qui coupe les actions en crise coûte cher, alors qu'une règle qui réduit l'exposition en proportion de la volatilité attendue reste cohérente.",
        ]
    )

    (out_dir / "INTERPRETATION_REGIMES.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    crisis_rows = []
    feats_by_split: dict[str, pd.DataFrame] = {}
    models_by_split: dict[str, dict[str, pd.DataFrame]] = {split: {} for split in SPLITS}

    all_regimes = load_all_regimes()
    if not all_regimes:
        print("Aucun modèle trouvé à interpréter.")
        return

    for split in SPLITS:
        feats = pd.read_csv(
            DATA_DIR / f"{split}_features.csv", index_col=0, parse_dates=True
        )[FEATURES].sort_index()
        feats_by_split[split] = feats

        for tag, reg_all in all_regimes.items():
            reg_split = reg_all.reindex(feats.index).dropna()
            if reg_split.empty:
                continue
            models_by_split[split][tag] = reg_split
            # Régime connu à la clôture de t-1, aligné sur les données de t
            regime_prev = reg_all["regime"].shift(1).reindex(feats.index)

            all_rows.append(interpret_model_split(feats, regime_prev, tag, split))
            crisis_rows.extend(evaluate_crises(reg_split, tag, split))

            if split in ("validation", "test"):
                aligned = feats.join(regime_prev.rename("regime"), how="inner").dropna()
                for reg, grp in aligned.groupby("regime"):
                    corr = grp[FEATURES].corr().round(3)
                    corr.to_csv(REPORT_DIR / f"corr_{tag.lower()}_{split}_regime_{int(reg)}.csv")

    summary_df = pd.concat(all_rows, ignore_index=True)
    summary_df.to_csv(REPORT_DIR / "regime_interpretation_summary.csv", index=False)

    order_df = check_volatility_order(summary_df)
    order_df.to_csv(REPORT_DIR / "regime_order_check.csv", index=False)

    crisis_df = pd.DataFrame(crisis_rows)
    if not crisis_df.empty:
        crisis_df.to_csv(REPORT_DIR / "crisis_coherence_summary.csv", index=False)

    plot_profiles(summary_df, "validation", REPORT_DIR)
    plot_profiles(summary_df, "test", REPORT_DIR)
    plot_timeline(feats_by_split["test"], models_by_split["test"], REPORT_DIR)

    write_markdown_report(summary_df, crisis_df, order_df, REPORT_DIR)

    print("=== INTERPRÉTATION DES RÉGIMES (VALIDATION, régime t-1 -> données t) ===")
    val_sub = summary_df[summary_df["split"] == "validation"]
    print(
        val_sub[
            [
                "model",
                "regime",
                "share_pct",
                "avg_duration_days",
                "ann_mkt_rf_pct",
                "ann_vol_pct",
                "mean_yield_slope",
                "corr_mkt_vol21d",
            ]
        ].to_string(index=False)
    )

    print("\n=== ORDRE DES RÉGIMES (volatilité du lendemain croissante ?) ===")
    print(order_df[order_df["split"] != "train"].to_string(index=False))

    if not crisis_df.empty:
        print("\n=== COHÉRENCE AVEC LES CRISES (VALIDATION & TEST) ===")
        print(
            crisis_df[crisis_df["split"].isin(["validation", "test"])].to_string(index=False)
        )

    print(f"\nRapports, matrices de corrélation et graphiques sauvegardés dans : {REPORT_DIR}")


if __name__ == "__main__":
    main()
