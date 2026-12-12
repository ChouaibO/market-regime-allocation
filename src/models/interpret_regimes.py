"""Interprétation complète des régimes détectés :
  - Statistiques par régime (rendement moyen annualisé, volatilité, Sharpe,
    pente des taux moyenne, durée moyenne des épisodes).
  - Matrices de corrélations intra-régime.
  - Cohérence avec les crises historiques connues (2008, 2011, 2015-2016,
    T4 2018, COVID-19 2020, marché baissier 2022).
  - Graphiques et rapport Markdown générés dans `reports/regimes/`.

Usage :
    python src/models/interpret_regimes.py
"""

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.Common import ROOT, regime_durations

DATA_DIR = ROOT / "data" / "processed" / "gmm"
MODELS_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "regimes"

FEATURES = ["Mkt-RF", "SMB", "HML", "Yield_Slope", "Vol_21d"]

CRISIS_WINDOWS = {
    "train": [
        ("2008 GFC (sept.-déc.)", "2008-09-01", "2008-12-31"),
        ("2011 Dette/US (août-oct.)", "2011-08-01", "2011-10-31"),
    ],
    "validation": [
        ("2015-2016 Selloff", "2015-08-15", "2016-02-15"),
        ("T4 2018 Selloff", "2018-10-01", "2018-12-31"),
    ],
    "test": [
        ("2020 COVID Crash", "2020-02-20", "2020-04-30"),
        ("2022 Marché baissier", "2022-01-01", "2022-12-31"),
    ],
}


def load_model_regimes(split: str) -> dict[str, pd.DataFrame]:
    """Charge toutes les sorties de régimes disponibles pour `split`."""
    found: dict[str, pd.DataFrame] = {}
    for family in ("gmm", "hmm", "clustering", "pelt"):
        folder = MODELS_DIR / family
        if not folder.exists():
            continue
        for f in sorted(folder.glob(f"{split}_regimes_*.csv")):
            tag = f.stem.replace(f"{split}_regimes_", "").upper()
            found[tag] = pd.read_csv(f, index_col=0, parse_dates=True).sort_index()

    if split == "test":
        feat_scaled_path = DATA_DIR / "test_scaled.csv"
        if feat_scaled_path.exists():
            X_test = pd.read_csv(feat_scaled_path, index_col=0, parse_dates=True).sort_index()
            for k in (2, 3, 4):
                tag = f"GMM_{k}"
                model_path = MODELS_DIR / "gmm" / f"gmm_{k}_components.joblib"
                if tag not in found and model_path.exists():
                    gmm = joblib.load(model_path)
                    proba = gmm.predict_proba(X_test)
                    df_out = pd.DataFrame({"regime": gmm.predict(X_test)}, index=X_test.index)
                    for j in range(proba.shape[1]):
                        df_out[f"proba_{j}"] = proba[:, j]
                    found[tag] = df_out
    return found


def interpret_model_split(
    features_df: pd.DataFrame,
    regimes_df: pd.DataFrame,
    model_name: str,
    split_name: str,
) -> pd.DataFrame:
    """Calcule rendement, volatilité, Sharpe, durées et corrélations par régime."""
    aligned = features_df.join(regimes_df[["regime"]], how="inner").dropna()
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
                "corr_mkt_slope": round(float(grp["Mkt-RF"].corr(grp["Yield_Slope"])), 3),
                "corr_mkt_vol21d": round(float(grp["Mkt-RF"].corr(grp["Vol_21d"])), 3),
                "corr_mkt_smb": round(float(grp["Mkt-RF"].corr(grp["SMB"])), 3),
                "corr_mkt_hml": round(float(grp["Mkt-RF"].corr(grp["HML"])), 3),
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
    axes[0].set_title(f"Rendement excédentaire moyen par régime ({split.upper()})")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(idx, vol_vals, color=colors, alpha=0.85)
    axes[1].set_xticks(idx)
    axes[1].set_xticklabels(x_labels, fontsize=7.5, rotation=30, ha="right")
    axes[1].set_ylabel("Volatilité annualisée (%)")
    axes[1].set_title(f"Volatilité réalisée par régime ({split.upper()})")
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
    summary_df: pd.DataFrame, crisis_df: pd.DataFrame, out_dir: Path
) -> None:
    """Génère un rapport Markdown synthétique d'interprétation des régimes."""
    lines = [
        "# Interprétation des régimes de marché",
        "",
        "Ce rapport synthétise les caractéristiques économiques (rendement moyen, volatilité,",
        "pente des taux, durée des épisodes et corrélations) des régimes détectés sans étiquettes",
        "par chaque famille de modèles : **GMM**, **HMM** (filtrage walk-forward),",
        "**Clustering** (seuil de volatilité et K-means sur fenêtres glissantes) et **PELT** (`ruptures`).",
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
        lines.append("## 1. Sélection du nombre d'états (BIC sur TRAIN)")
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
            "corr_mkt_slope",
            "corr_mkt_vol21d",
        ]
        lines.append(_df_to_markdown(sub[cols]))
        lines.append("")

    if not crisis_df.empty:
        lines.append("## 3. Cohérence avec les crises historiques connues")
        lines.append("")
        lines.append(_df_to_markdown(crisis_df))
        lines.append("")

    lines.extend(
        [
            "## 4. Lecture économique des régimes",
            "",
            "- **Régime 0 (Calme)** : volatilité faible, rendement excédentaire positif et ratio rendement/risque élevé, durée moyenne généralement longue pour les modèles à persistance (HMM, K-means, PELT).",
            "- **Régime intermédiaire (Stress / Transition)** : volatilité modérée à élevée, rendement comprimé ou incertain, souvent associé aux phases d'ajustement macroéconomique ou de retournement.",
            "- **Régime supérieur (`k-1`, Crise)** : forte volatilité réalisée, rendements moyens négatifs ou très bruités, corrélation négative marquée entre rendement du marché (`Mkt-RF`) et volatilité (`Vol_21d`).",
        ]
    )

    (out_dir / "INTERPRETATION_REGIMES.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    crisis_rows = []
    feats_by_split: dict[str, pd.DataFrame] = {}
    models_by_split: dict[str, dict[str, pd.DataFrame]] = {}

    for split in ("train", "validation", "test"):
        feats = pd.read_csv(
            DATA_DIR / f"{split}_features.csv", index_col=0, parse_dates=True
        )[FEATURES].sort_index()
        feats_by_split[split] = feats
        models = load_model_regimes(split)
        models_by_split[split] = models

        for tag, reg_df in models.items():
            summary = interpret_model_split(feats, reg_df, tag, split)
            all_rows.append(summary)
            crisis_rows.extend(evaluate_crises(reg_df, tag, split))

            if split in ("validation", "test"):
                aligned = feats.join(reg_df[["regime"]], how="inner").dropna()
                for reg, grp in aligned.groupby("regime"):
                    corr = grp[FEATURES].corr().round(3)
                    corr.to_csv(REPORT_DIR / f"corr_{tag.lower()}_{split}_regime_{int(reg)}.csv")

    if not all_rows:
        print("Aucun modèle trouvé à interpréter.")
        return

    summary_df = pd.concat(all_rows, ignore_index=True)
    summary_df.to_csv(REPORT_DIR / "regime_interpretation_summary.csv", index=False)

    crisis_df = pd.DataFrame(crisis_rows)
    if not crisis_df.empty:
        crisis_df.to_csv(REPORT_DIR / "crisis_coherence_summary.csv", index=False)

    plot_profiles(summary_df, "validation", REPORT_DIR)
    plot_profiles(summary_df, "test", REPORT_DIR)
    if "test" in models_by_split:
        plot_timeline(feats_by_split["test"], models_by_split["test"], REPORT_DIR)

    write_markdown_report(summary_df, crisis_df, REPORT_DIR)

    print("=== INTERPRÉTATION DES RÉGIMES (VALIDATION) ===")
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
                "corr_mkt_slope",
            ]
        ].to_string(index=False)
    )

    if not crisis_df.empty:
        print("\n=== COHÉRENCE AVEC LES CRISES (VALIDATION & TEST) ===")
        print(
            crisis_df[crisis_df["split"].isin(["validation", "test"])].to_string(index=False)
        )

    print(f"\nRapports, matrices de corrélation et graphiques sauvegardés dans : {REPORT_DIR}")


if __name__ == "__main__":
    main()
