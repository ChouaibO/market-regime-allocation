"""Script d'exécution du backtest et de comparaison face au 60/40 statique.

Usage (depuis la racine du projet) :
    python src/backtest/run_backtest.py
    python src/backtest/run_backtest.py --split test --cost-bps 5
"""

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.backtest.engine import BacktestResult, run_backtest
from src.backtest.metrics import regime_breakdown, summarize_comparison
from src.backtest.strategies import (
    buy_and_hold_weights,
    causal_empirical_weights,
    static_60_40_weights,
    weights_from_fixed_allocation,
)

ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = ROOT / "data" / "processed" / "splits"
GMM_DATA_DIR = ROOT / "data" / "processed" / "gmm"
MODELS_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "backtest"


def load_returns(split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge les rendements du train et du split évalué (`validation` ou `test`)."""
    train_df = pd.read_csv(
        SPLITS_DIR / "train_raw.csv", index_col=0, parse_dates=True
    ).sort_index()
    eval_df = pd.read_csv(
        SPLITS_DIR / f"{split}_raw.csv", index_col=0, parse_dates=True
    ).sort_index()
    return train_df, eval_df


def _predict_gmm_on_split(split: str, k: int) -> pd.DataFrame | None:
    """Calcule les régimes GMM à la volée depuis le modèle figé sur train."""
    model_path = MODELS_DIR / "gmm" / f"gmm_{k}_components.joblib"
    feat_path = GMM_DATA_DIR / f"{split}_scaled.csv"
    if not model_path.exists() or not feat_path.exists():
        return None
    gmm = joblib.load(model_path)
    X = pd.read_csv(feat_path, index_col=0, parse_dates=True).sort_index()
    proba = gmm.predict_proba(X)
    out = pd.DataFrame({"regime": gmm.predict(X)}, index=X.index)
    for j in range(proba.shape[1]):
        out[f"proba_{j}"] = proba[:, j]
    return out


def discover_regime_predictions(
    split: str,
) -> dict[str, tuple[pd.DataFrame | None, pd.DataFrame, Path]]:
    """Découvre les fichiers de régimes disponibles pour le split demandé.

    Retourne un dictionnaire {nom_modele: (train_regimes_df, eval_regimes_df, dossier)}.
    """
    discovered: dict[str, tuple[pd.DataFrame | None, pd.DataFrame, Path]] = {}

    for model_family in ("gmm", "hmm", "clustering", "pelt"):
        folder = MODELS_DIR / model_family
        if not folder.exists():
            continue
        for eval_file in sorted(folder.glob(f"{split}_regimes_*.csv")):
            tag = eval_file.stem.replace(f"{split}_regimes_", "")
            eval_df = pd.read_csv(eval_file, index_col=0, parse_dates=True).sort_index()
            train_file = folder / f"train_regimes_{tag}.csv"
            train_df = (
                pd.read_csv(train_file, index_col=0, parse_dates=True).sort_index()
                if train_file.exists()
                else None
            )
            discovered[tag.upper()] = (train_df, eval_df, folder)

    # Si `test` est demandé et que les CSV GMM test n'ont pas été écrits par
    # gmm_model.py, on utilise directement les modèles GMM déjà ajustés sur train.
    if split == "test":
        gmm_folder = MODELS_DIR / "gmm"
        for k in (2, 3, 4):
            tag = f"GMM_{k}"
            if tag not in discovered:
                eval_df = _predict_gmm_on_split("test", k)
                if eval_df is not None:
                    train_file = gmm_folder / f"train_regimes_gmm_{k}.csv"
                    train_df = (
                        pd.read_csv(train_file, index_col=0, parse_dates=True).sort_index()
                        if train_file.exists()
                        else None
                    )
                    discovered[tag] = (train_df, eval_df, gmm_folder)

    return discovered


def _prepend_last_train_decision(
    train_weights: pd.Series | None, eval_weights: pd.Series
) -> pd.Series:
    """Ajoute la dernière décision du train (ou du bloc précédent) pour que le
    1er jour de l'évaluation dispose d'une allocation causale via shift(1)."""
    if train_weights is None or train_weights.empty:
        return eval_weights
    last_row = train_weights.iloc[[-1]]
    combined = pd.concat([last_row, eval_weights]).sort_index()
    return combined[~combined.index.duplicated(keep="last")]


def format_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """Met en forme le tableau comparatif pour l'affichage console."""
    cols = [
        "total_return",
        "cagr",
        "ann_vol",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "avg_equity_weight",
        "ann_turnover",
        "total_cost",
    ]
    present = [c for c in cols if c in df.columns]
    out = df[present].copy()
    for pct_col in ("total_return", "cagr", "ann_vol", "max_drawdown", "avg_equity_weight", "ann_turnover", "total_cost"):
        if pct_col in out.columns:
            out[pct_col] = (out[pct_col] * 100.0).round(2)
    for ratio_col in ("sharpe", "sortino", "calmar"):
        if ratio_col in out.columns:
            out[ratio_col] = out[ratio_col].round(3)
    out = out.rename(
        columns={
            "total_return": "Total Ret (%)",
            "cagr": "CAGR (%)",
            "ann_vol": "Vol Ann (%)",
            "sharpe": "Sharpe",
            "sortino": "Sortino",
            "max_drawdown": "Max DD (%)",
            "calmar": "Calmar",
            "avg_equity_weight": "Avg Eq (%)",
            "ann_turnover": "Turnover Ann (%)",
            "total_cost": "Costs (%)",
        }
    )
    return out


def _select_results_for_plot(results: list[BacktestResult]) -> list[BacktestResult]:
    """Sélectionne un sous-ensemble lisible (<= 10 courbes) si trop de stratégies."""
    if len(results) <= 10:
        return results
    benchmarks = [r for r in results if r.name.startswith("Benchmark")]
    strat = [r for r in results if not r.name.startswith("Benchmark")]
    # Garder en priorité la variante `(Proba Fixe)` de chaque famille + top Sharpe
    proba_only = [r for r in strat if "(Proba Fixe)" in r.name]
    if len(proba_only) <= 7:
        chosen = proba_only
    else:
        chosen = sorted(proba_only, key=lambda r: r.metrics.get("sharpe", -99), reverse=True)[:6]
    return chosen + benchmarks


def plot_backtest_results(
    results: list[BacktestResult], split: str, out_dir: Path
) -> None:
    """Génère les graphiques de valeur du portefeuille et de drawdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    to_plot = _select_results_for_plot(results)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for res in to_plot:
        lw = 2.2 if "60/40" in res.name else 1.5
        ls = "--" if ("60/40" in res.name or "100%" in res.name) else "-"
        ax.plot(res.equity_curve.index, res.equity_curve.values, label=res.name, linewidth=lw, linestyle=ls)
    ax.set_title(f"Croissance d'un portefeuille (base 1.0) - {split.upper()}")
    ax.set_ylabel("Valeur du portefeuille")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / f"equity_curves_{split}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for res in to_plot:
        lw = 2.2 if "60/40" in res.name else 1.4
        ls = "--" if ("60/40" in res.name or "100%" in res.name) else "-"
        ax.plot(res.drawdown.index, res.drawdown.values * 100.0, label=res.name, linewidth=lw, linestyle=ls)
    ax.set_title(f"Drawdown (%) - {split.upper()}")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / f"drawdowns_{split}.png", dpi=150)
    plt.close(fig)


def run_all(
    split: str = "validation",
    cost_bps: float = 5.0,
    rebalance_threshold: float = 0.0,
    save_plots: bool = True,
) -> pd.DataFrame:
    """Lance le backtest sur l'ensemble des modèles disponibles et compare au 60/40."""
    train_df, eval_df = load_returns(split)
    models = discover_regime_predictions(split)
    if not models:
        raise FileNotFoundError(
            f"Aucune prédiction de régime trouvée pour le split '{split}' dans {MODELS_DIR}."
        )

    # Si le split est `test`, l'historique passé disponible inclut aussi `validation`.
    if split == "test":
        val_raw = pd.read_csv(
            SPLITS_DIR / "validation_raw.csv", index_col=0, parse_dates=True
        ).sort_index()
        history_returns = pd.concat([train_df, val_raw]).sort_index()
    else:
        history_returns = train_df

    results: list[BacktestResult] = []
    common_dates: pd.DatetimeIndex | None = None

    for model_name, (train_reg, eval_reg, folder) in models.items():
        # 1) Allocation fixe pondérée par les probabilités filtrées / a posteriori
        w_soft = weights_from_fixed_allocation(eval_reg, use_proba=True)
        # 2) Allocation fixe discrète (régime majoritaire)
        w_hard = weights_from_fixed_allocation(eval_reg, use_proba=False)

        if train_reg is not None:
            if split == "test":
                # Inclure les régimes de validation dans l'historique causal si présents
                val_reg_file = folder / f"validation_regimes_{model_name.lower()}.csv"
                if val_reg_file.exists():
                    val_reg = pd.read_csv(val_reg_file, index_col=0, parse_dates=True).sort_index()
                    hist_reg = pd.concat([train_reg, val_reg]).sort_index()
                else:
                    hist_reg = train_reg
            else:
                hist_reg = train_reg

            w_soft_full = _prepend_last_train_decision(
                weights_from_fixed_allocation(hist_reg, use_proba=True), w_soft
            )
            w_hard_full = _prepend_last_train_decision(
                weights_from_fixed_allocation(hist_reg, use_proba=False), w_hard
            )
            eval_returns_with_prev = pd.concat([history_returns.iloc[[-1]], eval_df])
        else:
            hist_reg = None
            w_soft_full = w_soft
            w_hard_full = w_hard
            eval_returns_with_prev = eval_df

        res_soft = run_backtest(
            eval_returns_with_prev,
            w_soft_full,
            name=f"{model_name} (Proba Fixe)",
            cost_bps=cost_bps,
            rebalance_threshold=rebalance_threshold,
        )
        res_hard = run_backtest(
            eval_returns_with_prev,
            w_hard_full,
            name=f"{model_name} (Dur Fixe)",
            cost_bps=cost_bps,
            rebalance_threshold=rebalance_threshold,
        )
        results.extend([res_soft, res_hard])

        if common_dates is None:
            common_dates = res_soft.returns.index

        # 3) Allocation causale estimée sur le passé (Mean-Variance / Vol-Target)
        if hist_reg is not None:
            eval_reg_with_prev = pd.concat([hist_reg.iloc[[-1]], eval_reg]).sort_index()
            eval_reg_with_prev = eval_reg_with_prev[
                ~eval_reg_with_prev.index.duplicated(keep="last")
            ]
            w_mv_full = causal_empirical_weights(
                train_returns=history_returns,
                train_regimes=hist_reg,
                eval_returns=eval_returns_with_prev,
                eval_regimes=eval_reg_with_prev,
                method="mean_variance",
                risk_aversion=3.0,
                expanding=True,
                refit_every=21,
                use_proba=True,
            )
            res_mv = run_backtest(
                eval_returns_with_prev,
                w_mv_full,
                name=f"{model_name} (MV Causal)",
                cost_bps=cost_bps,
                rebalance_threshold=rebalance_threshold,
            )
            results.append(res_mv)

    # Benchmarks sur exactement les mêmes dates (via prepend d'un jour avant common_dates[0])
    assert common_dates is not None
    full_eval = pd.concat([history_returns.iloc[[-1]], eval_df]).sort_index()
    full_eval = full_eval[~full_eval.index.duplicated(keep="last")]
    start_pos = full_eval.index.get_loc(common_dates[0])
    bench_slice = full_eval.iloc[max(0, start_pos - 1) :]
    bench_slice = bench_slice.loc[: common_dates[-1]]

    res_60_40_m = run_backtest(
        bench_slice,
        static_60_40_weights(bench_slice.index, 0.60),
        name="Benchmark 60/40 (Mensuel)",
        cost_bps=cost_bps,
        rebalance_freq="monthly",
    )
    res_60_40_d = run_backtest(
        bench_slice,
        static_60_40_weights(bench_slice.index, 0.60),
        name="Benchmark 60/40 (Quotidien)",
        cost_bps=cost_bps,
        rebalance_freq="daily",
    )
    res_bh = run_backtest(
        bench_slice,
        buy_and_hold_weights(bench_slice.index),
        name="Benchmark 100% Actions",
        cost_bps=cost_bps,
        rebalance_freq="daily",
    )
    results.extend([res_60_40_m, res_60_40_d, res_bh])

    comparison = summarize_comparison(results)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(REPORT_DIR / f"comparison_{split}.csv")

    if save_plots:
        plot_backtest_results(results, split, REPORT_DIR)

    print(
        f"\n=== BACKTEST ({split.upper()} : {common_dates[0].date()} -> {common_dates[-1].date()}, "
        f"{len(common_dates)} jours, coût={cost_bps} bps) ==="
    )
    print(format_comparison_table(comparison).to_string())

    # Diagnostic par régime pour le premier modèle découvert
    first_name, (_, first_eval_reg, _) = next(iter(models.items()))
    active_reg = first_eval_reg["regime"].shift(1)
    bd = regime_breakdown(results[0].returns, results[0].rf, active_reg)
    if not bd.empty:
        print(f"\n--- Performance réalisée par régime actif ({first_name}, décalage t-1 -> t) ---")
        print(bd.round(4).to_string())

    print(f"\nRésultats sauvegardés dans : {REPORT_DIR}")
    return comparison


def parse_args():
    parser = argparse.ArgumentParser(description="Backtest d'allocation par régimes de marché.")
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
        help="Jeu d'évaluation (défaut : validation).",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=5.0,
        help="Coût de transaction en points de base par unité de turnover (défaut : 5.0).",
    )
    parser.add_argument(
        "--rebalance-threshold",
        type=float,
        default=0.0,
        help="Seuil minimal de variation de poids pour rebalancer (défaut : 0.0).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Désactive la génération des graphiques PNG.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all(
        split=args.split,
        cost_bps=args.cost_bps,
        rebalance_threshold=args.rebalance_threshold,
        save_plots=not args.no_plots,
    )
