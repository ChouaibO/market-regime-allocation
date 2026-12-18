"""Script d'exécution du backtest et de comparaison face au 60/40 statique.

Protocole (three-way holdout) :
  0. Les hyperparamètres des modèles (k, fenêtre, fréquence de ré-estimation,
     pénalité de PELT) sont choisis sur la validation par
     src/models/model_selection.py.
  1. `--split validation` : pour chaque modèle, les poids des règles fixes
     sont choisis dans une petite grille (Sharpe de validation) ; puis la
     meilleure stratégie parmi les modèles retenus (k choisi sur la
     validation) est figée dans `reports/backtest/selection.json`.
  2. `--split test` : à lancer une seule fois, après la validation. La
     stratégie figée est la comparaison principale ; les autres lignes sont
     exploratoires (comparaisons multiples, aucune conclusion à en tirer).

Le « 60/40 » est 60 % actions (marché, Mkt-RF + RF) et 40 % actif sans risque
(RF, bons du Trésor à 1 mois), pas des obligations. Son Sharpe est égal à
celui du 100 % actions : la comparaison utile se fait à volatilité égale.

Usage (depuis la racine du projet) :
    python src/backtest/run_backtest.py --split validation
    python src/backtest/run_backtest.py --split test
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.backtest.engine import BacktestResult, run_backtest
from src.backtest.metrics import (
    block_bootstrap_indices,
    regime_breakdown,
    sharpe_difference_ci,
    summarize_comparison,
)
from src.backtest.strategies import (
    buy_and_hold_weights,
    causal_empirical_weights,
    static_60_40_weights,
    weights_from_fixed_allocation,
)

ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = ROOT / "data" / "processed" / "splits"
MODELS_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "backtest"
SELECTION_FILE = REPORT_DIR / "selection.json"

BENCH_6040 = "Benchmark 60/40 actions/sans risque (Mensuel)"
BENCH_6040_DAILY = "Benchmark 60/40 actions/sans risque (Quotidien)"
BENCH_EQUITY = "Benchmark 100% Actions"

RULES = ("Proba Fixe", "Dur Fixe", "MV Causal", "Vol Cible")
MODEL_SELECTION_FILE = MODELS_DIR / "model_selection.json"

# Poids en actions par régime (0 = calme ... k-1 = crise) testés sur la validation
WEIGHT_GRID: dict[int, list[tuple[float, ...]]] = {
    2: [(1.0, 0.2), (1.0, 0.5), (1.0, 0.0)],
    3: [(1.0, 0.5, 0.0), (1.0, 0.7, 0.3), (1.0, 1.0, 0.3), (1.0, 0.8, 0.5)],
    4: [(1.0, 0.7, 0.3, 0.0), (1.0, 0.8, 0.6, 0.3), (1.0, 1.0, 0.6, 0.3)],
}
MAX_LAG = 2           # délais d'exécution évalués : 1 (référence) et 2 (robustesse)
BOOT_SAMPLES = 2000
BOOT_BLOCK = 21


def load_returns(split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Historique disponible avant le split évalué, et rendements du split."""
    train_df = pd.read_csv(SPLITS_DIR / "train_raw.csv", index_col=0, parse_dates=True).sort_index()
    eval_df = pd.read_csv(SPLITS_DIR / f"{split}_raw.csv", index_col=0, parse_dates=True).sort_index()
    if split == "test":
        val_df = pd.read_csv(SPLITS_DIR / "validation_raw.csv", index_col=0, parse_dates=True).sort_index()
        history = pd.concat([train_df, val_df]).sort_index()
    else:
        history = train_df
    return history, eval_df


def discover_regime_predictions(split: str) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """{MODELE: (régimes de l'historique, régimes du split évalué)}.

    L'historique est le train (et la validation si le split évalué est le test).
    """
    discovered: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    history_splits = ["train"] + (["validation"] if split == "test" else [])
    for family in ("gmm", "hmm", "clustering", "pelt", "anomaly"):
        folder = MODELS_DIR / family
        if not folder.exists():
            continue
        for eval_file in sorted(folder.glob(f"{split}_regimes_*.csv")):
            tag = eval_file.stem.replace(f"{split}_regimes_", "")
            hist_files = [folder / f"{s}_regimes_{tag}.csv" for s in history_splits]
            if not all(f.exists() for f in hist_files):
                print(f"Historique de régimes incomplet pour {tag} : modèle ignoré.")
                continue
            hist = pd.concat(
                [pd.read_csv(f, index_col=0, parse_dates=True) for f in hist_files]
            ).sort_index()
            eval_df = pd.read_csv(eval_file, index_col=0, parse_dates=True).sort_index()
            discovered[tag.upper()] = (hist, eval_df)
    return discovered


def target_volatility(train_returns: pd.DataFrame) -> float:
    """Volatilité cible : celle du 60/40 sur le TRAIN (figée, jamais le test)."""
    r = 0.6 * (train_returns["Mkt-RF"] + train_returns["RF"]) + 0.4 * train_returns["RF"]
    return float(r.std(ddof=1) * np.sqrt(252.0))


def build_decisions(
    hist_reg: pd.DataFrame,
    eval_reg: pd.DataFrame,
    history: pd.DataFrame,
    eval_df: pd.DataFrame,
    vol_target: float,
    fixed_weights: list[float] | None = None,
) -> dict[str, pd.Series]:
    """Poids actions décidés à chaque clôture, pour les `MAX_LAG` dernières
    dates de l'historique puis toutes les dates du split évalué."""
    ext_reg = extended_regimes(hist_reg, eval_reg)
    ext_returns = pd.concat([history.iloc[-MAX_LAG:], eval_df]).sort_index()

    decisions = {
        "Proba Fixe": weights_from_fixed_allocation(ext_reg, fixed_weights, use_proba=True),
        "Dur Fixe": weights_from_fixed_allocation(ext_reg, fixed_weights, use_proba=False),
    }
    common = dict(
        train_returns=history,
        train_regimes=hist_reg,
        eval_returns=ext_returns,
        eval_regimes=ext_reg,
        expanding=True,
        refit_every=21,
        use_proba=True,
    )
    decisions["MV Causal"] = causal_empirical_weights(method="mean_variance", risk_aversion=3.0, **common)
    decisions["Vol Cible"] = causal_empirical_weights(method="vol_target", vol_target=vol_target, **common)
    return decisions


def extended_regimes(hist_reg: pd.DataFrame, eval_reg: pd.DataFrame) -> pd.DataFrame:
    ext = pd.concat([hist_reg.iloc[-MAX_LAG:], eval_reg]).sort_index()
    return ext[~ext.index.duplicated(keep="last")]


def choose_fixed_weights(
    hist_reg: pd.DataFrame,
    eval_reg: pd.DataFrame,
    history: pd.DataFrame,
    eval_df: pd.DataFrame,
    cost_bps: float,
    rebalance_threshold: float = 0.0,
) -> tuple[float, ...] | None:
    """Vecteur de poids de la grille au meilleur Sharpe (règle Proba Fixe).
    À n'appeler que sur la validation."""
    k = eval_reg.filter(like="proba_").shape[1]
    if k not in WEIGHT_GRID:
        return None
    ext_reg = extended_regimes(hist_reg, eval_reg)
    best, best_sharpe = None, -np.inf
    for vec in WEIGHT_GRID[k]:
        w = weights_from_fixed_allocation(ext_reg, list(vec), use_proba=True)
        sharpe = backtest_decisions(w, history, eval_df, "grille", cost_bps, rebalance_threshold).metrics["sharpe"]
        if sharpe > best_sharpe:
            best, best_sharpe = vec, sharpe
    return best


def selected_model_names() -> set[str] | None:
    """Modèles dont le k a été choisi sur la validation, plus les baselines
    sans k à choisir (seuil de volatilité, PELT, anomalies)."""
    if not MODEL_SELECTION_FILE.exists():
        return None
    chosen = json.loads(MODEL_SELECTION_FILE.read_text(encoding="utf-8"))
    names = {f"{fam}_{chosen[fam]['k']}" for fam in ("GMM", "HMM", "KMEANS") if fam in chosen}
    return names | {"VOLTHRESH_3", "PELT_3", "ANOMALY_2"}


def backtest_decisions(
    decisions: pd.Series,
    history: pd.DataFrame,
    eval_df: pd.DataFrame,
    name: str,
    cost_bps: float,
    rebalance_threshold: float,
    lag: int = 1,
    rebalance_freq: str = "daily",
) -> BacktestResult:
    """Backtest sur exactement les dates du split : `lag` décisions de
    l'historique précèdent le premier jour évalué."""
    returns = pd.concat([history.iloc[-lag:], eval_df]).sort_index()
    w = decisions.reindex(returns.index)
    res = run_backtest(
        returns,
        w,
        name=name,
        cost_bps=cost_bps,
        rebalance_threshold=rebalance_threshold,
        rebalance_freq=rebalance_freq,
        execution_lag=lag,
    )
    if res.returns.index[0] != eval_df.index[0] or res.returns.index[-1] != eval_df.index[-1]:
        raise ValueError(f"{name} : période du backtest différente du split évalué.")
    return res


def add_robustness_columns(
    comparison: pd.DataFrame,
    results: list[BacktestResult],
    lag2: dict[str, BacktestResult],
    history: pd.DataFrame,
    eval_df: pd.DataFrame,
    cost_bps: float,
) -> pd.DataFrame:
    """Ajoute : écart de Sharpe au 60/40 avec intervalle bootstrap, CAGR des
    portefeuilles statiques à volatilité et à exposition égales, et
    performance avec un jour d'exécution en plus."""
    by_name = {r.name: r for r in results}
    bench = by_name[BENCH_6040]
    equity_vol = by_name[BENCH_EQUITY].metrics["ann_vol"]
    indices = block_bootstrap_indices(len(bench.excess_returns), BOOT_SAMPLES, BOOT_BLOCK)

    static_cache: dict[float, float] = {}

    def static_cagr(weight: float) -> float:
        w = round(float(np.clip(weight, 0.0, 1.0)), 4)
        if w not in static_cache:
            res = backtest_decisions(
                static_60_40_weights(pd.concat([history.iloc[-1:], eval_df]).index, w),
                history, eval_df, "statique", cost_bps, 0.0,
            )
            static_cache[w] = res.metrics["cagr"]
        return static_cache[w]

    extra = []
    for res in results:
        row = {"strategy": res.name}
        row.update(sharpe_difference_ci(res.excess_returns, bench.excess_returns, indices))
        w_vol = res.metrics["ann_vol"] / equity_vol if equity_vol > 0 else np.nan
        row["static_same_vol_weight"] = w_vol
        row["cagr_static_same_vol"] = static_cagr(w_vol)
        row["excess_cagr_vs_same_vol"] = res.metrics["cagr"] - row["cagr_static_same_vol"]
        row["cagr_static_same_exposure"] = static_cagr(res.metrics["avg_equity_weight"])
        if res.name in lag2:
            row["sharpe_lag2"] = lag2[res.name].metrics["sharpe"]
            row["cagr_lag2"] = lag2[res.name].metrics["cagr"]
        extra.append(row)
    return comparison.join(pd.DataFrame(extra).set_index("strategy"))


def format_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """Met en forme le tableau comparatif pour l'affichage console."""
    out = pd.DataFrame(index=df.index)
    out["CAGR (%)"] = (df["cagr"] * 100).round(2)
    out["Vol (%)"] = (df["ann_vol"] * 100).round(2)
    out["Sharpe"] = df["sharpe"].round(3)
    out["dSharpe vs 60/40 [IC 95 %]"] = [
        f"{d:+.2f} [{lo:+.2f} ; {hi:+.2f}]"
        for d, lo, hi in zip(df["sharpe_diff"], df["sharpe_diff_ci_low"], df["sharpe_diff_ci_high"])
    ]
    out["Max DD (%)"] = (df["max_drawdown"] * 100).round(2)
    out["Expo (%)"] = (df["avg_equity_weight"] * 100).round(1)
    out["CAGR - statique même vol (pts)"] = (df["excess_cagr_vs_same_vol"] * 100).round(2)
    out["Sharpe lag 2"] = df["sharpe_lag2"].round(3)
    out["Turnover (%/an)"] = (df["ann_turnover"] * 100).round(0)
    out["Coûts (%)"] = (df["total_cost"] * 100).round(2)
    return out


def plot_backtest_results(
    results: list[BacktestResult], split: str, out_dir: Path, highlight: str | None
) -> None:
    """Courbes de richesse et de drawdown : règle Vol Cible des modèles à
    3 régimes, stratégie retenue et benchmarks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    to_plot = [r for r in results if r.name.endswith("_3 (Vol Cible)")]
    if highlight and highlight not in {r.name for r in to_plot}:
        to_plot += [r for r in results if r.name == highlight]
    to_plot += [r for r in results if r.name in (BENCH_6040, BENCH_EQUITY)]

    for kind, ylabel in (("equity", "Valeur du portefeuille"), ("drawdown", "Drawdown (%)")):
        fig, ax = plt.subplots(figsize=(11, 5.5 if kind == "equity" else 4.5))
        for res in to_plot:
            series = res.equity_curve if kind == "equity" else res.drawdown * 100.0
            is_bench = res.name.startswith("Benchmark")
            lw = 2.4 if res.name == highlight else (2.0 if is_bench else 1.3)
            ax.plot(series.index, series.values, label=res.name, linewidth=lw,
                    linestyle="--" if is_bench else "-")
        title = "Croissance d'un portefeuille (base 1.0)" if kind == "equity" else "Drawdown (%)"
        ax.set_title(f"{title} - {split.upper()}")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        name = "equity_curves" if kind == "equity" else "drawdowns"
        fig.savefig(out_dir / f"{name}_{split}.png", dpi=150)
        plt.close(fig)


def save_selection(
    comparison: pd.DataFrame,
    eval_df: pd.DataFrame,
    fixed_weights: dict[str, tuple[float, ...] | None],
    models: set[str] | None,
) -> str:
    """Fige la stratégie de meilleur Sharpe sur la validation, parmi les
    modèles retenus, ainsi que les poids des règles fixes de chaque modèle."""
    candidates = comparison[~comparison.index.str.startswith("Benchmark")]
    if models is not None:
        candidates = candidates[[n.rsplit(" (", 1)[0] in models for n in candidates.index]]
    best = str(candidates["sharpe"].idxmax())
    selection = {
        "strategy": best,
        "criterion": "Sharpe maximal sur la validation, parmi les stratégies des modèles retenus",
        "candidate_models": sorted(models) if models is not None else "tous",
        "fixed_weights": {m: list(v) if v is not None else None for m, v in fixed_weights.items()},
        "n_candidates": int(len(candidates)),
        "validation_period": [str(eval_df.index[0].date()), str(eval_df.index[-1].date())],
        "validation_sharpe": round(float(candidates.loc[best, "sharpe"]), 4),
        "validation_sharpe_diff_vs_60_40": round(float(candidates.loc[best, "sharpe_diff"]), 4),
        "frozen_on": str(date.today()),
    }
    SELECTION_FILE.write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")
    return best


def load_selection() -> dict | None:
    if not SELECTION_FILE.exists():
        return None
    return json.loads(SELECTION_FILE.read_text(encoding="utf-8"))


def run_all(
    split: str = "validation",
    cost_bps: float = 5.0,
    rebalance_threshold: float = 0.0,
    save_plots: bool = True,
) -> pd.DataFrame:
    """Lance le backtest sur l'ensemble des modèles disponibles et compare au 60/40."""
    history, eval_df = load_returns(split)
    train_df = pd.read_csv(SPLITS_DIR / "train_raw.csv", index_col=0, parse_dates=True).sort_index()
    models = discover_regime_predictions(split)
    if not models:
        raise FileNotFoundError(f"Aucune prédiction de régime trouvée pour '{split}' dans {MODELS_DIR}.")

    vol_target = target_volatility(train_df)

    results: list[BacktestResult] = []
    lag2: dict[str, BacktestResult] = {}
    decision_table: dict[str, pd.Series] = {}
    frozen = load_selection() if split == "test" else None
    fixed_weights: dict[str, tuple[float, ...] | None] = {}

    for model_name, (hist_reg, eval_reg) in models.items():
        if split == "validation":
            fixed_weights[model_name] = choose_fixed_weights(
                hist_reg, eval_reg, history, eval_df, cost_bps, rebalance_threshold
            )
        elif frozen is not None:
            fixed_weights[model_name] = frozen.get("fixed_weights", {}).get(model_name)
        else:
            fixed_weights[model_name] = None
        vec = fixed_weights[model_name]
        decisions = build_decisions(
            hist_reg, eval_reg, history, eval_df, vol_target, list(vec) if vec is not None else None
        )
        for rule in RULES:
            name = f"{model_name} ({rule})"
            w = decisions[rule]
            results.append(backtest_decisions(w, history, eval_df, name, cost_bps, rebalance_threshold, lag=1))
            lag2[name] = backtest_decisions(w, history, eval_df, name, cost_bps, rebalance_threshold, lag=2)
            decision_table[name] = w.reindex(eval_df.index)

    bench_index = pd.concat([history.iloc[-1:], eval_df]).index
    for name, weight, freq in (
        (BENCH_6040, 0.60, "monthly"),
        (BENCH_6040_DAILY, 0.60, "daily"),
        (BENCH_EQUITY, 1.0, "daily"),
    ):
        w = static_60_40_weights(bench_index, weight)
        results.append(backtest_decisions(w, history, eval_df, name, cost_bps, 0.0, lag=1, rebalance_freq=freq))

    comparison = summarize_comparison(results)
    comparison = add_robustness_columns(comparison, results, lag2, history, eval_df, cost_bps)
    comparison["fixed_weights"] = [
        "/".join(f"{w:.0%}" for w in fixed_weights[n.rsplit(" (", 1)[0]])
        if n.rsplit(" (", 1)[0] in fixed_weights and fixed_weights[n.rsplit(" (", 1)[0]] is not None
        and ("Fixe" in n) else ""
        for n in comparison.index
    ]

    if split == "validation":
        primary = save_selection(comparison, eval_df, fixed_weights, selected_model_names())
        selection_note = f"Stratégie figée pour le test (meilleur Sharpe en validation) : {primary}"
    else:
        primary = frozen["strategy"] if frozen else None
        if primary is None:
            selection_note = "Aucune sélection figée : lancez d'abord --split validation."
        elif primary not in comparison.index:
            selection_note = f"Stratégie figée introuvable dans ce split : {primary}"
            primary = None
        else:
            selection_note = f"Comparaison principale (stratégie figée sur la validation) : {primary}"

    comparison.insert(
        0,
        "role",
        [
            "benchmark" if n.startswith("Benchmark") else ("principale" if n == primary else "exploratoire")
            for n in comparison.index
        ],
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(REPORT_DIR / f"comparison_{split}.csv")
    pd.DataFrame(decision_table).round(4).to_csv(REPORT_DIR / f"weights_{split}.csv")

    if save_plots:
        plot_backtest_results(results, split, REPORT_DIR, primary)

    print(
        f"\n=== BACKTEST ({split.upper()} : {eval_df.index[0].date()} -> {eval_df.index[-1].date()}, "
        f"{len(eval_df)} jours, coût={cost_bps} bps, volatilité cible={vol_target:.2%}) ==="
    )
    print("60/40 = 60 % actions + 40 % actif sans risque (RF), pas d'obligations.")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(format_comparison_table(comparison).to_string())

    print(f"\n{selection_note}")
    if primary is not None:
        row = comparison.loc[primary]
        print(
            f"  Sharpe {row['sharpe']:.3f} contre {comparison.loc[BENCH_6040, 'sharpe']:.3f} (60/40) ; "
            f"écart {row['sharpe_diff']:+.2f}, IC 95 % [{row['sharpe_diff_ci_low']:+.2f} ; {row['sharpe_diff_ci_high']:+.2f}] "
            f"(bootstrap par blocs de {BOOT_BLOCK} j, {BOOT_SAMPLES} tirages)"
        )
        model_name = primary.rsplit(" (", 1)[0]
        res_primary = next(r for r in results if r.name == primary)
        active = models[model_name][1]["regime"].shift(1)
        bd = regime_breakdown(res_primary.returns, res_primary.rf, active)
        if not bd.empty:
            print(f"\n--- {primary} : performance réalisée par régime actif (t-1 -> t) ---")
            print(bd.round(4).to_string())
    if split == "test":
        print("Les autres stratégies sont exploratoires : avec ~40 comparaisons, "
              "un écart isolé n'est pas une preuve.")

    print(f"\nRésultats sauvegardés dans : {REPORT_DIR}")
    return comparison


def parse_args():
    parser = argparse.ArgumentParser(description="Backtest d'allocation par régimes de marché.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation",
                        help="Jeu d'évaluation (défaut : validation).")
    parser.add_argument("--cost-bps", type=float, default=5.0,
                        help="Coût de transaction en points de base par unité de turnover (défaut : 5.0).")
    parser.add_argument("--rebalance-threshold", type=float, default=0.0,
                        help="Seuil minimal de variation de poids pour rebalancer (défaut : 0.0).")
    parser.add_argument("--no-plots", action="store_true", help="Désactive les graphiques PNG.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all(
        split=args.split,
        cost_bps=args.cost_bps,
        rebalance_threshold=args.rebalance_threshold,
        save_plots=not args.no_plots,
    )
