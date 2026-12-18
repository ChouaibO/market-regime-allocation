"""Évaluation complète des modèles de régimes (après les modèles et le backtest).

1. Métriques internes (silhouette, Davies–Bouldin, Calinski–Harabasz,
   inertie) des régimes walk-forward de K-means, GMM et HMM, validation et test.
2. Détection des crises : précision, rappel, F1 et AUC face aux fenêtres de
   crise connues (score = proba du régime le plus volatil), sur données
   réelles et synthétiques.
3. Prévision de la variance du lendemain (MSE, MAE, QLIKE) et test de
   Diebold–Mariano contre la variance glissante sur 21 jours.
4. ACP des 25 portefeuilles Fama–French (KMO, Bartlett, part du premier
   facteur sur fenêtre glissante comme indicateur de stress) et
   multicolinéarité des variables des modèles (VIF, conditionnement, KMO).
5. ANOVA (classique et de Welch), Kruskal–Wallis, Levene et post-hoc
   (Tukey HSD, Mann–Whitney avec correction de Holm) par régime.
6. Interprétabilité : régression logistique softmax qui prédit le régime à
   partir des variables (odds-ratios, cours p. 143) et importance par
   permutation. Elle explique les régimes, elle ne les détecte pas.

Sorties : reports/evaluation/ (CSV, PNG et EVALUATION.md).
Usage : python src/evaluation/evaluate_models.py
"""
import json
import subprocess
import sys
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.outliers_influence import variance_inflation_factor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.features import GMM_FEATURES, HMM_FEATURES
from src.evaluation.cluster_metrics import internal_metrics
from src.evaluation.crisis import (
    CRISIS_WINDOWS,
    best_f1_threshold,
    classification_scores,
    crisis_labels,
    roc_points,
)
from src.evaluation.forecast import (
    diebold_mariano,
    forecast_losses,
    realized_target,
    regime_variance_forecast,
    rolling_variance_forecast,
)
from src.models.anomaly import GaussianAnomalyDetector
from src.models.Clustering import kmeans_regimes, rolling_features, volatility_threshold
from src.models.clustering_real import COLUMNS as KMEANS_COLUMNS
from src.models.Common import ROOT, chronological_split, load_synthetic, to_regime_frame
from src.models.gmm_model import fit_sorted_gmm
from src.models.interpret_regimes import load_all_regimes
from src.models.pelt_model import causal_pelt_segment_volatility, classify_segment_volatilities

DATA_DIR = ROOT / "data" / "processed" / "gmm"
SPLITS_DIR = ROOT / "data" / "processed" / "splits"
OUT = ROOT / "reports" / "evaluation"
SPLITS = ("train", "validation", "test")
EVAL_SPLITS = ("validation", "test")
PORTFOLIOS_SLICE = slice("SMALL LoBM", "BIG HiBM")
PC1_WINDOW = 63
OLD_COMMIT = "6b4f696"  # avant les corrections (Yield_Slope en niveau)
INTERP_FEATURES = ["Mkt-RF", "SMB", "HML", "Vol_21d", "Slope_Chg_21d",
                   "Mkt-RF_21d", "SMB_21d", "HML_21d", "Yield_Slope"]


# ------------------------------------------------------------------
# Données
# ------------------------------------------------------------------
def load_inputs():
    feats = {s: pd.read_csv(DATA_DIR / f"{s}_features.csv", index_col=0, parse_dates=True).sort_index()
             for s in SPLITS}
    raw = {s: pd.read_csv(SPLITS_DIR / f"{s}_raw.csv", index_col=0, parse_dates=True).sort_index()
           for s in SPLITS}
    full_raw = pd.concat(raw.values()).sort_index()
    return feats, raw, full_raw


def split_of(index: pd.DatetimeIndex, feats: dict) -> dict[str, pd.DatetimeIndex]:
    return {s: index.intersection(feats[s].index) for s in SPLITS}


def n_states(frame: pd.DataFrame) -> int:
    return frame.filter(like="proba_").shape[1]


# ------------------------------------------------------------------
# 1. Métriques internes des régimes walk-forward
# ------------------------------------------------------------------
def cluster_metrics_walkforward(regimes, feats, full_raw) -> pd.DataFrame:
    full_raw = full_raw.copy()
    full_raw["Slope_Chg_1d"] = full_raw["Yield_Slope"].diff()
    km_feats = rolling_features(full_raw, KMEANS_COLUMNS, window=21)
    spaces = {
        "KMEANS": km_feats,
        "GMM": pd.concat(feats.values())[GMM_FEATURES],
        "HMM": pd.concat(feats.values())[HMM_FEATURES],
    }
    rows = []
    for fam, X in spaces.items():
        train_idx = X.index.intersection(feats["train"].index)
        scaler = StandardScaler().fit(X.loc[train_idx])
        for k in (2, 3, 4):
            tag = f"{fam}_{k}"
            if tag not in regimes:
                continue
            for split in EVAL_SPLITS:
                idx = X.index.intersection(feats[split].index).intersection(regimes[tag].index)
                Z = scaler.transform(X.loc[idx])
                rows.append({"family": fam, "k": k, "split": split,
                             **internal_metrics(Z, regimes[tag].loc[idx, "regime"].to_numpy())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# 2. Crises : précision, rappel, F1, AUC
# ------------------------------------------------------------------
def rolling_pc1_share(returns: pd.DataFrame, window: int = PC1_WINDOW) -> pd.Series:
    """Part de variance du premier facteur (ACP sur corrélations), fenêtre arrière."""
    values = returns.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    for t in range(window - 1, len(values)):
        corr = np.corrcoef(values[t - window + 1 : t + 1], rowvar=False)
        eig = np.linalg.eigvalsh(corr)
        out[t] = eig[-1] / eig.sum()
    return pd.Series(out, index=returns.index, name="pc1_share")


def crisis_metrics_real(regimes, feats, scores_extra) -> tuple[pd.DataFrame, dict]:
    """Chaque modèle : score = proba du régime le plus volatil, décision = argmax.
    Scores continus supplémentaires (sans régime) : seuil choisi sur la validation."""
    rows, rocs = [], {}
    for tag, frame in regimes.items():
        k = n_states(frame)
        for split in EVAL_SPLITS:
            sub = frame.loc[frame.index.intersection(feats[split].index)]
            y = crisis_labels(sub.index, split)
            score = sub[f"proba_{k - 1}"]
            if tag == "ANOMALY_2":
                score = scores_extra["anomaly_neg_log_density"].reindex(sub.index)
            pred = (sub["regime"] == k - 1).astype(int)
            score_type = "continu" if tag == "ANOMALY_2" else (
                "binaire" if score.dropna().isin([0.0, 1.0]).all() else "probabilité")
            rows.append({"model": tag, "split": split, "score_type": score_type,
                         **classification_scores(y, score, pred)})
            if split == "test":
                rocs[tag] = roc_points(y, score)
    for name, score in scores_extra.items():
        if name == "anomaly_neg_log_density":
            continue
        val_idx = feats["validation"].index
        thr, _ = best_f1_threshold(crisis_labels(val_idx, "validation"), score.reindex(val_idx))
        for split in EVAL_SPLITS:
            idx = feats[split].index
            s = score.reindex(idx)
            y = crisis_labels(idx, split)
            rows.append({"model": f"score : {name}", "split": split, "score_type": "continu",
                         **classification_scores(y, s, (s >= thr).astype(int))})
            if split == "test":
                rocs[f"score : {name}"] = roc_points(y, s)
    return pd.DataFrame(rows), rocs


def crisis_metrics_synthetic() -> pd.DataFrame:
    """Régime « crise » (vrai régime 2) seul, sur le test synthétique."""
    df = load_synthetic()
    train, test = chronological_split(df)
    cols = ["Market_Return", "Volatility_Factor"]
    y_test = (test["True_Regime"] == 2).astype(int)
    rows = []

    def add(name, score, pred):
        rows.append({"model": name, **classification_scores(y_test, score, pred.astype(int))})

    hmm_path = ROOT / "models" / "hmm" / "hmm_3_walkforward_synthetic.csv"
    if hmm_path.exists():
        hmm = pd.read_csv(hmm_path, index_col=0, parse_dates=True).reindex(test.index)
        add("HMM_3 (filtrage walk-forward)", hmm["proba_2"], hmm["regime"] == 2)

    scaler, gmm = fit_sorted_gmm(train[cols], train["Market_Return"].to_numpy(), 3)
    proba = gmm.predict_proba(scaler.transform(test[cols]))
    add("GMM_3 (estimé sur le train)", pd.Series(proba[:, 2], index=test.index),
        pd.Series(proba.argmax(axis=1) == 2, index=test.index))

    rf = rolling_features(df, cols, 21)
    rf_train, rf_test = rf[rf.index < test.index[0]], rf[rf.index >= test.index[0]]
    thr = volatility_threshold(rf_train["Market_Return_std"], rf_test["Market_Return_std"], 3)
    add("Seuil de volatilité", rf_test["Market_Return_std"].reindex(test.index),
        (thr["regime"] == 2).reindex(test.index).fillna(False))
    km = kmeans_regimes(rf_train, rf_test, "Market_Return_std", 3)
    add("K-means fenêtres", (km["regime"] == 2).astype(float).reindex(test.index),
        (km["regime"] == 2).reindex(test.index).fillna(False))

    Z = StandardScaler().fit(train[cols]).transform(df[cols])
    seg_vol, _ = causal_pelt_segment_volatility(Z, df["Market_Return"].to_numpy(), window=252,
                                                pen=1.5, min_size=15, jump=5, step=5)
    labels = classify_segment_volatilities(seg_vol[: len(train)], seg_vol, 3)[len(train):]
    add("PELT", pd.Series(seg_vol[len(train):], index=test.index),
        pd.Series(labels == 2, index=test.index))

    det = GaussianAnomalyDetector().fit(train[cols])
    neg_logp_train = -det.log_density(train[cols])
    thr_a, _ = best_f1_threshold((train["True_Regime"] == 2).astype(int), neg_logp_train)
    neg_logp = -det.log_density(test[cols])
    add("Anomalies gaussiennes (seuil choisi sur le train)", neg_logp, neg_logp >= thr_a)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# 3. Prévision de variance et Diebold–Mariano
# ------------------------------------------------------------------
def variance_forecast_tests(regimes, feats, excess) -> tuple[pd.DataFrame, pd.DataFrame]:
    target = realized_target(excess)
    bench = rolling_variance_forecast(excess)
    loss_rows, dm_rows = [], []
    for split in EVAL_SPLITS:
        idx = feats[split].index
        bench_losses = forecast_losses(target.reindex(idx), bench.reindex(idx))
        loss_rows.append({"model": "Variance glissante 21 j (référence)", "split": split,
                          **bench_losses.mean().to_dict()})
        before = [s for s in SPLITS if s != split and SPLITS.index(s) < SPLITS.index(split)]
        for tag, frame in regimes.items():
            hist = frame.loc[frame.index.intersection(pd.concat([feats[s] for s in before]).index)]
            ev = frame.loc[frame.index.intersection(idx)]
            fc = regime_variance_forecast(hist, ev, excess)
            losses = forecast_losses(target.reindex(ev.index), fc)
            loss_rows.append({"model": tag, "split": split, **losses.mean().to_dict()})
            common = losses.index.intersection(bench_losses.index)
            for loss in ("MSE", "MAE", "QLIKE"):
                res = diebold_mariano(losses.loc[common, loss], bench_losses.loc[common, loss])
                dm_rows.append({"model": tag, "split": split, "loss": loss, **res})
    return pd.DataFrame(loss_rows), pd.DataFrame(dm_rows)


# ------------------------------------------------------------------
# 4. ACP des portefeuilles et multicolinéarité
# ------------------------------------------------------------------
def kmo_bartlett(X: pd.DataFrame) -> dict[str, float]:
    """KMO (cours p. 250) et test de sphéricité de Bartlett (p. 251)."""
    R = np.corrcoef(X.to_numpy(dtype=float), rowvar=False)
    n, p = X.shape
    inv = np.linalg.inv(R)
    d = np.sqrt(np.outer(np.diag(inv), np.diag(inv)))
    partial = -inv / d
    off = ~np.eye(p, dtype=bool)
    r2, a2 = (R[off] ** 2).sum(), (partial[off] ** 2).sum()
    sign, logdet = np.linalg.slogdet(R)
    chi2 = -(n - 1 - (2 * p + 5) / 6.0) * logdet
    dof = p * (p - 1) / 2
    return {"KMO": float(r2 / (r2 + a2)), "bartlett_chi2": float(chi2), "bartlett_df": float(dof),
            "bartlett_p_value": float(stats.chi2.sf(chi2, dof))}


def pca_portfolios(raw: dict, full_raw: pd.DataFrame):
    ports = full_raw.loc[:, PORTFOLIOS_SLICE]
    train_ports = raw["train"].loc[:, PORTFOLIOS_SLICE]
    adequacy = {"variables": "25 portefeuilles Fama–French (train)", **kmo_bartlett(train_ports)}
    eig = np.linalg.eigvalsh(np.corrcoef(train_ports.to_numpy(), rowvar=False))[::-1]
    explained = pd.DataFrame({"composante": [f"CP{i + 1}" for i in range(len(eig))],
                              "valeur_propre": eig, "part_variance": eig / eig.sum(),
                              "part_cumulee": np.cumsum(eig) / eig.sum()})
    return adequacy, explained, rolling_pc1_share(ports)


def multicollinearity(feats: dict, full_raw: pd.DataFrame) -> pd.DataFrame:
    full_raw = full_raw.copy()
    full_raw["Slope_Chg_1d"] = full_raw["Yield_Slope"].diff()
    km_feats = rolling_features(full_raw, KMEANS_COLUMNS, window=21)
    sets = {"HMM / PELT": feats["train"][HMM_FEATURES], "GMM": feats["train"][GMM_FEATURES],
            "K-means": km_feats.loc[km_feats.index.intersection(feats["train"].index)]}
    rows = []
    for name, X in sets.items():
        Z = StandardScaler().fit_transform(X)
        Zc = np.column_stack([np.ones(len(Z)), Z])
        vifs = {col: variance_inflation_factor(Zc, i + 1) for i, col in enumerate(X.columns)}
        R = np.corrcoef(Z, rowvar=False)
        eig = np.linalg.eigvalsh(R)
        off = R[~np.eye(len(R), dtype=bool)]
        rows.append({"variables": name, "VIF_max": max(vifs.values()),
                     "VIF_par_variable": "; ".join(f"{c}={v:.2f}" for c, v in vifs.items()),
                     "corr_abs_max": float(np.abs(off).max()),
                     "conditionnement": float(np.sqrt(eig.max() / eig.min())),
                     "KMO": kmo_bartlett(X)["KMO"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# 5. ANOVA, Kruskal–Wallis et post-hoc
# ------------------------------------------------------------------
HAC_LAGS = 21  # un mois de bourse : la volatilité est persistante


def hac_regime_test(y: pd.Series, regime: pd.Series, maxlags: int = HAC_LAGS) -> float:
    """p-value du test de Wald « toutes les indicatrices de régime sont
    nulles » dans y = a + Σ b_j 1{régime = j} + e, avec une variance de
    Newey–West. Contrairement à l'ANOVA, il tolère l'autocorrélation et
    l'hétéroscédasticité des rendements quotidiens."""
    dummies = pd.get_dummies(regime.astype(int), prefix="r", drop_first=True, dtype=float)
    X = sm.add_constant(dummies)
    res = sm.OLS(y.to_numpy(dtype=float), X.to_numpy()).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    R = np.zeros((dummies.shape[1], X.shape[1]))
    R[:, 1:] = np.eye(dummies.shape[1])
    return float(res.f_test(R).pvalue)


def regime_tests(regimes, feats, excess) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, post = [], []
    for tag, frame in regimes.items():
        prev = frame["regime"].shift(1)
        for split in EVAL_SPLITS:
            idx = feats[split].index.intersection(frame.index)
            data = pd.DataFrame({"r": excess.reindex(idx), "regime": prev.reindex(idx)}).dropna()
            groups = {int(g): grp["r"].to_numpy() for g, grp in data.groupby("regime") if len(grp) >= 5}
            if len(groups) < 2:
                continue
            vals = list(groups.values())
            welch = anova_oneway(vals, use_var="unequal")
            rows.append({
                "model": tag, "split": split, "n_regimes": len(groups),
                "anova_F": stats.f_oneway(*vals).statistic, "anova_p": stats.f_oneway(*vals).pvalue,
                "welch_F": float(welch.statistic), "welch_p": float(welch.pvalue),
                "kruskal_H": stats.kruskal(*vals).statistic, "kruskal_p": stats.kruskal(*vals).pvalue,
                "levene_W": stats.levene(*vals, center="median").statistic,
                "levene_p": stats.levene(*vals, center="median").pvalue,
                "kruskal_absret_p": stats.kruskal(*[np.abs(v) for v in vals]).pvalue,
                "hac_mean_p": hac_regime_test(data["r"], data["regime"]),
                "hac_absret_p": hac_regime_test(data["r"].abs(), data["regime"]),
            })
            sub = data[data["regime"].isin(groups)]
            tukey = pairwise_tukeyhsd(sub["r"], sub["regime"].astype(int))
            table = tukey.summary().data
            tk = pd.DataFrame(table[1:], columns=[str(c) for c in table[0]])
            tk["group1"] = tk["group1"].astype(str)
            tk["group2"] = tk["group2"].astype(str)
            pairs = [(a, b) for i, a in enumerate(groups) for b in list(groups)[i + 1:]]
            mw_p = [stats.mannwhitneyu(np.abs(groups[a]), np.abs(groups[b])).pvalue for a, b in pairs]
            holm = multipletests(mw_p, method="holm")[1]
            for (a, b), p_raw, p_holm in zip(pairs, mw_p, holm):
                trow = tk[(tk["group1"] == str(a)) & (tk["group2"] == str(b))]
                post.append({"model": tag, "split": split, "regime_a": a, "regime_b": b,
                             "tukey_meandiff_ann_pct": float(trow["meandiff"].iloc[0]) * 252 * 100 if len(trow) else np.nan,
                             "tukey_p_adj": float(trow["p-adj"].iloc[0]) if len(trow) else np.nan,
                             "mannwhitney_absret_p": p_raw, "mannwhitney_absret_p_holm": p_holm})
    return pd.DataFrame(rows), pd.DataFrame(post)


# ------------------------------------------------------------------
# 6. Interprétabilité : logistique softmax et permutation
# ------------------------------------------------------------------
def explain_regimes(train_reg: pd.Series, val_reg: pd.Series, feats: dict, label: str):
    Xtr = feats["train"][INTERP_FEATURES].loc[feats["train"].index.intersection(train_reg.index)]
    Xva = feats["validation"][INTERP_FEATURES].loc[feats["validation"].index.intersection(val_reg.index)]
    ytr, yva = train_reg.reindex(Xtr.index).astype(int), val_reg.reindex(Xva.index).astype(int)
    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000).fit(scaler.transform(Xtr), ytr)
    perm = permutation_importance(clf, scaler.transform(Xva), yva, scoring="accuracy",
                                  n_repeats=10, random_state=0)
    classes = list(clf.classes_)
    # k = 2 : un seul vecteur β (classe 1 contre classe 0) ; on ajoute β_0 = 0.
    coef_mat = np.vstack([np.zeros(len(INTERP_FEATURES)), clf.coef_[0]]) if len(classes) == 2 else clf.coef_
    coef = pd.DataFrame(coef_mat, index=classes, columns=INTERP_FEATURES)
    rel = coef - coef.loc[classes[0]]  # par rapport au régime 0 (calme)
    rows = []
    for j, col in enumerate(INTERP_FEATURES):
        row = {"analyse": label, "variable": col,
               "importance_permutation": perm.importances_mean[j],
               "importance_ecart_type": perm.importances_std[j]}
        for c in classes[1:]:
            row[f"odds_ratio_regime_{c}_vs_0"] = float(np.exp(rel.loc[c, col]))
        rows.append(row)
    summary = {"analyse": label, "accuracy_train": clf.score(scaler.transform(Xtr), ytr),
               "accuracy_validation": clf.score(scaler.transform(Xva), yva), "n_classes": len(classes)}
    return pd.DataFrame(rows), summary


def git_regimes(path: str) -> pd.DataFrame | None:
    """Régimes d'une version antérieure (avant les corrections), si Git est disponible."""
    try:
        text = subprocess.run(["git", "show", f"{OLD_COMMIT}:{path}"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return pd.read_csv(StringIO(text), index_col=0, parse_dates=True)


def interpretability(regimes, feats) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables, summaries = [], []
    for tag in ("HMM_2", "HMM_3", "GMM_3", "KMEANS_2", "KMEANS_3", "PELT_3"):
        if tag not in regimes:
            continue
        frame = regimes[tag]
        t, s = explain_regimes(frame["regime"], frame["regime"], feats, f"{tag} (actuel)")
        tables.append(t)
        summaries.append(s)
    for tag, path in (("HMM_3", "models/hmm/{s}_regimes_hmm_3.csv"),
                      ("GMM_3", "models/gmm/{s}_regimes_gmm_3.csv")):
        old_tr, old_va = git_regimes(path.format(s="train")), git_regimes(path.format(s="validation"))
        if old_tr is None or old_va is None:
            continue
        t, s = explain_regimes(old_tr["regime"], old_va["regime"], feats,
                               f"{tag} (avant correction, commit {OLD_COMMIT})")
        tables.append(t)
        summaries.append(s)
    return pd.concat(tables, ignore_index=True), pd.DataFrame(summaries)


# ------------------------------------------------------------------
# Rapport
# ------------------------------------------------------------------
def md_table(df: pd.DataFrame, digits: int = 3) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}g}" if abs(v) >= 1000 or (0 < abs(v) < 0.001) else f"{v:.{digits}f}")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def plot_roc(rocs: dict, out: Path) -> None:
    keep = [k for k in rocs if k.endswith("_3") or k.startswith("score") or k == "ANOMALY_2"]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name in keep:
        fpr, tpr = rocs[name]
        ax.plot(fpr, tpr, label=name, linewidth=1.3)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs (rappel)")
    ax.set_title("Courbes ROC - détection des crises (TEST)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_pc1(pc1: pd.Series, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(pc1.index, pc1.values * 100, linewidth=0.8, color="#1d3557")
    for split in CRISIS_SPANS:
        for _, start, end in split:
            ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#e76f51", alpha=0.25)
    ax.set_ylabel("Part de CP1 (%)")
    ax.set_title(f"Part de variance du 1er facteur des 25 portefeuilles (fenêtre {PC1_WINDOW} j) ; crises en rouge")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


CRISIS_SPANS = list(CRISIS_WINDOWS.values())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feats, raw, full_raw = load_inputs()
    excess = full_raw["Mkt-RF"]
    regimes = load_all_regimes()
    print(f"Modèles évalués : {', '.join(regimes)}")

    print("1. Métriques internes...")
    cm = cluster_metrics_walkforward(regimes, feats, full_raw)
    cm.to_csv(OUT / "cluster_metrics_walkforward.csv", index=False)

    print("4. ACP des portefeuilles et multicolinéarité...")
    adequacy, explained, pc1 = pca_portfolios(raw, full_raw)
    pd.DataFrame([adequacy]).to_csv(OUT / "pca_kmo_bartlett.csv", index=False)
    explained.to_csv(OUT / "pca_explained_variance.csv", index=False)
    pc1.dropna().round(5).to_csv(OUT / "pc1_share.csv")
    plot_pc1(pc1, OUT / "pc1_share.png")
    mc = multicollinearity(feats, full_raw)
    mc.to_csv(OUT / "multicollinearity.csv", index=False)

    print("2. Détection des crises...")
    anomaly_path = ROOT / "models" / "anomaly" / "log_density.csv"
    extra = {"Vol_21d": pd.concat(feats.values())["Vol_21d"], "part CP1 (ACP 25 portefeuilles)": pc1}
    if anomaly_path.exists():
        extra["anomaly_neg_log_density"] = -pd.read_csv(anomaly_path, index_col=0, parse_dates=True)["log_density"]
    crisis_df, rocs = crisis_metrics_real(regimes, feats, extra)
    crisis_df.to_csv(OUT / "crisis_detection.csv", index=False)
    plot_roc(rocs, OUT / "crisis_roc_test.png")
    synth = crisis_metrics_synthetic()
    synth.to_csv(OUT / "crisis_detection_synthetic.csv", index=False)

    print("3. Prévision de variance et Diebold–Mariano...")
    losses, dm = variance_forecast_tests(regimes, feats, excess)
    losses.to_csv(OUT / "variance_forecast_losses.csv", index=False)
    dm.to_csv(OUT / "diebold_mariano.csv", index=False)

    print("5. ANOVA, Kruskal–Wallis et post-hoc...")
    tests, posthoc = regime_tests(regimes, feats, excess)
    tests.to_csv(OUT / "regime_tests.csv", index=False)
    posthoc.to_csv(OUT / "regime_posthoc.csv", index=False)

    print("6. Interprétabilité...")
    interp, interp_summary = interpretability(regimes, feats)
    interp.to_csv(OUT / "interpretability_logit.csv", index=False)
    interp_summary.to_csv(OUT / "interpretability_accuracy.csv", index=False)

    pc1_by_regime = []
    for tag in ("HMM_2", "HMM_3", "GMM_3", "KMEANS_2", "KMEANS_3", "PELT_3"):
        if tag in regimes:
            for split in EVAL_SPLITS:
                idx = feats[split].index.intersection(regimes[tag].index)
                m = pc1.reindex(idx).groupby(regimes[tag].loc[idx, "regime"]).mean()
                pc1_by_regime.append({"model": tag, "split": split,
                                      **{f"regime_{int(r)}": round(v * 100, 1) for r, v in m.items()}})
    pc1_reg = pd.DataFrame(pc1_by_regime)
    pc1_reg.to_csv(OUT / "pc1_share_by_regime.csv", index=False)

    frozen = frozen_strategy_check(regimes, feats)
    if not frozen[1].empty:
        frozen[1].to_csv(OUT / "frozen_strategy_regimes.csv", index=False)
    order = order_check()
    write_report(cm, crisis_df, synth, losses, dm, adequacy, explained, mc, pc1_reg,
                 tests, interp, interp_summary, frozen, order)
    print(f"\nRapport et tableaux : {OUT}")


# ------------------------------------------------------------------
# 7. Points de vigilance : stratégie figée et ordre des régimes
# ------------------------------------------------------------------
def selected_models() -> set[str]:
    path = ROOT / "models" / "model_selection.json"
    if not path.exists():
        return set()
    chosen = json.loads(path.read_text(encoding="utf-8"))
    return {f"{f}_{chosen[f]['k']}" for f in ("KMEANS", "GMM", "HMM") if f in chosen}


def frozen_strategy_check(regimes, feats) -> tuple[str | None, pd.DataFrame]:
    """Part des jours par régime du modèle de la stratégie figée : une règle
    jamais confrontée à son régime de crise sur la validation n'a pas été
    réellement évaluée par la sélection."""
    path = ROOT / "reports" / "backtest" / "selection.json"
    if not path.exists():
        return None, pd.DataFrame()
    strategy = json.loads(path.read_text(encoding="utf-8"))["strategy"]
    tag = strategy.rsplit(" (", 1)[0]
    if tag not in regimes:
        return strategy, pd.DataFrame()
    frame = regimes[tag]
    k = n_states(frame)
    rows = []
    for split in EVAL_SPLITS:
        reg = frame.loc[frame.index.intersection(feats[split].index), "regime"]
        share = reg.value_counts(normalize=True).reindex(range(k), fill_value=0.0)
        rows.append({"model": tag, "split": split,
                     **{f"part_regime_{j}_pct": round(100 * share[j], 1) for j in range(k)},
                     "jours_regime_crise": int((reg == k - 1).sum())})
    return strategy, pd.DataFrame(rows)


def order_check() -> pd.DataFrame:
    path = ROOT / "reports" / "regimes" / "regime_order_check.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["k_retenu_sur_validation"] = df["model"].isin(selected_models())
    return df


def synthesis(crisis_df, dm, interp, sel_path, frozen=None, order=None) -> list[str]:
    """Quelques constats calculés (pas de texte figé qui deviendrait faux)."""
    L = ["## Synthèse", ""]
    test = crisis_df[crisis_df["split"] == "test"].set_index("model")
    vol_auc = test.loc["score : Vol_21d", "auc"] if "score : Vol_21d" in test.index else np.nan
    models = test[~test.index.str.startswith("score")]
    best = models["auc"].idxmax()
    L.append(f"- Crises (test) : meilleure AUC des modèles {models['auc'].max():.3f} ({best}) contre "
             f"{vol_auc:.3f} pour la seule volatilité sur 21 jours ; meilleur F1 {models['f1'].max():.3f} "
             f"({models['f1'].idxmax()}).")
    q = dm[dm["loss"] == "QLIKE"]
    for split in EVAL_SPLITS:
        sub = q[q["split"] == split]
        better = sub[(sub["dm"] < 0) & (sub["p_value_hac"] < 0.05)]["model"].tolist()
        worse = sub[(sub["dm"] > 0) & (sub["p_value_hac"] < 0.05)]["model"].tolist()
        L.append(f"- Diebold–Mariano ({split}, QLIKE, 5 %) : significativement meilleurs que la variance "
                 f"glissante : {', '.join(better) or 'aucun'} ; significativement moins bons : {', '.join(worse) or 'aucun'}.")
    ys = interp[interp["variable"] == "Yield_Slope"].set_index("analyse")["importance_permutation"]
    top = interp.sort_values("importance_permutation", ascending=False).groupby("analyse").head(1).set_index("analyse")["variable"]
    L.append("- Variable dominante (importance par permutation) : "
             + " ; ".join(f"{a} → {top[a]} (Yield_Slope : {ys.get(a, np.nan):.3f})" for a in top.index) + ".")
    if sel_path.exists():
        chosen = json.loads(sel_path.read_text(encoding="utf-8"))
        L.append("- k retenus sur la validation : " + ", ".join(
            f"{f} = {chosen[f]['k']}" for f in ("KMEANS", "GMM", "HMM") if f in chosen) + ".")
    if frozen is not None and frozen[0] is not None and not frozen[1].empty:
        val = frozen[1][frozen[1]["split"] == "validation"].iloc[0]
        tst = frozen[1][frozen[1]["split"] == "test"].iloc[0]
        warn = (" : la règle n'a donc jamais été confrontée à ce régime pendant la sélection"
                if val["jours_regime_crise"] == 0 else "")
        L.append(f"- Stratégie figée {frozen[0]} : {val['jours_regime_crise']} jour(s) dans le régime le plus "
                 f"volatil sur la validation, {tst['jours_regime_crise']} sur le test{warn} (section 7).")
    if order is not None and not order.empty:
        bad = order[~order["monotone"]]
        bad_sel = bad[bad["k_retenu_sur_validation"]]
        L.append(f"- Ordre des régimes : {len(order) - len(bad)} cas monotones sur {len(order)} ; non monotones : "
                 + (", ".join(f"{r.model} ({r.split})" for r in bad.itertuples()) or "aucun")
                 + (f" ; dont modèle(s) à k retenu : {', '.join(f'{r.model} ({r.split})' for r in bad_sel.itertuples())}"
                    if len(bad_sel) else "") + ".")
    return L + [""]


def write_report(cm, crisis_df, synth, losses, dm, adequacy, explained, mc, pc1_reg,
                 tests, interp, interp_summary, frozen=(None, pd.DataFrame()), order=pd.DataFrame()) -> None:
    sel_path = ROOT / "models" / "model_selection.json"
    L = ["# Évaluation des modèles de régimes", "",
         "Généré par `src/evaluation/evaluate_models.py`. Les choix (k, fenêtre, fréquence de",
         "ré-estimation, pénalité de PELT, seuil des anomalies, poids) ont été faits sur la",
         "validation ; les chiffres du test ne servent qu'au constat final.", ""]
    L += synthesis(crisis_df, dm, interp, sel_path, frozen, order)
    if sel_path.exists():
        L += ["## 0. Hyperparamètres choisis sur la validation", "", "```json", sel_path.read_text(encoding="utf-8"), "```", "",
              "Détail : `k_selection_validation.csv` (et `.png`), `window_selection_validation.csv`,",
              "`pelt_pen_selection_validation.csv`.", ""]
    L += ["## 1. Métriques internes des régimes walk-forward", "",
          "Silhouette et Calinski–Harabasz : à maximiser ; Davies–Bouldin : à minimiser.",
          "Calinski–Harabasz favorise les k élevés (cours). Les régimes du HMM reposent sur des",
          "variables quotidiennes bruitées et sur la dynamique : leurs métriques géométriques sont",
          "logiquement plus faibles que celles des méthodes sur variables lissées.", "",
          md_table(cm[["family", "k", "split", "n_clusters_present", "silhouette", "silhouette_course",
                       "davies_bouldin", "calinski_harabasz", "inertia"]]), ""]
    L += ["## 2. Détection des crises (fenêtres connues = vérité terrain)", "",
          "Score = probabilité du régime le plus volatil ; décision = régime le plus volatil.",
          "Les scores continus (Vol_21d, part du 1er facteur, anomalies) ont un seuil choisi sur la validation.",
          "Attention : pour les modèles à régimes durs (`score_type` = binaire : K-means, seuil de",
          "volatilité, PELT), le score vaut 0 ou 1 ; leur AUC se réduit à (rappel + spécificité) / 2",
          "et ne se compare pas directement à celle des modèles à probabilités (GMM, HMM).", "",
          md_table(crisis_df.sort_values(["split", "auc"], ascending=[True, False])), "",
          "Courbes ROC du test : `crisis_roc_test.png`.", "",
          "### Données synthétiques : régime « crise » seul (test)", "", md_table(synth), ""]
    best = dm[dm["loss"] == "QLIKE"][["model", "split", "mean_loss_diff", "dm", "p_value", "dm_hac", "p_value_hac"]]
    L += ["## 3. Prévision de la variance du lendemain", "",
          "Cible r²(t+1). Référence : moyenne des carrés des 21 derniers rendements.", "",
          md_table(losses), "",
          "### Test de Diebold–Mariano contre la référence (perte QLIKE)", "",
          "DM < 0 : le modèle prévoit mieux que la référence. `p_value` : formule du cours (h = 1) ;",
          "`p_value_hac` : variance de Newey–West (écarts de perte autocorrélés). MSE et MAE dans",
          "`diebold_mariano.csv`.", "", md_table(best), ""]
    L += ["## 4. ACP des 25 portefeuilles Fama–French", "",
          f"KMO = {adequacy['KMO']:.3f} (≥ 0,6 : ACP pertinente) ; Bartlett : χ² = {adequacy['bartlett_chi2']:.0f}, "
          f"ddl = {adequacy['bartlett_df']:.0f}, p = {adequacy['bartlett_p_value']:.3g}.", "",
          md_table(explained.head(5)), "",
          f"Part du 1er facteur sur fenêtre glissante de {PC1_WINDOW} jours : `pc1_share.png`. Moyenne par régime (%) :", "",
          md_table(pc1_reg), "",
          "### Multicolinéarité des variables des modèles (train)", "",
          "VIF > 5-10 ou conditionnement > 30 signalent une redondance ; un KMO faible indique au",
          "contraire des variables peu redondantes.", "", md_table(mc), ""]
    L += ["## 5. Différences entre régimes : ANOVA, Kruskal–Wallis, Levene", "",
          "Rendement excédentaire du lendemain (régime connu en t-1). ANOVA de Welch : variances",
          "inégales. Levene (médiane) et Kruskal sur |r| : différences de volatilité. Post-hoc dans",
          "`regime_posthoc.csv` (Tukey HSD ; Mann–Whitney sur |r| avec correction de Holm).", "",
          "Ces tests supposent des jours indépendants ; la volatilité des rendements est persistante,",
          f"donc leurs p-values sont trop optimistes. `hac_mean_p` et `hac_absret_p` refont le test par",
          f"régression sur les indicatrices de régime avec une variance de Newey–West ({HAC_LAGS} retards) :",
          "ce sont les p-values à retenir.", "",
          md_table(tests[["model", "split", "n_regimes", "welch_p", "kruskal_p", "hac_mean_p",
                          "levene_p", "kruskal_absret_p", "hac_absret_p"]]), "",
          "Statistiques complètes (F, H, W) dans `regime_tests.csv`.", ""]
    analysis_rank = {a: i for i, a in enumerate(interp["analyse"].unique())}
    top = (interp.sort_values("importance_permutation", ascending=False).groupby("analyse").head(3)
           .assign(_o=lambda d: d["analyse"].map(analysis_rank))
           .sort_values(["_o", "importance_permutation"], ascending=[True, False])
           [["analyse", "variable", "importance_permutation", "importance_ecart_type"]])
    L += ["## 6. Interprétabilité : régression logistique softmax", "",
          "Prédit le régime à partir des variables (normalisées sur le train). Importance =",
          "baisse d'exactitude sur la validation quand la variable est permutée. Odds-ratios",
          "(par écart-type, régime j contre régime 0) dans `interpretability_logit.csv`.", "",
          md_table(interp_summary), "", "Les 3 variables les plus importantes par analyse :", "",
          md_table(top), ""]
    L += ["## 7. Points de vigilance", "",
          "### Stratégie figée sur la validation", ""]
    if frozen[0] is not None and not frozen[1].empty:
        L += [f"Stratégie : `{frozen[0]}`. Part des jours par régime (le dernier régime est le plus volatil) :", "",
              md_table(frozen[1]), "",
              "Si le régime le plus volatil n'apparaît pas sur la validation, la règle s'y comporte comme",
              "une allocation fixe : la sélection n'a pas pu juger sa réaction aux crises. La règle de",
              "sélection (Sharpe maximal) a été fixée avant les résultats ; elle n'est pas modifiée après",
              "coup, ce qui serait un ajustement sur le test.", ""]
    if not order.empty:
        L += ["### Ordre des régimes hors échantillon", "",
              "Les régimes sont triés par volatilité réalisée sur la période d'estimation ; hors échantillon,",
              "l'ordre peut s'inverser. Cas non monotones (volatilité annualisée du lendemain, %) :", "",
              md_table(order[~order["monotone"]]) if (~order["monotone"]).any() else "Aucun.", "",
              f"{int(order['monotone'].sum())} cas monotones sur {len(order)} (`reports/regimes/regime_order_check.csv`).",
              "Pour un modèle non monotone, le « régime de crise » (k-1) n'est pas le plus volatil sur la",
              "période : les règles à poids fixes y réduisent l'exposition au mauvais moment. La règle",
              "`Vol Cible` n'en dépend pas.", ""]
    (OUT / "EVALUATION.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
