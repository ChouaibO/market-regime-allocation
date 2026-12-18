"""Application Streamlit : dernier régime détecté et allocation recommandée.

Lit les résultats versionnés du pipeline (models/ et reports/) : aucune
donnée brute ni ré-estimation n'est nécessaire en ligne.
Lancement depuis la racine : streamlit run app/streamlit_app.py
"""
import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
BACKTEST_DIR = ROOT / "reports" / "backtest"
BENCH_6040 = "Benchmark 60/40 actions/sans risque (Mensuel)"

MODELS = {
    "HMM à 3 états": ("hmm", "hmm_3"),
    "HMM à 2 états": ("hmm", "hmm_2"),
    "HMM à 4 états": ("hmm", "hmm_4"),
    "GMM à 3 composantes": ("gmm", "gmm_3"),
    "GMM à 2 composantes": ("gmm", "gmm_2"),
    "GMM à 4 composantes": ("gmm", "gmm_4"),
    "K-means à 3 régimes": ("clustering", "kmeans_3"),
    "K-means à 2 régimes": ("clustering", "kmeans_2"),
    "K-means à 4 régimes": ("clustering", "kmeans_4"),
    "Seuil de volatilité à 3 régimes": ("clustering", "volthresh_3"),
    "PELT à 3 régimes": ("pelt", "pelt_3"),
    "Anomalies gaussiennes (2 états)": ("anomaly", "anomaly_2"),
}
FAMILY_KEY = {"hmm": "HMM", "gmm": "GMM", "clustering": "KMEANS"}
RULES = {
    "Ciblage de volatilité": "Vol Cible",
    "Pondérée par les probabilités (100/50/0 %)": "Proba Fixe",
    "Régime le plus probable (100/50/0 %)": "Dur Fixe",
}
NAMES = {
    2: ["Calme", "Volatil"],
    3: ["Calme", "Stress", "Crise"],
    4: ["Calme", "Modéré", "Stress", "Crise"],
}
COLORS = {2: ["#2a9d8f", "#e76f51"], 3: ["#2a9d8f", "#e9c46a", "#e76f51"],
          4: ["#2a9d8f", "#e9c46a", "#e76f51", "#7b2d26"]}


@st.cache_data
def load_regimes(family: str, tag: str) -> pd.DataFrame:
    frames = [
        pd.read_csv(ROOT / "models" / family / f"{split}_regimes_{tag}.csv",
                    index_col=0, parse_dates=True)
        for split in ("validation", "test")
    ]
    return pd.concat(frames).sort_index()


@st.cache_data
def load_weights() -> pd.DataFrame:
    frames = [
        pd.read_csv(BACKTEST_DIR / f"weights_{split}.csv", index_col=0, parse_dates=True)
        for split in ("validation", "test")
    ]
    return pd.concat(frames).sort_index()


def chosen_k() -> dict:
    path = ROOT / "models" / "model_selection.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_selection() -> dict | None:
    path = BACKTEST_DIR / "selection.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


st.set_page_config(page_title="Régimes de marché", layout="centered")
st.title("Régimes de marché et allocation")

selection_k = chosen_k()


def label(name: str) -> str:
    family, tag = MODELS[name]
    key = FAMILY_KEY.get(family)
    if key and key in selection_k and tag.endswith(f"_{selection_k[key]['k']}") and not tag.startswith("volthresh"):
        return f"{name} (k retenu sur la validation)"
    return name


choice = st.sidebar.selectbox("Modèle", list(MODELS), format_func=label)
rule = st.sidebar.radio("Règle d'allocation", list(RULES))

family, tag = MODELS[choice]
strategy = f"{tag.upper()} ({RULES[rule]})"
try:
    regimes = load_regimes(family, tag)
    weights = load_weights()[strategy].dropna()
except FileNotFoundError as error:
    st.error(f"Fichier absent : {error.filename}. Relancez le pipeline.")
    st.stop()
except KeyError:
    st.error(f"Stratégie absente des résultats du backtest : {strategy}. Relancez run_backtest.py.")
    st.stop()

proba = regimes.filter(like="proba_")
names = ["Normal", "Anomalie"] if family == "anomaly" else NAMES[proba.shape[1]]

last_date = regimes.index[-1]
current = int(regimes["regime"].iloc[-1])
weight = float(weights.iloc[-1])

age = (date.today() - last_date.date()).days
st.warning(
    f"Dernières données : {last_date:%d/%m/%Y}, il y a {age} jours. "
    "Ce n'est pas le régime d'aujourd'hui. Prototype universitaire, "
    "pas un conseil en investissement."
)

left, mid, right = st.columns(3)
left.metric("Dernier régime", names[current])
mid.metric("Actions", f"{weight:.0%}")
right.metric("Actif sans risque", f"{1 - weight:.0%}")
if family in ("hmm", "gmm"):
    st.caption(f"Probabilité du régime affiché : {proba.iloc[-1, current]:.0%}")

months = st.select_slider("Historique affiché (mois)", [6, 12, 24, 60, 120], value=24)
since = last_date - pd.DateOffset(months=months)

st.subheader("Probabilité de chaque régime")
chart = proba.loc[since:].copy()
chart.columns = [f"{i}. {name}" for i, name in enumerate(names)]
st.area_chart(chart, color=COLORS[len(names)])

st.subheader("Part recommandée en actions")
st.line_chart((weights.loc[since:] * 100).rename("Actions (%)"), color="#1d3557")

st.subheader("Performance sur la période de test (depuis 2020)")
path = BACKTEST_DIR / "comparison_test.csv"
selection = load_selection()
if path.exists():
    perf = pd.read_csv(path, index_col="strategy")
    rows = {strategy: choice, BENCH_6040: "60/40 statique (actions / sans risque)"}
    table = perf.reindex(list(rows))[
        ["cagr", "ann_vol", "sharpe", "max_drawdown", "cagr_static_same_vol"]
    ].dropna(how="all")
    table.index = [rows[r] for r in table.index]
    for col in ("cagr", "ann_vol", "max_drawdown", "cagr_static_same_vol"):
        table[col] = table[col].map("{:.1%}".format)
    table["sharpe"] = table["sharpe"].map("{:.2f}".format)
    table.columns = ["Rendement annuel", "Volatilité", "Sharpe", "Drawdown maximal",
                     "Statique à même volatilité"]
    st.table(table)
    if strategy in perf.index:
        row = perf.loc[strategy]
        st.caption(
            f"Écart de Sharpe avec le 60/40 : {row['sharpe_diff']:+.2f}, intervalle de confiance "
            f"à 95 % [{row['sharpe_diff_ci_low']:+.2f} ; {row['sharpe_diff_ci_high']:+.2f}] "
            "(bootstrap par blocs). Un intervalle qui contient 0 ne permet pas de conclure."
        )
    if selection:
        status = ("C'est la stratégie figée sur la validation."
                  if selection["strategy"] == strategy else
                  f"Stratégie figée sur la validation : {selection['strategy']}. "
                  "Les autres combinaisons sont exploratoires.")
        st.info(status)
else:
    st.info("Lancez run_backtest.py --split test pour afficher la comparaison.")

with st.expander("Méthode et limites"):
    st.markdown(
        "- **Ciblage de volatilité** : part en actions = volatilité cible / volatilité "
        "attendue du régime, estimée sur le passé uniquement, plafonnée à 100 %. "
        "La cible est la volatilité du 60/40 sur 1981-2013. Cette règle ne dépend pas "
        "de l'ordre des régimes.\n"
        "- **Règles 100/50/0 %** : 100/20 % (2 régimes), 100/50/0 % (3), 100/70/30/0 % (4). "
        "Elles supposent que la volatilité croît avec le numéro du régime, ce qui n'est pas "
        "garanti hors échantillon.\n"
        "- Le « 40 » du 60/40 est l'actif sans risque (bons du Trésor à 1 mois), pas des "
        "obligations.\n"
        "- Le nombre d'états, la fenêtre d'estimation et les poids des règles fixes ont été "
        "choisis sur la validation (2013-2020) ; le test (depuis 2020) n'a servi qu'au constat.\n"
        "- La décision prise à une clôture s'applique à la séance suivante.\n"
        "- Les données Fama–French sont publiées avec retard."
    )
