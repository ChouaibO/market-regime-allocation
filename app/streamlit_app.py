"""Application Streamlit : dernier régime détecté et allocation recommandée.

Lit les résultats versionnés du pipeline (models/ et reports/) : aucune
donnée brute ni ré-estimation n'est nécessaire en ligne.
Lancement depuis la racine : streamlit run app/streamlit_app.py
"""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtest.strategies import weights_from_fixed_allocation  # noqa: E402

MODELS = {
    "HMM à 3 états": ("hmm", "hmm_3"),
    "HMM à 2 états": ("hmm", "hmm_2"),
    "HMM à 4 états": ("hmm", "hmm_4"),
    "K-means à 3 régimes": ("clustering", "kmeans_3"),
    "Seuil de volatilité à 3 régimes": ("clustering", "volthresh_3"),
    "PELT à 3 régimes": ("pelt", "pelt_3"),
}
NAMES = {
    2: ["Calme", "Volatil"],
    3: ["Calme", "Stress", "Crise"],
    4: ["Calme", "Modéré", "Stress", "Crise"],
}


@st.cache_data
def load_regimes(family: str, tag: str) -> pd.DataFrame:
    frames = [
        pd.read_csv(ROOT / "models" / family / f"{split}_regimes_{tag}.csv",
                    index_col=0, parse_dates=True)
        for split in ("validation", "test")
    ]
    return pd.concat(frames).sort_index()


st.set_page_config(page_title="Régimes de marché", layout="centered")
st.title("Régimes de marché et allocation")

choice = st.sidebar.selectbox("Modèle", list(MODELS))
rule = st.sidebar.radio(
    "Règle d'allocation",
    ["Pondérée par les probabilités", "Régime le plus probable"],
)

family, tag = MODELS[choice]
try:
    regimes = load_regimes(family, tag)
except FileNotFoundError as error:
    st.error(f"Fichier de régimes absent : {error.filename}. Relancez le pipeline.")
    st.stop()

proba = regimes.filter(like="proba_")
names = NAMES[proba.shape[1]]
weights = weights_from_fixed_allocation(
    regimes, use_proba=rule.startswith("Pondérée")
)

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
if proba.shape[1] > 1 and family == "hmm":
    st.caption(f"Probabilité du régime affiché : {proba.iloc[-1, current]:.0%}")

months = st.select_slider("Historique affiché (mois)", [6, 12, 24, 60, 120], value=24)
since = last_date - pd.DateOffset(months=months)

st.subheader("Probabilité de chaque régime")
chart = proba.loc[since:].copy()
chart.columns = [f"{i}. {name}" for i, name in enumerate(names)]
st.area_chart(chart, color=["#2a9d8f", "#e9c46a", "#e76f51", "#7b2d26"][: len(names)]
              if len(names) > 2 else ["#2a9d8f", "#e76f51"])

st.subheader("Part recommandée en actions")
st.line_chart((weights.loc[since:] * 100).rename("Actions (%)"), color="#1d3557")

st.subheader("Performance sur la période de test (depuis 2020)")
path = ROOT / "reports" / "backtest" / "comparison_test.csv"
if path.exists():
    perf = pd.read_csv(path, index_col="strategy")
    suffix = "Proba Fixe" if rule.startswith("Pondérée") else "Dur Fixe"
    rows = [f"{tag.upper()} ({suffix})", "Benchmark 60/40 (Mensuel)"]
    table = perf.reindex(rows)[["cagr", "ann_vol", "sharpe", "max_drawdown"]].dropna()
    table.index = [choice if r.startswith(tag.upper()) else "60/40 statique" for r in table.index]
    for col in ("cagr", "ann_vol", "max_drawdown"):
        table[col] = table[col].map("{:.1%}".format)
    table["sharpe"] = table["sharpe"].map("{:.2f}".format)
    table.columns = ["Rendement annuel", "Volatilité", "Sharpe", "Drawdown maximal"]
    st.table(table)
else:
    st.info("Lancez run_backtest.py --split test pour afficher la comparaison.")

with st.expander("Méthode et limites"):
    st.markdown(
        "- Allocation en actions : 100/20 % (2 régimes), 100/50/0 % (3), "
        "100/70/30/0 % (4).\n"
        "- Les noms des régimes suivent leur numéro. Ils ne sont pas tous "
        "confirmés par la volatilité observée.\n"
        "- La pente des taux influence certains régimes ; ce point reste à corriger.\n"
        "- Les données Fama–French sont publiées avec retard."
    )
