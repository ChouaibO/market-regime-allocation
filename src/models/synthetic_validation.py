
import numpy as np
import pandas as pd

# ==================================================
# 1. PARAMETRES DE LA SIMULATION
# ==================================================

np.random.seed(42)

N = 5000
N_REGIMES = 3

# Probabilités de transition entre les régimes
transition_matrix = np.array([
    [0.96, 0.03, 0.01],
    [0.03, 0.94, 0.03],
    [0.02, 0.08, 0.90]
])

# Moyennes des trois régimes
means = np.array([
    [0.001, 0.0005],   # Régime 0 : marché calme
    [-0.002, 0.001],   # Régime 1 : marché défavorable
    [-0.005, -0.003]   # Régime 2 : marché très volatil
])

# Matrices de covariance
covariances = np.array([
    [[0.005**2, 0], [0, 0.004**2]],
    [[0.015**2, 0], [0, 0.010**2]],
    [[0.035**2, 0], [0, 0.025**2]]
])

print("Paramètres de simulation définis.")
print("Nombre d'observations :", N)
print("Nombre de régimes :", N_REGIMES)
print("Matrice de transition :")
print(transition_matrix)


# ==================================================
# 2. GENERATION DE LA SEQUENCE DES REGIMES
# ==================================================

# Chaque observation possède un véritable régime caché
hidden_states = np.zeros(N, dtype=int)

# Régime initial
hidden_states[0] = 0

# Génération des transitions de Markov
for t in range(1, N):
    current_state = hidden_states[t - 1]

    hidden_states[t] = np.random.choice(
        N_REGIMES,
        p=transition_matrix[current_state]
    )

# ==================================================
# 3. GENERATION DES OBSERVATIONS
# ==================================================

observations = np.zeros((N, 2))

for t in range(N):
    state = hidden_states[t]

    observations[t] = np.random.multivariate_normal(
        mean=means[state],
        cov=covariances[state]
    )

# Création du DataFrame
synthetic_df = pd.DataFrame(
    observations,
    columns=["Market_Return", "Volatility_Factor"]
)

synthetic_df["True_Regime"] = hidden_states

# ==================================================
# 4. PREMIERE INSPECTION
# ==================================================

print("\n========== DONNEES SYNTHETIQUES ==========")

print("Dimensions :", synthetic_df.shape)

print("\nRépartition des vrais régimes :")
print(synthetic_df["True_Regime"].value_counts().sort_index())

print("\nProportions (%) :")
print(
    synthetic_df["True_Regime"]
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
    .round(2)
)

print("\nStatistiques par régime :")
print(
    synthetic_df.groupby("True_Regime")[
        ["Market_Return", "Volatility_Factor"]
    ].agg(["mean", "std"]).round(5)
)

# Sauvegarde
from pathlib import Path

OUTPUT_DIR = Path("data/synthetic")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

synthetic_df.to_csv(
    OUTPUT_DIR / "synthetic_market_data.csv",
    index=False
)

print("\nDataset sauvegardé dans data/synthetic/")

# ==================================================
# 5. PREPARATION DES DONNEES POUR LE GMM
# ==================================================

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, confusion_matrix

# Variables utilisées par le GMM
X = synthetic_df[[
    "Market_Return",
    "Volatility_Factor"
]]

# Véritables régimes : uniquement pour l'évaluation
y_true = synthetic_df["True_Regime"]

# Découpage chronologique 70% / 30%
split_index = int(0.70 * len(X))

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train_true = y_true.iloc[:split_index]
y_test_true = y_true.iloc[split_index:]

print("\n========== DECOUPAGE ==========")
print("Train :", X_train.shape)
print("Test :", X_test.shape)

# ==================================================
# 6. NORMALISATION
# ==================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==================================================
# 7. ENTRAINEMENT DU GMM
# ==================================================

gmm = GaussianMixture(
    n_components=3,
    covariance_type="full",
    n_init=10,
    max_iter=500,
    random_state=42,
    reg_covar=1e-6
)

gmm.fit(X_train_scaled)

print("\n========== MODELE GMM ==========")
print("Convergence :", gmm.converged_)
print("Nombre d'itérations :", gmm.n_iter_)

# ==================================================
# 8. PREDICTION SUR LE TEST
# ==================================================

y_pred = gmm.predict(X_test_scaled)

# ==================================================
# 9. EVALUATION
# ==================================================

ari = adjusted_rand_score(y_test_true, y_pred)

print("\n========== EVALUATION ==========")
print(f"Adjusted Rand Index (ARI) : {ari:.4f}")

print("\nMatrice de confusion :")
print(
    confusion_matrix(
        y_test_true,
        y_pred,
        labels=[0, 1, 2]
    )
)

print("\nRépartition des vrais régimes dans le test :")
print(y_test_true.value_counts().sort_index())

print("\nRépartition des régimes détectés par le GMM :")
print(pd.Series(y_pred).value_counts().sort_index())


# ==================================================
# DIAGNOSTIC DU MODELE GMM
# ==================================================

print("\n========== DIAGNOSTIC GMM ==========")

# Vérifier le modèle
print("Nombre de composantes :", gmm.n_components)
print("Convergence :", gmm.converged_)
print("Nombre d'itérations :", gmm.n_iter_)

# Vérifier les dimensions des données
X_train_array = np.asarray(X_train_scaled)
X_test_array = np.asarray(X_test_scaled)

print("\nDimensions :")
print("X_train :", X_train_array.shape)
print("X_test :", X_test_array.shape)

# Vérifier les prédictions sur TRAIN
train_predictions = gmm.predict(X_train_array)

print("\nPrédictions sur TRAIN :")
print(
    pd.Series(train_predictions)
    .value_counts()
    .sort_index()
)

# Vérifier les prédictions sur TEST
test_predictions = gmm.predict(X_test_array)

print("\nPrédictions sur TEST :")
print(
    pd.Series(test_predictions)
    .value_counts()
    .sort_index()
)

# Examiner les probabilités d'appartenance
test_probabilities = gmm.predict_proba(X_test_array)

print("\nProbabilités moyennes par composante :")
print(test_probabilities.mean(axis=0))

print("\nProbabilités maximales moyennes :")
print(test_probabilities.max(axis=1).mean())

# Examiner les centres des composantes
print("\nMoyennes des composantes GMM :")
print(gmm.means_)

# ==================================================
# 5. VISUALISATION DES REGIMES AVEC MATPLOTLIB
# ==================================================

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

# --------------------------------------------------
# 5.1. PREPARATION DES DONNEES
# --------------------------------------------------

# Conversion des variables explicatives en NumPy
X_test_array = np.asarray(X_test_scaled)

# Récupération des vrais régimes du jeu de test
y_test = synthetic_df.loc[
    X_test.index, "True_Regime"
].to_numpy()

# Prédictions du GMM
test_predictions = gmm.predict(X_test_array)

# Vérification des dimensions
print("\n========== VERIFICATION DES DONNEES ==========")
print("X_test :", X_test_array.shape)
print("Vrais régimes :", y_test.shape)
print("Prédictions GMM :", test_predictions.shape)

# Vérification de la répartition des régimes
print("\n========== REPARTITION DES REGIMES DETECTES ==========")

for regime in range(N_REGIMES):
    count = np.sum(test_predictions == regime)
    percentage = count / len(test_predictions) * 100

    print(
        f"Régime {regime} : {count} observations "
        f"({percentage:.2f} %)"
    )

# --------------------------------------------------
# 5.2. CONFIGURATION GRAPHIQUE
# --------------------------------------------------

# Palette de couleurs distinctes
regime_colors = {
    0: "royalblue",
    1: "darkorange",
    2: "crimson"
}

fig, axes = plt.subplots(
    nrows=1,
    ncols=2,
    figsize=(15, 6)
)

# --------------------------------------------------
# 5.3. GRAPHIQUE DES VRAIS REGIMES
# --------------------------------------------------

for regime in range(N_REGIMES):

    mask = y_test == regime

    axes[0].scatter(
        X_test_array[mask, 0],
        X_test_array[mask, 1],
        color=regime_colors[regime],
        label=f"Régime réel {regime}",
        s=18,
        alpha=0.65,
        edgecolors="none"
    )

axes[0].set_title(
    "Vrais régimes",
    fontsize=13,
    fontweight="bold"
)

axes[0].set_xlabel(
    "Market Return",
    fontsize=11
)

axes[0].set_ylabel(
    "Volatility Factor",
    fontsize=11
)

axes[0].legend(
    loc="upper left",
    fontsize=9
)

axes[0].grid(
    alpha=0.2
)

# --------------------------------------------------
# 5.4. GRAPHIQUE DES REGIMES DETECTES PAR GMM
# --------------------------------------------------

for regime in range(N_REGIMES):

    mask = test_predictions == regime

    count = mask.sum()

    print(
        f"Nombre de points affichés pour le régime "
        f"GMM {regime} : {count}"
    )

    axes[1].scatter(
        X_test_array[mask, 0],
        X_test_array[mask, 1],
        color=regime_colors[regime],
        label=f"Régime GMM {regime}",
        s=18,
        alpha=0.65,
        edgecolors="none"
    )

axes[1].set_title(
    "Régimes détectés par GMM",
    fontsize=13,
    fontweight="bold"
)

axes[1].set_xlabel(
    "Market Return",
    fontsize=11
)

axes[1].set_ylabel(
    "Volatility Factor",
    fontsize=11
)

axes[1].legend(
    loc="upper left",
    fontsize=9
)

axes[1].grid(
    alpha=0.2
)

# --------------------------------------------------
# 5.5. MISE EN FORME ET SAUVEGARDE
# --------------------------------------------------

fig.suptitle(
    "Comparaison entre les vrais régimes et les régimes détectés par GMM",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()

# Sauvegarde de la figure
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

figure_path = OUTPUT_DIR / "comparison_gmm.png"

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nFigure sauvegardée :", figure_path)

# Affichage
plt.show()


# ==================================================
# 10. EXPERIENCE 2 : AUGMENTATION DE LA SEPARATION
# ==================================================

print("\n========== EXPERIENCE 2 : SEPARATION RENFORCEE ==========")

# On conserve les mêmes régimes cachés
# et les mêmes matrices de covariance.

# Facteur d'augmentation de la séparation
separation_factor = 3

# Centre global des moyennes initiales
mean_center = means.mean(axis=0)

# Augmentation des distances entre les moyennes
means_exp2 = mean_center + separation_factor * (
    means - mean_center
)

print("\nMoyennes initiales :")
print(means)

print("\nNouvelles moyennes :")
print(means_exp2)

# Génération de nouvelles observations
# avec les mêmes régimes cachés et les mêmes covariances.
rng = np.random.default_rng(42)
standard_noise = rng.standard_normal((N, 2))

observations_exp2 = np.zeros((N, 2))

for t in range(N):
    state = hidden_states[t]

    L = np.linalg.cholesky(covariances[state])

    observations_exp2[t] = (
        means_exp2[state] + L @ standard_noise[t]
    )

# Nouveau DataFrame
synthetic_df_exp2 = pd.DataFrame(
    observations_exp2,
    columns=["Market_Return", "Volatility_Factor"]
)

synthetic_df_exp2["True_Regime"] = hidden_states

# Sauvegarde séparée
synthetic_df_exp2.to_csv(
    OUTPUT_DIR / "synthetic_market_data_exp2.csv",
    index=False
)

# ==================================================
# PREPARATION TRAIN / TEST
# ==================================================

X_exp2 = synthetic_df_exp2[
    ["Market_Return", "Volatility_Factor"]
]

y_exp2 = synthetic_df_exp2["True_Regime"]

split_index = int(0.70 * len(X_exp2))

X_train_exp2 = X_exp2.iloc[:split_index]
X_test_exp2 = X_exp2.iloc[split_index:]

y_test_exp2 = y_exp2.iloc[split_index:]

# Normalisation : ajustement uniquement sur TRAIN
scaler_exp2 = StandardScaler()

X_train_scaled_exp2 = scaler_exp2.fit_transform(X_train_exp2)
X_test_scaled_exp2 = scaler_exp2.transform(X_test_exp2)

# ==================================================
# ENTRAINEMENT DU GMM
# ==================================================

gmm_exp2 = GaussianMixture(
    n_components=3,
    covariance_type="full",
    n_init=10,
    max_iter=500,
    random_state=42,
    reg_covar=1e-6
)

gmm_exp2.fit(X_train_scaled_exp2)

# Prédiction
y_pred_exp2 = gmm_exp2.predict(X_test_scaled_exp2)

# ==================================================
# EVALUATION
# ==================================================

ari_exp2 = adjusted_rand_score(
    y_test_exp2,
    y_pred_exp2
)

cm_exp2 = confusion_matrix(
    y_test_exp2,
    y_pred_exp2,
    labels=[0, 1, 2]
)

print("\n========== RESULTATS EXPERIENCE 2 ==========")
print("Convergence :", gmm_exp2.converged_)
print("ARI :", round(ari_exp2, 4))

print("\nMatrice de confusion :")
print(cm_exp2)

print("\nRépartition des régimes détectés :")
print(
    pd.Series(y_pred_exp2)
    .value_counts()
    .sort_index()
)

print("\n========== COMPARAISON ==========")
print("ARI expérience initiale :", 0.2665)
print("ARI expérience 2 :", round(ari_exp2, 4))
print("Variation :", round(ari_exp2 - 0.2665, 4))


# ==================================================
# 11. EXPERIENCE 3 : COMPARAISON DES SEPARATIONS
# ==================================================

print("\n========== EXPERIENCE 3 : COMPARAISON ==========")

factors = [1, 2, 3, 4, 5]

# Même bruit aléatoire pour tous les facteurs
rng = np.random.default_rng(42)
standard_noise = rng.standard_normal((N, 2))

mean_center = means.mean(axis=0)

results = []

for factor in factors:

    # Modifier uniquement la séparation des moyennes
    means_current = mean_center + factor * (means - mean_center)

    # Générer les observations
    observations_current = np.zeros((N, 2))

    for t in range(N):
        state = hidden_states[t]
        L = np.linalg.cholesky(covariances[state])

        observations_current[t] = (
            means_current[state] + L @ standard_noise[t]
        )

    # Préparation des données
    X_current = observations_current

    X_train_current = X_current[:split_index]
    X_test_current = X_current[split_index:]

    y_test_current = hidden_states[split_index:]

    # Normalisation
    scaler_current = StandardScaler()

    X_train_scaled_current = scaler_current.fit_transform(
        X_train_current
    )

    X_test_scaled_current = scaler_current.transform(
        X_test_current
    )

    # Entraînement GMM
    model = GaussianMixture(
        n_components=3,
        covariance_type="full",
        n_init=10,
        max_iter=500,
        random_state=42,
        reg_covar=1e-6
    )

    model.fit(X_train_scaled_current)

    # Prédiction
    predictions = model.predict(X_test_scaled_current)

    # Evaluation
    score = adjusted_rand_score(
        y_test_current,
        predictions
    )

    results.append({
        "Separation": factor,
        "ARI": score,
        "Convergence": model.converged_
    })

    print(
        f"Facteur {factor} | "
        f"ARI = {score:.4f} | "
        f"Convergence = {model.converged_}"
    )

# Tableau comparatif
results_df = pd.DataFrame(results)

print("\n========== TABLEAU COMPARATIF ==========")
print(results_df.to_string(index=False))

# Visualisation
plt.figure(figsize=(9, 5))

plt.plot(
    results_df["Separation"],
    results_df["ARI"],
    marker="o",
    linewidth=2
)

plt.xlabel("Facteur de séparation")
plt.ylabel("Adjusted Rand Index")
plt.title("Influence de la séparation des régimes sur le GMM")
plt.xticks(factors)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==================================================
# 12. EXPERIENCE 4 : COMPARAISON DES COVARIANCES
# ==================================================

print("\n========== EXPERIENCE 4 : COVARIANCE TYPE ==========")

# On fixe le facteur de séparation à 3
factor = 3

mean_center = means.mean(axis=0)

means_cov = mean_center + factor * (means - mean_center)

# Même bruit aléatoire pour cette expérience
rng = np.random.default_rng(42)
standard_noise = rng.standard_normal((N, 2))

observations_cov = np.zeros((N, 2))

for t in range(N):
    state = hidden_states[t]
    L = np.linalg.cholesky(covariances[state])

    observations_cov[t] = (
        means_cov[state] + L @ standard_noise[t]
    )

# Découpage chronologique
X_train_cov = observations_cov[:split_index]
X_test_cov = observations_cov[split_index:]

y_test_cov = hidden_states[split_index:]

# Normalisation
scaler_cov = StandardScaler()

X_train_scaled_cov = scaler_cov.fit_transform(X_train_cov)
X_test_scaled_cov = scaler_cov.transform(X_test_cov)

# Comparaison des types de covariance
covariance_types = ["full", "diag", "spherical", "tied"]

results_cov = []

for cov_type in covariance_types:

    model = GaussianMixture(
        n_components=3,
        covariance_type=cov_type,
        n_init=10,
        max_iter=500,
        random_state=42,
        reg_covar=1e-6
    )

    model.fit(X_train_scaled_cov)

    predictions = model.predict(X_test_scaled_cov)

    ari_score = adjusted_rand_score(
        y_test_cov,
        predictions
    )

    results_cov.append({
        "Covariance_Type": cov_type,
        "ARI": ari_score,
        "BIC": model.bic(X_train_scaled_cov),
        "Convergence": model.converged_
    })

    print(
        f"{cov_type} | "
        f"ARI = {ari_score:.4f} | "
        f"BIC = {model.bic(X_train_scaled_cov):.2f} | "
        f"Convergence = {model.converged_}"
    )

# Tableau comparatif
results_cov_df = pd.DataFrame(results_cov)

print("\n========== COMPARAISON DES COVARIANCES ==========")
print(
    results_cov_df
    .sort_values("ARI", ascending=False)
    .to_string(index=False)
)


# ==================================================
# 13. EXPERIENCE 5 : NOMBRE DE COMPOSANTES
# ==================================================

print("\n========== EXPERIENCE 5 : NOMBRE DE COMPOSANTES ==========")

n_components_list = [2, 3, 4]

results_components = []

for n_comp in n_components_list:

    model = GaussianMixture(
        n_components=n_comp,
        covariance_type="full",
        n_init=10,
        max_iter=500,
        random_state=42,
        reg_covar=1e-6
    )

    model.fit(X_train_scaled_cov)

    predictions = model.predict(X_test_scaled_cov)

    ari_score = adjusted_rand_score(
        y_test_cov,
        predictions
    )

    bic_score = model.bic(X_train_scaled_cov)
    aic_score = model.aic(X_train_scaled_cov)

    results_components.append({
        "Components": n_comp,
        "ARI": ari_score,
        "BIC": bic_score,
        "AIC": aic_score,
        "Convergence": model.converged_
    })

    print(
        f"Composantes : {n_comp} | "
        f"ARI : {ari_score:.4f} | "
        f"BIC : {bic_score:.2f} | "
        f"AIC : {aic_score:.2f} | "
        f"Convergence : {model.converged_}"
    )

# Tableau comparatif
results_components_df = pd.DataFrame(results_components)

print("\n========== COMPARAISON FINALE ==========")
print(results_components_df.to_string(index=False))

# Meilleurs modèles selon les critères
print("\nMeilleur modèle selon ARI :")
print(
    results_components_df.loc[
        results_components_df["ARI"].idxmax()
    ]
)

print("\nMeilleur modèle selon BIC :")
print(
    results_components_df.loc[
        results_components_df["BIC"].idxmin()
    ]
)

print("\nMeilleur modèle selon AIC :")
print(
    results_components_df.loc[
        results_components_df["AIC"].idxmin()
    ]
)

P_high = np.array([
    [0.99, 0.008, 0.002],
    [0.008, 0.985, 0.007],
    [0.002, 0.008, 0.990]
])
P_initial = np.array([
    [0.96, 0.03, 0.01],
    [0.03, 0.94, 0.03],
    [0.02, 0.08, 0.90]
])
P_low = np.array([
    [0.70, 0.20, 0.10],
    [0.20, 0.60, 0.20],
    [0.15, 0.25, 0.60]
])


# ==================================================
# 13. EXPERIENCE 6 : PERSISTANCE DES REGIMES
# ==================================================

transition_scenarios = {
    "Forte persistance": P_high,
    "Persistance initiale": P_initial,
    "Faible persistance": P_low
}

print("\n========== VERIFICATION DES MATRICES ==========")

for name, matrix in transition_scenarios.items():
    print(f"\n{name} :")
    print(matrix)
    print("Somme des lignes :", matrix.sum(axis=1))


# ==================================================
# 14. GENERATION DES SEQUENCES DE REGIMES
# ==================================================

print("\n========== GENERATION DES REGIMES ==========")

hidden_states_scenarios = {}

for i, (name, matrix) in enumerate(transition_scenarios.items()):

    # Générateur reproductible pour chaque scénario
    rng = np.random.default_rng(100 + i)

    states = np.zeros(N, dtype=int)

    # Même régime initial pour les trois scénarios
    states[0] = 0

    # Génération selon la chaîne de Markov
    for t in range(1, N):
        previous_state = states[t - 1]

        states[t] = rng.choice(
            N_REGIMES,
            p=matrix[previous_state]
        )

    hidden_states_scenarios[name] = states

    print(f"\n{name}")
    print("Répartition des régimes :")
    print(
        pd.Series(states)
        .value_counts()
        .sort_index()
    )

    print("\nProportions (%) :")
    print(
        pd.Series(states)
        .value_counts(normalize=True)
        .sort_index()
        .mul(100)
        .round(2)
    )

    # Nombre de changements de régime
    changes = np.sum(states[1:] != states[:-1])

    print("Nombre de changements :", changes)
    print("Taux de changement (%) :", round(changes / (N - 1) * 100, 2))


# ==================================================
# 15. GENERATION DES OBSERVATIONS PAR SCENARIO
# ==================================================

print("\n========== GENERATION DES OBSERVATIONS ==========")

factor = 3
mean_center = means.mean(axis=0)

means_exp = mean_center + factor * (means - mean_center)

# Même bruit de base pour les trois scénarios
rng = np.random.default_rng(42)
standard_noise = rng.standard_normal((N, 2))

observations_scenarios = {}

for name, states in hidden_states_scenarios.items():

    observations_current = np.zeros((N, 2))

    for t in range(N):

        state = states[t]

        L = np.linalg.cholesky(covariances[state])

        observations_current[t] = (
            means_exp[state] + L @ standard_noise[t]
        )

    observations_scenarios[name] = observations_current

    print(f"\n{name}")
    print("Dimensions :", observations_current.shape)

    # Vérification des moyennes empiriques
    df_current = pd.DataFrame(
        observations_current,
        columns=["Market_Return", "Volatility_Factor"]
    )

    df_current["True_Regime"] = states

    print("\nStatistiques par régime :")
    print(
        df_current.groupby("True_Regime")[
            ["Market_Return", "Volatility_Factor"]
        ].agg(["mean", "std"]).round(5)
    )


# ==================================================
# 16. EVALUATION DU GMM SELON LA PERSISTANCE
# ==================================================

print("\n========== EXPERIENCE 6 : EVALUATION GMM ==========")

results_persistence = []

split_index = int(0.70 * N)

for name, observations_current in observations_scenarios.items():

    states = hidden_states_scenarios[name]

    # Découpage chronologique
    X_train_current = observations_current[:split_index]
    X_test_current = observations_current[split_index:]

    y_test_current = states[split_index:]

    # Normalisation sans fuite d'information
    scaler_current = StandardScaler()

    X_train_scaled = scaler_current.fit_transform(
        X_train_current
    )

    X_test_scaled = scaler_current.transform(
        X_test_current
    )

    # Entraînement GMM
    model = GaussianMixture(
        n_components=3,
        covariance_type="full",
        n_init=10,
        max_iter=500,
        random_state=42,
        reg_covar=1e-6
    )

    model.fit(X_train_scaled)

    # Prédictions
    predictions = model.predict(X_test_scaled)

    # Evaluation
    ari = adjusted_rand_score(
        y_test_current,
        predictions
    )

    cm = confusion_matrix(
        y_test_current,
        predictions,
        labels=[0, 1, 2]
    )

    results_persistence.append({
        "Scenario": name,
        "ARI": ari,
        "BIC": model.bic(X_train_scaled),
        "AIC": model.aic(X_train_scaled),
        "Convergence": model.converged_
    })

    print(f"\n--- {name} ---")
    print("ARI :", round(ari, 4))
    print("BIC :", round(model.bic(X_train_scaled), 2))
    print("AIC :", round(model.aic(X_train_scaled), 2))

    print("\nMatrice de confusion :")
    print(cm)

# Tableau final
results_persistence_df = pd.DataFrame(results_persistence)

print("\n========== COMPARAISON FINALE ==========")
print(results_persistence_df.to_string(index=False))

# Graphique comparatif
plt.figure(figsize=(9, 5))

plt.bar(
    results_persistence_df["Scenario"],
    results_persistence_df["ARI"]
)

plt.ylabel("Adjusted Rand Index")
plt.xlabel("Scénario de persistance")
plt.title("Influence de la persistance sur les performances du GMM")
plt.ylim(0, 1)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


print("\n========== REPARTITION TRAIN / TEST ==========")

split_index = int(0.70 * N)

for name, states in hidden_states_scenarios.items():

    train_states = states[:split_index]
    test_states = states[split_index:]

    print(f"\n--- {name} ---")

    print("Train :")
    print(
        pd.Series(train_states)
        .value_counts(normalize=True)
        .sort_index()
        .round(3)
    )

    print("Test :")
    print(
        pd.Series(test_states)
        .value_counts(normalize=True)
        .sort_index()
        .round(3)
    )

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

print("\n========== EXPERIENCE 7 : CHRONOLOGIQUE VS ALEATOIRE ==========")

results_split = []

for name, observations_current in observations_scenarios.items():

    states = hidden_states_scenarios[name]

    # Deux découpages sur les mêmes observations
    splits = {
        "Chronologique": (
            np.arange(int(0.70 * N)),
            np.arange(int(0.70 * N), N)
        )
    }

    train_idx, test_idx = train_test_split(
        np.arange(N),
        test_size=0.30,
        random_state=42,
        stratify=states
    )

    splits["Aleatoire"] = (train_idx, test_idx)

    for split_name, (train_idx, test_idx) in splits.items():

        X_train = observations_current[train_idx]
        X_test = observations_current[test_idx]

        y_train = states[train_idx]
        y_test = states[test_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = GaussianMixture(
            n_components=3,
            covariance_type="full",
            n_init=10,
            max_iter=500,
            random_state=42,
            reg_covar=1e-6
        )

        model.fit(X_train_scaled)
        predictions = model.predict(X_test_scaled)

        ari = adjusted_rand_score(y_test, predictions)

        results_split.append({
            "Scenario": name,
            "Decoupage": split_name,
            "ARI": ari
        })

        print(
            f"{name} | {split_name} | ARI = {ari:.4f}"
        )

results_split_df = pd.DataFrame(results_split)

print("\n========== TABLEAU COMPARATIF ==========")
print(results_split_df.pivot(
    index="Scenario",
    columns="Decoupage",
    values="ARI"
))


# ============================================================
# EXPERIENCE 8 : ROBUSTESSE SUR 10 REPETITIONS
# ============================================================

print("\n========== EXPERIENCE 8 : ROBUSTESSE GMM ==========")

results_robustness = []

seeds = range(10)
split_index = int(0.70 * N)

for scenario_name, observations_current in observations_scenarios.items():

    states = hidden_states_scenarios[scenario_name]

    for seed in seeds:

        # Découpage chronologique
        chronological_train = np.arange(split_index)
        chronological_test = np.arange(split_index, N)

        # Découpage aléatoire
        random_train, random_test = train_test_split(
            np.arange(N),
            test_size=0.30,
            random_state=seed,
            stratify=states
        )

        splits = {
            "Chronologique": (
                chronological_train,
                chronological_test
            ),
            "Aleatoire": (
                random_train,
                random_test
            )
        }

        for split_name, (train_idx, test_idx) in splits.items():

            X_train = observations_current[train_idx]
            X_test = observations_current[test_idx]

            y_test = states[test_idx]

            # Normalisation sans fuite de données
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Entraînement GMM
            model = GaussianMixture(
                n_components=3,
                covariance_type="full",
                n_init=10,
                max_iter=500,
                random_state=seed,
                reg_covar=1e-6
            )

            model.fit(X_train_scaled)

            predictions = model.predict(X_test_scaled)

            ari = adjusted_rand_score(
                y_test,
                predictions
            )

            results_robustness.append({
                "Scenario": scenario_name,
                "Decoupage": split_name,
                "Seed": seed,
                "ARI": ari
            })

# Résultats détaillés
results_robustness_df = pd.DataFrame(results_robustness)

# Statistiques descriptives
summary_robustness = (
    results_robustness_df
    .groupby(["Scenario", "Decoupage"])["ARI"]
    .agg(
        ARI_moyen="mean",
        Ecart_type="std",
        ARI_min="min",
        ARI_max="max"
    )
    .reset_index()
)

print("\n========== SYNTHESE DES 10 REPETITIONS ==========")
print(summary_robustness.round(4).to_string(index=False))

# Graphique comparatif des ARI moyens
plt.figure(figsize=(12, 6))

for split_name in ["Chronologique", "Aleatoire"]:

    subset = summary_robustness[
        summary_robustness["Decoupage"] == split_name
    ]

    plt.bar(
        subset["Scenario"] + " - " + split_name,
        subset["ARI_moyen"],
        label=split_name
    )

plt.ylabel("ARI moyen")
plt.title("Robustesse du GMM sur 10 répétitions")
plt.xticks(rotation=25, ha="right")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# EXPERIENCE 9 : SIMULATIONS INDEPENDANTES
# ============================================================

print("\n========== EXPERIENCE 9 : SIMULATIONS INDEPENDANTES ==========")

N_SIMULATIONS = 30
split_index = int(0.70 * N)

results_independent = []

factor = 3
mean_center = means.mean(axis=0)
means_exp = mean_center + factor * (means - mean_center)

for scenario_index, (scenario_name, transition_matrix) in enumerate(
    transition_scenarios.items()
):

    print(f"\n--- {scenario_name} ---")

    for simulation in range(N_SIMULATIONS):

        seed = 1000 + scenario_index * 100 + simulation

        rng = np.random.default_rng(seed)

        # 1. Génération d'une nouvelle séquence de régimes
        states = np.zeros(N, dtype=int)
        states[0] = 0

        for t in range(1, N):
            states[t] = rng.choice(
                N_REGIMES,
                p=transition_matrix[states[t - 1]]
            )

        # 2. Génération de nouvelles observations
        standard_noise = rng.standard_normal((N, 2))
        observations = np.zeros((N, 2))

        for t in range(N):
            state = states[t]

            L = np.linalg.cholesky(covariances[state])

            observations[t] = (
                means_exp[state]
                + L @ standard_noise[t]
            )

        # 3. Découpage chronologique
        X_train = observations[:split_index]
        X_test = observations[split_index:]

        y_test = states[split_index:]

        # 4. Normalisation sans fuite de données
        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 5. Entraînement du GMM
        model = GaussianMixture(
            n_components=3,
            covariance_type="full",
            n_init=10,
            max_iter=500,
            random_state=42,
            reg_covar=1e-6
        )

        model.fit(X_train_scaled)

        # 6. Prédiction et évaluation
        predictions = model.predict(X_test_scaled)

        ari = adjusted_rand_score(y_test, predictions)

        results_independent.append({
            "Scenario": scenario_name,
            "Simulation": simulation + 1,
            "ARI": ari,
            "Convergence": model.converged_
        })

# 7. Tableau détaillé
results_independent_df = pd.DataFrame(results_independent)

# 8. Statistiques descriptives
summary_independent = (
    results_independent_df
    .groupby("Scenario")["ARI"]
    .agg(
        ARI_moyen="mean",
        Ecart_type="std",
        ARI_min="min",
        ARI_max="max"
    )
    .reset_index()
)

print("\n========== SYNTHESE DES SIMULATIONS ==========")
print(summary_independent.round(4).to_string(index=False))

# 9. Taux de convergence
convergence_summary = (
    results_independent_df
    .groupby("Scenario")["Convergence"]
    .mean()
    .mul(100)
)

print("\n========== TAUX DE CONVERGENCE ==========")
print(convergence_summary.round(2))

# 10. Visualisation
plt.figure(figsize=(11, 6))

for scenario_name in transition_scenarios.keys():

    subset = results_independent_df[
        results_independent_df["Scenario"] == scenario_name
    ]

    plt.hist(
        subset["ARI"],
        bins=10,
        alpha=0.5,
        label=scenario_name
    )

plt.xlabel("ARI")
plt.ylabel("Nombre de simulations")
plt.title("Distribution des ARI sur 30 simulations indépendantes")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
