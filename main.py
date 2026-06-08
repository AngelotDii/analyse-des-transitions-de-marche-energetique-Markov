"""
main.py
-------
Script principal — Analyse des Transitions de Marché Énergétique
                   via le Modèle de Markov

Plan d'exécution :
    1. Génération / chargement des données
    2. Discrétisation en séquence d'états
    3. Estimation de la matrice de transition
    4. Calcul de la distribution stationnaire
    5. Calibrage : X = A·x1 + B·x2 + C·x3 + ε
    6. Simulation Monte Carlo
    7. Visualisations et rapport

Auteur  : Groupe — Méthodes Avancées d'Analyse de Données
Date    : 2025-2026
"""

import os
import numpy as np

from src.data_loader import generate_synthetic_data, split_train_test
from src.markov_model import MarkovEnergyModel
from src.calibration import MarkovCalibration
from src.visualization import (
    plot_transition_matrix,
    plot_stationary_distribution,
    plot_simulated_trajectories,
    plot_calibration_fit,
)

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SAVE_FIGURES = True   # Mettre False pour afficher sans sauvegarder
N_YEARS     = 30      # Années de données synthétiques
N_SIM       = 500     # Trajectoires Monte Carlo
N_STEPS_SIM = 40      # Longueur de chaque trajectoire


def main():
    print("\n" + "=" * 60)
    print("  ANALYSE DES TRANSITIONS ÉNERGÉTIQUES — MODÈLE DE MARKOV")
    print("=" * 60)

    # ------------------------------------------------------------------
    # ÉTAPE 1 : Données
    # ------------------------------------------------------------------
    print("\n[ÉTAPE 1] Chargement des données...")
    df = generate_synthetic_data(n_years=N_YEARS, seed=42)
    df_train, df_test = split_train_test(df, test_ratio=0.2)

    # ------------------------------------------------------------------
    # ÉTAPE 2 : Discrétisation
    # ------------------------------------------------------------------
    print("\n[ÉTAPE 2] Discrétisation en états discrets...")
    model = MarkovEnergyModel()
    sequence_train = model.discretize(
        df_train,
        col_fossile="part_fossile",
        col_renouv="part_renouvelable",
        col_nucleaire="part_nucleaire",
    )
    print(f"  Séquence (train) : longueur = {len(sequence_train)}")
    print(f"  Distribution états : "
          f"Fossile={np.sum(sequence_train==0)}, "
          f"Renouv.={np.sum(sequence_train==1)}, "
          f"Nucl.={np.sum(sequence_train==2)}")

    # ------------------------------------------------------------------
    # ÉTAPE 3 : Estimation de la matrice de transition
    # ------------------------------------------------------------------
    print("\n[ÉTAPE 3] Estimation de la matrice de transition...")
    P = model.fit(sequence_train)

    path_matrix = os.path.join(OUTPUT_DIR, "matrice_transition.png") \
        if SAVE_FIGURES else None
    plot_transition_matrix(P, save_path=path_matrix)

    # ------------------------------------------------------------------
    # ÉTAPE 4 : Distribution stationnaire
    # ------------------------------------------------------------------
    print("\n[ÉTAPE 4] Calcul de la distribution stationnaire...")
    pi_stat = model.stationary_distribution()
    model.summary()

    path_stat = os.path.join(OUTPUT_DIR, "distribution_stationnaire.png") \
        if SAVE_FIGURES else None
    plot_stationary_distribution(pi_stat, save_path=path_stat)

    # ------------------------------------------------------------------
    # ÉTAPE 5 : Calibrage X = Ax1 + Bx2 + Cx3 + ε
    # ------------------------------------------------------------------
    print("\n[ÉTAPE 5] Calibrage : X = A·x1 + B·x2 + C·x3 + ε...")
    cal = MarkovCalibration()

    X_target = df_train["prix_spot"].values
    x1 = df_train["part_fossile"].values
    x2 = df_train["part_renouvelable"].values
    x3 = df_train["part_nucleaire"].values

    results = cal.fit_ols(X_target, x1, x2, x3)
    cal.summary()

    # Validation sur le test set
    X_pred_test = cal.predict(
        df_test["part_fossile"].values,
        df_test["part_renouvelable"].values,
        df_test["part_nucleaire"].values,
    )

    path_calib = os.path.join(OUTPUT_DIR, "calibrage_fit.png") \
        if SAVE_FIGURES else None
    plot_calibration_fit(
        df_test["prix_spot"].values,
        X_pred_test,
        results["R2"],
        save_path=path_calib,
    )

    # ------------------------------------------------------------------
    # ÉTAPE 6 : Simulation Monte Carlo
    # ------------------------------------------------------------------
    print(f"\n[ÉTAPE 6] Simulation Monte Carlo "
          f"({N_SIM} trajectoires, {N_STEPS_SIM} pas)...")
    trajectories = model.simulate(
        n_steps=N_STEPS_SIM,
        n_simulations=N_SIM,
        seed=42,
    )

    path_sim = os.path.join(OUTPUT_DIR, "trajectoires_simulees.png") \
        if SAVE_FIGURES else None
    plot_simulated_trajectories(trajectories, n_display=15,
                                save_path=path_sim)

    # ------------------------------------------------------------------
    # RAPPORT FINAL
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  RAPPORT FINAL")
    print("=" * 60)
    print(f"\n  📊 Matrice de transition estimée :")
    for i in range(3):
        row_str = "  ".join(f"{model.P[i,j]:.4f}" for j in range(3))
        print(f"    [{row_str}]")

    print(f"\n  📈 Distribution stationnaire :")
    names = ["Fossile", "Renouvelable", "Nucléaire"]
    for i, name in enumerate(names):
        print(f"    {name:15} : {pi_stat[i]:.4f} ({pi_stat[i]*100:.1f}%)")

    print(f"\n  🔧 Paramètres calibrés :")
    print(f"    A (Fossile)      = {results['A']:.6f}")
    print(f"    B (Renouvelable) = {results['B']:.6f}")
    print(f"    C (Nucléaire)    = {results['C']:.6f}")
    print(f"    R²               = {results['R2']:.4f}")

    print(f"\n  💾 Fichiers sauvegardés dans : ./{OUTPUT_DIR}/")
    print("=" * 60)
    print("  ✅ Analyse complète terminée avec succès.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
