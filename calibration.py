"""
calibration.py
--------------
Calibrage du modèle : X = A·x1 + B·x2 + C·x3 + ε

Auteur  : Groupe — Méthodes Avancées d'Analyse de Données
Date    : 2025-2026
"""

import numpy as np
import pandas as pd
from scipy import stats


class MarkovCalibration:
    """
    Calibrage des paramètres A, B, C du modèle linéaire :

        X = A·x1 + B·x2 + C·x3 + ε

    Où :
        X  = variable cible (ex: prix spot, part de marché)
        x1 = variable liée à l'état Fossile
        x2 = variable liée à l'état Renouvelable
        x3 = variable liée à l'état Nucléaire
        ε  = terme d'erreur stochastique ~ N(0, σ²)
    """

    def __init__(self):
        self.A = None      # Coefficient Fossile
        self.B = None      # Coefficient Renouvelable
        self.C = None      # Coefficient Nucléaire
        self.residuals = None
        self.r_squared = None
        self.std_errors = None

    # ------------------------------------------------------------------
    # ESTIMATION OLS (Moindres Carrés Ordinaires)
    # ------------------------------------------------------------------
    def fit_ols(self, X_target: np.ndarray,
                x1: np.ndarray,
                x2: np.ndarray,
                x3: np.ndarray) -> dict:
        """
        Estime A, B, C par OLS :
            min ||X - (A·x1 + B·x2 + C·x3)||²

        Parameters
        ----------
        X_target : variable cible (n,)
        x1, x2, x3 : variables explicatives (n,)

        Returns
        -------
        dict : résultats de la calibration
        """
        n = len(X_target)

        # Matrice de design [x1, x2, x3]
        design_matrix = np.column_stack([x1, x2, x3])

        # Solution OLS : β = (X^T X)^(-1) X^T y
        coeffs, residuals_ss, rank, sv = np.linalg.lstsq(
            design_matrix, X_target, rcond=None
        )

        self.A, self.B, self.C = coeffs

        # Prédictions et résidus
        X_pred = design_matrix @ coeffs
        self.residuals = X_target - X_pred

        # R² (coefficient de détermination)
        ss_res = np.sum(self.residuals ** 2)
        ss_tot = np.sum((X_target - X_target.mean()) ** 2)
        self.r_squared = 1 - ss_res / ss_tot if ss_tot != 0 else 0

        # Erreurs standards des coefficients
        sigma2 = ss_res / (n - 3)
        cov_matrix = sigma2 * np.linalg.pinv(design_matrix.T @ design_matrix)
        self.std_errors = np.sqrt(np.diag(cov_matrix))

        # Statistiques t
        t_stats = coeffs / self.std_errors
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=n - 3))

        return {
            "A": self.A,
            "B": self.B,
            "C": self.C,
            "R2": self.r_squared,
            "std_errors": self.std_errors,
            "t_stats": t_stats,
            "p_values": p_values,
            "n_obs": n,
        }

    # ------------------------------------------------------------------
    # PRÉDICTION
    # ------------------------------------------------------------------
    def predict(self, x1: np.ndarray,
                x2: np.ndarray,
                x3: np.ndarray) -> np.ndarray:
        """
        Calcule X_prédit = A·x1 + B·x2 + C·x3

        Parameters
        ----------
        x1, x2, x3 : nouvelles observations

        Returns
        -------
        X_pred : prédictions (n,)
        """
        if self.A is None:
            raise ValueError("Modèle non calibré. Appelez d'abord fit_ols().")
        return self.A * x1 + self.B * x2 + self.C * x3

    # ------------------------------------------------------------------
    # RÉSUMÉ
    # ------------------------------------------------------------------
    def summary(self) -> None:
        """Affiche le résumé de la calibration."""
        if self.A is None:
            print("Modèle non calibré.")
            return

        print("=" * 55)
        print("   CALIBRAGE : X = A·x1 + B·x2 + C·x3 + ε")
        print("=" * 55)
        print(f"\n  A (Fossile)      : {self.A:>10.6f}  "
              f"(SE = {self.std_errors[0]:.6f})")
        print(f"  B (Renouvelable) : {self.B:>10.6f}  "
              f"(SE = {self.std_errors[1]:.6f})")
        print(f"  C (Nucléaire)    : {self.C:>10.6f}  "
              f"(SE = {self.std_errors[2]:.6f})")
        print(f"\n  R²               : {self.r_squared:.4f}")
        print(f"  σ résidus        : {self.residuals.std():.6f}")
        print("=" * 55)


# ------------------------------------------------------------------
# TEST RAPIDE
# ------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(0)
    n = 100

    # Données synthétiques
    x1 = np.random.uniform(30, 70, n)   # part fossile
    x2 = np.random.uniform(10, 50, n)   # part renouvelable
    x3 = np.random.uniform(5, 30, n)    # part nucléaire
    eps = np.random.normal(0, 2, n)

    # Vrais paramètres : A=0.35, B=0.45, C=0.20
    X = 0.35 * x1 + 0.45 * x2 + 0.20 * x3 + eps

    cal = MarkovCalibration()
    results = cal.fit_ols(X, x1, x2, x3)
    cal.summary()

    print(f"\n  Vrais paramètres : A=0.35, B=0.45, C=0.20")
    print(f"  Estimés          : A={results['A']:.4f}, "
          f"B={results['B']:.4f}, C={results['C']:.4f}")
