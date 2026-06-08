"""
visualization.py
----------------
Visualisation des résultats du Modèle de Markov énergétique.

Auteur  : Groupe — Méthodes Avancées d'Analyse de Données
Date    : 2025-2026
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os


COLORS = {
    0: "#D95F02",   # Fossile — orange
    1: "#1B9E77",   # Renouvelable — vert
    2: "#7570B3",   # Nucléaire — violet
}
STATE_NAMES = {0: "Fossile", 1: "Renouvelable", 2: "Nucléaire"}


def plot_transition_matrix(P: np.ndarray,
                           save_path: str = None) -> None:
    """
    Affiche la matrice de transition sous forme de heatmap.

    Parameters
    ----------
    P         : matrice de transition (3x3)
    save_path : chemin de sauvegarde (optionnel)
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    cmap = plt.cm.Blues
    im = ax.imshow(P, cmap=cmap, vmin=0, vmax=1)

    labels = [STATE_NAMES[i] for i in range(3)]
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Vers", fontsize=12, fontweight="bold")
    ax.set_ylabel("De", fontsize=12, fontweight="bold")
    ax.set_title("Matrice de Transition — Marché Énergétique",
                 fontsize=13, fontweight="bold", pad=15)

    for i in range(3):
        for j in range(3):
            color = "white" if P[i, j] > 0.6 else "black"
            ax.text(j, i, f"{P[i, j]:.3f}",
                    ha="center", va="center",
                    fontsize=13, fontweight="bold", color=color)

    plt.colorbar(im, ax=ax, label="Probabilité de transition")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✅ Sauvegardé : {save_path}")
    plt.show()


def plot_stationary_distribution(pi_stat: np.ndarray,
                                 save_path: str = None) -> None:
    """
    Affiche la distribution stationnaire sous forme de barres.

    Parameters
    ----------
    pi_stat   : vecteur de distribution stationnaire (3,)
    save_path : chemin de sauvegarde (optionnel)
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [STATE_NAMES[i] for i in range(3)]
    colors = [COLORS[i] for i in range(3)]

    bars = ax.bar(labels, pi_stat, color=colors, edgecolor="black",
                  linewidth=0.8, width=0.5)

    for bar, val in zip(bars, pi_stat):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=12, fontweight="bold")

    ax.set_ylim(0, max(pi_stat) * 1.25)
    ax.set_ylabel("Probabilité stationnaire π*", fontsize=11)
    ax.set_title("Distribution Stationnaire — Équilibre de Long Terme",
                 fontsize=13, fontweight="bold", pad=12)
    ax.axhline(y=1/3, color="gray", linestyle="--",
               linewidth=1, label="Équipartition (1/3)")
    ax.legend(fontsize=10)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✅ Sauvegardé : {save_path}")
    plt.show()


def plot_simulated_trajectories(trajectories: np.ndarray,
                                n_display: int = 10,
                                save_path: str = None) -> None:
    """
    Affiche les trajectoires simulées du marché énergétique.

    Parameters
    ----------
    trajectories : matrice (n_simulations x n_steps)
    n_display    : nombre de trajectoires à afficher
    save_path    : chemin de sauvegarde (optionnel)
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    n_steps = trajectories.shape[1]

    for i in range(min(n_display, len(trajectories))):
        traj = trajectories[i]
        for t in range(n_steps - 1):
            color = COLORS[traj[t]]
            ax.plot([t, t + 1], [traj[t] + i * 0.05, traj[t + 1] + i * 0.05],
                    color=color, alpha=0.6, linewidth=1.2)

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels([STATE_NAMES[i] for i in range(3)], fontsize=11)
    ax.set_xlabel("Pas de temps (années)", fontsize=11)
    ax.set_title(f"Trajectoires Simulées — Monte Carlo (n={n_display})",
                 fontsize=13, fontweight="bold", pad=12)

    # Légende
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=COLORS[i], label=STATE_NAMES[i])
                       for i in range(3)]
    ax.legend(handles=legend_elements, fontsize=10, loc="upper right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✅ Sauvegardé : {save_path}")
    plt.show()


def plot_calibration_fit(X_true: np.ndarray,
                         X_pred: np.ndarray,
                         r_squared: float,
                         save_path: str = None) -> None:
    """
    Compare les valeurs réelles et prédites par le modèle calibré.

    Parameters
    ----------
    X_true    : valeurs observées
    X_pred    : valeurs prédites
    r_squared : coefficient de détermination R²
    save_path : chemin de sauvegarde (optionnel)
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Graphique 1 : Séries temporelles
    t = np.arange(len(X_true))
    axes[0].plot(t, X_true, label="Observé", color="#1F3864",
                 linewidth=1.8, alpha=0.9)
    axes[0].plot(t, X_pred, label="Prédit (X = Ax1+Bx2+Cx3)",
                 color="#D95F02", linewidth=1.8, linestyle="--", alpha=0.9)
    axes[0].set_xlabel("Observations", fontsize=11)
    axes[0].set_ylabel("X", fontsize=11)
    axes[0].set_title("Valeurs Observées vs Prédites", fontsize=12,
                      fontweight="bold")
    axes[0].legend(fontsize=10)

    # Graphique 2 : Nuage de points
    axes[1].scatter(X_true, X_pred, color="#2C4770", alpha=0.6, s=30)
    lims = [min(X_true.min(), X_pred.min()),
            max(X_true.max(), X_pred.max())]
    axes[1].plot(lims, lims, "r--", linewidth=1.5, label="Ajustement parfait")
    axes[1].set_xlabel("Valeurs observées", fontsize=11)
    axes[1].set_ylabel("Valeurs prédites", fontsize=11)
    axes[1].set_title(f"Qualité du Calibrage (R² = {r_squared:.4f})",
                      fontsize=12, fontweight="bold")
    axes[1].legend(fontsize=10)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✅ Sauvegardé : {save_path}")
    plt.show()
