"""
markov_model.py
---------------
Classe principale : MarkovEnergyModel
Modèle de Markov pour l'analyse des transitions de marché énergétique.

Auteur  : Groupe — Méthodes Avancées d'Analyse de Données
Date    : 2025-2026
"""

import numpy as np
import pandas as pd


class MarkovEnergyModel:
    """
    Implémentation d'une Chaîne de Markov à temps discret
    pour modéliser les transitions entre régimes de marché énergétique.

    États possibles
    ---------------
    0 : Dominance Fossile   (part fossile > 60%)
    1 : Transition Renouvelable (part renouvelable > 30%)
    2 : Nucléaire Stabilisé (part nucléaire > 25%)
    """

    STATES = {
        0: "Fossile",
        1: "Renouvelable",
        2: "Nucléaire"
    }

    def __init__(self):
        self.n_states = 3
        self.P = None          # Matrice de transition (n x n)
        self.pi_init = None    # Distribution initiale
        self.pi_stat = None    # Distribution stationnaire

    # ------------------------------------------------------------------
    # 1. DISCRÉTISATION DES DONNÉES
    # ------------------------------------------------------------------
    def discretize(self, df: pd.DataFrame,
                   col_fossile: str,
                   col_renouv: str,
                   col_nucleaire: str) -> np.ndarray:
        """
        Convertit des séries continues de parts de marché
        en une séquence d'états discrets.

        Règle de priorité : l'état dominant est celui dont
        la part dépasse le seuil en premier dans l'ordre :
        fossile > renouvelable > nucléaire.

        Parameters
        ----------
        df            : DataFrame contenant les colonnes de parts (%)
        col_fossile   : nom de la colonne part fossile
        col_renouv    : nom de la colonne part renouvelable
        col_nucleaire : nom de la colonne part nucléaire

        Returns
        -------
        sequence : np.ndarray d'entiers {0, 1, 2}
        """
        sequence = []
        for _, row in df.iterrows():
            if row[col_fossile] > 60:
                sequence.append(0)
            elif row[col_renouv] > 30:
                sequence.append(1)
            elif row[col_nucleaire] > 25:
                sequence.append(2)
            else:
                # État le plus représenté
                vals = [row[col_fossile], row[col_renouv], row[col_nucleaire]]
                sequence.append(int(np.argmax(vals)))
        return np.array(sequence)

    # ------------------------------------------------------------------
    # 2. ESTIMATION DE LA MATRICE DE TRANSITION
    # ------------------------------------------------------------------
    def fit(self, sequence: np.ndarray) -> np.ndarray:
        """
        Estime la matrice de transition P par comptage.

        pij = nij / sum_k(nik)

        Parameters
        ----------
        sequence : séquence d'états discrets

        Returns
        -------
        P : matrice de transition (n_states x n_states)
        """
        counts = np.zeros((self.n_states, self.n_states))

        for t in range(len(sequence) - 1):
            i = sequence[t]
            j = sequence[t + 1]
            counts[i, j] += 1

        # Normalisation par ligne (gestion division par zéro)
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        self.P = counts / row_sums

        # Distribution initiale
        self.pi_init = np.zeros(self.n_states)
        self.pi_init[sequence[0]] = 1.0

        return self.P

    # ------------------------------------------------------------------
    # 3. DISTRIBUTION STATIONNAIRE
    # ------------------------------------------------------------------
    def stationary_distribution(self) -> np.ndarray:
        """
        Calcule la distribution stationnaire π* telle que :
            π* · P = π*   et   sum(π*) = 1

        Méthode : résolution du système linéaire par moindres carrés.

        Returns
        -------
        pi_stat : vecteur de distribution stationnaire
        """
        if self.P is None:
            raise ValueError("Modèle non ajusté. Appelez d'abord fit().")

        n = self.n_states
        # (P^T - I) · π = 0  avec contrainte sum(π) = 1
        A = (self.P.T - np.eye(n))
        A = np.vstack([A.T, np.ones(n)])
        b = np.append(np.zeros(n), 1)

        self.pi_stat, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        self.pi_stat = np.abs(self.pi_stat)
        self.pi_stat /= self.pi_stat.sum()  # Renormalisation

        return self.pi_stat

    # ------------------------------------------------------------------
    # 4. SIMULATION MONTE CARLO
    # ------------------------------------------------------------------
    def simulate(self, n_steps: int = 50,
                 n_simulations: int = 1000,
                 initial_state: int = None,
                 seed: int = 42) -> np.ndarray:
        """
        Génère N trajectoires simulées de longueur T.

        Parameters
        ----------
        n_steps       : longueur de chaque trajectoire
        n_simulations : nombre de trajectoires simulées
        initial_state : état de départ (None = aléatoire selon pi_init)
        seed          : graine aléatoire pour reproductibilité

        Returns
        -------
        trajectories : matrice (n_simulations x n_steps) d'états
        """
        if self.P is None:
            raise ValueError("Modèle non ajusté. Appelez d'abord fit().")

        rng = np.random.default_rng(seed)
        trajectories = np.zeros((n_simulations, n_steps), dtype=int)

        for sim in range(n_simulations):
            if initial_state is None:
                state = rng.choice(self.n_states, p=self.pi_init)
            else:
                state = initial_state

            for t in range(n_steps):
                trajectories[sim, t] = state
                state = rng.choice(self.n_states, p=self.P[state])

        return trajectories

    # ------------------------------------------------------------------
    # 5. RÉSUMÉ DU MODÈLE
    # ------------------------------------------------------------------
    def summary(self) -> None:
        """Affiche un résumé du modèle estimé."""
        print("=" * 55)
        print("   MODÈLE DE MARKOV — TRANSITIONS ÉNERGÉTIQUES")
        print("=" * 55)

        if self.P is not None:
            print("\n📊 Matrice de Transition P :")
            header = f"{'':15}" + "".join(
                f"{self.STATES[j]:>15}" for j in range(self.n_states)
            )
            print(header)
            for i in range(self.n_states):
                row = f"{self.STATES[i]:15}" + "".join(
                    f"{self.P[i, j]:>15.4f}" for j in range(self.n_states)
                )
                print(row)

        if self.pi_stat is not None:
            print("\n📈 Distribution Stationnaire π* :")
            for i in range(self.n_states):
                bar = "█" * int(self.pi_stat[i] * 30)
                print(f"  {self.STATES[i]:15} {self.pi_stat[i]:.4f}  {bar}")

        print("=" * 55)


# ------------------------------------------------------------------
# TEST RAPIDE
# ------------------------------------------------------------------
if __name__ == "__main__":
    # Données synthétiques — séquence d'états observés
    np.random.seed(42)
    test_sequence = np.array([
        0, 0, 0, 1, 0, 0, 1, 1, 2, 0,
        0, 1, 1, 1, 2, 2, 1, 0, 0, 0,
        1, 1, 2, 2, 2, 1, 1, 0, 0, 1
    ])

    model = MarkovEnergyModel()
    P = model.fit(test_sequence)
    pi = model.stationary_distribution()
    model.summary()

    trajectories = model.simulate(n_steps=20, n_simulations=5)
    print("\n🎲 5 trajectoires simulées (20 pas) :")
    for i, traj in enumerate(trajectories):
        states_str = " → ".join(
            MarkovEnergyModel.STATES[s] for s in traj[:6]
        )
        print(f"  Sim {i+1}: {states_str} ...")
