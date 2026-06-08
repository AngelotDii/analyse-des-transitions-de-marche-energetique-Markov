"""
data_loader.py
--------------
Chargement, validation et prétraitement des données énergétiques.

Auteur  : Groupe — Méthodes Avancées d'Analyse de Données
Date    : 2025-2026
"""

import numpy as np
import pandas as pd


def load_energy_data(filepath: str) -> pd.DataFrame:
    """
    Charge le fichier CSV des données de mix énergétique.

    Colonnes attendues
    ------------------
    - annee       : année d'observation
    - part_fossile     : part des énergies fossiles (%)
    - part_renouvelable: part des énergies renouvelables (%)
    - part_nucleaire   : part de l'énergie nucléaire (%)
    - prix_spot        : prix spot moyen de l'électricité (€/MWh)

    Parameters
    ----------
    filepath : chemin vers le fichier CSV

    Returns
    -------
    df : DataFrame nettoyé et validé
    """
    required_cols = [
        "annee", "part_fossile",
        "part_renouvelable", "part_nucleaire", "prix_spot"
    ]

    try:
        df = pd.read_csv(filepath, sep=",", encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(f"Fichier non trouvé : {filepath}")

    # Vérification des colonnes
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    # Nettoyage
    df = df.dropna(subset=required_cols)
    df = df.sort_values("annee").reset_index(drop=True)

    # Validation des parts (doivent être entre 0 et 100)
    for col in ["part_fossile", "part_renouvelable", "part_nucleaire"]:
        df[col] = df[col].clip(0, 100)

    print(f"  ✅ {len(df)} observations chargées "
          f"({df['annee'].min()}–{df['annee'].max()})")
    return df


def generate_synthetic_data(n_years: int = 30,
                            seed: int = 42) -> pd.DataFrame:
    """
    Génère des données synthétiques réalistes pour les tests.

    Simule une transition progressive :
    fossile dominant → montée des renouvelables → stabilisation nucléaire.

    Parameters
    ----------
    n_years : nombre d'années à simuler
    seed    : graine aléatoire

    Returns
    -------
    df : DataFrame synthétique
    """
    rng = np.random.default_rng(seed)
    annees = np.arange(2000, 2000 + n_years)

    # Tendances de base (transition progressive)
    t = np.linspace(0, 1, n_years)
    fossile_base = 70 - 30 * t          # Déclin fossile : 70% → 40%
    renouv_base  = 10 + 35 * t          # Montée renouvelable : 10% → 45%
    nucleaire_base = 20 - 5 * t          # Stable nucléaire : 20% → 15%

    # Bruit stochastique
    noise_scale = 3.5
    fossile     = fossile_base  + rng.normal(0, noise_scale, n_years)
    renouvelable = renouv_base  + rng.normal(0, noise_scale, n_years)
    nucleaire   = nucleaire_base + rng.normal(0, noise_scale / 2, n_years)

    # Normalisation pour que la somme = 100%
    total = fossile + renouvelable + nucleaire
    fossile      = (fossile / total * 100).clip(0, 100)
    renouvelable = (renouvelable / total * 100).clip(0, 100)
    nucleaire    = (nucleaire / total * 100).clip(0, 100)

    # Prix spot (corrélé négativement aux renouvelables)
    prix_spot = (80 - 0.5 * renouvelable
                 + rng.normal(0, 5, n_years)).clip(20, 150)

    df = pd.DataFrame({
        "annee"             : annees,
        "part_fossile"      : fossile.round(2),
        "part_renouvelable" : renouvelable.round(2),
        "part_nucleaire"    : nucleaire.round(2),
        "prix_spot"         : prix_spot.round(2),
    })

    print(f"  ✅ Données synthétiques générées : {n_years} années "
          f"({annees[0]}–{annees[-1]})")
    return df


def split_train_test(df: pd.DataFrame,
                     test_ratio: float = 0.2):
    """
    Sépare les données en ensembles d'entraînement et de test.

    Parameters
    ----------
    df         : DataFrame complet
    test_ratio : proportion de données réservées pour le test

    Returns
    -------
    df_train, df_test : DataFrames d'entraînement et de test
    """
    n = len(df)
    split_idx = int(n * (1 - test_ratio))
    df_train = df.iloc[:split_idx].reset_index(drop=True)
    df_test  = df.iloc[split_idx:].reset_index(drop=True)

    print(f"  📊 Train : {len(df_train)} obs. | Test : {len(df_test)} obs.")
    return df_train, df_test


# ------------------------------------------------------------------
# TEST RAPIDE
# ------------------------------------------------------------------
if __name__ == "__main__":
    df = generate_synthetic_data(n_years=25)
    print(df.head(10).to_string(index=False))
    df_train, df_test = split_train_test(df, test_ratio=0.2)
