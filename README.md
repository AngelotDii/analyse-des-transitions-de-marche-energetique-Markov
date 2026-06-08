# 🔋 Analyse des Transitions de Marché Énergétique — Modèle de Markov

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Implémentation du Modèle de Markov pour l'analyse des transitions entre régimes de marché énergétique (fossile, renouvelable, nucléaire).  
> Réalisé dans le cadre du cours **Méthodes Avancées d'Analyse de Données** — Université.

---

## 📁 Structure du Projet

```
markov-energy-transitions/
│
├── src/
│   ├── markov_model.py        # Classe principale MarkovEnergyModel
│   ├── calibration.py         # Calibrage : X = Ax1 + Bx2 + Cx3 + ε
│   ├── visualization.py       # Graphiques et matrices de transition
│   └── data_loader.py         # Chargement et prétraitement des données
│
├── data/
│   └── energy_data_sample.csv # Données d'exemple (mix énergétique)
│
├── notebooks/
│   └── analyse_complete.ipynb # Jupyter Notebook — analyse pas à pas
│
├── outputs/                   # Résultats générés (graphiques, rapports)
│
├── main.py                    # Script principal d'exécution
├── requirements.txt           # Dépendances Python
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/VOTRE_USERNAME/markov-energy-transitions.git
cd markov-energy-transitions

# 2. Créer un environnement virtuel (recommandé)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Installer les dépendances
pip install -r requirements.txt
```

---

## 🚀 Utilisation

```bash
# Exécuter l'analyse complète
python main.py

# Ou ouvrir le Jupyter Notebook
jupyter notebook notebooks/analyse_complete.ipynb
```

---

## 📐 Formule de Calibrage

Le modèle utilise la formule de calibrage suivante :

```
X = A·x1 + B·x2 + C·x3 + ε
```

| Paramètre | Description                        | Valeur typique |
|-----------|------------------------------------|----------------|
| A (alpha) | Poids de l'état Fossile            | 0.35           |
| B (beta)  | Poids de l'état Renouvelable       | 0.45           |
| C (gamma) | Poids de l'état Nucléaire          | 0.20           |
| ε         | Terme d'erreur stochastique        | ~N(0, σ²)      |

---

## 📊 États du Marché

| État | Régime              | Critère                        |
|------|---------------------|--------------------------------|
| s1   | Dominance Fossile   | Part fossile > 60%             |
| s2   | Transition Renouv.  | Part renouvelable > 30%        |
| s3   | Nucléaire Stable    | Part nucléaire > 25%           |

---

## 📦 Dépendances

```
numpy>=1.21
pandas>=1.3
matplotlib>=3.4
seaborn>=0.11
scipy>=1.7
scikit-learn>=0.24
hmmlearn>=0.2.6
jupyter>=1.0
```

---

## 👤 Auteur

Réalisé dans le cadre du cours de **Méthodes Avancées d'Analyse de Données**.  
Université — Année Universitaire 2025–2026.

---

## 📄 Licence

Ce projet est sous licence MIT — voir le fichier [LICENSE](LICENSE) pour les détails.
