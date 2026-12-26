"""
pso_utils/problem.py : description d'une instance du problème.

Contenu
-------
Problem : coûts, gains, échéance, fonctions du modèle (fitness, repair,
          générateur de plan), conversions plan <-> matrice, évaluation.

Conventions
-----------
- M : nombre de missions, H : nombre d'hélicoptères réels
- Véhicules : indices 0..H-1 = hélicoptères, indice H = véhicule fictif
- Plan : tableau d'entiers (M,), plan[m] = véhicule de la mission m
- Matrice de position : (M, H+1), exactement un 1 par ligne

Dépendances
-----------
scenario.py (Étudiant 1) fournit les fonctions par défaut : fitness, repair,
random_feasible_plan. Elles peuvent être remplacées à la construction
(utile pour les tests avec de fausses fonctions).
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Callable
import scenario

@dataclass(frozen=True)
class Problem:
    """
    Instance du problème. Objet immuable (frozen) : pour comparer deux
    échéances, créer deux Problem.

    Champs
    ------
    cost           : (M, H) temps en heures de la mission m par l'hélicoptère h
                     (éq. 8). Converti en tableau float à la création.
    reward         : (M,) évacués sauvés si la mission m est réalisée.
                     Converti en tableau float à la création.
    t_lim          : échéance en heures (même pour tous les hélicoptères)
    fitness        : f(plan, reward, H) -> aptitude (éq. 4-5). Attention : H est
                     le 3e argument (le guide indique seulement (plan, reward)).
    repair         : f(plan, cost, reward, t_lim) -> plan faisable
    plan_generator : f(cost, t_lim, rng) -> plan faisable aléatoire

    Propriétés
    ----------
    M : nombre de missions ; H : nombre d'hélicoptères réels
    """
    cost: np.ndarray                 # (M, H) en heures
    reward: np.ndarray               # (M,)
    t_lim: float
    fitness: Callable = scenario.fitness                       # (plan, reward, H)
    repair: Callable = scenario.repair                         # (plan, cost, reward, t_lim)
    plan_generator: Callable = scenario.random_feasible_plan   # (cost, t_lim, rng)

    def __post_init__(self):
        object.__setattr__(self, "cost", np.asarray(self.cost, dtype=float))
        object.__setattr__(self, "reward", np.asarray(self.reward, dtype=float))

    @property
    def M(self):
        return self.cost.shape[0]

    @property
    def H(self):
        return self.cost.shape[1]

    # -- conversions plan <-> matrice ---------------------------------------
    @staticmethod
    def plan_to_matrix(plan, H):
        """
        Convertit un plan en matrice binaire (M, H+1) avec un seul 1 par ligne.

        plan : array-like d'entiers, forme (M,), valeurs dans [0, H]
        H    : nombre d'hélicoptères réels (le fictif a l'indice H)
        Lève ValueError si une valeur est hors de [0, H].
        """
        plan = np.asarray(plan, dtype=np.int64)

        if plan.ndim != 1:
            raise ValueError("plan doit être un tableau à une dimension")

        M = plan.shape[0]
        if M > 0 and (plan.min() < 0 or plan.max() > H):
            raise ValueError(f"Les valeurs du plan doivent être dans [0, {H}]")

        X = np.zeros((M, H + 1), dtype=np.int8)
        X[np.arange(M), plan] = 1
        return X

    @staticmethod
    def matrix_to_plan(X):
        """
        Convertit une matrice binaire (M, H+1) en plan (M,).
        Lève ValueError si une ligne n'a pas exactement un 1.
        """
        X = np.asarray(X)

        if X.ndim != 2:
            raise ValueError("X doit être une matrice à deux dimensions")

        if not np.isin(X, (0, 1)).all() or not (X.sum(axis=1) == 1).all():
            raise ValueError("Chaque ligne de X doit contenir exactement un 1 (le reste à 0)")

        return np.argmax(X, axis=1).astype(np.int64)

    # -- évaluation -----------------------------------------------------------
    def evaluate(self, X):
        """
        Aptitude de chaque particule (éq. 4-5), par une boucle sur l'essaim.

        X : (n, M, H+1), positions binaires -> (n,) tableau de float
        Lève ValueError si une particule n'a pas exactement un 1 par ligne.
        """
        return np.array([self.fitness(self.matrix_to_plan(x), self.reward, self.H)
                         for x in X])