"""
pso.py : cœur de la PSO discrète (Étudiant 2), version orientée objet.

Conventions
-----------
- M : nombre de missions
- H : nombre d'hélicoptères réels
- Véhicules : indices 0..H-1 = hélicoptères, indice H = véhicule fictif (F)
- Plan : np.ndarray d'entiers, forme (M,), plan[m] = indice du véhicule de la mission m
- Matrice de position X : np.ndarray, forme (M, H+1), exactement un 1 par ligne
- Essaim : X de forme (n_particles, M, H+1), V de forme (n_particles, M, H+1)

Classes
-------
Problem    : instance (coûts, gains, t_lim) + conversions plan <-> matrice + évaluation
PSOParams  : paramètres de l'algorithme
Swarm      : état de l'essaim + règles (éq. 3, éq. 7, tirage, réparation, p_i/p_bi/p_g)
History    : courbes enregistrées à chaque itération
PSOResult  : résultat d'une exécution
PSO        : boucle principale (figure 3 de l'article)
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scenario


# ---------------------------------------------------------------------------
# Problème
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Problem:
    """Instance du problème : coûts, gains, échéance + fonctions du modèle."""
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
        """Aptitude de chaque particule. X : (n, M, H+1) -> (n,)"""
        return np.array([self.fitness(self.matrix_to_plan(x), self.reward, self.H)
                         for x in X])


# ---------------------------------------------------------------------------
# Paramètres, historique, résultat
# ---------------------------------------------------------------------------

@dataclass
class PSOParams:
    """Paramètres de l'algorithme (valeurs de l'article : c1=2, c2=0, c3=1, w=1)."""
    n_particles: int = 30
    n_iter: int = 2000
    c1: float = 2.0
    c2: float = 0.0
    c3: float = 1.0
    omega: float = 1.0

    @classmethod
    def from_dict(cls, d=None):
        return cls(**(d or {}))

    def as_dict(self):
        return dict(self.__dict__)


@dataclass
class History:
    """Historique d'une exécution (une valeur par itération)."""
    best: list = field(default_factory=list)
    mean: list = field(default_factory=list)
    repairs: list = field(default_factory=list)
    # "diversity" sera ajoutée à l'étape 4

    def as_dict(self):
        return {"best": self.best, "mean": self.mean, "repairs": self.repairs}


@dataclass
class PSOResult:
    best_plan: np.ndarray
    best_fitness: float
    history: History

    def __iter__(self):
        """Permet : best_plan, best_fitness, history = run_pso(...)"""
        yield self.best_plan
        yield self.best_fitness
        yield self.history.as_dict()


# ---------------------------------------------------------------------------
# Essaim
# ---------------------------------------------------------------------------

class Swarm:
    """
    L'essaim : positions, vitesses et les trois mémoires p_i, p_bi, p_g.
    Chaque particule est une ligne de X (n, M, H+1).
    """

    def __init__(self, problem, params, rng):
        self.problem = problem
        self.params = params
        self.rng = rng

        self.X, self.V = self.init_swarm()
        self.fit = problem.evaluate(self.X)

        self.P_i = self.X.astype(float)                  # meilleur personnel
        self.fit_pi = self.fit.copy()
        b = int(np.argmax(self.fit))
        self.P_g = self.X[b].astype(float)               # meilleur global
        self.fit_g = float(self.fit[b])
        self.P_bi = self.P_g.copy()                      # meilleur de l'itération
        self.n_repairs = 0

    # -- initialisation -------------------------------------------------------
    def init_swarm(self):
        """
        Positions : un plan faisable par particule (permutation aléatoire puis
        remplissage jusqu'à t_lim). Vitesses : aléatoires dans [-1, 1].
        -> X (n, M, H+1), V (n, M, H+1)
        L'ordre des tirages (plans puis vitesses) garantit la reproductibilité.
        """
        pb, n = self.problem, self.params.n_particles
        X = np.zeros((n, pb.M, pb.H + 1), dtype=np.int8)
        for i in range(n):
            plan = pb.plan_generator(pb.cost, pb.t_lim, self.rng)
            X[i] = pb.plan_to_matrix(plan, pb.H)
        V = self.rng.uniform(-1, 1, size=(n, pb.M, pb.H + 1))
        return X, V

    # -- règles de l'essaim -----------------------------------------------------
    def update_velocity(self):
        """
        Éq. 7 (avec inertie omega, = 1 dans l'article) :
        V <- omega*V + c1*r1*(p_i - x) + c2*r2*(p_g - x) + c3*r3*(p_bi - x)
        r1, r2, r3 : un tirage dans [0, 1] par particule et par itération.
        """
        p = self.params
        n = self.V.shape[0]
        r1 = self.rng.random((n, 1, 1))
        r2 = self.rng.random((n, 1, 1))
        r3 = self.rng.random((n, 1, 1))
        X = self.X.astype(float)
        self.V = (p.omega * self.V
                  + p.c1 * r1 * (self.P_i - X)
                  + p.c2 * r2 * (self.P_g - X)
                  + p.c3 * r3 * (self.P_bi - X))
        return self.V

    @staticmethod
    def sigmoid(V):
        """Éq. 3 : s(V) = 1 / (1 + exp(-V))."""
        return 1.0 / (1.0 + np.exp(-V))

    @staticmethod
    def normalize_rows(S):
        """Divise chaque ligne par sa somme : chaque ligne devient une loi de probabilité."""
        return S / S.sum(axis=-1, keepdims=True)

    @classmethod
    def velocity_to_probs(cls, V):
        """Sigmoïde puis normalisation par ligne (tableau 3 -> tableau 4 de l'article)."""
        return cls.normalize_rows(cls.sigmoid(V))

    def sample_plans(self, probs):
        """
        Tire un véhicule par mission selon les probabilités de sa ligne.
        probs : (n, M, H+1) -> plans : (n, M), entiers dans [0, H]
        Méthode : inversion de la fonction de répartition, sans boucle.
        """
        cum = np.cumsum(probs, axis=-1)
        u = self.rng.random(probs.shape[:-1] + (1,))
        idx = (u > cum).sum(axis=-1)                 # nombre de seuils dépassés
        return np.minimum(idx, probs.shape[-1] - 1)  # évite les dépassements dus aux arrondis

    def move(self):
        """
        Un déplacement de tout l'essaim :
        vitesse (éq. 7) -> sigmoïde + normalisation -> tirage -> réparation.
        Met à jour X, V et n_repairs (nb de plans modifiés par la réparation).
        """
        pb = self.problem
        self.update_velocity()
        plans = self.sample_plans(self.velocity_to_probs(self.V))

        X_new = np.zeros_like(self.X)
        n_repairs = 0
        for i, plan in enumerate(plans):
            repaired = pb.repair(plan, pb.cost, pb.reward, pb.t_lim)
            if not np.array_equal(repaired, plan):
                n_repairs += 1
            X_new[i] = pb.plan_to_matrix(repaired, pb.H)
        self.X, self.n_repairs = X_new, n_repairs

    def update_bests(self):
        """
        Évalue l'essaim puis met à jour les trois mémoires (figure 3).
        - p_i  : meilleure position de chaque particule        (n, M, H+1)
        - p_bi : meilleure position de l'itération courante    (M, H+1)
        - p_g  : meilleure position de tout l'essaim jusqu'ici (M, H+1)
        """
        self.fit = self.problem.evaluate(self.X)

        better = self.fit > self.fit_pi
        self.P_i[better] = self.X[better]
        self.fit_pi[better] = self.fit[better]

        b = int(np.argmax(self.fit))
        self.P_bi = self.X[b].astype(float)

        if self.fit[b] > self.fit_g:
            self.P_g, self.fit_g = self.X[b].astype(float), float(self.fit[b])

    # -- accès ------------------------------------------------------------------
    @property
    def best_plan(self):
        return self.problem.matrix_to_plan(self.P_g.astype(int))


# ---------------------------------------------------------------------------
# Boucle principale
# ---------------------------------------------------------------------------

class PSO:
    """Orchestre l'exécution : construit l'essaim, itère, enregistre l'historique."""

    def __init__(self, problem, params=None, seed=0):
        self.problem = problem
        self.params = params if isinstance(params, PSOParams) else PSOParams.from_dict(params)
        self.seed = seed
        self.swarm = None
        self.history = None

    def run(self):
        self.swarm = Swarm(self.problem, self.params, np.random.default_rng(self.seed))
        self.history = History()
        for _ in range(self.params.n_iter):
            self.swarm.update_bests()
            self._record()
            self.swarm.move()
        return PSOResult(self.swarm.best_plan, self.swarm.fit_g, self.history)

    def _record(self):
        s, h = self.swarm, self.history
        h.best.append(s.fit_g)
        h.mean.append(float(s.fit.mean()))
        h.repairs.append(s.n_repairs)


# ---------------------------------------------------------------------------
# Interface du guide (section 4) : run_pso(cost, reward, t_lim, params, seed)
# ---------------------------------------------------------------------------

DEFAULT_PARAMS = PSOParams().as_dict()


def run_pso(cost, reward, t_lim, params=None, seed=0,
            plan_generator=scenario.random_feasible_plan,
            fitness=scenario.fitness, repair=scenario.repair):
    """-> best_plan, best_fitness, history (dict). Enveloppe de PSO.run()."""
    problem = Problem(cost, reward, t_lim, fitness=fitness, repair=repair,
                      plan_generator=plan_generator)
    return tuple(PSO(problem, params, seed).run())