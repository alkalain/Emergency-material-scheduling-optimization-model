"""
pso.py : point d'entrée de la PSO discrète, version orientée objet.

Ce module contient la boucle principale et l'interface du guide. Les autres
briques sont dans le paquet pso_utils/ et sont réexportées ici : on peut donc
écrire `from pso import Problem, Swarm, History, PSOParams, PSO, run_pso`.

Organisation
------------
pso_utils/problem.py : Problem   (coûts, gains, t_lim, conversions plan <-> matrice, évaluation)
pso_utils/swarm.py   : Swarm     (positions, vitesses, p_i/p_bi/p_g, éq. 3 et 7, tirage, réparation)
pso_utils/history.py : History   (courbes best / mean / repairs)
pso.py (ce fichier)  : PSOParams (paramètres), PSOResult (résultat), PSO (boucle), run_pso (interface)

Conventions
-----------
- M : nombre de missions
- H : nombre d'hélicoptères réels
- Véhicules : indices 0..H-1 = hélicoptères, indice H = véhicule fictif (F)
- Plan : np.ndarray d'entiers, forme (M,), plan[m] = indice du véhicule de la mission m
- Matrice de position (une particule) : forme (M, H+1), exactement un 1 par ligne
- Essaim : X et V de forme (n_particles, M, H+1)

Dépendances
-----------
scenario.py (Étudiant 1) : fitness(plan, reward, H), repair, random_feasible_plan.
Note : fitness prend H en 3e argument (le guide indique (plan, reward)).

Exemple
-------
    >>> cost, reward, t_lim = scenario.load_toy()
    >>> plan, fit, history = run_pso(cost, reward, t_lim, {"n_iter": 200}, seed=0)
    >>> fit      # optimum du jouet (énumération exhaustive) : 96
    96.0
"""

from dataclasses import dataclass

import numpy as np
import scenario
from pso_utils.swarm import Swarm
from pso_utils.problem import Problem
from pso_utils.history import History

# ---------------------------------------------------------------------------
# Paramètres, résultat
# ---------------------------------------------------------------------------

@dataclass
class PSOParams:
    """
    Paramètres de l'algorithme. Valeurs par défaut = réglages de l'article.

    n_particles : taille de l'essaim (30)
    n_iter      : nombre d'itérations (2000 ; mettre ~200 sur le jouet)
    c1          : poids de p_i, meilleure position personnelle (2)
    c2          : poids de p_g, meilleur global (0 : évite la convergence prématurée)
    c3          : poids de p_bi, meilleur de l'itération (1)
    omega       : inertie (1 : pas d'inertie). Pas de V_max.
    """
    n_particles: int = 30
    n_iter: int = 2000
    c1: float = 2.0
    c2: float = 0.0
    c3: float = 1.0
    omega: float = 1.0

    @classmethod
    def from_dict(cls, d=None):
        """
        Construit les paramètres depuis un dict partiel (les clés absentes
        gardent leur valeur par défaut). Lève TypeError si une clé est inconnue.
        """
        return cls(**(d or {}))

    def as_dict(self):
        """Copie des paramètres sous forme de dict."""
        return dict(self.__dict__)

@dataclass
class PSOResult:
    """
    Résultat d'une exécution.

    best_plan    : meilleur plan trouvé (p_g), tableau (M,)
    best_fitness : son aptitude (évacués sauvés)
    history      : objet History (courbes par itération)

    Se déballe comme un tuple : best_plan, best_fitness, history_dict = result
    (le 3e élément est alors history.as_dict(), pas l'objet History).
    """
    best_plan: np.ndarray
    best_fitness: float
    history: History

    def __iter__(self):
        """Permet : best_plan, best_fitness, history_dict = result."""
        yield self.best_plan
        yield self.best_fitness
        yield self.history.as_dict()

# ---------------------------------------------------------------------------
# Boucle principale
# ---------------------------------------------------------------------------

class PSO:
    """
    Boucle principale (figure 3 de l'article). Orchestre l'exécution :
    construit l'essaim, itère, enregistre l'historique.

    Paramètres
    ----------
    problem : Problem
    params  : PSOParams, dict partiel (voir PSOParams.from_dict) ou None
    seed    : graine du générateur aléatoire (même graine = même exécution)

    Après run(), l'essaim final et l'historique restent accessibles dans
    self.swarm et self.history.
    """

    def __init__(self, problem, params=None, seed=0):
        self.problem = problem
        self.params = params if isinstance(params, PSOParams) else PSOParams.from_dict(params)
        self.seed = seed
        self.swarm = None
        self.history = None

    def run(self):
        """
        Lance n_iter itérations. À chaque itération :
        update_bests() (évaluer, mémoriser) -> _record() -> move() (déplacer).
        Chaque exécution repart d'un nouvel essaim : run() peut être rappelée.
        -> PSOResult
        """
        self.swarm = Swarm(self.problem, self.params, np.random.default_rng(self.seed))
        self.history = History()
        for _ in range(self.params.n_iter):
            self.swarm.update_bests()
            self._record()
            self.swarm.move()
        return PSOResult(self.swarm.best_plan, self.swarm.fit_g, self.history)

    def _record(self):
        """Ajoute à l'historique les valeurs de l'itération courante."""
        s, h = self.swarm, self.history
        h.best.append(s.fit_g)
        h.mean.append(float(s.fit.mean()))
        h.repairs.append(s.n_repairs)


# ---------------------------------------------------------------------------
# Interface du guide (section 4) : run_pso(cost, reward, t_lim, params, seed)
# ---------------------------------------------------------------------------

# Paramètres par défaut sous forme de dict (compatibilité avec experiments.py)
DEFAULT_PARAMS = PSOParams().as_dict()


def run_pso(cost, reward, t_lim, params=None, seed=0,
            plan_generator=scenario.random_feasible_plan,
            fitness=scenario.fitness, repair=scenario.repair):
    """
    Interface du guide (section 4). Enveloppe de PSO.run().

    cost   : (M, H) heures ; reward : (M,) ; t_lim : heures
    params : dict partiel de PSOParams (ex. {"n_iter": 200, "c2": 2.0}) ou None
    seed   : graine
    plan_generator, fitness, repair : remplaçables (tests avec de fausses fonctions)

    -> (best_plan, best_fitness, history) avec history = dict
       {"best": [...], "mean": [...], "repairs": [...]}
    """
    problem = Problem(cost, reward, t_lim, fitness=fitness, repair=repair,
                      plan_generator=plan_generator)
    return tuple(PSO(problem, params, seed).run())