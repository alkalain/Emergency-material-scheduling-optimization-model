"""
pso_utils/swarm.py : l'essaim et ses règles de déplacement.

Contenu
-------
Swarm : positions X, vitesses V, mémoires p_i / p_bi / p_g, et les règles
        de l'article (éq. 3 et éq. 7, tirage d'un véhicule par mission,
        réparation).

Cycle d'une itération (ordre à respecter, voir PSO.run dans pso.py)
-------------------------------------------------------------------
1. update_bests() : évaluer X, mettre à jour p_i, p_bi, p_g
2. move()         : éq. 7 -> sigmoïde -> normalisation -> tirage -> réparation

Dépendances
-----------
Swarm ne dépend que de NumPy. Elle reçoit en arguments :
- problem : objet Problem (pso_utils/problem.py)
- params  : objet avec les attributs n_particles, c1, c2, c3, omega
            (PSOParams de pso.py ; pas d'import ici pour éviter un cycle)
- rng     : np.random.Generator. Tous les tirages passent par lui : même
            graine, même exécution.
"""

import numpy as np

class Swarm:
    """
    L'essaim : positions, vitesses et les trois mémoires p_i, p_bi, p_g.
    Chaque particule est un tableau (M, H+1) ; X empile les n particules.

    Attributs
    ---------
    problem, params, rng : voir le module
    X       : (n, M, H+1) int8, positions binaires (un 1 par ligne)
    V       : (n, M, H+1) float, vitesses (pas de V_max, comme l'article)
    fit     : (n,) aptitude de chaque particule (mise à jour par update_bests)
    P_i     : (n, M, H+1) float, meilleure position de chaque particule
    fit_pi  : (n,) aptitude de P_i
    P_bi    : (M, H+1) float, meilleure position de l'itération courante
    P_g     : (M, H+1) float, meilleure position depuis le début
    fit_g   : float, aptitude de P_g
    n_repairs : nombre de plans modifiés par la réparation au dernier move()

    Remarque : P_g et P_bi sont partagés par toutes les particules (une seule
    matrice diffusée sur l'axe des particules). Avec c2 = 0, P_g est mis à
    jour mais n'influence pas la vitesse.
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
        Crée les positions et les vitesses initiales (appelée par __init__).

        Positions : un plan faisable par particule, produit par
        problem.plan_generator (permutation aléatoire puis remplissage de
        chaque hélicoptère jusqu'à t_lim), converti en matrice.
        Vitesses : tirées uniformément dans [-1, 1].
        -> X (n, M, H+1) int8, V (n, M, H+1) float

        L'ordre des tirages (tous les plans, puis les vitesses) est fixe :
        le modifier changerait la population initiale pour une même graine.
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

        Lit self.X, self.P_i, self.P_g, self.P_bi et les coefficients de
        self.params. Remplace self.V et le renvoie.
        Pour des matrices binaires, (p - x) vaut -1, 0 ou +1 par case : +1 là
        où la meilleure position a un 1 que la particule n'a pas.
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
        """Éq. 3 : s(V) = 1 / (1 + exp(-V)). Ramène chaque valeur dans ]0, 1[."""
        return 1.0 / (1.0 + np.exp(-V))

    @staticmethod
    def normalize_rows(S):
        """
        Divise chaque ligne (dernier axe) par sa somme : chaque ligne devient
        une loi de probabilité sur les H+1 véhicules (somme = 1).
        """
        return S / S.sum(axis=-1, keepdims=True)

    @classmethod
    def velocity_to_probs(cls, V):
        """
        Sigmoïde puis normalisation par ligne (tableau 3 -> tableau 4 de l'article).
        V : (..., M, H+1) -> probabilités de même forme, chaque ligne somme à 1.
        """
        return cls.normalize_rows(cls.sigmoid(V))

    def sample_plans(self, probs):
        """
        Tire un véhicule par mission selon les probabilités de sa ligne.
        probs : (n, M, H+1) -> plans : (n, M), entiers dans [0, H]
        Méthode : inversion de la fonction de répartition, sans boucle.
        Consomme un tirage par mission et par particule dans self.rng.
        Les plans obtenus ne sont pas forcément faisables (voir move).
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

        La réparation (problem.repair) rend chaque plan faisable : après
        move(), toutes les particules respectent t_lim.
        À appeler après update_bests() (qui doit voir les positions courantes).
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

        P_i est modifié en place. p_g ne change que si une particule fait
        strictement mieux (en cas d'égalité, on garde l'ancienne). p_bi est
        celle de la première particule en cas d'égalité (argmax).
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
        """Meilleur plan trouvé (p_g) sous forme de plan (M,), pas de matrice."""
        return self.problem.matrix_to_plan(self.P_g.astype(int))