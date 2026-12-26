"""
pso.py : cœur de la PSO discrète (Étudiant 2)

Étape 2 : représentation des particules.

Conventions
-----------
- M : nombre de missions
- H : nombre d'hélicoptères réels
- Véhicules : indices 0..H-1 = hélicoptères, indice H = véhicule fictif (F)
- Plan : np.ndarray d'entiers, forme (M,), plan[m] = indice du véhicule de la mission m
- Matrice de position X : np.ndarray, forme (M, H+1), exactement un 1 par ligne
- Essaim : X de forme (n_particles, M, H+1), V de forme (n_particles, M, H+1)
"""

import numpy as np


# ---------------------------------------------------------------------------
# Fausses fonctions de l'étudiant 1 (à supprimer à l'intégration)
# ---------------------------------------------------------------------------
def _fake_helicopter_times(plan, cost):
    """Temps total par hélicoptère. cost : (M, H). -> tableau (H,)"""
    plan = np.asarray(plan, dtype=np.int64)
    M, H = cost.shape
    times = np.zeros(H)
    for m in range(M):
        if plan[m] < H:                  # on ignore le fictif (indice H)
            times[plan[m]] += cost[m, plan[m]]
    return times


def _fake_random_feasible_plan(cost, t_lim, rng):
    """
    Plan faisable aléatoire :
    1. permutation aléatoire des missions
    2. pour chaque hélicoptère, ajouter des missions tant que t_lim n'est pas dépassé
    3. les missions restantes vont au fictif (indice H)
    -> plan (M,)
    """
    M, H = cost.shape
    plan = np.full(M, H, dtype=np.int64)   # tout au fictif au départ
    remaining = list(rng.permutation(M))   # missions non encore affectées

    for h in range(H):
        total = 0.0
        still_remaining = []
        for m in remaining:
            if total + cost[m, h] <= t_lim:
                plan[m] = h
                total += cost[m, h]
            else:
                still_remaining.append(m)  # pourra être prise par l'hélico suivant
        remaining = still_remaining

    return plan                            # ce qui reste est déjà au fictif

# ---------------------------------------------------------------------------
# Conversions plan <-> matrice
# ---------------------------------------------------------------------------

def plan_to_matrix(plan, H):
    """
    Convertit un plan en matrice binaire (M, H+1) avec un seul 1 par ligne.

    Paramètres
    ----------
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


def matrix_to_plan(X):
    """
    Convertit une matrice binaire (M, H+1) en plan (M,).

    Lève ValueError si une ligne n'a pas exactement un 1.
    """
    X = np.asarray(X)

    if X.ndim != 2:
        raise ValueError("X doit être une matrice à deux dimensions")

    # Chaque entrée doit valoir 0 ou 1, et chaque ligne contenir exactement un 1
    if not np.isin(X, (0, 1)).all() or not (X.sum(axis=1) == 1).all():
        raise ValueError("Chaque ligne de X doit contenir exactement un 1 (le reste à 0)")

    return np.argmax(X, axis=1).astype(np.int64)

    


# ---------------------------------------------------------------------------
# initialisation de l'essaim
# ---------------------------------------------------------------------------

def init_swarm(cost, t_lim, n_particles=30, rng=None,
               plan_generator=_fake_random_feasible_plan):
    """
    Initialise l'essaim.

    Paramètres
    ----------
    cost           : tableau (M, H) en heures
    t_lim          : échéance en heures
    n_particles    : taille de l'essaim (30 par défaut, comme l'article)
    rng            : np.random.Generator (créé avec default_rng() si None)
    plan_generator : fonction (cost, t_lim, rng) -> plan faisable.
                     Par défaut la fausse version ; à l'intégration, passer
                     scenario.random_feasible_plan.

    Retourne
    --------
    X : (n_particles, M, H+1), positions binaires
    V : (n_particles, M, H+1), vitesses aléatoires dans [-1, 1]
    """
    cost = np.asarray(cost, dtype=float)
    M, H = cost.shape

    if rng is None:
        rng = np.random.default_rng()

    X = np.zeros((n_particles, M, H + 1), dtype=np.int8)
    for n in range(n_particles):
        plan = plan_generator(cost, t_lim, rng)
        X[n] = plan_to_matrix(plan, H)

    V = rng.uniform(-1, 1, size=(n_particles, M, H + 1))

    return X, V

# ---------------------------------------------------------------------------
# Fausses fonctions de l'étudiant 1 (à supprimer à l'intégration)
# ---------------------------------------------------------------------------

def _fake_fitness(plan, reward, H):
    """Évacués sauvés = somme des gains des missions pas au fictif (éq. 4-5)."""
    plan = np.asarray(plan)
    return float(np.asarray(reward, dtype=float)[plan < H].sum())


def _fake_repair(plan, cost, reward, t_lim):
    """
    Tant qu'un hélicoptère dépasse t_lim, envoie au fictif sa mission
    de plus faible rapport gain/coût. -> plan faisable
    """
    plan = np.array(plan, dtype=np.int64)
    M, H = cost.shape
    for h in range(H):
        while True:
            idx = np.where(plan == h)[0]
            if idx.size == 0 or cost[idx, h].sum() <= t_lim:
                break
            ratios = reward[idx] / cost[idx, h]
            plan[idx[np.argmin(ratios)]] = H
    return plan


# ---------------------------------------------------------------------------
# règles de l'essaim
# ---------------------------------------------------------------------------

def update_velocity(V, X, P_i, P_g, P_bi, c1, c2, c3, omega, rng):
    """
    Éq. 7 (avec inertie omega, = 1 dans l'article) :
    V <- omega*V + c1*r1*(p_i - x) + c2*r2*(p_g - x) + c3*r3*(p_bi - x)

    V, X, P_i : (n, M, H+1) ; P_g, P_bi : (M, H+1) (diffusés sur les n particules).
    r1, r2, r3 : un tirage dans [0, 1] par particule et par itération.
    """
    n = V.shape[0]
    r1 = rng.random((n, 1, 1))
    r2 = rng.random((n, 1, 1))
    r3 = rng.random((n, 1, 1))
    X = X.astype(float)
    return (omega * V
            + c1 * r1 * (P_i - X)
            + c2 * r2 * (P_g - X)
            + c3 * r3 * (P_bi - X))


def sigmoid(V):
    """Éq. 3 : s(V) = 1 / (1 + exp(-V))."""
    return 1.0 / (1.0 + np.exp(-V))


def normalize_rows(S):
    """Divise chaque ligne par sa somme : chaque ligne devient une loi de probabilité."""
    return S / S.sum(axis=-1, keepdims=True)


def velocity_to_probs(V):
    """Sigmoïde puis normalisation par ligne (tableau 3 -> tableau 4 de l'article)."""
    return normalize_rows(sigmoid(V))


def sample_plans(probs, rng):
    """
    Tire un véhicule par mission selon les probabilités de sa ligne.
    probs : (n, M, H+1) -> plans : (n, M), entiers dans [0, H]
    Méthode : inversion de la fonction de répartition, sans boucle.
    """
    cum = np.cumsum(probs, axis=-1)
    u = rng.random(probs.shape[:-1] + (1,))
    idx = (u > cum).sum(axis=-1)                 # nombre de seuils dépassés
    return np.minimum(idx, probs.shape[-1] - 1)  # évite les dépassements dus aux arrondis


def swarm_step(X, V, P_i, P_g, P_bi, params, rng, cost, reward, t_lim,
               repair=_fake_repair):
    """
    Un déplacement de tout l'essaim :
    vitesse (éq. 7) -> sigmoïde + normalisation -> tirage -> réparation.

    Retourne X_new (n, M, H+1), V_new, n_repairs (nb de plans modifiés par la réparation).
    """
    n, M, K = X.shape
    H = K - 1

    V = update_velocity(V, X, P_i, P_g, P_bi,
                        params["c1"], params["c2"], params["c3"],
                        params["omega"], rng)
    plans = sample_plans(velocity_to_probs(V), rng)

    X_new = np.zeros_like(X)
    n_repairs = 0
    for i in range(n):
        repaired = repair(plans[i], cost, reward, t_lim)
        if not np.array_equal(repaired, plans[i]):
            n_repairs += 1
        X_new[i] = plan_to_matrix(repaired, H)
    return X_new, V, n_repairs


def update_bests(X, fit, P_i, fit_pi, P_g, fit_g):
    """
    Met à jour les trois mémoires (organigramme de la figure 3).
    - p_i  : meilleure position de chaque particule        (n, M, H+1)
    - p_bi : meilleure position de l'itération courante    (M, H+1)
    - p_g  : meilleure position de tout l'essaim jusqu'ici (M, H+1)
    """
    better = fit > fit_pi
    P_i[better] = X[better]
    fit_pi[better] = fit[better]

    b = int(np.argmax(fit))
    P_bi = X[b].astype(float)

    if fit[b] > fit_g:
        P_g, fit_g = X[b].astype(float), float(fit[b])
    return P_i, fit_pi, P_bi, P_g, fit_g


# ---------------------------------------------------------------------------
# Boucle principale
# ---------------------------------------------------------------------------

DEFAULT_PARAMS = {"n_particles": 30, "n_iter": 2000,
                  "c1": 2.0, "c2": 0.0, "c3": 1.0, "omega": 1.0}


def run_pso(cost, reward, t_lim, params=None, seed=0,
            plan_generator=_fake_random_feasible_plan,
            fitness=_fake_fitness, repair=_fake_repair):
    """
    -> best_plan, best_fitness, history
    history = {"best": [...], "mean": [...], "repairs": [...]}
    (la clé "diversity" sera ajoutée à l'étape 4)
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    cost = np.asarray(cost, dtype=float)
    reward = np.asarray(reward, dtype=float)
    M, H = cost.shape
    rng = np.random.default_rng(seed)

    X, V = init_swarm(cost, t_lim, p["n_particles"], rng, plan_generator)

    def evaluate(X):
        return np.array([fitness(matrix_to_plan(x), reward, H) for x in X])

    fit = evaluate(X)
    P_i, fit_pi = X.astype(float), fit.copy()
    P_g, fit_g = X[int(np.argmax(fit))].astype(float), float(fit.max())
    P_bi = P_g.copy()

    history = {"best": [], "mean": [], "repairs": []}
    n_repairs = 0
    for _ in range(p["n_iter"]):
        fit = evaluate(X)
        P_i, fit_pi, P_bi, P_g, fit_g = update_bests(X, fit, P_i, fit_pi, P_g, fit_g)
        history["best"].append(fit_g)
        history["mean"].append(float(fit.mean()))
        history["repairs"].append(n_repairs)
        X, V, n_repairs = swarm_step(X, V, P_i, P_g, P_bi, p, rng,
                                     cost, reward, t_lim, repair)

    return matrix_to_plan(P_g.astype(int)), fit_g, history
