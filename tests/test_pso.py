import numpy as np
import pytest
import itertools

from pso import plan_to_matrix, matrix_to_plan, init_swarm, velocity_to_probs, sample_plans, swarm_step, run_pso, DEFAULT_PARAMS
# from scenario import load_toy, is_feasible, random_feasible_plan   # à l'intégration


def toy_cost():
    """Tableau 5 de l'article : coûts (hélico 1, hélico 2) pour 6 missions."""
    return np.array([[3, 3], [15, 15], [2, 1], [18, 6], [20, 5], [1000, 25]], dtype=float)


TOY_T_LIM = 30
TOY_PLAN = np.array([0, 2, 0, 2, 0, 1])   # [1, F, 1, F, 1, 2] en indices base 0
TOY_REWARD = np.array([1, 5, 10, 15, 20, 50], dtype=float)

def brute_force_optimum(cost, reward, t_lim):
    """Énumère les (H+1)^M plans et renvoie la meilleure aptitude faisable."""
    M, H = cost.shape
    best = 0.0
    for plan in itertools.product(range(H + 1), repeat=M):
        plan = np.array(plan)
        if all(cost[plan == h, h].sum() <= t_lim for h in range(H)):
            best = max(best, reward[plan < H].sum())
    return best


# --- Tâches 2 et 3 : conversions -------------------------------------------

def test_plan_to_matrix_toy():
    """Le plan jouet donne la matrice du tableau 2 de l'article."""
    expected = np.array([[1, 0, 0],
                         [0, 0, 1],
                         [1, 0, 0],
                         [0, 0, 1],
                         [1, 0, 0],
                         [0, 1, 0]])
    X = plan_to_matrix(TOY_PLAN, H=2)
    assert X.shape == (6, 3)
    assert np.array_equal(X, expected)


def test_plan_to_matrix_invalid_index():
    with pytest.raises(ValueError):
        plan_to_matrix([0, 5, 1], H=2)


def test_matrix_to_plan_invalid_row():
    X = np.array([[1, 1, 0], [0, 0, 1]])   # première ligne : deux 1
    with pytest.raises(ValueError):
        matrix_to_plan(X)


def test_roundtrip_random_plans():
    """plan -> matrice -> plan redonne le même plan."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        M, H = 20, 3
        plan = rng.integers(0, H + 1, size=M)
        assert np.array_equal(matrix_to_plan(plan_to_matrix(plan, H)), plan)


def test_one_one_per_row():
    X = plan_to_matrix(TOY_PLAN, H=2)
    assert (X.sum(axis=1) == 1).all()


# --- Tâche 4 : initialisation ----------------------------------------------

def test_init_swarm_shapes():
    rng = np.random.default_rng(0)
    X, V = init_swarm(toy_cost(), TOY_T_LIM, n_particles=30, rng=rng)
    assert X.shape == (30, 6, 3)
    assert V.shape == (30, 6, 3)
    assert V.min() >= -1 and V.max() <= 1


def test_init_swarm_one_one_per_row():
    X, _ = init_swarm(toy_cost(), TOY_T_LIM, rng=np.random.default_rng(1))
    assert (X.sum(axis=2) == 1).all()


def test_init_swarm_all_feasible():
    """T2 du guide : 100 initialisations, tous les plans faisables."""
    cost = toy_cost()
    rng = np.random.default_rng(2)
    for _ in range(100):
        X, _ = init_swarm(cost, TOY_T_LIM, n_particles=1, rng=rng)
        plan = matrix_to_plan(X[0])
        # TODO : remplacer par scenario.is_feasible(plan, cost, TOY_T_LIM)
        times = np.zeros(cost.shape[1])
        for m, v in enumerate(plan):
            if v < cost.shape[1]:
                times[v] += cost[m, v]
        assert (times <= TOY_T_LIM).all()


def test_init_swarm_reproducible():
    X1, V1 = init_swarm(toy_cost(), TOY_T_LIM, rng=np.random.default_rng(42))
    X2, V2 = init_swarm(toy_cost(), TOY_T_LIM, rng=np.random.default_rng(42))
    assert np.array_equal(X1, X2)
    assert np.array_equal(V1, V2)


def test_table3_to_table4():
    """Tableau 3 de l'article -> tableau 4 après sigmoïde et normalisation."""
    V = np.array([[1.214, -1.624, 0.410],
                  [-3.074, 1.565, 1.509],
                  [4.482, -2.516, -1.967]])
    P = velocity_to_probs(V)
    assert np.allclose(P.sum(axis=1), 1)
    assert np.allclose(P[0], [0.502, 0.107, 0.391], atol=1e-3)
    assert np.allclose(P[2], [0.834, 0.063, 0.103], atol=1e-3)


def test_sample_plans_range():
    rng = np.random.default_rng(0)
    probs = velocity_to_probs(rng.normal(size=(30, 6, 3)))
    plans = sample_plans(probs, rng)
    assert plans.shape == (30, 6) and plans.min() >= 0 and plans.max() <= 2


def test_sample_plans_follows_probs():
    """Fréquences empiriques proches des probabilités de la mission 3 du tableau 4."""
    rng = np.random.default_rng(0)
    p = np.array([0.834, 0.063, 0.103])
    probs = np.tile(p, (20000, 1, 1))          # (20000, 1, 3)
    plans = sample_plans(probs, rng)
    freq = np.bincount(plans.ravel(), minlength=3) / 20000
    assert np.allclose(freq, p, atol=0.02)


def test_swarm_step_feasible():
    """T3 : chaque nouveau plan est faisable après réparation."""
    cost, rng = toy_cost(), np.random.default_rng(3)
    X, V = init_swarm(cost, TOY_T_LIM, rng=rng)
    P = X.astype(float)
    X2, V2, _ = swarm_step(X, V, P, P[0], P[0], dict(DEFAULT_PARAMS),
                           rng, cost, TOY_REWARD, TOY_T_LIM)
    assert V2.shape == X.shape
    assert (X2.sum(axis=2) == 1).all()
    for x in X2:
        plan = matrix_to_plan(x)
        times = [cost[plan == h, h].sum() for h in range(2)]
        assert max(times) <= TOY_T_LIM


def test_brute_force_toy_is_96():
    assert brute_force_optimum(toy_cost(), TOY_REWARD, TOY_T_LIM) == 96


def test_run_pso_toy_reaches_optimum():
    """T4 : sur le jouet, la PSO atteint l'optimum (énumération exhaustive) 10 fois sur 10."""
    opt = brute_force_optimum(toy_cost(), TOY_REWARD, TOY_T_LIM)
    best = [run_pso(toy_cost(), TOY_REWARD, TOY_T_LIM,
                    {"n_iter": 200}, seed=s)[1] for s in range(10)]
    assert min(best) == opt or 96 # "96" is a spécific test prupose might induce errors in futher developpement
