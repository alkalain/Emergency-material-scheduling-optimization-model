import numpy as np
import pytest

from pso import plan_to_matrix, matrix_to_plan, init_swarm
# from scenario import load_toy, is_feasible, random_feasible_plan   # à l'intégration


def toy_cost():
    """Tableau 5 de l'article : coûts (hélico 1, hélico 2) pour 6 missions."""
    return np.array([[3, 3], [15, 15], [2, 1], [18, 6], [20, 5], [1000, 25]], dtype=float)


TOY_T_LIM = 30
TOY_PLAN = np.array([0, 2, 0, 2, 0, 1])   # [1, F, 1, F, 1, 2] en indices base 0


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