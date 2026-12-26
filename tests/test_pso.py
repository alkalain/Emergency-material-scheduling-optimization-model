import itertools

import numpy as np
import pytest

from pso import Problem, Swarm, PSOParams, PSO, History, run_pso, DEFAULT_PARAMS

# Les fonctions sont maintenant des méthodes : alias pour garder des tests lisibles
plan_to_matrix = Problem.plan_to_matrix
matrix_to_plan = Problem.matrix_to_plan
velocity_to_probs = Swarm.velocity_to_probs


# ---------------------------------------------------------------------------
# Données du jouet (tableau 5 de l'article)
# ---------------------------------------------------------------------------

def toy_cost():
    """Coûts (hélico 1, hélico 2) pour 6 missions."""
    return np.array([[3, 3], [15, 15], [2, 1], [18, 6], [20, 5], [1000, 25]], dtype=float)


TOY_REWARD = np.array([1, 5, 10, 15, 20, 50], dtype=float)
TOY_T_LIM = 30
TOY_PLAN = np.array([0, 2, 0, 2, 0, 1])   # [1, F, 1, F, 1, 2] en indices base 0


def toy_problem():
    return Problem(toy_cost(), TOY_REWARD, TOY_T_LIM)


def make_swarm(seed=0, n_particles=30, **param_overrides):
    params = PSOParams(n_particles=n_particles, **param_overrides)
    return Swarm(toy_problem(), params, np.random.default_rng(seed))


def brute_force_optimum(cost, reward, t_lim):
    """Énumère les (H+1)^M plans et renvoie la meilleure aptitude faisable."""
    M, H = cost.shape
    best = 0.0
    for plan in itertools.product(range(H + 1), repeat=M):
        plan = np.array(plan)
        if all(cost[plan == h, h].sum() <= t_lim for h in range(H)):
            best = max(best, reward[plan < H].sum())
    return best


# ---------------------------------------------------------------------------
# Problem : conversions plan <-> matrice
# ---------------------------------------------------------------------------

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


def test_matrix_to_plan_invalid_values():
    X = np.array([[2, -1, 0], [0, 0, 1]])  # somme 1 mais valeurs interdites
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


def test_problem_dimensions_and_evaluate():
    pb = toy_problem()
    assert (pb.M, pb.H) == (6, 2)
    X = plan_to_matrix(TOY_PLAN, 2)[None]          # une seule particule
    assert pb.evaluate(X)[0] == 81                 # T1 : plan du tableau 2


# ---------------------------------------------------------------------------
# Swarm : initialisation
# ---------------------------------------------------------------------------

def test_init_swarm_shapes():
    s = make_swarm()
    assert s.X.shape == (30, 6, 3)
    assert s.V.shape == (30, 6, 3)
    assert s.V.min() >= -1 and s.V.max() <= 1


def test_init_swarm_one_one_per_row():
    s = make_swarm(1)
    assert (s.X.sum(axis=2) == 1).all()


def test_init_swarm_all_feasible():
    """T2 : 100 initialisations, tous les plans sont faisables."""
    cost = toy_cost()
    for seed in range(100):
        s = make_swarm(seed, n_particles=1)
        plan = matrix_to_plan(s.X[0])
        times = [cost[plan == h, h].sum() for h in range(2)]
        assert max(times) <= TOY_T_LIM


def test_init_swarm_reproducible():
    a, b = make_swarm(42), make_swarm(42)
    assert np.array_equal(a.X, b.X)
    assert np.array_equal(a.V, b.V)


# ---------------------------------------------------------------------------
# Swarm : règles de l'essaim
# ---------------------------------------------------------------------------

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
    s = make_swarm()
    probs = velocity_to_probs(np.random.default_rng(0).normal(size=(30, 6, 3)))
    plans = s.sample_plans(probs)
    assert plans.shape == (30, 6) and plans.min() >= 0 and plans.max() <= 2


def test_sample_plans_follows_probs():
    """Fréquences empiriques proches des probabilités de la mission 3 du tableau 4."""
    s = make_swarm()
    p = np.array([0.834, 0.063, 0.103])
    plans = s.sample_plans(np.tile(p, (20000, 1, 1)))      # (20000, 1)
    freq = np.bincount(plans.ravel(), minlength=3) / 20000
    assert np.allclose(freq, p, atol=0.02)


def test_update_velocity_shape_and_zero_attraction():
    """Si p_i = p_bi = x et c2 = 0, la vitesse ne change pas (omega = 1)."""
    s = make_swarm(5)
    s.P_i = s.X.astype(float)
    s.P_bi = s.X[0].astype(float)
    s.params.c3 = 0.0
    V_before = s.V.copy()
    s.update_velocity()
    assert s.V.shape == (30, 6, 3)
    assert np.allclose(s.V, V_before)


def test_move_feasible():
    """T3 : chaque nouveau plan est faisable après réparation."""
    cost = toy_cost()
    s = make_swarm(3)
    s.move()
    assert s.X.shape == (30, 6, 3)
    assert (s.X.sum(axis=2) == 1).all()
    for x in s.X:
        plan = matrix_to_plan(x)
        assert max(cost[plan == h, h].sum() for h in range(2)) <= TOY_T_LIM


def test_update_bests_monotone():
    """p_g ne peut jamais empirer ; p_i non plus."""
    s = make_swarm(7)
    prev_g, prev_pi = s.fit_g, s.fit_pi.copy()
    for _ in range(20):
        s.update_bests()
        assert s.fit_g >= prev_g
        assert (s.fit_pi >= prev_pi).all()
        prev_g, prev_pi = s.fit_g, s.fit_pi.copy()
        s.move()


# ---------------------------------------------------------------------------
# PSOParams, History, PSO, run_pso
# ---------------------------------------------------------------------------

def test_params_defaults_and_dict():
    p = PSOParams()
    assert (p.n_particles, p.c1, p.c2, p.c3, p.omega) == (30, 2.0, 0.0, 1.0, 1.0)
    assert DEFAULT_PARAMS == p.as_dict()


def test_params_unknown_key_raises():
    with pytest.raises(TypeError):
        PSOParams.from_dict({"c_2": 1.0})


def test_pso_history_lengths():
    res = PSO(toy_problem(), {"n_iter": 25}, seed=0).run()
    h = res.history
    assert isinstance(h, History)
    assert len(h.best) == len(h.mean) == len(h.repairs) == 25
    assert all(b >= a for a, b in zip(h.best, h.best[1:]))   # courbe monotone


def test_run_pso_interface():
    plan, fit, hist = run_pso(toy_cost(), TOY_REWARD, TOY_T_LIM, {"n_iter": 20}, seed=0)
    assert plan.shape == (6,)
    assert set(hist) == {"best", "mean", "repairs"}
    assert fit == hist["best"][-1]


def test_run_pso_reproducible():
    a = run_pso(toy_cost(), TOY_REWARD, TOY_T_LIM, {"n_iter": 30}, seed=4)
    b = run_pso(toy_cost(), TOY_REWARD, TOY_T_LIM, {"n_iter": 30}, seed=4)
    assert np.array_equal(a[0], b[0]) and a[2]["best"] == b[2]["best"]


# ---------------------------------------------------------------------------
# T4 : convergence sur le jouet
# ---------------------------------------------------------------------------

def test_brute_force_toy_is_96():
    assert brute_force_optimum(toy_cost(), TOY_REWARD, TOY_T_LIM) == 96


def test_run_pso_toy_reaches_optimum():
    """T4 : la PSO atteint l'optimum (énumération exhaustive) 10 fois sur 10."""
    opt = brute_force_optimum(toy_cost(), TOY_REWARD, TOY_T_LIM)
    best = [run_pso(toy_cost(), TOY_REWARD, TOY_T_LIM, {"n_iter": 200}, seed=s)[1]
            for s in range(10)]
    assert min(best) == opt