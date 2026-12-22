"""
tests/test_scenario.py — Tests automatiques de scenario.py (Étudiant 1).

Chaque fonction test_... vérifie UNE chose. Si quelqu'un modifie scenario.py
et casse une règle, le test correspondant échoue et dit laquelle.

Lancer tous les tests, depuis la racine du projet :
    python3 -m pytest tests/test_scenario.py
Résultat attendu : 7 passed

"assert condition" = le test réussit si la condition est vraie, échoue sinon.
"""
import numpy as np
import pytest

from scenario import (fitness, helicopter_times, is_feasible, load_toy, make_scenario,
                      random_feasible_plan, repair, validate_plan)

# Plan donné dans l'article pour le scénario jouet (2 = véhicule fictif, personne n'y va) :
# H1 fait les missions 1, 3, 5 ; H2 fait la mission 6 ; les missions 2 et 4 sont abandonnées.
PLAN_ARTICLE = np.array([0, 2, 0, 2, 0, 1])


def test_load_toy():
    """Le jouet a la bonne forme : 6 missions (lignes), 2 hélicoptères (colonnes), 30 h."""
    cost, reward, t_lim = load_toy()
    assert cost.shape == (6, 2) and reward.shape == (6,) and t_lim == 30


def test_fitness_plan_article():
    """Le plan de l'article sauve 81 personnes (1 + 10 + 20 + 50), comme dans l'article."""
    _, reward, _ = load_toy()
    assert fitness(PLAN_ARTICLE, reward, H=2) == 81


def test_times_et_faisabilite():
    """Dans le plan de l'article, H1 vole 3 + 2 + 20 = 25 h et H2 vole 25 h : c'est faisable."""
    cost, _, t_lim = load_toy()
    assert list(helicopter_times(PLAN_ARTICLE, cost)) == [25, 25]
    assert is_feasible(PLAN_ARTICLE, cost, t_lim)


def test_repair_plan_surcharge():
    """repair rend faisable un plan trop chargé, sans modifier le plan d'origine."""
    cost, reward, t_lim = load_toy()
    surcharge = np.array([0, 0, 0, 2, 0, 1])      # H1 fait 3 + 15 + 2 + 20 = 40 h > 30 h
    assert not is_feasible(surcharge, cost, t_lim)
    repare = repair(surcharge, cost, reward, t_lim)
    assert is_feasible(repare, cost, t_lim)       # après réparation : sous 30 h
    assert list(surcharge) == [0, 0, 0, 2, 0, 1]  # l'original n'a pas changé (repair travaille sur une copie)


def test_random_feasible_plan():
    """100 plans de départ tirés au hasard respectent tous la limite de 30 h."""
    cost, _, t_lim = load_toy()
    rng = np.random.default_rng(0)
    for _ in range(100):
        assert is_feasible(random_feasible_plan(cost, t_lim, rng), cost, t_lim)


def test_validate_plan_refuse_indice_inconnu():
    """Avec 2 hélicoptères, les numéros permis sont 0, 1 et 2 (fictif) : 3 doit être refusé."""
    with pytest.raises(AssertionError):           # le test réussit SI validate_plan s'arrête
        validate_plan([0, 3, 0, 2, 0, 1], M=6, H=2)


def test_make_scenario_base():
    """Le scénario de base a la bonne forme, des coûts cohérents, et il est reproductible."""
    cost, reward, t_lim, positions, capacities = make_scenario(seed=42)
    assert cost.shape == (160, 5) and positions.shape == (160, 2)
    assert list(capacities) == [5, 14, 14, 14, 25]
    # Le petit hélicoptère (colonne 0) met au moins autant de temps que le grand (colonne 4),
    # car il a moins de places donc fait plus d'allers-retours
    assert np.all(cost[:, 0] >= cost[:, 4])
    # Même graine = même scénario, pour que toute l'équipe ait les mêmes données
    assert np.array_equal(cost, make_scenario(seed=42)[0])