"""
scenario.py — Étudiant 1 : environnement, scénarios et règles du problème.

Ce fichier fournit les DONNÉES (les scénarios) et les RÈGLES (calculer un plan,
vérifier qu'il respecte la limite d'heures, le réparer). La PSO (pso.py) utilise
ces fonctions mais ne modifie jamais les données.

CONVENTIONS — à respecter dans tout le projet (détails : docs/hypotheses.md)
---------------------------------------------------------------------------
  M      = nombre de missions (sites à évacuer)
  H      = nombre d'hélicoptères réels
  cost   = tableau (M, H) : cost[m, h] = heures de vol de la mission m par l'hélicoptère h
           -> une LIGNE = une mission, une COLONNE = un hélicoptère
  reward = tableau (M,)   : reward[m] = nombre de personnes sauvées si la mission m est faite
  t_lim  = nombre : heures de vol maximum pour CHAQUE hélicoptère
  plan   = tableau (M,) d'entiers : plan[m] = qui fait la mission m
           -> 0 à H-1 : un vrai hélicoptère (attention, Python compte à partir de 0 : H1 = 0)
           -> H       : "véhicule fictif" = personne n'y va (mission abandonnée)
  Unités : toutes les durées en HEURES, toutes les distances en KM.

EXEMPLE (scénario jouet, M = 6 missions, H = 2 hélicoptères)
  plan = [0, 2, 0, 2, 0, 1]
  -> H1 (0) fait les missions 1, 3 et 5 ; H2 (1) fait la mission 6 ;
     les missions 2 et 4 vont au véhicule fictif (2) : personne n'y va.
"""
import numpy as np


# =============================================================================
# CONSTANTES (hypothèses de l'article, section III.B)
# Elles servent à calculer les temps de mission du scénario de base
# (voir mission_cost et make_scenario). Le scénario jouet ne les utilise pas :
# ses temps sont donnés directement par le tableau 5 de l'article.
# =============================================================================

# Conversion : 1 nœud (unité de vitesse en aviation) = 1,852 km/h
KNOT_KMH = 1.852

# Nombre de places selon le type d'hélicoptère
CAPACITY = {"small": 5, "medium": 14, "large": 25}

# Vitesse de croisière, la même pour tous : 100 nœuds = 185,2 km/h
SPEED_KMH = 100 * KNOT_KMH

# Décollage + atterrissage : 10 minutes par aller-retour (converties en heures)
T_TL = 10 / 60

# Embarquement : 1 minute par personne (convertie en heures)
T_LOAD = 1 / 60

# Taille de la zone sinistrée en km, la base est en (0, 0) (Fig. 8 de l'article).
# Les sites du scénario de base sont placés au hasard dans cette zone.
AREA_X = (-40.0, 60.0)
AREA_Y = (-10.0, 80.0)


# =============================================================================
# VALIDATION (garde-fous)
# Ces fonctions arrêtent le programme avec un message clair si des données ou
# un plan sont mal formés, au lieu de laisser des résultats faux passer.
# "assert condition, message" = si la condition est fausse, on s'arrête et on
# affiche le message.
# =============================================================================

def validate_scenario(cost, reward, t_lim):
    """
    Vérifie que les données d'un scénario respectent les conventions.

    Reçoit : cost (M, H), reward (M,), t_lim (nombre)
    Renvoie : (M, H), les tailles du scénario
    Exemple : M, H = validate_scenario(cost, reward, t_lim)   # -> (6, 2) pour le jouet
    """
    # Accepte aussi des listes Python : on les transforme en tableaux NumPy
    cost, reward = np.asarray(cost), np.asarray(reward)

    # cost doit avoir des lignes (missions) ET des colonnes (hélicoptères)
    assert cost.ndim == 2, f"cost doit être 2D (M, H), reçu {cost.shape}"
    M, H = cost.shape

    # Une seule valeur de reward par mission
    assert reward.shape == (M,), f"reward doit être ({M},), reçu {reward.shape}"

    # Des durées réelles et positives (une mission impossible = grand nombre, ex. 1000 h)
    assert np.all(np.isfinite(cost)) and np.all(cost > 0), "cost : valeurs finies et > 0"

    # Chaque mission sauve au moins une personne
    assert np.all(reward > 0), "reward : valeurs > 0"

    # La limite d'heures est positive
    assert t_lim > 0, "t_lim doit être > 0"

    return M, H


def validate_plan(plan, M, H):
    """
    Vérifie qu'un plan respecte les conventions : une case par mission,
    des entiers entre 0 et H (H = véhicule fictif).
    Ne vérifie PAS la limite d'heures : c'est le rôle de is_feasible.

    Reçoit : plan (M,), M, H
    Renvoie : rien (s'arrête avec un message si le plan est mal formé)
    Exemple : validate_plan([0, 2, 0, 2, 0, 1], M=6, H=2)   # OK
              validate_plan([0, 3, 0, 2, 0, 1], M=6, H=2)   # erreur : 3 n'existe pas
    """
    plan = np.asarray(plan)

    # Exactement une case par mission
    assert plan.shape == (M,), f"plan doit être ({M},), reçu {plan.shape}"

    # Des numéros entiers (pas d'"hélicoptère 1,5")
    assert np.issubdtype(plan.dtype, np.integer), "plan : entiers seulement"

    # Chaque numéro existe : 0 à H-1 = un hélicoptère, H = personne n'y va
    assert np.all((plan >= 0) & (plan <= H)), f"plan : valeurs entre 0 et {H} (fictif)"


    # =============================================================================
# SCÉNARIOS (les données)
# =============================================================================

def load_toy():
    """
    Scénario jouet : l'exemple du tableau 5 de l'article.
    6 missions, 2 hélicoptères, 30 h maximum chacun, 101 personnes au total.

    Sert à TESTER le code, car on connaît la bonne réponse :
      - le plan de l'article [0, 2, 0, 2, 0, 1] sauve 81 personnes (25 h / 25 h) ;
      - le meilleur plan possible [0, 2, 0, 0, 1, 1] sauve 96 personnes (23 h / 30 h),
        vérifié en testant les 729 plans possibles.
    Si la PSO trouve 96 sur ce scénario, elle fonctionne.

    Reçoit : rien
    Renvoie : cost (6, 2), reward (6,), t_lim
    Exemple : cost, reward, t_lim = load_toy()
              cost[3, 1]   # -> 6.0 : la mission 4 prend 6 h à H2
    """
    # Heures de vol : une LIGNE par mission, colonne 0 = H1, colonne 1 = H2
    cost = np.array([
        #  H1   H2
        [   3,   3],   # mission 1
        [  15,  15],   # mission 2
        [   2,   1],   # mission 3
        [  18,   6],   # mission 4
        [  20,   5],   # mission 5
        [1000,  25],   # mission 6 : 1000 h = impossible pour H1 (trop petit)
    ], dtype=float)    # dtype=float : nombres à virgule (des heures)

    # Personnes sauvées par mission, dans le même ordre que les lignes de cost
    reward = np.array([1, 5, 10, 15, 20, 50], dtype=float)

    # Heures de vol maximum pour chaque hélicoptère
    t_lim = 30.0

    # Garde-fou : vérifie que les tableaux respectent les conventions
    validate_scenario(cost, reward, t_lim)

    return cost, reward, t_lim

# =============================================================================
# RÈGLES (évaluer et corriger un plan)
# =============================================================================

def fitness(plan, reward, H):
    """
    Nombre de personnes sauvées par un plan (la "fitness", éq. 5 de l'article).
    On additionne reward[m] pour chaque mission faite par un vrai hélicoptère ;
    les missions envoyées au véhicule fictif (numéro H) ne comptent pas.
    Ne vérifie PAS la limite d'heures (voir is_feasible).

    Reçoit : plan (M,), reward (M,), H (nombre d'hélicoptères réels)
    Renvoie : un nombre (personnes sauvées)
    Exemple : fitness([0, 2, 0, 2, 0, 1], reward, H=2)   # -> 81.0 (1 + 10 + 20 + 50)
    """
    plan = np.asarray(plan)

    # plan != H donne un tableau de True/False : True = la mission est faite
    done = plan != H

    # On garde seulement les reward des missions faites, puis on additionne
    return float(np.asarray(reward)[done].sum())

def helicopter_times(plan, cost): ...
def is_feasible(plan, cost, t_lim): ...
def repair(plan, cost, reward, t_lim): ...
def random_feasible_plan(cost, t_lim, rng): ...
def make_scenario(n_missions, fleet, t_lim, seed): ...