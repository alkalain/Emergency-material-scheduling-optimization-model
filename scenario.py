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

def helicopter_times(plan, cost):
    """
    Heures de vol de chaque hélicoptère dans un plan.
    Le véhicule fictif n'est pas compté (personne ne vole).

    Reçoit : plan (M,), cost (M, H)
    Renvoie : tableau (H,) : times[h] = heures de vol de l'hélicoptère h
    Exemple : helicopter_times([0, 2, 0, 2, 0, 1], cost)   # -> [25., 25.]
              (H1 : 3 + 2 + 20 = 25 h ; H2 : 25 h)
    """
    plan, cost = np.asarray(plan), np.asarray(cost)
    M, H = cost.shape

    # Garde-fou : le plan doit être bien formé avant de calculer
    validate_plan(plan, M, H)

    # Un compteur d'heures par hélicoptère, à 0 au départ
    times = np.zeros(H)

    # On parcourt les missions une par une
    for m in range(M):
        h = plan[m]                    # qui fait la mission m ?
        if h < H:                      # un vrai hélicoptère (pas le fictif)
            times[h] += cost[m, h]     # on ajoute la durée de cette mission à son compteur
    return times


def is_feasible(plan, cost, t_lim):
    """
    Vrai si AUCUN hélicoptère ne dépasse t_lim dans ce plan.

    Reçoit : plan (M,), cost (M, H), t_lim
    Renvoie : True ou False
    Exemple : is_feasible([0, 2, 0, 2, 0, 1], cost, 30)   # -> True (25 h et 25 h)
              is_feasible([0, 0, 0, 2, 0, 1], cost, 30)   # -> False (H1 : 40 h)
    """
    # + 1e-9 : petite marge pour les arrondis des nombres à virgule
    # (sans elle, 30.000000001 h serait refusé alors que c'est 30 h)
    return bool(np.all(helicopter_times(plan, cost) <= t_lim + 1e-9))

def repair(plan, cost, reward, t_lim):
    """
    Rend un plan faisable : tant qu'un hélicoptère dépasse t_lim, on retire
    sa mission la moins "rentable" (le moins de personnes par heure de vol)
    et on l'envoie au véhicule fictif.
    Le plan reçu n'est PAS modifié : la fonction travaille sur une copie.

    Reçoit : plan (M,), cost (M, H), reward (M,), t_lim
    Renvoie : un nouveau plan (M,), faisable
    Exemple : repair([0, 0, 0, 2, 0, 1], cost, reward, 30)   # -> [2, 2, 0, 2, 0, 1]
              H1 avait 40 h : on retire la mission 1 puis la mission 2 (1/3 de personne
              par heure chacune), il reste 22 h.
    """
    # np.array(...) fait une COPIE : le plan d'origine (celui de la PSO) ne change pas
    plan = np.array(plan, dtype=int)
    cost, reward = np.asarray(cost), np.asarray(reward)
    M, H = cost.shape

    # Heures de vol de chaque hélicoptère avant réparation
    times = helicopter_times(plan, cost)

    for h in range(H):
        # Tant que cet hélicoptère dépasse la limite...
        while times[h] > t_lim + 1e-9:
            # ses missions actuelles (les numéros des lignes où plan vaut h)
            missions = np.where(plan == h)[0]

            # rentabilité de chacune : personnes sauvées par heure de vol
            ratio = reward[missions] / cost[missions, h]

            # la moins rentable
            worst = missions[np.argmin(ratio)]

            # on l'abandonne (véhicule fictif) et on retire ses heures du compteur
            plan[worst] = H
            times[h] -= cost[worst, h]
    return plan

def random_feasible_plan(cost, t_lim, rng):
    """
    Un plan de départ au hasard, déjà faisable (article, Step 1 de la PSO).
    On mélange les missions, puis chaque hélicoptère, l'un après l'autre,
    prend les missions qui tiennent encore dans ses t_lim heures.
    Les missions qui ne tiennent nulle part vont au véhicule fictif.

    Reçoit : cost (M, H), t_lim, rng (générateur de hasard : np.random.default_rng(graine))
    Renvoie : un plan (M,), faisable
    Exemple : rng = np.random.default_rng(0)
              random_feasible_plan(cost, 30, rng)   # un plan différent selon la graine
    """
    cost = np.asarray(cost)
    M, H = cost.shape

    # Au départ, toutes les missions sont au véhicule fictif (personne n'y va)
    plan = np.full(M, H, dtype=int)

    # Les missions dans un ordre au hasard (c'est ici qu'entre le hasard)
    remaining = list(rng.permutation(M))

    for h in range(H):
        time_h = 0.0          # heures déjà utilisées par l'hélicoptère h
        still = []            # missions qu'il ne peut pas prendre
        for m in remaining:
            if time_h + cost[m, h] <= t_lim:   # la mission tient encore dans ses heures
                plan[m] = h
                time_h += cost[m, h]
            else:                              # trop long : on la garde pour le suivant
                still.append(m)
        remaining = still     # l'hélicoptère suivant essaie les missions restantes
    return plan
# =============================================================================
# SCÉNARIO DE BASE (générer de grands scénarios)
# =============================================================================

def mission_cost(distance_km, evacuees, capacity):
    """
    Heures de vol d'une mission (éq. 8 de l'article, étendue aux allers-retours).
    Si le site a plus de personnes que de places, l'hélicoptère fait plusieurs
    allers-retours (choix du groupe, voir docs/hypotheses.md).

    temps = trajets × (aller-retour + décollage/atterrissage) + embarquement de chaque personne

    Reçoit : distance base-site (km), nombre de personnes, places de l'hélicoptère
    Renvoie : un nombre d'heures
    Exemple : mission_cost(50, 25, 5)    # -> 3.95 h : petit (5 places), 5 trajets
              mission_cost(50, 25, 25)   # -> 1.12 h : grand (25 places), 1 trajet
    """
    # Nombre d'allers-retours : on arrondit au-dessus (25 personnes, 5 places -> 5 trajets)
    trips = int(np.ceil(evacuees / capacity))

    # Un aller-retour = 2 × distance / vitesse, plus le décollage et l'atterrissage
    one_trip = 2 * distance_km / SPEED_KMH + T_TL

    # Total : tous les trajets, plus 1 minute d'embarquement par personne
    return trips * one_trip + evacuees * T_LOAD

def make_scenario(n_missions=160, fleet=(1, 3, 1), t_lim=20.0, seed=42):
    """
    Génère un scénario de base : des sites au hasard autour de la base.
    Même graine (seed) = même scénario : toute l'équipe a les mêmes données.

    Reçoit :
      n_missions : nombre de sites (160 par défaut)
      fleet      : (nb de petits, nb de moyens, nb de grands) hélicoptères, (1, 3, 1) par défaut
      t_lim      : heures de vol maximum par hélicoptère (20 h par défaut)
      seed       : graine du hasard (42 par défaut)
    Renvoie : cost (M, H), reward (M,), t_lim, positions (M, 2) en km, capacities (H,)
    Exemple : cost, reward, t_lim, positions, capacities = make_scenario()
              cost.shape   # -> (160, 5)
    """
    # Générateur de hasard reproductible
    rng = np.random.default_rng(seed)

    # Position de chaque site, au hasard dans la zone (base en (0, 0))
    x = rng.uniform(*AREA_X, size=n_missions)
    y = rng.uniform(*AREA_Y, size=n_missions)
    positions = np.column_stack([x, y])      # tableau (M, 2) : une ligne = (x, y) d'un site

    # Distance base-site à vol d'oiseau : racine(x² + y²)
    distances = np.hypot(x, y)

    # Personnes à évacuer par site : un entier entre 1 et 25
    reward = rng.integers(1, 26, size=n_missions).astype(float)

    # La flotte : (1, 3, 1) -> ["small", "medium", "medium", "medium", "large"]
    types = ["small"] * fleet[0] + ["medium"] * fleet[1] + ["large"] * fleet[2]
    capacities = np.array([CAPACITY[t] for t in types])   # -> [5, 14, 14, 14, 25]
    H = len(types)

    # Tableau des coûts : la durée de chaque mission pour chaque hélicoptère
    cost = np.zeros((n_missions, H))
    for m in range(n_missions):
        for h in range(H):
            cost[m, h] = mission_cost(distances[m], reward[m], capacities[h])

    # Garde-fou : vérifie que tout respecte les conventions
    validate_scenario(cost, reward, t_lim)

    return cost, reward, float(t_lim), positions, capacities