"""
Ce fichier décrit l'ENVIRONNEMENT (le monde simulé), les RÈGLES (calculer un
plan, vérifier qu'il respecte la limite d'heures, le réparer) et les SCÉNARIOS
(des situations précises). La PSO (pso.py) utilise ces fonctions mais ne
modifie jamais les données.

PLAN DU FICHIER
  1. ENVIRONNEMENT   class Environment : base, zone, hélicoptères,
                     mission_cost (durée d'une mission), make_scenario
  2. VALIDATION      validate_scenario, validate_plan (garde-fous)
  3. RÈGLES          fitness, helicopter_times, is_feasible, repair,
                     random_feasible_plan
  4. SCÉNARIOS       load_toy (jouet de l'article), make_scenario (base)

CONVENTIONS — à respecter dans tout le projet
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
from dataclasses import dataclass, field

import numpy as np

# =============================================================================
# ENVIRONNEMENT
# Le TYPE de monde simulé, sous forme d'un objet : ses entités, leurs
# propriétés et la loi qui donne la durée d'une mission. C'est lui qui
# fabrique les scénarios (make_scenario).
#
# Entités : une base, des sites (missions) avec des personnes à évacuer,
#           des hélicoptères de 3 types, et le véhicule fictif (indice H)
#           pour les missions que personne ne fait.
# Règle   : chaque hélicoptère a un temps de vol maximum, t_lim (en heures).
#           Sa valeur dépend du scénario (30 h pour le jouet, 20 h pour la base).
# Source  : Andreeva-Mori et al. (2015), sections II.D et III.
#
# Exemple :
#   env = Environment()                    # le monde de l'article
#   cost, reward, t_lim, positions, capacities = env.make_scenario()
#   rapide = Environment(speed_kmh=278)    # un autre monde : hélicoptères plus rapides
# =============================================================================

@dataclass
class Environment:
    """
    Le monde simulé. Les valeurs par défaut sont celles de l'article ;
    on peut en changer une pour tester un autre monde, par exemple
    Environment(speed_kmh=278) ou Environment(t_load=2 / 60).
    """
    # --- La base : tous les hélicoptères partent d'ici et y reviennent (km)
    base: tuple = (0.0, 0.0)

    # --- La zone sinistrée autour de la base (km, Fig. 8 de l'article)
    area_x: tuple = (-40.0, 60.0)
    area_y: tuple = (-10.0, 80.0)

    # --- Les sites : personnes à évacuer par site, entre 1 et 25
    #     (l'article découpe les grosses missions en blocs de 25, section III.A)
    evacuees_min: int = 1
    evacuees_max: int = 25

    # --- Les hélicoptères (section III.B)
    # Nombre de places selon le type
    capacity: dict = field(default_factory=lambda: {"small": 5, "medium": 14, "large": 25})
    # Vitesse de croisière, la même pour tous : 100 nœuds = 185,2 km/h (1 nœud = 1,852 km/h)
    speed_kmh: float = 100 * 1.852
    # Décollage + atterrissage : 10 minutes par aller-retour (en heures)
    t_tl: float = 10 / 60
    # Embarquement : 1 minute par personne (en heures)
    t_load: float = 1 / 60

    def mission_cost(self, distance_km, evacuees, capacity):
        """
        La loi du monde : heures de vol d'une mission (éq. 8 de l'article).
        Si le site a plus de personnes que de places, le même hélicoptère fait
        plusieurs allers-retours (article, section II.D).

        temps = trajets × (aller-retour + décollage/atterrissage) + embarquement de chaque personne

        Reçoit : distance base-site (km), nombre de personnes, places de l'hélicoptère
        Renvoie : un nombre d'heures
        Exemple : Environment().mission_cost(50, 25, 5)    # -> 3.95 h : petit, 5 trajets
                  Environment().mission_cost(50, 25, 25)   # -> 1.12 h : grand, 1 trajet
        """
        # Nombre d'allers-retours : on arrondit au-dessus (25 personnes, 5 places -> 5 trajets)
        trips = int(np.ceil(evacuees / capacity))

        # Un aller-retour = 2 × distance / vitesse, plus le décollage et l'atterrissage
        one_trip = 2 * distance_km / self.speed_kmh + self.t_tl

        # Total : tous les trajets, plus le temps d'embarquement de chaque personne
        return trips * one_trip + evacuees * self.t_load

    def make_scenario(self, n_missions=160, fleet=(1, 3, 1), t_lim=20.0, seed=42):
        """
        Fabrique un scénario de base DANS cet environnement : des sites au hasard
        dans la zone. Même graine (seed) = même scénario pour toute l'équipe.

        Reçoit :
          n_missions : nombre de sites (160 par défaut)
          fleet      : (nb de petits, nb de moyens, nb de grands) hélicoptères, (1, 3, 1) par défaut
          t_lim      : heures de vol maximum par hélicoptère (20 h par défaut)
          seed       : graine du hasard (42 par défaut)
        Renvoie : cost (M, H), reward (M,), t_lim, positions (M, 2) en km, capacities (H,)
        Exemple : cost, reward, t_lim, positions, capacities = Environment().make_scenario()
                  cost.shape   # -> (160, 5)
        """
        # Générateur de hasard reproductible
        rng = np.random.default_rng(seed)

        # Position de chaque site, au hasard dans la zone
        x = rng.uniform(*self.area_x, size=n_missions)
        y = rng.uniform(*self.area_y, size=n_missions)
        positions = np.column_stack([x, y])      # tableau (M, 2) : une ligne = (x, y) d'un site

        # Distance base-site à vol d'oiseau (Pythagore)
        distances = np.hypot(x - self.base[0], y - self.base[1])

        # Personnes à évacuer par site : un entier entre evacuees_min et evacuees_max
        reward = rng.integers(self.evacuees_min, self.evacuees_max + 1,
                              size=n_missions).astype(float)

        # La flotte : (1, 3, 1) -> ["small", "medium", "medium", "medium", "large"]
        types = ["small"] * fleet[0] + ["medium"] * fleet[1] + ["large"] * fleet[2]
        capacities = np.array([self.capacity[t] for t in types])   # -> [5, 14, 14, 14, 25]
        H = len(types)

        # Tableau des coûts : la durée de chaque mission pour chaque hélicoptère
        cost = np.zeros((n_missions, H))
        for m in range(n_missions):
            for h in range(H):
                cost[m, h] = self.mission_cost(distances[m], reward[m], capacities[h])

        # Garde-fou : vérifie que tout respecte les conventions
        validate_scenario(cost, reward, t_lim)

        return cost, reward, float(t_lim), positions, capacities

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
# SCÉNARIOS (des situations précises dans l'environnement)
#   load_toy      : le jouet de l'article (tableau 5), pour tester le code
#   make_scenario : le scénario de base (160 sites), pour les vrais résultats
#                   (raccourci pour Environment().make_scenario())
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


def make_scenario(n_missions=160, fleet=(1, 3, 1), t_lim=20.0, seed=42):
    """
    Scénario de base dans l'environnement de l'article (raccourci pour
    Environment().make_scenario()). Même graine (seed) = même scénario.

    Reçoit :
      n_missions : nombre de sites (160 par défaut)
      fleet      : (nb de petits, nb de moyens, nb de grands) hélicoptères, (1, 3, 1) par défaut
      t_lim      : heures de vol maximum par hélicoptère (20 h par défaut)
      seed       : graine du hasard (42 par défaut)
    Renvoie : cost (M, H), reward (M,), t_lim, positions (M, 2) en km, capacities (H,)
    Exemple : cost, reward, t_lim, positions, capacities = make_scenario()
              cost.shape   # -> (160, 5)
    """
    # Raccourci : le scénario est fabriqué par l'environnement de l'article
    return Environment().make_scenario(n_missions=n_missions, fleet=fleet, t_lim=t_lim, seed=seed)