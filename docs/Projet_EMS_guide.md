# Projet IA et systèmes complexes : affectation de missions d’hélicoptères par essaim particulaire

16 décembre 2026 · Fedra

**Trinôme • soutenance de 15 minutes le 14 janvier 2027 • projet = 75 % de la note**

## 1. Contexte et objectif

Après une catastrophe, une flotte d’hélicoptères doit évacuer des personnes depuis de nombreux sites vers une base, avant une échéance t\_lim. Les ressources ne suffisent pas pour tout le monde : il faut choisir quelles missions réaliser et quel hélicoptère réalise chacune. Le projet reproduit et évalue l’approche d’Andreeva-Mori et al. (2015), *Helicopter Mission Assignment in Disaster Relief Based on Particle Swarm Optimization*, comme un système d’intelligence en essaim.

Le sujet du cours demande quatre choses :

- **Modéliser** : agents, environnement, système de communication, règles
- **Simuler** l’essaim
- **Évaluer** le comportement émergent, avec un taux de réussite selon les scénarios
- **Présenter** en 15 minutes : modèle, évolution des paramètres, résultats, choix d’implémentation, difficultés

Il faut aussi une recherche bibliographique (Andreeva-Mori 2015, Gan 2013, revue de Hu 2019) et faire valider le scénario par l’enseignante.

Aucun code ni aucune donnée ne sont fournis par l’article : les 160 missions de la préfecture d’Iwate ne sont pas publiques. Nous générons nos propres scénarios. Python + NumPy + Matplotlib.

## 2. Environnement

Une base unique d’hélicoptères, M missions d’évacuation autour d’elle, une flotte hétérogène et une échéance t\_lim.

| Type Hélicoptère | Capacité    | Vitesse    | Flotte de base |
| ------------------ | ------------ | ---------- | -------------- |
| Petit              | 5 personnes  | 100 nœuds | 1              |
| Moyen              | 14 personnes | 100 nœuds | 3              |
| Grand              | 25 personnes | 100 nœuds | 1              |

Chaque mission m a une position (x, y) et un nombre d’évacués N\_m (1 à 25 ; les missions plus grandes sont découpées en blocs de 25). Une mission est réalisée par un seul hélicoptère, en un ou plusieurs allers-retours. Le temps total de chaque hélicoptère ne dépasse pas t\_lim.

| Scénario | Missions | Flotte (petit/moyen/grand)                 | t\_lim | Rôle                               |
| --------- | -------- | ------------------------------------------ | ------ | ----------------------------------- |
| Jouet     | 6        | 2 hélicoptères (tableau 5 de l’article) | 30     | Vérifier le code                   |
| Small     | 20       | 1/1/1                                      | 10 h   | Débogage, cartes lisibles          |
| Base      | 160      | 1/3/1                                      | 20 h   | Cas principal, proche de l’article |
| Scarce    | 160      | 1/1/1                                      | 12 h   | Forte pénurie                      |
| Rich      | 160      | 1/5/1                                      | 30 h   | Faible pénurie                     |

**Hypothèses à fixer en conception commune** (l’article ne les donne pas)

| Point                           | Choix proposé                                                                                        |
| ------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Temps d’embarquement t\_load   | 1 min par évacué                                                                                    |
| Décollage + atterrissage t\_tl | 10 min                                                                                                |
| Plusieurs allers-retours        | allers-retours = ⌈N\_m / capacité⌉ ; coût = allers-retours × (2 d\_m / V + t\_tl) + N\_m t\_load |
| Plan qui dépasse t\_lim        | Réparation : missions envoyées au véhicule fictif, plus faible rapport gain/coût d’abord         |
| Ravitaillement                  | Ignoré dans la version 1                                                                             |

Exemple — Dans l’exemple jouet (tableau 5), les missions 1, 3 et 5 vont à l’hélicoptère 1 (3 + 2 + 20 = 25 h), la mission 6 à l’hélicoptère 2 (25 h), et les missions 2 et 4 au véhicule fictif. Avec t\_lim = 30, le plan est faisable et sauve 1 + 10 + 20 + 50 = 81 personnes.

## 3. Travail demandé : modélisation, simulation, évaluation

### Étape 1 — Modéliser l’environnement

Choisir les structures de données pour les missions, la flotte et les coûts. Calculer la table des coûts c\_mh (éq. 8 avec les allers-retours), l’aptitude d’un plan, le temps total de chaque hélicoptère, la faisabilité et la réparation. Un affichage textuel suffit au début ; les cartes viennent ensuite.

**c\_mh = 2 × d\_m / V\_cruise,h + t\_tl,h + N\_m × t\_load,h**

Exemple — Un plan surchargé (l’hélicoptère 1 totalise 32 h avec t\_lim = 30) doit être détecté comme infaisable, puis réparé en envoyant une mission au véhicule fictif.

### Étape 2 — Représenter les particules

Chaque particule est une matrice binaire missions × (hélicoptères + fictif), avec exactement un 1 par ligne. Une mission affectée au fictif n’est pas réalisée. Initialiser chaque particule avec un plan faisable : permutation aléatoire des missions, puis remplir chaque hélicoptère jusqu’à t\_lim.

Exemple — Le plan \[1, F, 1, F, 1, 2\] (F = fictif) correspond au tableau 2 de l’article : missions 1, 3, 5 → hélicoptère 1 ; mission 6 → hélicoptère 2 ; missions 2 et 4 non réalisées.

### Étape 3 — Simuler l’essaim (règles)

Implémenter la mise à jour de la vitesse (éq. 7), la sigmoïde (éq. 3), la normalisation de chaque ligne, le tirage d’un véhicule par mission, la réparation, et la mise à jour de p\_i, p\_bi, p\_g. Réglages de départ : 30 particules, ω = 1, pas de V\_max, c₁ = 2, c₂ = 0, c₃ = 1.

**V\_i ← V\_i + c₁ r₁ (p\_i − x\_i) + c₂ r₂ (p\_g − x\_i) + c₃ r₃ (p\_bi − x\_i)**

Exemple — Dans le tableau 4 de l’article, la ligne de la mission 3 vaut (0,834 ; 0,063 ; 0,103) après sigmoïde et normalisation : elle sera très probablement affectée à l’hélicoptère 1.

### Étape 4 — Communication et décentralisation

Définir trois modes de partage d’information : global (p\_g), meilleur de l’itération (p\_bi, choix de l’article), anneau (chaque particule ne voit que ses deux voisines). Mesurer la diversité de l’essaim à chaque itération : distance de Hamming entre la colonne « fictif » de chaque particule et celle de la meilleure.

Exemple — L’article observe qu’avec c₂ = 2 la diversité chute très tôt (convergence prématurée) et que c₂ = 0 donne de meilleures solutions. Nous devons retrouver cette tendance.

### Étape 5 — Évaluer le comportement émergent

Lancer 10 exécutions par configuration. Mesurer le taux de réussite (évacués sauvés / total), la fréquence d’abandon de chaque mission, l’effet du nombre d’hélicoptères et de t\_lim, la dispersion entre exécutions.

Exemple — Dans l’article, avec t\_lim = 20 h, la moyenne est de 1374 évacués sur 2153 ; 6 missions sont toujours abandonnées et 15 jamais ; ajouter 3 hélicoptères (1870) équivaut presque à passer t\_lim à 30 h (1879). Aucune règle ne dit « abandonner telle mission » : ce sont des propriétés émergentes.

### Étape 6 — Intégration

Générer le scénario → calculer les coûts → initialiser l’essaim → répéter (vitesses, positions, réparation, aptitude, meilleurs) → enregistrer l’historique → tracer les figures. Répéter jusqu’au nombre maximal d’itérations ou à une stagnation.

Exemple — Sur l’exemple jouet, `main.py` doit afficher un plan d’aptitude 81, faisable, et sauvegarder la courbe de convergence.

## 4. Interfaces entre modules

Les interfaces sont définies collectivement dès la conception commune, pour que chaque module soit développé et testé séparément, avec de fausses versions des autres en attendant.

```mermaid
flowchart LR
    E1["Étudiant 1 · scenario.py<br/>missions, flotte, coûts<br/>fitness, repair, faisabilité"]
    E2["Étudiant 2 · pso.py<br/>30 particules, éq. 7 + sigmoïde<br/>communication, historique"]
    E3["Étudiant 3 · experiments.py<br/>10 exécutions par configuration<br/>taux de réussite, émergence"]
    E1 -- "cost, reward, t_lim" --> E2
    E2 -- "meilleur plan + historique" --> E3
    E2 -. "appelle fitness() et repair()" .-> E1
```

- `M` missions, `H` hélicoptères réels ; l’indice `H` = le véhicule fictif
- Un **plan** est un tableau de longueur `M` : `plan[m]` = indice du véhicule de la mission `m`
- `cost` : tableau `M × H` en heures ; `reward` : tableau de longueur `M` ; `t_lim` en heures

```python
# scenario.py (Étudiant 1)
load_toy()                                     # -> cost, reward, t_lim
make_scenario(n_missions, fleet, t_lim, seed)  # -> cost, reward, t_lim, positions
fitness(plan, reward)                          # -> évacués sauvés
helicopter_times(plan, cost)                   # -> heures par hélicoptère
is_feasible(plan, cost, t_lim)                 # -> True / False
repair(plan, cost, reward, t_lim)              # -> plan faisable
random_feasible_plan(cost, t_lim, rng)         # -> plan faisable

# pso.py (Étudiant 2)
run_pso(cost, reward, t_lim, params, seed)
# -> best_plan, best_fitness, history
# history = {"best": [...], "mean": [...], "diversity": [...], "repairs": [...]}

# experiments.py (Étudiant 3)
run_many(scenario, params, n_runs=10)          # -> tableau des résultats
```

Exemple — L’étudiant 1 fournit `fitness` et `repair` dont les entrées et sorties sont convenues avec l’étudiant 2. L’étudiant 2 fournit `run_pso`, exploitable par les scripts d’expériences de l’étudiant 3. En attendant, l’étudiant 2 utilise de fausses `fitness`/`repair`, et l’étudiant 3 une fausse `run_pso` qui renvoie des résultats aléatoires.

## 5. Organisation du trinôme et planning

Chaque étudiante est responsable d’un module, mais chacune doit comprendre toute la chaîne (modèle, essaim, évaluation) et pouvoir l’expliquer en soutenance. Les heures sont une estimation d’environ 20 h par personne, à ajuster ensemble.

| Activité                                 | Étudiant 1    | Étudiant 2    | Étudiant 3    |
| ----------------------------------------- | -------------- | -------------- | -------------- |
| Conception commune                        | 1 h            | 1 h            | 1 h            |
| Environnement et coûts (étape 1)        | 4 h            | —             | —             |
| Scénarios, cartes, chronogrammes         | 4 h            | —             | —             |
| Représentation des particules (étape 2) | —             | 3 h            | —             |
| Règles de l’essaim (étape 3)           | —             | 5 h            | —             |
| Communication et diversité (étape 4)    | —             | 3 h            | —             |
| Scripts d’expériences et figures        | —             | —             | 5 h            |
| Expériences (étape 5)                   | 2 h            | —             | 6 h            |
| Intégration (étape 6)                   | 2 h            | 2 h            | 2 h            |
| Tests et corrections                      | 2 h            | 2 h            | 2 h            |
| Diapositives et soutenance                | 3 h            | 2 h            | 3 h            |
| Marge                                     | 2 h            | 2 h            | 1 h            |
| **Total**                           | **20 h** | **20 h** | **20 h** |

Le détail des tâches de chaque étudiante est dans le fichier `Projet_EMS_roles_detailles.md`.

**Semaine du 14 déc. :** conception commune (réunion 1, environ 1 h, cette semaine) et développement des modules sur l’exemple jouet. Jalon : modules testables séparément, puis intégration 1 — la PSO trouve 81.

**Semaine du 21 déc. :** scénarios complets, communication et diversité, premières expériences. Jalon : intégration 2 — la PSO tourne sur Base assez vite pour 10 exécutions ; le code des étudiants 1 et 2 est figé. Envoyer les scénarios à l’enseignante.

**Vacances (jusqu’au 4 janv.) :** toutes les expériences et figures. Jalon : intégration 3 — figures dans les diapositives.

**Semaine du 5 janv. :** diapositives finies, deux répétitions chronométrées. Jalon : soutenance le 14 janvier.

Exemple — La réunion 1 fixe les signatures de la section 4 et les hypothèses de la section 2, crée le dépôt (une branche par personne, un commit par petite étape) et répartit les rôles. La PSO de l’étudiant 2 est le chemin critique : si elle bloque, les deux autres aident en priorité.

## 6. Validation obligatoire

Chaque test doit passer et sa trace doit apparaître dans la soutenance.

| Test                       | Exemple et résultat attendu                                                                                                                                          |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| T1 — Environnement        | Plan \[1, F, 1, F, 1, 2\] de l’exemple jouet : aptitude 81, hélicoptères à 25 h et 25 h, faisable avec t\_lim = 30 ; un plan à 32 h est infaisable puis réparé |
| T2 — Particules           | plan → matrice → plan redonne le même plan ; chaque ligne contient exactement un 1 ; 100 initialisations sont toutes faisables                                     |
| T3 — Règles de l’essaim | Après sigmoïde et normalisation, chaque ligne somme à 1 ; chaque nouveau plan est faisable après réparation                                                      |
| T4 — Convergence          | Sur l’exemple jouet, la PSO atteint 81 dans les 10 exécutions                                                                                                       |
| T5 — Communication        | Sur Base, la diversité chute plus tôt avec c₂ = 2 qu’avec c₂ = 0, comme dans l’article                                                                          |
| T6 — Intégration         | Sur Base : 10 exécutions terminées, tous les plans finaux faisables, taux de réussite et missions abandonnées affichés                                           |

Exemple — Une trace de validation peut indiquer : T4, exemple jouet, 10 exécutions, meilleure aptitude 81 dans 10/10, itération moyenne de convergence \[n\], résultat conforme. Les chiffres doivent venir de notre programme.

## 7. Livrables et soutenance

Le trinôme remet le code source complet avec un README, et présente une soutenance de 15 minutes qui couvre les points d’évaluation du sujet.

| Min    | Diapositive                     | Contenu                                                                                                    | Qui parle   |
| ------ | ------------------------------- | ---------------------------------------------------------------------------------------------------------- | ----------- |
| 0–1   | Contexte                        | Sauvetage après une catastrophe, ressources limitées, pourquoi l’intelligence en essaim ; bibliographie | Étudiant 1 |
| 1–3   | Scénario et environnement      | Carte, missions, flotte, t\_lim, coût, hypothèses                                                        | Étudiant 1 |
| 3–5   | Modèle                         | Agents, environnement, communication, règles                                                              | Étudiant 1 |
| 5–7   | Algorithme                      | Matrice des particules, véhicule fictif, vitesse + sigmoïde, réparation                                 | Étudiant 2 |
| 7–9   | Évolution des paramètres      | Effet de c₁, c₂, c₃ et du mode de communication sur la convergence et la diversité                     | Étudiant 2 |
| 9–12  | Résultats                      | Taux de réussite par scénario ; flotte vs. t\_lim ; tests T1–T6                                         | Étudiant 3 |
| 12–14 | Comportement émergent          | Missions toujours / jamais abandonnées ; auto-organisation de l’essaim                                   | Étudiant 3 |
| 14–15 | Implémentation et difficultés | Choix Python, interface graphique s’il y en a une, lacunes de l’article                                  | Toutes      |

Exemple — Le README explique comment lancer `main.py` (exemple jouet) et `experiments.py` (toutes les figures), et liste nos hypothèses. Garder une diapositive de secours avec le tableau des hypothèses pour les questions.

## 8. Périmètre et risques

La priorité est une PSO correcte, intégrée et évaluée, plutôt que des fonctionnalités en plus.

**Ne sont pas exigés :** ravitaillement, plusieurs bases, routage entre missions (chaque mission est un aller-retour), données réelles d’Iwate, interface graphique (un plus si le temps le permet : animation des hélicoptères sur la carte).

| Risque                                        | Signe                                    | Solution de repli                                                                     |
| --------------------------------------------- | ---------------------------------------- | ------------------------------------------------------------------------------------- |
| La PSO n’atteint pas 81 sur l’exemple jouet | Aptitude bloquée après 200 itérations | Vérifier la normalisation et le tirage ; afficher les probabilités d’une particule |
| Exécutions trop lentes                       | Une exécution Base > 1 min              | Vectoriser avec NumPy ; 500 itérations au lieu de 2000 ; lancer la nuit              |
| La réparation domine la recherche            | La plupart des plans sont réparés      | Indiquer le taux de réparation ; comparer deux règles de réparation                |
| « Où sont les agents ? »                   | Question en soutenance                   | Les particules sont les agents ; montrer l’animation si elle existe                  |
| Résultats différents de l’article          | Chiffres différents                     | Normal : données différentes ; comparer les tendances                               |
| Scénario non validé à temps                | Pas de réponse de l’enseignante        | Envoyer le tableau des scénarios dès l’intégration 1                              |

Tenir une liste des difficultés au fil du projet : le sujet les demande sur la dernière diapositive.
