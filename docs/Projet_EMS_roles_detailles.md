# Rôles détaillés

Ce document détaille, pour chaque étudiante, les tâches dans l’ordre, le fichier concerné, comment tester et ce qu’elle présente. Les heures restent celles du tableau de la section 5 de `Projet_EMS_guide.md`.

## Ensemble (les trois)

Ces tâches se font à trois, en réunion, et chacune doit pouvoir expliquer le résultat en soutenance.

**Réunion 1 — Conception commune (cette semaine, environ 1 h)**

1. Lire ensemble les sections 2 à 4 de `Projet_EMS_guide.md`
2. Valider ou modifier les hypothèses (t\_load, t\_tl, allers-retours, réparation) et les noter dans le README
3. Valider les signatures des fonctions de la section 4, sans les changer ensuite sans prévenir les deux autres
4. Créer le dépôt GitHub : `scenario.py`, `pso.py`, `experiments.py`, `main.py`, `README.md`, dossier `figures/`
5. Règle de travail : une branche par personne, un commit par petite étape, message clair (« ajout de fitness »), fusion dans `main` seulement quand les tests de sa partie passent
6. Choisir qui est Étudiant 1, 2 et 3

**Réunions 2, 3, 4 — Intégration (environ 30 min chacune)**

- Chaque personne montre ce qui marche et ce qui bloque, en 5 minutes
- On fusionne les branches et on lance `main.py` ensemble
- On note dans une liste partagée les difficultés rencontrées (pour la dernière diapositive)
- On fixe la prochaine réunion avant de partir

**Pour tout le monde, à tout moment :** savoir expliquer le véhicule fictif, l’équation 7 et ce qu’est le comportement émergent dans notre projet, car l’enseignante peut poser la question à n’importe qui.

## Étudiant 1 — Environnement, scénarios, visualisation

L’étudiant 1 construit le « monde » : les missions, la flotte, les coûts, et les règles qui disent si un plan est autorisé. Fichier : `scenario.py`. C’est la partie dont les deux autres dépendent en premier.

**Semaine 1 — sur l’exemple jouet (à pousser en priorité)**

1. `load_toy()` : recopier le tableau 5 de l’article. Coûts (hélico 1, hélico 2) : M1 (3, 3), M2 (15, 15), M3 (2, 1), M4 (18, 6), M5 (20, 5), M6 (1000, 25). Gains : 1, 5, 10, 15, 20, 50. t\_lim = 30
2. `fitness(plan, reward)` : somme des gains des missions qui ne sont pas au fictif. Test : \[0, 2, 0, 2, 0, 1\] (indices à partir de 0, 2 = fictif) donne 81
3. `helicopter_times(plan, cost)` et `is_feasible(plan, cost, t_lim)`. Test : même plan → \[25, 25\], faisable
4. `repair(plan, cost, reward, t_lim)` : tant qu’un hélicoptère dépasse t\_lim, envoyer au fictif sa mission au plus faible rapport gain/coût. Test : donner M2 en plus à l’hélico 1 (40 h) → le plan redevient faisable
5. `random_feasible_plan(cost, t_lim, rng)` : permutation aléatoire des missions, puis pour chaque hélicoptère ajouter les missions tant que t\_lim n’est pas dépassé, le reste au fictif. Test : 100 plans générés, tous faisables
6. Pousser sur sa branche et prévenir l’étudiant 2 : il remplace ses fausses fonctions

**Semaine 2 — scénarios réalistes**

7. `make_scenario(n_missions, fleet, t_lim, seed)` : base en (0, 0), missions tirées dans un carré de 100 × 100 km, évacués de 1 à 25, missions plus grandes découpées en blocs de 25. Attention : 100 nœuds = 185 km/h
8. Coût de chaque couple mission × hélicoptère par l’éq. 8 avec les allers-retours (⌈N\_m / capacité⌉). Test : un petit hélicoptère coûte plus cher qu’un grand pour une mission de 25 personnes
9. Scénarios prédéfinis `small`, `base`, `scarce`, `rich` (section 2), chacun avec une graine fixe
10. Envoyer le tableau des scénarios à l’enseignante pour validation

**Semaine 2 → vacances — figures**

11. Carte des missions : base, missions, taille des points = nombre d’évacués (équivalent de la fig. 8 de l’article)
12. Carte d’un plan final : une couleur par hélicoptère, missions abandonnées en gris
13. Chronogramme (Gantt) : une ligne par hélicoptère, une barre par mission, ligne verticale à t\_lim
14. Aider l’étudiant 3 à lancer les expériences (2 h)
15. *Bonus* : animation des hélicoptères qui exécutent le plan sur la carte

**Présente (min 0–5) :** contexte et bibliographie, scénario et environnement, le modèle (agents, environnement, communication, règles), les hypothèses.

**Doit savoir expliquer :** l’éq. 8, pourquoi un hélicoptère peut faire plusieurs allers-retours, et comment la réparation choisit les missions abandonnées.

## Étudiant 2 — Cœur de la PSO, communication, diversité

L’étudiant 2 construit l’essaim : les particules, leurs règles de déplacement et la façon dont elles partagent l’information. Fichier : `pso.py`. C’est le chemin critique du projet : sans PSO qui marche, pas de résultats.

**Semaine 1 — sur l’exemple jouet, avec de fausses `fitness`/`repair` au début**

1. `plan_to_matrix(plan, H)` et `matrix_to_plan(X)` : matrice M × (H+1), un seul 1 par ligne. Test : plan → matrice → plan redonne le même plan
2. Initialisation : 30 particules, positions = `random_feasible_plan` (étudiant 1) converties en matrices, vitesses aléatoires dans \[−1, 1\]. Test : chaque ligne contient exactement un 1
3. Mise à jour de la vitesse (éq. 7) : `V = V + c1*r1*(P_i - X) + c2*r2*(P_g - X) + c3*r3*(P_bi - X)`, avec r1, r2, r3 tirés dans \[0, 1\] pour chaque particule. Test : les dimensions restent M × (H+1)
4. Sigmoïde (éq. 3) puis division de chaque ligne par sa somme. Test : `np.allclose(probs.sum(axis=1), 1)`
5. Nouvelle position : pour chaque mission, tirer un véhicule selon les probabilités de sa ligne (`rng.choice`), puis appeler `repair`. Test : chaque nouveau plan est faisable
6. Boucle principale : évaluer chaque particule, mettre à jour p\_i (meilleur personnel), p\_bi (meilleur de l’itération), p\_g (meilleur global) ; enregistrer la meilleure aptitude à chaque itération. Test : avec c₁ = 2, c₂ = 0, c₃ = 1, la PSO trouve 81 sur l’exemple jouet
7. Remplacer les fausses fonctions par celles de l’étudiant 1, puis intégration 1 à trois

**Semaine 2 — communication, diversité, vitesse**

8. Paramètre `mode` : `global` (utilise p\_g), `iteration` (utilise p\_bi), `ring` (chaque particule utilise la meilleure parmi elle-même et ses 2 voisines dans un anneau)
9. Diversité : à chaque itération, distance de Hamming entre la colonne « fictif » de chaque particule et celle de la meilleure ; enregistrer min, moyenne, max (fig. 5 de l’article)
10. Historique complet renvoyé par `run_pso` : meilleure et moyenne aptitude, diversité, nombre de réparations, plan final
11. Paramètre `seed` : même population initiale pour toutes les configurations comparées
12. Arrêt : nombre max d’itérations, ou aucune amélioration pendant N itérations
13. Test de vitesse sur Base (160 missions, 2000 itérations) ; si une exécution dépasse une minute, vectoriser (toutes les particules en un seul tableau NumPy)
14. Intégration 2 : le code est figé ensuite, seules les corrections de bugs sont permises

**Présente (min 5–9) :** l’algorithme (matrice, véhicule fictif, vitesse + sigmoïde, réparation) et l’effet des paramètres et du mode de communication sur la convergence et la diversité.

**Doit savoir expliquer :** pourquoi une sigmoïde puis une normalisation, ce que veut dire xᵢ − pᵢ pour des matrices binaires, et pourquoi c₂ = 0 (moins de centralisation) évite la convergence prématurée.

## Étudiant 3 — Expériences, comportement émergent, présentation

L’étudiant 3 produit les preuves : chaque figure de la partie résultats répond à un concept du cours et à un point du sujet. Fichier : `experiments.py`, plus l’assemblage des diapositives.

**Semaine 1 — préparer tout le système d’expériences, avec une fausse `run_pso`**

1. Fausse `run_pso` : renvoie un plan aléatoire et un historique aléatoire (une courbe qui monte), avec le même format que la vraie (section 4)
2. `run_many(scenario, params, n_runs=10)` : lance 10 exécutions avec les graines 0 à 9 et renvoie un tableau (exécution, graine, meilleure aptitude, historique, plan final). Sauvegarder les résultats dans un fichier pour ne pas tout relancer
3. Graphique de convergence : meilleure aptitude par itération, avec une bande min / moyenne / max sur les 10 exécutions
4. Graphique récapitulatif : min / moyenne / max par configuration (une barre avec une moustache par configuration)
5. Squelette des diapositives : une diapositive par ligne du tableau de la section 7, avec la personne responsable
6. Intégration 1 : remplacer la fausse `run_pso` par la vraie et tracer la convergence sur l’exemple jouet

**Semaine 2 → vacances — une expérience par concept du cours**

7. **Taux de réussite par scénario** (demandé par le sujet) : évacués sauvés / total, min / moyenne / max, pour Small, Base, Scarce, Rich
8. **Sensibilité aux paramètres** sur Base : (c₁, c₂, c₃) = (2, 0, 2), (0, 2, 2), (2, 2, 0), (2, 2, 2) ; puis c₁ et c₃ de 0 à 5 (fig. 4, 6, 7 de l’article)
9. **Décentralisation** : modes global, itération et anneau ; comparer aptitude finale et diversité
10. **Auto-organisation** : courbe de diversité au fil des itérations ; montrer que l’essaim converge vers un attracteur
11. **Émergence** : pour chaque mission, combien de fois sur 10 elle est abandonnée (histogramme, fig. 10) ; regarder sur la carte de l’étudiant 1 si les missions toujours abandonnées sont lointaines ou petites
12. **Compromis** : meilleure aptitude selon le nombre d’hélicoptères (2 à 9) et selon t\_lim (12 à 32 h) (fig. 11)
13. **Non-déterminisme** : montrer la dispersion entre exécutions, pas seulement le meilleur résultat
14. Traces des tests T1–T6 (section 6) pour la diapositive des résultats

**Janvier — présentation**

15. Assembler les diapositives ; chaque personne remplit les siennes
16. Organiser deux répétitions chronométrées à trois

**Présente (min 9–14) :** les résultats (taux de réussite, flotte vs. t\_lim, tests) et le comportement émergent.

**Doit savoir expliquer :** pourquoi les missions toujours abandonnées sont une propriété émergente, la différence entre émergence et auto-organisation, et pourquoi on compare des tendances et non les chiffres exacts de l’article.
