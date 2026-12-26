"""
pso_utils/history.py : historique d'une exécution de la PSO.

Contenu
-------
History : trois courbes (une valeur par itération), remplies par PSO._record().

Utilisé par
-----------
- pso.py (PSO.run crée un History et le remplit ; PSOResult le transporte)
- experiments.py (via run_pso, qui renvoie history.as_dict())
"""

from dataclasses import dataclass, field


@dataclass
class History:
    """
    Historique d'une exécution : une valeur ajoutée par itération.

    Champs
    ------
    best    : meilleure aptitude globale (p_g) à l'itération t. Courbe de
              convergence ; elle ne peut que monter ou rester stable.
    mean    : aptitude moyenne de l'essaim à l'itération t (juste après
              l'évaluation). Montre si tout l'essaim converge ou seulement
              quelques particules.
    repairs : nombre de plans modifiés par la réparation lors du dernier
              déplacement. Un taux élevé signifie que la réparation fait une
              grande partie de la recherche.

    Les trois listes ont la même longueur (= nombre d'itérations effectuées).
    La clé "diversity" (distance de Hamming) sera ajoutée à l'étape 4.
    """
    best: list = field(default_factory=list)
    mean: list = field(default_factory=list)
    repairs: list = field(default_factory=list)

    def as_dict(self):
        """
        Format de la section 4 du guide : {"best": [...], "mean": [...], "repairs": [...]}.
        Les listes sont celles de l'objet (pas de copie).
        """
        return {"best": self.best, "mean": self.mean, "repairs": self.repairs}