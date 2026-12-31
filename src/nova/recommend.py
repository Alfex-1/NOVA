"""Réglages conseillés selon la taille des données."""

from __future__ import annotations

from dataclasses import dataclass, field

from nova.config import Task


@dataclass
class Recommendation:
    """Réglages par défaut, avec leur justification."""

    models: list[str]
    metric: str
    n_trials: int
    inner_folds: int
    outer_folds: int
    outer_repeats: int
    nested: bool
    tuning_max_rows: int
    reasons: list[str] = field(default_factory=list)


def recommend(n_rows: int, task: Task, rare_class: int | None = None) -> Recommendation:
    """Conseille un protocole d'évaluation.

    Sur un petit fichier, l'incertitude domine : on répète. Sur un gros, elle est négligeable et
    le calcul coûte cher : on simplifie.

    Args:
        rare_class: effectif de la classe la plus rare (classification).
    """
    metric = "rmse" if task == "regression" else "log_loss"
    if n_rows < 1000:
        r = Recommendation(["linear", "random_forest"], metric, 15, 5, 5, 2, True, 50_000)
        r.reasons.append(
            "Peu de lignes : validation imbriquée et répétée, car un seul découpage serait une "
            "loterie."
        )
    elif n_rows < 20_000:
        r = Recommendation(["linear", "lightgbm"], metric, 20, 3, 5, 1, True, 50_000)
        r.reasons.append("Taille moyenne : validation imbriquée à 5 plis, sans répétition.")
    else:
        r = Recommendation(["linear", "lightgbm"], metric, 20, 3, 3, 1, False, 30_000)
        r.reasons.append(
            "Beaucoup de lignes : validation simple et optimisation sur 30 000 lignes. Le jeu de "
            "test, très grand, suffit à une estimation précise."
        )
    if rare_class is not None:
        # Chaque pli interne doit contenir la classe rare, après retrait du test et du pli externe.
        available = int(rare_class * 0.8)
        if available < r.outer_folds * 4:
            r.outer_folds = max(2, min(r.outer_folds, available // 4))
            inner = int(available * (1 - 1 / r.outer_folds))
            r.inner_folds = max(2, min(r.inner_folds, inner // 2))
            r.reasons.append(f"Classe rare ({rare_class} lignes) : moins de plis.")
    return r
