"""Erreurs destinées à l'utilisateur."""


class NovaError(ValueError):
    """Problème de données ou de configuration que l'utilisateur peut corriger.

    Le message est affiché tel quel dans l'interface. Toute autre exception est un bug.
    """
