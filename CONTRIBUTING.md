# Contribuer

```bash
uv sync --all-extras        # environnement complet, versions verrouillées
uv run pre-commit install   # contrôles avant chaque commit
```

Avant de proposer une modification :

```bash
uv run ruff format . && uv run ruff check .
uv run mypy
uv run pytest
```

Les mêmes contrôles tournent sur GitHub à chaque push.

Un changement statistique s'accompagne d'un test sur données simulées, où la bonne réponse est
connue : retrouver un signal planté, ne rien trouver dans du bruit, couvrir la vraie valeur.

Consignez les changements visibles dans [CHANGELOG.md](CHANGELOG.md).
