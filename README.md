<p align="center"><img src="assets/logo_nova.png" alt="NOVA" width="180"></p>

# NOVA : Numerical Optimization & Validation Assistant

NOVA est un assistant de Machine Learning pour données tabulaires. On importe un fichier, on pose
une question, et on obtient une réponse accompagnée de son incertitude.

![Résultats d'une expérience supervisée](docs/images/resultats.png)

| Domaine | Question | Ce que fait NOVA |
|---|---|---|
| **Supervisé** | Que va valoir cette variable ? | Prétraitement, optimisation et comparaison de 5 familles de modèles, test final, diagnostics, interprétation |
| **Non supervisé** | Y a-t-il une structure ? | Groupes (4 algorithmes) avec test contre le hasard, ACP et t-SNE, anomalies |

## Démarrer

Python 3.12 ou plus récent.

```bash
git clone https://github.com/Alfex-1/NOVA.git
cd NOVA
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -e ".[app]"
streamlit run app/main.py
```

Trois jeux de données d'exemple sont inclus dans la page « Importer ».

Avec [uv](https://docs.astral.sh/uv/), `uv sync --extra app` installe les versions exactes du
fichier `uv.lock`.

## Sans interface

Le calcul vit dans un package Python, `nova`, que l'application ne fait qu'appeler.

En ligne de commande, pour les gros fichiers ou l'automatisation :

```bash
nova init --data clients.csv --target churn --config nova.json   # propose une configuration
nova supervised --data clients.csv --config nova.json --out resultats
nova clustering --data clients.csv --config groupes.json
nova anomalies --data clients.csv --config anomalies.json
```

Dans un notebook :

```python
from nova.io import read_table
from nova.config import ColumnRoles
from nova.supervised import ModelingConfig, SupervisedConfig, run_experiment

config = SupervisedConfig(
    roles=ColumnRoles(target="prix", numeric=["surface"], nominal=["ville"]),
    modeling=ModelingConfig(task="regression", metric="rmse", models=["linear", "lightgbm"]),
)
result = run_experiment(read_table("maisons.csv"), config)

result.comparison  # validation croisée, avec intervalles
result.test_scores  # score final, sur des lignes jamais vues
result.bundle.save("modele.joblib")  # prédit directement sur des données brutes
```

## Ce que NOVA garantit

- **Aucune fuite de données.** Tout le prétraitement est dans un `Pipeline`, réappris dans chaque pli.
- **Le jeu de test sert une fois**, à noter le modèle déjà choisi.
- **Un score vient avec son intervalle**, et chaque modèle est comparé à une prédiction constante.
- **Des groupes peuvent être déclarés inexistants.** Le clustering est confronté à des données mélangées.
- **Même configuration, même résultat.** Une expérience tient dans un fichier JSON.
- **Rien n'est téléchargé tout seul.** Modèle, rapport et code s'obtiennent par un bouton.

Le détail des choix statistiques, et leurs limites, est dans [docs/methodologie.md](docs/methodologie.md).

## Structure

```
app/                 application Streamlit (affichage seulement)
src/nova/            moteur de calcul
  supervised/        régression et classification
  unsupervised/      groupes, dimensions, anomalies
tests/               tests sur données simulées et parcours complets de l'application
docs/                méthodologie et architecture
```

Pour contribuer ou modifier le code : [CONTRIBUTING.md](CONTRIBUTING.md) et
[docs/architecture.md](docs/architecture.md).

## Déploiement

- **Streamlit Community Cloud** : fichier principal `app/main.py`. `requirements.txt` installe le package.
- **Docker** : `docker build -t nova . && docker run -p 8501:8501 nova`

NOVA n'a pas de comptes utilisateurs. Sur une instance publique, n'importez pas de données
confidentielles.
