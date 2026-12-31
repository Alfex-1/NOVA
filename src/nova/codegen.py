"""Scripts Python qui rejouent une analyse à l'identique."""

from __future__ import annotations

import json

from nova import __version__
from nova.config import Config
from nova.supervised.config import SupervisedConfig
from nova.unsupervised.config import AnomalyConfig, ClusteringConfig

_HEADER = '''"""Analyse générée par NOVA {version}.

Installation : pip install -e . depuis le dossier du projet NOVA.
"""

from nova.io import read_table
{imports}

CONFIG = {config}

'''

_SUPERVISED = """
if __name__ == "__main__":
    data = read_table({data!r})
    test = {test}
    result = run_experiment(data, SupervisedConfig.model_validate(CONFIG), test)

    print(result.comparison.to_string(index=False))
    print(f"\\nModèle retenu : {{result.best.label}} {{result.best.params}}")
    print(result.test_scores.to_string(index=False))
    for warning in result.warnings:
        print("Attention :", warning)

    # Pour enregistrer le modèle :
    # result.bundle.save("modele.joblib")
    # predictions = result.bundle.predict(nouvelles_donnees)
"""

_CLUSTERING = """
if __name__ == "__main__":
    data = read_table({data!r})
    result = run_clustering(data, ClusteringConfig.model_validate(CONFIG))

    print(result.candidates.to_string(index=False))
    print(f"\\n{{result.k}} groupes, p = {{result.p_value:.3f}}")
    print(result.labels.value_counts())
    for warning in result.warnings:
        print("Attention :", warning)
"""

_ANOMALIES = """
if __name__ == "__main__":
    data = read_table({data!r})
    result = run_anomalies(data, AnomalyConfig.model_validate(CONFIG))

    print(result.flagged.join(data).to_string())
"""


def generate_script(config: Config, data_name: str, test_name: str | None = None) -> str:
    """Script autonome (avec le package `nova`) correspondant à une configuration."""
    if isinstance(config, SupervisedConfig):
        imports = "from nova.supervised import SupervisedConfig, run_experiment"
        test = f"read_table({test_name!r})" if test_name else "None"
        body = _SUPERVISED.format(data=data_name, test=test)
    elif isinstance(config, ClusteringConfig):
        imports = "from nova.unsupervised import ClusteringConfig, run_clustering"
        body = _CLUSTERING.format(data=data_name)
    elif isinstance(config, AnomalyConfig):
        imports = "from nova.unsupervised import AnomalyConfig, run_anomalies"
        body = _ANOMALIES.format(data=data_name)
    else:
        raise TypeError(f"Pas de script pour {type(config).__name__}")
    literal = _python_literal(config.model_dump(mode="json"))
    header = _HEADER.format(version=__version__, imports=imports, config=literal)
    return header + body


def _python_literal(value: object, indent: int = 0) -> str:
    """Dictionnaire Python lisible, une clé par ligne."""
    if isinstance(value, dict) and value:
        pad = " " * (indent + 4)
        lines = [f"{pad}{k!r}: {_python_literal(v, indent + 4)},\n" for k, v in value.items()]
        return "{\n" + "".join(lines) + " " * indent + "}"
    return repr(json.loads(json.dumps(value)))
