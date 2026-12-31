import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from nova.cli import main
from nova.codegen import generate_script
from nova.config import ColumnRoles
from nova.unsupervised import AnomalyConfig, ClusteringConfig


@pytest.fixture
def csv(df, tmp_path):
    path = tmp_path / "données.csv"
    df.to_csv(path, index=False)
    return path


def test_cli_supervised_end_to_end(csv, tmp_path, make_config, capsys):
    config = tmp_path / "c.json"
    make_config("achat", nested=False, n_trials=1).save(config)
    out = tmp_path / "out"
    assert main(["supervised", "--data", str(csv), "--config", str(config), "--out", str(out)]) == 0
    assert "Modèle retenu" in capsys.readouterr().out
    assert (out / "modele.joblib").exists()
    html = (out / "rapport.html").read_text(encoding="utf-8")
    assert "Points d&#39;attention" in html
    assert 'src="http' not in html, "le rapport doit s'ouvrir hors ligne"


def test_cli_unsupervised(csv, tmp_path):
    roles = ColumnRoles(numeric=["age", "revenu", "bruit"], nominal=["ville"])
    configs = {
        "clustering": ClusteringConfig(
            roles=roles, algorithms=["kmeans"], k_max=3, n_stability=2, n_permutations=19
        ),
        "anomalies": AnomalyConfig(roles=roles),
    }
    for command, config in configs.items():
        path, out = tmp_path / f"{command}.json", tmp_path / command
        config.save(path)
        assert main([command, "--data", str(csv), "--config", str(path), "--out", str(out)]) == 0
        assert (out / "rapport.html").exists()


@pytest.mark.parametrize("target", [["--target", "achat"], []])
def test_cli_init_writes_a_valid_config(csv, tmp_path, target):
    path = tmp_path / "c.json"
    assert main(["init", "--data", str(csv), "--config", str(path), *target]) == 0
    (type_ := ClusteringConfig if not target else None)
    if type_:
        type_.load(path)


def test_cli_user_errors_are_one_line(csv, tmp_path, capsys):
    assert main(["init", "--data", str(csv), "--target", "absente"]) == 1
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert main(["clustering", "--data", str(csv), "--config", str(bad)]) == 1
    assert "Traceback" not in capsys.readouterr().err


def test_generated_script_runs_and_reproduces(csv, make_config, df, tmp_path):
    from nova.supervised import run_experiment

    config = make_config(nested=False, n_trials=1)
    script = tmp_path / "script.py"
    script.write_text(generate_script(config, csv.name), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, script.name],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    expected = run_experiment(pd.read_csv(csv), config).test_scores["value"][0]
    assert f"{expected:.4f}"[:7] in done.stdout


def test_report_escapes_column_names(make_config, df):
    from nova.report import supervised_report
    from nova.supervised import run_experiment

    evil = "<script>alert(1)</script>"
    config = make_config(nested=False, n_trials=1).model_dump()
    config["roles"]["numeric"] = ["age", evil]
    from nova.supervised import SupervisedConfig

    result = run_experiment(
        df.rename(columns={"revenu": evil}), SupervisedConfig.model_validate(config)
    )
    assert np.isfinite(result.test_scores["value"]).all()
    assert evil not in supervised_report(result)
