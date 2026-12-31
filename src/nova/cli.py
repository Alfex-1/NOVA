"""Commande `nova` : les mêmes analyses que l'application, sans interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from nova import __version__
from nova.errors import NovaError
from nova.io import read_table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nova", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="écrire une configuration de départ")
    init.add_argument("--data", required=True)
    init.add_argument("--target", help="variable cible ; sans elle, configuration de clustering")
    init.add_argument("--config", default="nova.json")

    for name, text in (
        ("supervised", "entraîner, comparer et tester des modèles"),
        ("clustering", "chercher des groupes"),
        ("anomalies", "signaler les lignes inhabituelles"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--data", required=True)
        command.add_argument("--config", required=True)
        command.add_argument("--out", default="resultats", help="dossier de sortie")
        if name == "supervised":
            command.add_argument("--test", help="jeu de test séparé")

    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            _init(args)
        else:
            _run(args)
    except NovaError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    except ValidationError as exc:
        for error in exc.errors():
            place = ".".join(map(str, error["loc"])) or "configuration"
            print(f"Erreur : {place} : {error['msg']}", file=sys.stderr)
        return 1
    return 0


def _init(args: argparse.Namespace) -> None:
    from nova.profiling import suggest_roles, suggest_task
    from nova.recommend import recommend
    from nova.supervised import ModelingConfig, SupervisedConfig
    from nova.unsupervised import ClusteringConfig

    df = read_table(args.data)
    if args.target is not None and args.target not in df.columns:
        raise NovaError(f"La colonne « {args.target} » est absente. Colonnes : {list(df.columns)}")
    roles = suggest_roles(df, args.target)
    if args.target is None:
        ClusteringConfig(roles=roles).save(args.config)
    else:
        task = suggest_task(df[args.target])
        rare = int(df[args.target].value_counts().min()) if task == "classification" else None
        advice = recommend(len(df), task, rare)
        for reason in advice.reasons:
            print(reason)
        settings = {k: v for k, v in vars(advice).items() if k != "reasons"}
        SupervisedConfig(roles=roles, modeling=ModelingConfig(task=task, **settings)).save(
            args.config
        )
    print(
        f"Configuration écrite dans {args.config}. Relisez les rôles des colonnes avant de lancer."
    )


def _run(args: argparse.Namespace) -> None:
    from nova import report
    from nova.supervised import SupervisedConfig, run_experiment
    from nova.unsupervised import (
        AnomalyConfig,
        ClusteringConfig,
        run_anomalies,
        run_clustering,
    )

    if not Path(args.config).is_file():
        raise NovaError(f"Fichier introuvable : {args.config}")
    df = read_table(args.data)
    out = Path(args.out)

    if args.command == "supervised":
        config = SupervisedConfig.load(args.config)
        test = read_table(args.test) if args.test else None
        result = run_experiment(df, config, test, _progress)
        out.mkdir(parents=True, exist_ok=True)
        result.bundle.save(out / "modele.joblib")
        (out / "rapport.html").write_text(report.supervised_report(result), encoding="utf-8")
        print(report.comparison_display(result).to_string(index=False))
        print(f"\nModèle retenu : {result.best.label}")
        print(report.test_display(result).to_string(index=False))
        warnings = result.warnings
    elif args.command == "clustering":
        clusters = run_clustering(df, ClusteringConfig.load(args.config), _progress)
        out.mkdir(parents=True, exist_ok=True)
        df.assign(groupe=clusters.labels).to_csv(out / "groupes.csv", index=False)
        (out / "rapport.html").write_text(report.clustering_report(clusters), encoding="utf-8")
        print(report.candidates_display(clusters).to_string(index=False))
        warnings = clusters.warnings
    else:
        settings = AnomalyConfig.load(args.config)
        anomalies = run_anomalies(df, settings)
        out.mkdir(parents=True, exist_ok=True)
        df.join(anomalies.table).to_csv(out / "anomalies.csv", index=False)
        (out / "rapport.html").write_text(
            report.anomaly_report(anomalies, settings), encoding="utf-8"
        )
        print(f"{len(anomalies.flagged)} lignes signalées")
        warnings = []
    for warning in warnings:
        print(f"Attention : {warning}")
    print(f"\nRésultats dans {out}/")


def _progress(fraction: float, message: str) -> None:
    if sys.stderr.isatty():
        end = "\n" if fraction >= 1 else ""
        print(f"\r{fraction:4.0%} {message:<60}", end=end, file=sys.stderr, flush=True)


if __name__ == "__main__":
    sys.exit(main())
