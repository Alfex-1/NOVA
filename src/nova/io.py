"""Lecture des fichiers tabulaires."""

from __future__ import annotations

import csv
from io import BytesIO
from pathlib import Path

import pandas as pd

from nova.errors import NovaError

SUPPORTED_EXTENSIONS = ("csv", "txt", "tsv", "xlsx", "parquet")


def read_table(source: str | Path | bytes, name: str | None = None) -> pd.DataFrame:
    """Lit un fichier CSV, TXT, TSV, XLSX ou Parquet.

    Args:
        source: chemin, ou contenu binaire d'un fichier téléversé.
        name: nom du fichier, obligatoire avec un contenu binaire (donne le format).
    """
    if isinstance(source, bytes):
        if name is None:
            raise TypeError("`name` est obligatoire quand `source` est un contenu binaire")
        content = source
    else:
        path = Path(source)
        if not path.is_file():
            raise NovaError(f"Fichier introuvable : {path}")
        content, name = path.read_bytes(), path.name

    extension = Path(name).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_EXTENSIONS:
        raise NovaError(
            f"Format « .{extension} » non pris en charge ({', '.join(SUPPORTED_EXTENSIONS)})"
        )
    if not content.strip():
        raise NovaError(f"Le fichier {name} est vide")

    try:
        if extension == "xlsx":
            df = pd.read_excel(BytesIO(content))
        elif extension == "parquet":
            df = pd.read_parquet(BytesIO(content))
        else:
            df = _read_delimited(content)
    except NovaError:
        raise
    except Exception as exc:
        raise NovaError(f"Lecture de {name} impossible : {exc}") from exc

    df.columns = [str(c).strip() for c in df.columns]
    duplicated = df.columns[df.columns.duplicated()].unique().tolist()
    if duplicated:
        raise NovaError(f"Noms de colonnes en double : {', '.join(duplicated)}")
    if df.empty:
        raise NovaError(f"Le fichier {name} ne contient aucune ligne de données")
    return df


def _read_delimited(content: bytes) -> pd.DataFrame:
    try:
        text, encoding = content.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        text, encoding = content.decode("cp1252", errors="replace"), "cp1252"

    header = text.lstrip().splitlines()[0]
    separator = _detect_separator(text, header)
    # Un CSV français sépare par « ; » et écrit les décimales avec une virgule.
    decimal = "," if separator in (";", "\t") and _uses_decimal_comma(text, separator) else "."
    return pd.read_csv(
        BytesIO(content),
        sep=separator,
        decimal=decimal,
        encoding=encoding,
        encoding_errors="replace",
    )


def _detect_separator(text: str, header: str) -> str:
    """Choisit le séparateur qui donne le même nombre de champs (> 1) sur les premières lignes."""
    lines = [line for line in text.splitlines()[:50] if line.strip()]
    best, best_width = ",", 1
    for separator in (";", "\t", ",", "|"):
        widths = {len(row) for row in csv.reader(lines, delimiter=separator)}
        if len(widths) == 1 and (width := widths.pop()) > best_width:
            best, best_width = separator, width
    if best_width == 1:
        # Largeurs irrégulières : on se rabat sur l'en-tête.
        best = max((";", "\t", ",", "|"), key=header.count)
    return best


def _uses_decimal_comma(text: str, separator: str) -> bool:
    comma = point = 0
    for row in csv.reader(text.splitlines()[1:200], delimiter=separator):
        for cell in row:
            value = cell.strip().lstrip("-+")
            if value.count(",") == 1 and value.replace(",", "").isdigit():
                comma += 1
            elif value.count(".") == 1 and value.replace(".", "").isdigit():
                point += 1
    return comma > point
