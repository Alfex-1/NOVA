import pandas as pd
import pytest

from nova.errors import NovaError
from nova.io import read_table


@pytest.mark.parametrize("separator", [",", ";", "\t", "|"])
def test_detects_separator(separator):
    text = separator.join(["a", "b"]) + "\n" + separator.join(["1", "x"]) + "\n"
    out = read_table(text.encode(), "f.txt")
    assert out.columns.tolist() == ["a", "b"]
    assert out.shape == (1, 2)


def test_french_csv_with_decimal_comma():
    out = read_table(b"prix;ville\n1,5;Paris\n2,25;Lyon\n", "f.csv")
    assert out["prix"].tolist() == [1.5, 2.25]


def test_quoted_commas_do_not_fool_the_separator():
    out = read_table(b'nom,ville\n"Durand, Paul",Paris\n"Roy, Lea",Lyon\n', "f.csv")
    assert out.shape == (2, 2)


def test_latin_encoding():
    assert read_table("été;b\n1;2\n".encode("cp1252"), "f.csv").columns[0] == "été"


def test_xlsx_is_read_as_xlsx(tmp_path):
    path = tmp_path / "f.xlsx"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_excel(path, index=False)
    assert read_table(path).shape == (2, 2)


@pytest.mark.parametrize(
    ("content", "name", "message"),
    [(b"", "f.csv", "vide"), (b"a", "f.pdf", "Format"), (b"a,a\n1,2\n", "f.xlsx", "impossible")],
)
def test_clear_errors(content, name, message):
    with pytest.raises(NovaError, match=message):
        read_table(content, name)
