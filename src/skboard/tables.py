"""Reading user datasets (CSV, XLSX, Parquet) for backtests and EDA uploads."""

from __future__ import annotations

import csv
import re

import pandas as pd

_COMMA_DECIMAL = re.compile(r"-?(\d{1,3}(\.\d{3})+|\d+),\d+")  # 1,5 · -0,25 · 1.234,5
_DOT_DECIMAL = re.compile(r"-?(\d{1,3}(,\d{3})+|\d+)\.\d+")  # 1.5 · -0.25 · 1,234.5


def csv_format(sample: str) -> tuple[str, str]:
    """(separator, decimal mark) of a CSV from its first bytes.

    A ';' file uses decimal comma only when the sample actually has numbers written like 1,5 and none
    like 1.5: `to_csv(sep=';')` from Python writes dot decimals, Excel in Spanish writes commas.
    """
    try:
        sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    if sep == ",":
        return sep, "."
    fields = [f.strip().strip('"') for line in sample.splitlines()[1:] for f in line.split(sep)]
    commas = sum(bool(_COMMA_DECIMAL.fullmatch(f)) for f in fields)
    dots = sum(bool(_DOT_DECIMAL.fullmatch(f)) for f in fields)
    return sep, "," if commas > dots else "."


def read_table(file, name: str | None = None) -> pd.DataFrame:
    """DataFrame from a path or an uploaded file object (Streamlit UploadedFile, BytesIO with .name)."""
    name = (name or getattr(file, "name", None) or str(file)).lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    if hasattr(file, "read"):
        head = file.read(65536)
        file.seek(0)
    else:
        with open(file, "rb") as fh:
            head = fh.read(65536)
    if isinstance(head, bytes):
        head = head.decode("utf-8-sig", errors="replace")
    sep, decimal = csv_format(head)
    return pd.read_csv(file, sep=sep, decimal=decimal, encoding="utf-8-sig", low_memory=False)
