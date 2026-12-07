from pathlib import Path

import pandas as pd


def read_dataset(path, file_format=None):
    """
    Read datasets using a common interface.

    Supported formats:
        - CSV
        - XLSX
        - Parquet
    """

    path = Path(path)

    extension = file_format.lower() if file_format else path.suffix.lower().lstrip(".")

    if extension == "csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False)

    if extension == "xlsx":
        return pd.read_excel(path, engine="openpyxl", dtype=str, keep_default_na=False)

    if extension == "parquet":
        return pd.read_parquet(path)

    raise ValueError(f"Unsupported file format: {extension}")
