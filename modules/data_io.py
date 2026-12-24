import io
import warnings

import pandas as pd


NUMERIC_THRESHOLD = 0.9
DATETIME_THRESHOLD = 0.9


def read_file(file_bytes, filename, sheet_name):
    buffer = io.BytesIO(file_bytes)
    name = filename.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(buffer, low_memory=False)
    elif name.endswith(".xlsx"):
        df = pd.read_excel(buffer, sheet_name=sheet_name, engine="openpyxl")
    else:
        raise ValueError("Only CSV and XLSX files are supported.")
    return df


def is_text_series(series):
    return not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_datetime64_any_dtype(series)


def parse_datetime(series):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, errors="coerce")


def _parse_ratio(series, parser):
    non_null = series.dropna().astype("string").str.strip()
    if non_null.empty:
        return 0.0
    parsed = parser(non_null)
    return parsed.notna().mean()


def detect_types(df):
    """Return a semantic type mapping using content-based heuristics."""
    types = {}
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            types[col] = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(series):
            types[col] = "datetime"
        elif isinstance(series.dtype, pd.CategoricalDtype):
            types[col] = "categorical"
        else:
            numeric_ratio = _parse_ratio(
                series, lambda s: pd.to_numeric(s, errors="coerce")
            )
            datetime_ratio = _parse_ratio(series, parse_datetime)
            non_null = series.dropna()
            unique_count = int(non_null.nunique())
            ratio = unique_count / max(len(non_null), 1)
            if numeric_ratio >= NUMERIC_THRESHOLD:
                types[col] = "numeric"
            elif datetime_ratio >= DATETIME_THRESHOLD:
                types[col] = "datetime"
            elif unique_count <= 50 or ratio <= 0.05:
                types[col] = "categorical"
            else:
                types[col] = "text"
    return types


def convert_detected_types(df):
    df = df.copy()
    types = detect_types(df)
    for col, kind in types.items():
        series = df[col].astype("string").str.strip()
        if kind == "numeric":
            df[col] = pd.to_numeric(series, errors="coerce")
        elif kind == "datetime":
            df[col] = parse_datetime(series)
        else:
            df[col] = df[col].astype("string")
    return df


def load_data(file_bytes, filename, sheet_name):
    df = read_file(file_bytes, filename, sheet_name)
    if df.columns.empty:
        raise ValueError("The selected dataset has no columns.")
    return convert_detected_types(df)


def load_sheet_names(file_bytes):
    with pd.ExcelFile(io.BytesIO(file_bytes), engine="openpyxl") as workbook:
        return workbook.sheet_names


def semantic_types(df):
    """Classify columns after load using stored dtypes and cardinality."""
    types = {}
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            types[col] = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(series):
            types[col] = "datetime"
        elif isinstance(series.dtype, pd.CategoricalDtype):
            types[col] = "categorical"
        else:
            non_null = series.dropna()
            unique_count = int(non_null.nunique())
            ratio = unique_count / max(len(non_null), 1)
            types[col] = "categorical" if unique_count <= 50 or ratio <= 0.05 else "text"
    return types
