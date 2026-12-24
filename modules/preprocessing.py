import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


MAX_DUMMY_COLUMNS = 200


def label_encode(df, mappings):
    work = df.copy()
    for column, mapping in mappings.items():
        values = work[column].astype("string")
        work[column] = pd.to_numeric(values.map(mapping), errors="coerce")
    return work


def estimate_dummy_columns(df, columns, drop_first):
    total = 0
    for col in columns:
        levels = int(df[col].dropna().nunique())
        total += max(levels - 1, 0) if drop_first else levels
    return total


def one_hot_encode(df, columns, drop_first):
    if not columns:
        return df.copy()
    return pd.get_dummies(df, columns=columns, drop_first=drop_first, dtype=int)


def scale_columns(df, scalers):
    work = df.copy()
    skipped = []
    for column, method in scalers.items():
        if method == "None":
            continue
        series = pd.to_numeric(work[column], errors="coerce")
        non_null = series.dropna()
        if non_null.empty or non_null.nunique() <= 1:
            skipped.append(column)
            continue
        scaler = StandardScaler() if method == "StandardScaler" else MinMaxScaler()
        values = scaler.fit_transform(series.to_frame(name=column))
        work[column] = values.ravel()
    return work, skipped
