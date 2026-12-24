import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from core.data_io import is_text_series, parse_datetime, semantic_types


KNN_NEIGHBORS = 5
NUMERIC_MISSING_ACTIONS = ["Keep", "Fill mean", "Fill median", "Fill KNN", "Drop rows"]
CATEGORICAL_MISSING_ACTIONS = ["Keep", "Fill mode", "Fill KNN", "Drop rows"]
DATETIME_MISSING_ACTIONS = ["Keep", "Fill KNN", "Drop rows"]


def missing_summary(df):
    missing = df.isna().sum()
    kinds = semantic_types(df)
    result = pd.DataFrame(
        {
            "Column": df.columns,
            "Type": [kinds[col] for col in df.columns],
            "Missing": missing.values,
            "Missing %": (missing.values / max(len(df), 1) * 100).round(2),
        }
    )
    return result[result["Missing"] > 0].reset_index(drop=True)


def _knn_fill_column(work, column, kind, n_neighbors=KNN_NEIGHBORS):
    series = work[column]
    missing = series.isna()
    if not missing.any():
        return work, 0
    if not series.notna().any():
        raise ValueError(f"`{column}` has no non-missing values for KNN imputation.")

    feature_cols = [
        col
        for col in work.columns
        if col != column
        and pd.api.types.is_numeric_dtype(work[col])
        and work[col].notna().any()
    ]
    if feature_cols:
        features = (
            work[feature_cols]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=float)
        )
        features = SimpleImputer(strategy="median").fit_transform(features)
        features = StandardScaler().fit_transform(features)
        known = series.notna().to_numpy()
        missing_rows = missing.to_numpy()
        k = min(n_neighbors, int(known.sum()))
        neighbors = NearestNeighbors(n_neighbors=k).fit(features[known])
        _, indices = neighbors.kneighbors(features[missing_rows])
        known_values = series[known]
        if kind == "numeric":
            values = pd.to_numeric(known_values, errors="coerce").to_numpy(dtype=float)
            imputed = values[indices].mean(axis=1)
            filled = pd.to_numeric(series, errors="coerce").astype("Float64")
            filled.loc[missing] = imputed
        else:
            neighbor_values = known_values.to_numpy()[indices]
            imputed = pd.DataFrame(neighbor_values).mode(axis=1).iloc[:, 0].to_numpy()
            filled = series.copy()
            filled.loc[missing] = imputed
    elif kind == "numeric":
        filled = pd.to_numeric(series, errors="coerce").astype("Float64")
        fill_value = filled.median()
        if pd.isna(fill_value):
            raise ValueError(f"`{column}` has no numeric values to compute a fill value.")
        filled = filled.fillna(fill_value)
    else:
        modes = series.mode(dropna=True)
        if modes.empty:
            raise ValueError(f"`{column}` has no non-missing values to compute a mode.")
        filled = series.fillna(modes.iloc[0])

    work[column] = filled
    return work, int(missing.sum())


def apply_missing_actions(df, actions):
    work = df.copy()
    kinds = semantic_types(df)
    changed = 0
    for column, action in actions:
        if column not in work.columns or action == "Keep":
            continue
        series = work[column]
        kind = kinds.get(column)
        if action == "Drop column":
            work = work.drop(columns=[column])
            changed += len(series)
        elif action == "Drop rows":
            before = len(work)
            work = work[work[column].notna()]
            changed += before - len(work)
        elif action in ("Fill mean", "Fill median"):
            if kind != "numeric" or not pd.api.types.is_numeric_dtype(series):
                raise ValueError(f"`{column}` is not numeric; use mode for categorical columns.")
            fill_value = series.mean() if action == "Fill mean" else series.median()
            if pd.isna(fill_value):
                raise ValueError(f"`{column}` has no non-missing values to compute a fill value.")
            before = int(work[column].isna().sum())
            work[column] = pd.to_numeric(series, errors="coerce").astype("Float64").fillna(fill_value)
            changed += before
        elif action == "Fill mode":
            if kind not in ("categorical", "text") or not is_text_series(series):
                raise ValueError(f"Mode filling only applies to categorical/text columns, not `{column}`.")
            modes = series.mode(dropna=True)
            if modes.empty:
                raise ValueError(f"`{column}` has no non-missing values to compute a mode.")
            before = int(work[column].isna().sum())
            work[column] = series.fillna(modes.iloc[0])
            changed += before
        elif action == "Fill KNN":
            work, added = _knn_fill_column(work, column, kind)
            changed += added
        else:
            raise ValueError(f"Unknown missing-value action: {action}")
    return work, changed


def drop_rows_with_missing(df, columns):
    if not columns:
        return df.copy(), 0
    before = len(df)
    work = df.dropna(subset=columns).reset_index(drop=True)
    return work, before - len(work)


def duplicate_count(df, subset):
    return int(df.duplicated(subset=subset if subset else None).sum())


def drop_duplicates(df, subset):
    before = len(df)
    work = df.drop_duplicates(subset=subset if subset else None).reset_index(drop=True)
    return work, before - len(work)


def convert_column(df, column, target):
    work = df.copy()
    series = work[column]
    if target == "numeric":
        converted = pd.to_numeric(series.astype("string").str.strip(), errors="coerce")
        invalid = int((series.notna() & converted.isna()).sum())
        work[column] = converted
    elif target == "datetime":
        converted = parse_datetime(series.astype("string").str.strip())
        invalid = int((series.notna() & converted.isna()).sum())
        work[column] = converted
    elif target == "categorical":
        work[column] = series.astype("category")
        invalid = 0
    elif target == "text":
        work[column] = series.astype("string")
        invalid = 0
    else:
        raise ValueError(f"Unknown target type: {target}")
    return work, invalid


def clean_whitespace(df):
    work = df.copy()
    changed = 0
    for col in work.columns:
        if not is_text_series(work[col]):
            continue
        old = work[col].astype("string")
        new = old.str.replace(r"\s+", " ", regex=True).str.strip()
        new = new.mask(new == "")
        changed += int((old.fillna("") != new.fillna("")).sum())
        if isinstance(work[col].dtype, pd.CategoricalDtype):
            work[col] = new.astype("category")
        else:
            work[col] = new
    return work, changed


def normalize_categories(df):
    work = df.copy()
    changed = 0
    for col in work.columns:
        if not is_text_series(work[col]):
            continue
        values = work[col].astype("string")
        non_null = values.dropna()
        if non_null.empty:
            continue
        lookup = pd.DataFrame({"value": non_null})
        lookup["key"] = lookup["value"].str.casefold()
        counts = (
            lookup.groupby(["key", "value"])
            .size()
            .reset_index(name="count")
            .sort_values(["key", "count", "value"], ascending=[True, False, True])
        )
        canonical = counts.drop_duplicates("key").set_index("key")["value"]
        mapped = values.str.casefold().map(canonical).astype("string")
        changed += int((values.fillna("") != mapped.fillna("")).sum())
        if isinstance(work[col].dtype, pd.CategoricalDtype):
            work[col] = mapped.astype("category")
        else:
            work[col] = mapped
    return work, changed


def iqr_table(df):
    rows = []
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = int(((series < lower) | (series > upper)).sum())
        rows.append(
            {
                "Column": col,
                "Q1": q1,
                "Q3": q3,
                "Lower bound": lower,
                "Upper bound": upper,
                "Outliers": outliers,
            }
        )
    return pd.DataFrame(rows)


def winsorize_iqr_outliers(df, columns):
    work = df.copy()
    total = 0
    for col in columns:
        series = work[col]
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        below = series.notna() & (series < lower)
        above = series.notna() & (series > upper)
        below = below.fillna(False).astype(bool)
        above = above.fillna(False).astype(bool)
        total += int(below.sum() + above.sum())
        values = pd.to_numeric(series, errors="coerce").astype("Float64")
        work[col] = values.mask(below, lower).mask(above, upper)
    return work, total


def unique_values(series):
    """Return non-missing unique values and their counts."""
    counts = series.dropna().value_counts()
    values = counts.index.tolist()
    return values, counts


def mass_replace(df, column, values):
    work = df.copy()
    if not isinstance(values, (list, tuple, set, pd.Series, pd.Index, np.ndarray)):
        values = [values]
    mask = work[column].isin(values)
    count = int(mask.sum())
    work[column] = work[column].mask(mask)
    return work, count
