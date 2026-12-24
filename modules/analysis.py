import numpy as np
import pandas as pd

from core.data_io import semantic_types


def describe_numeric(df, columns=None):
    if columns is None:
        types = semantic_types(df)
        columns = [col for col, kind in types.items() if kind == "numeric"]
    rows = []
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce")
        mode = series.mode(dropna=True)
        rows.append(
            {
                "Column": col,
                "Count": int(series.notna().sum()),
                "Missing": int(series.isna().sum()),
                "Mean": series.mean(),
                "Median": series.median(),
                "Mode": mode.iloc[0] if not mode.empty else np.nan,
                "Std": series.std(),
                "Min": series.min(),
                "Max": series.max(),
            }
        )
    return pd.DataFrame(rows)


def describe_categorical(df, columns=None):
    if columns is None:
        types = semantic_types(df)
        columns = [
            col for col, kind in types.items() if kind in ("categorical", "text")
        ]
    rows = []
    for col in columns:
        series = df[col]
        non_null = series.dropna()
        counts = non_null.value_counts()
        rows.append(
            {
                "Column": col,
                "Count": int(non_null.size),
                "Missing": int(series.isna().sum()),
                "Unique": int(non_null.nunique()),
                "Top": counts.index[0] if not counts.empty else None,
                "Top frequency": int(counts.iloc[0]) if not counts.empty else 0,
            }
        )
    return pd.DataFrame(rows)


def frequency_table(df, column, top_n=None):
    counts = df[column].value_counts(dropna=True)
    if top_n:
        counts = counts.head(top_n)
    total = max(df[column].notna().sum(), 1)
    result = counts.rename_axis("Value").reset_index(name="Count")
    result["Percent"] = (result["Count"] / total * 100).round(2)
    return result


def group_aggregate(df, group_cols, value_col, agg):
    if value_col is None:
        result = (
            df.groupby(group_cols, dropna=False, observed=True)
            .size()
            .reset_index(name="Count")
        )
        return result, "Count"
    result = (
        df.groupby(group_cols, dropna=False, observed=True)[value_col]
        .agg(agg)
        .reset_index()
    )
    result = result.rename(columns={value_col: f"{value_col} ({agg})"})
    return result, f"{value_col} ({agg})"


def correlation_matrix(df, columns, method="pearson"):
    return df[columns].apply(pd.to_numeric, errors="coerce").corr(method=method)


def strongest_pairs(corr, n=10):
    pairs = []
    columns = list(corr.columns)
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            value = corr.iloc[i, j]
            if pd.notna(value):
                pairs.append({"Column 1": columns[i], "Column 2": columns[j], "Correlation": value})
    if not pairs:
        return pd.DataFrame(columns=["Column 1", "Column 2", "Correlation"])
    result = pd.DataFrame(pairs)
    result["Abs"] = result["Correlation"].abs()
    result = result.sort_values("Abs", ascending=False).drop(columns="Abs").head(n)
    return result.reset_index(drop=True)


def pair_correlation(df, col1, col2, method="pearson"):
    pair = df[[col1, col2]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pair) < 2:
        return np.nan
    return pair[col1].corr(pair[col2], method=method)
