import pandas as pd

from core.cleaning import iqr_table, missing_summary
from core.data_io import is_text_series


def _row(area, column, issue, count):
    return {"Area": area, "Column": column, "Issue": issue, "Count": count}


def data_quality_score(df):
    """Return a simple 0-100 cleanliness score for the current view."""
    if df.empty:
        return 0.0
    missing_ratio = float(df.isna().to_numpy().mean())
    duplicate_ratio = float(df.duplicated().mean())
    constant_cols = sum(
        1
        for col in df.columns
        if df[col].notna().any() and df[col].nunique(dropna=True) <= 1
    )
    constant_ratio = constant_cols / max(len(df.columns), 1)
    numeric_cols = [
        col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])
    ]
    numeric_cells = sum(int(df[col].notna().sum()) for col in numeric_cols)
    iqr = iqr_table(df)
    outliers = int(iqr["Outliers"].sum()) if not iqr.empty else 0
    outlier_ratio = outliers / numeric_cells if numeric_cells else 0.0
    penalty = (
        50 * missing_ratio
        + 25 * duplicate_ratio
        + 15 * outlier_ratio
        + 10 * constant_ratio
    )
    return round(max(0.0, 100.0 - penalty), 1)


def quality_report(df):
    rows = []
    for _, item in missing_summary(df).iterrows():
        rows.append(
            _row(
                "Missing values",
                item["Column"],
                f"{item['Missing %']:.2f}% missing",
                int(item["Missing"]),
            )
        )

    duplicates = int(df.duplicated().sum())
    if duplicates:
        rows.append(_row("Duplicate rows", "-", "Exact duplicate rows", duplicates))

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        if not non_null.empty and non_null.nunique() <= 1:
            rows.append(_row("Constant column", col, "Only one non-missing value", len(non_null)))
        if is_text_series(series):
            unique_count = int(non_null.nunique())
            if unique_count > 50:
                rows.append(
                    _row("High cardinality", col, "More than 50 unique values", unique_count)
                )
            values = series.astype("string")
            spaced = int(
                values.str.contains(r"^\s|\s$|\s{2,}", regex=True, na=False).sum()
            )
            if spaced:
                rows.append(
                    _row("Text formatting", col, "Extra or surrounding whitespace", spaced)
                )
            case_variants = int(values.dropna().nunique() - values.dropna().str.casefold().nunique())
            if case_variants > 0:
                rows.append(
                    _row("Text formatting", col, "Case-only category variants", case_variants)
                )

    iqr = iqr_table(df)
    if not iqr.empty:
        for _, item in iqr[iqr["Outliers"] > 0].iterrows():
            rows.append(
                _row("IQR outliers", item["Column"], "Values outside 1.5 x IQR", int(item["Outliers"]))
            )

    columns = ["Area", "Column", "Issue", "Count"]
    if not rows:
        return pd.DataFrame(columns=columns)
    result = pd.DataFrame(rows, columns=columns)
    result["Count"] = pd.to_numeric(result["Count"], errors="coerce")
    return result
