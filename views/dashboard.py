import streamlit as st

from core.data_io import semantic_types
from core.quality import data_quality_score, quality_report


def render(df, filtered_df, filters_summary):
    st.title("Dashboard")
    st.caption("Overview of the current cleaned dataset and analytical view.")

    if filters_summary:
        st.info(
            f"Analysis filters active: {len(filtered_df):,} of {len(df):,} rows shown. "
            + "; ".join(filters_summary)
        )

    overview_tab, quality_tab = st.tabs(
        ["Overview", "Data quality report"], key="dashboard_tabs"
    )

    with overview_tab:
        score = data_quality_score(filtered_df)
        metrics = st.columns(5)
        metrics[0].metric(
            "Data quality score",
            f"{score:.1f} / 100" if len(filtered_df) else "N/A",
            help="Based on missing values, duplicate rows, IQR outliers, and constant columns.",
        )
        metrics[1].metric("Rows", f"{len(filtered_df):,}")
        metrics[2].metric("Columns", f"{filtered_df.shape[1]:,}")
        metrics[3].metric("Missing cells", f"{int(filtered_df.isna().sum().sum()):,}")
        metrics[4].metric("Duplicate rows", f"{int(filtered_df.duplicated().sum()):,}")
        st.caption(
            "Score weights: missing cells 50%, duplicate rows 25%, "
            "IQR outliers 15%, constant columns 10%."
        )

        types = semantic_types(filtered_df)
        numeric_count = sum(1 for kind in types.values() if kind == "numeric")
        categorical_count = sum(
            1 for kind in types.values() if kind in ("categorical", "text")
        )
        datetime_count = sum(1 for kind in types.values() if kind == "datetime")
        type_cols = st.columns(3)
        type_cols[0].metric("Numeric columns", f"{numeric_count:,}")
        type_cols[1].metric("Categorical/text columns", f"{categorical_count:,}")
        type_cols[2].metric("Datetime columns", f"{datetime_count:,}")

    with quality_tab:
        st.caption(
            "Checks are run on the currently filtered view."
            if filters_summary
            else "Checks are run on the full cleaned dataset."
        )
        if filtered_df.empty:
            st.info("No rows match the active filters.")
        else:
            report = quality_report(filtered_df)
            if report.empty:
                st.success("No data quality issues were detected.")
            else:
                st.dataframe(report, hide_index=True, height=380)
