import pandas as pd
import streamlit as st

from core.analysis import describe_categorical, describe_numeric
from core.cleaning import unique_values
from core.data_io import semantic_types


def render(df):
    version = st.session_state["data_version"]
    st.title("Data Explorer")
    st.caption("Inspect the structure, data types, preview rows, statistics, and unique values.")

    metrics = st.columns(4)
    metrics[0].metric("Rows", f"{len(df):,}")
    metrics[1].metric("Columns", f"{df.shape[1]:,}")
    metrics[2].metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    metrics[3].metric(
        "Memory",
        f"{df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB",
    )

    types = semantic_types(df)
    tabs = st.tabs(
        [
            "Columns & types",
            "Rows preview",
            "Column groups",
            "Descriptive statistics",
            "Unique values",
        ],
        key="explorer_tabs",
    )

    with tabs[0]:
        schema = pd.DataFrame(
            {
                "Column": df.columns,
                "Dtype": [str(dtype) for dtype in df.dtypes],
                "Detected type": [types[col] for col in df.columns],
                "Missing": df.isna().sum().values,
                "Unique": [int(df[col].nunique(dropna=True)) for col in df.columns],
            }
        )
        st.dataframe(schema, hide_index=True, height=300)

    with tabs[1]:
        max_rows = max(1, min(50, len(df)))
        row_count = st.slider("Rows to preview", 1, max_rows, min(5, max_rows))
        first_tab, last_tab = st.tabs(
            ["First rows", "Last rows"], key="explorer_rows_tabs"
        )
        with first_tab:
            st.dataframe(df.head(row_count), hide_index=True)
        with last_tab:
            st.dataframe(df.tail(row_count), hide_index=True)

    with tabs[2]:
        num_cols = [col for col, kind in types.items() if kind == "numeric"]
        cat_cols = [col for col, kind in types.items() if kind == "categorical"]
        text_cols = [col for col, kind in types.items() if kind == "text"]
        date_cols = [col for col, kind in types.items() if kind == "datetime"]
        group_cols = st.columns(4)
        group_cols[0].write("**Numeric**\n\n" + (", ".join(num_cols) or "None"))
        group_cols[1].write("**Categorical**\n\n" + (", ".join(cat_cols) or "None"))
        group_cols[2].write("**Text**\n\n" + (", ".join(text_cols) or "None"))
        group_cols[3].write("**Datetime**\n\n" + (", ".join(date_cols) or "None"))

    with tabs[3]:
        num_cols = [col for col, kind in types.items() if kind == "numeric"]
        cat_cols = [col for col, kind in types.items() if kind == "categorical"]
        text_cols = [col for col, kind in types.items() if kind == "text"]
        stats_tabs = st.tabs(
            ["Numeric", "Categorical / text"], key="explorer_stats_tabs"
        )
        with stats_tabs[0]:
            numeric_stats = describe_numeric(df, num_cols)
            if numeric_stats.empty:
                st.info("No numeric columns available.")
            else:
                st.dataframe(numeric_stats, hide_index=True)
        with stats_tabs[1]:
            categorical_stats = describe_categorical(df, cat_cols + text_cols)
            if categorical_stats.empty:
                st.info("No categorical or text columns available.")
            else:
                st.dataframe(categorical_stats, hide_index=True, height=300)

    with tabs[4]:
        selected_col = st.selectbox(
            "Column", list(df.columns), key=f"unique_col_{version}"
        )
        values, counts = unique_values(df[selected_col])
        st.caption(
            f"{len(values):,} unique non-missing value(s); "
            f"{int(df[selected_col].isna().sum()):,} missing value(s)."
        )
        if not values:
            st.info("This column has no non-missing values.")
        else:
            table = pd.DataFrame({"Value": values, "Count": counts.values})
            search = st.text_input(
                "Search values", key=f"unique_search_{version}_{selected_col}"
            )
            if search:
                table = table[
                    table["Value"]
                    .astype("string")
                    .str.contains(search, case=False, na=False, regex=False)
                ]
            st.dataframe(table, hide_index=True, height=300)
