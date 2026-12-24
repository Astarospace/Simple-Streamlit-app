import pandas as pd
import streamlit as st

from core import charts
from core.analysis import (
    correlation_matrix,
    describe_categorical,
    describe_numeric,
    frequency_table,
    group_aggregate,
    pair_correlation,
    strongest_pairs,
)
from core.data_io import semantic_types
from views import common


def render(filtered_df):
    version = st.session_state["data_version"]
    st.title("Exploratory Data Analysis")
    st.caption("Statistical summaries, frequencies, group-by operations, and relationships.")
    if filtered_df.empty:
        st.warning("No rows match the current filters.")
        return

    df, source_key = common.select_analysis_dataset(
        filtered_df, version, "eda", "Dataset to analyze"
    )
    if df.empty:
        st.warning("No rows are available for the selected dataset and filters.")
        return
    sig = f"{version}_{source_key}"

    types = semantic_types(df)
    numeric_cols = [col for col, kind in types.items() if kind == "numeric"]
    cat_cols = [col for col, kind in types.items() if kind == "categorical"]
    text_cols = [col for col, kind in types.items() if kind == "text"]

    tabs = st.tabs(
        [
            "Descriptive statistics",
            "Frequency distribution",
            "Group-by & aggregation",
            "Correlation analysis",
            "Column relationships",
        ],
        key="eda_tabs",
    )

    with tabs[0]:
        stats_tabs = st.tabs(
            ["Numeric", "Categorical / text"], key=f"eda_stats_tabs_{sig}"
        )
        with stats_tabs[0]:
            table = describe_numeric(df, numeric_cols)
            if table.empty:
                st.info("No numeric columns available.")
            else:
                st.dataframe(table, hide_index=True)
        with stats_tabs[1]:
            table = describe_categorical(df, cat_cols + text_cols)
            if table.empty:
                st.info("No categorical or text columns available.")
            else:
                st.dataframe(table, hide_index=True, height=300)

    with tabs[1]:
        col = st.selectbox(
            "Column", list(df.columns), key=f"eda_freq_col_{sig}"
        )
        top_n = st.slider(
            "Rows to show", 5, 50, 20, key=f"eda_freq_top_{sig}"
        )
        st.dataframe(frequency_table(df, col, top_n), hide_index=True)

    with tabs[2]:
        group_cols = st.multiselect(
            "Group by columns",
            list(df.columns),
            key=f"eda_group_cols_{sig}",
            placeholder="Choose one or more grouping columns",
        )
        value_options = ["Row count (count rows)"] + numeric_cols
        value_choice = st.selectbox(
            "Value column", value_options, key=f"eda_group_value_{sig}"
        )
        if value_choice == "Row count (count rows)":
            value_col = None
            agg = "count"
        else:
            value_col = value_choice
            agg = st.selectbox(
                "Aggregation",
                ["count", "mean", "median", "sum", "min", "max", "std"],
                key=f"eda_group_agg_{sig}",
            )
        if group_cols:
            try:
                result, result_col = group_aggregate(df, group_cols, value_col, agg)
            except Exception as exc:
                st.error(f"Could not aggregate: {exc}")
            else:
                if result.empty:
                    st.info("No groups were produced.")
                else:
                    st.dataframe(result.head(200), hide_index=True)
                    chart_data = result.copy()
                    if len(group_cols) == 1:
                        label_col = group_cols[0]
                    else:
                        label_col = "_group"
                        chart_data[label_col] = (
                            chart_data[group_cols].astype("string").agg(" / ".join, axis=1)
                        )
                    chart_data = (
                        chart_data[[label_col, result_col]]
                        .dropna()
                        .sort_values(result_col, ascending=False)
                        .head(30)
                        .set_index(label_col)
                    )
                    if not chart_data.empty:
                        st.bar_chart(chart_data)
        else:
            st.caption("Select grouping columns to run a group-by aggregation.")

    with tabs[3]:
        if len(numeric_cols) < 2:
            st.info("At least two numeric columns are needed for correlation analysis.")
        else:
            corr_cols = st.multiselect(
                "Numeric columns",
                numeric_cols,
                default=numeric_cols,
                key=f"eda_corr_cols_{sig}",
            )
            method = st.radio(
                "Method", ["pearson", "spearman"], horizontal=True, key=f"eda_corr_method_{sig}"
            )
            if len(corr_cols) < 2:
                st.warning("Select at least two numeric columns.")
            else:
                corr = correlation_matrix(df, corr_cols, method)
                st.plotly_chart(
                    charts.correlation_heatmap(corr),
                    key=f"eda_corr_chart_{sig}",
                    config={"displaylogo": False},
                )
                st.dataframe(corr.round(3), width="stretch")
                st.write("Strongest pairs")
                st.dataframe(strongest_pairs(corr, n=10), hide_index=True)

    with tabs[4]:
        pair_cols = st.columns(2)
        col1 = pair_cols[0].selectbox(
            "Column 1", list(df.columns), key=f"eda_pair_col1_{sig}"
        )
        col2 = pair_cols[1].selectbox(
            "Column 2",
            list(df.columns),
            index=1 if len(df.columns) > 1 else 0,
            key=f"eda_pair_col2_{sig}",
        )
        if col1 == col2:
            st.info("Choose two different columns.")
            return

        kind1, kind2 = types[col1], types[col2]
        if kind1 == "numeric" and kind2 == "numeric":
            corr_value = pair_correlation(df, col1, col2)
            st.metric("Pearson correlation", f"{corr_value:.3f}" if pd.notna(corr_value) else "N/A")
            st.plotly_chart(
                charts.scatter_chart(df, col1, col2),
                key=f"eda_pair_scatter_{sig}",
                config={"displaylogo": False},
            )
        elif (kind1 == "numeric" and kind2 in ("categorical", "text")) or (
            kind2 == "numeric" and kind1 in ("categorical", "text")
        ):
            num_col, cat_col = (col1, col2) if kind1 == "numeric" else (col2, col1)
            stats = (
                df.groupby(cat_col, dropna=False, observed=True)[num_col]
                .agg(["count", "mean", "median", "std", "min", "max"])
                .reset_index()
            )
            st.dataframe(stats, hide_index=True)
            top_cats = df[cat_col].dropna().value_counts().head(15).index
            chart_df = df[df[cat_col].isin(top_cats)]
            if df[cat_col].dropna().nunique() > 15:
                st.caption(f"Charts show the 15 most frequent values of `{cat_col}`.")
            viz_tabs = st.tabs(
                ["Box plot", "Mean bar chart"],
                key=f"eda_pair_viz_{sig}_{col1}_{col2}",
            )
            with viz_tabs[0]:
                st.plotly_chart(
                    charts.box_chart(chart_df, num_col, cat_col),
                    key=f"eda_pair_box_{sig}_{col1}_{col2}",
                    config={"displaylogo": False},
                )
            with viz_tabs[1]:
                st.plotly_chart(
                    charts.bar_chart(chart_df, cat_col, num_col, "mean", top_n=20),
                    key=f"eda_pair_bar_{sig}_{col1}_{col2}",
                    config={"displaylogo": False},
                )
        elif (kind1 == "numeric" and kind2 == "datetime") or (
            kind2 == "numeric" and kind1 == "datetime"
        ):
            date_col, num_col = (col1, col2) if kind1 == "datetime" else (col2, col1)
            st.plotly_chart(
                charts.scatter_chart(df, date_col, num_col),
                key=f"eda_pair_datescatter_{sig}_{col1}_{col2}",
                config={"displaylogo": False},
            )
        elif kind1 == "datetime" or kind2 == "datetime":
            st.dataframe(df[[col1, col2]], hide_index=True)
        else:
            top1 = df[col1].dropna().value_counts().head(15).index
            top2 = df[col2].dropna().value_counts().head(15).index
            left = df[col1].astype("string")
            right = df[col2].astype("string")
            left = left.where(df[col1].isin(top1) | df[col1].isna(), "Other")
            right = right.where(df[col2].isin(top2) | df[col2].isna(), "Other")
            left = left.fillna("(Missing)")
            right = right.fillna("(Missing)")
            table = pd.crosstab(left, right)
            table.index.name = col1
            table.columns.name = col2
            st.dataframe(table, width="stretch")
            st.plotly_chart(
                charts.crosstab_chart(table, col1, col2),
                key=f"eda_pair_cat_{sig}_{col1}_{col2}",
                config={"displaylogo": False},
            )
