import streamlit as st

from core import charts
from core.analysis import correlation_matrix
from core.data_io import semantic_types
from views import common


CHART_TYPES = [
    "Histogram",
    "Bar Chart",
    "Pie Chart",
    "Box Plot",
    "Scatter Plot",
    "Line Chart",
    "Correlation Heatmap",
]


def _show_chart(fig, chart_type):
    filename = chart_type.lower().replace(" ", "_")
    config = {
        "displaylogo": False,
        "toImageButtonOptions": {"format": "png", "filename": filename, "scale": 2},
    }
    st.plotly_chart(fig, width="stretch", config=config)


def render(filtered_df):
    version = st.session_state["data_version"]
    st.title("Visualization")
    st.caption("Build interactive charts and download them as PNG from the chart toolbar.")

    df, source_key = common.select_analysis_dataset(
        filtered_df, version, "viz", "Dataset to visualize"
    )

    if df.empty:
        st.warning("No rows are available for the selected dataset and filters.")
        return

    types = semantic_types(df)
    numeric_cols = [col for col, kind in types.items() if kind == "numeric"]
    cat_cols = [col for col, kind in types.items() if kind == "categorical"]
    text_cols = [col for col, kind in types.items() if kind == "text"]
    date_cols = [col for col, kind in types.items() if kind == "datetime"]
    category_cols = cat_cols + text_cols

    chart_type = st.selectbox("Chart type", CHART_TYPES, key=f"viz_type_{version}")
    key_prefix = f"viz_{version}_{source_key}_{chart_type.lower().replace(' ', '_')}"
    group_options = ["None"] + category_cols
    fig = None

    try:
        if chart_type == "Histogram":
            if not numeric_cols:
                st.info("A numeric column is required for a histogram.")
                return
            x = st.selectbox("Numeric column", numeric_cols, key=f"{key_prefix}_x")
            bins = st.slider("Bins", 5, 100, 30, key=f"{key_prefix}_bins")
            color = st.selectbox("Optional group", group_options, key=f"{key_prefix}_color")
            fig = charts.histogram_chart(df, x, bins, None if color == "None" else color)

        elif chart_type == "Bar Chart":
            if not category_cols:
                st.info("A categorical or text column is required for a bar chart.")
                return
            x = st.selectbox("X-axis column", category_cols, key=f"{key_prefix}_x")
            y_options = ["None (row count)"] + numeric_cols
            y = st.selectbox("Y-axis column", y_options, key=f"{key_prefix}_y")
            if y == "None (row count)":
                fig = charts.bar_chart(df, x, None, top_n=20)
            else:
                agg = st.selectbox(
                    "Aggregation",
                    ["count", "mean", "median", "sum", "min", "max"],
                    key=f"{key_prefix}_agg",
                )
                top_n = st.slider("Top categories", 5, 50, 20, key=f"{key_prefix}_top")
                fig = charts.bar_chart(df, x, y, agg, top_n)

        elif chart_type == "Pie Chart":
            if not category_cols:
                st.info("A categorical or text column is required for a pie chart.")
                return
            names = st.selectbox("Category column", category_cols, key=f"{key_prefix}_names")
            value_options = ["None (row count)"] + numeric_cols
            values = st.selectbox("Optional numeric column", value_options, key=f"{key_prefix}_values")
            top_n = st.slider("Top categories", 3, 20, 10, key=f"{key_prefix}_top")
            fig = charts.pie_chart(
                df, names, None if values == "None (row count)" else values, top_n
            )

        elif chart_type == "Box Plot":
            if not numeric_cols:
                st.info("A numeric column is required for a box plot.")
                return
            y = st.selectbox("Numeric column", numeric_cols, key=f"{key_prefix}_y")
            group = st.selectbox("Optional group", group_options, key=f"{key_prefix}_group")
            fig = charts.box_chart(df, y, None if group == "None" else group)

        elif chart_type == "Scatter Plot":
            if len(numeric_cols) < 2:
                st.info("Two numeric columns are required for a scatter plot.")
                return
            cols = st.columns(2)
            x = cols[0].selectbox("X-axis column", numeric_cols, key=f"{key_prefix}_x")
            y = cols[1].selectbox(
                "Y-axis column", numeric_cols, index=1, key=f"{key_prefix}_y"
            )
            color = st.selectbox("Optional color column", ["None"] + cat_cols, key=f"{key_prefix}_color")
            show_line = st.checkbox("Show trend line", key=f"{key_prefix}_line")
            fig = charts.scatter_chart(
                df, x, y, None if color == "None" else color, show_line=show_line
            )

        elif chart_type == "Line Chart":
            x_options = date_cols + numeric_cols
            if not x_options or not numeric_cols:
                st.info("A numeric Y column and a datetime or numeric X column are required.")
                return
            cols = st.columns(2)
            x = cols[0].selectbox("X-axis column", x_options, key=f"{key_prefix}_x")
            y = cols[1].selectbox("Y-axis column", numeric_cols, key=f"{key_prefix}_y")
            color = st.selectbox("Optional color column", ["None"] + cat_cols, key=f"{key_prefix}_color")
            fig = charts.line_chart(df, x, y, None if color == "None" else color)

        elif chart_type == "Correlation Heatmap":
            if len(numeric_cols) < 2:
                st.info("At least two numeric columns are required.")
                return
            corr_cols = st.multiselect(
                "Numeric columns", numeric_cols, default=numeric_cols, key=f"{key_prefix}_cols"
            )
            method = st.radio(
                "Method", ["pearson", "spearman"], horizontal=True, key=f"{key_prefix}_method"
            )
            if len(corr_cols) >= 2:
                corr = correlation_matrix(df, corr_cols, method)
                fig = charts.correlation_heatmap(corr)
            else:
                st.warning("Select at least two numeric columns.")

    except Exception as exc:
        st.error(f"Could not build chart: {exc}")
        return

    if fig is not None:
        _show_chart(fig, chart_type)
