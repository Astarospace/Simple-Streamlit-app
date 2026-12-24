import pandas as pd
import streamlit as st

from core.data_io import semantic_types


ANALYSIS_PAGES = {
    "Dashboard",
    "Exploratory Data Analysis",
    "Visualization",
    "Export & Download",
}


def select_analysis_dataset(filtered_df, version, key, label):
    processed = st.session_state.get("processed_df")
    options = ["Cleaned dataset"]
    if processed is not None:
        options.append("Preprocessed dataset")
    else:
        st.caption(
            "Generate preprocessed data in Data Preprocessing to enable the "
            "preprocessed dataset option."
        )
    source = st.selectbox(label, options, key=f"{key}_source_{version}")
    if source == "Preprocessed dataset":
        return processed.loc[filtered_df.index].copy(), "processed"
    return filtered_df.copy(), "clean"


def render_filters(df, version):
    prefix = f"filt_{version}_"
    filter_cols = st.sidebar.multiselect(
        "Filter columns",
        list(df.columns),
        key=f"{prefix}cols",
        help="Add type-aware filters. Filters affect analysis views and the PDF report only.",
    )
    filtered = df
    summary = []
    types = semantic_types(df)

    for col in filter_cols:
        if col not in df.columns:
            continue
        kind = types.get(col, "text")
        key = f"{prefix}{col}"

        if kind == "numeric":
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            if series.empty:
                continue
            low, high = float(series.min()), float(series.max())
            if low >= high:
                continue
            selected = st.sidebar.slider(
                f"{col} range",
                min_value=low,
                max_value=high,
                value=(low, high),
                key=key,
            )
            if selected[0] > low or selected[1] < high:
                values = pd.to_numeric(filtered[col], errors="coerce")
                filtered = filtered[values.between(selected[0], selected[1])]
                summary.append(f"{col}: {selected[0]:g} to {selected[1]:g}")

        elif kind == "datetime":
            series = df[col].dropna()
            if series.empty:
                continue
            start, end = series.min().date(), series.max().date()
            selected = st.sidebar.date_input(
                f"{col} range",
                value=(start, end),
                min_value=start,
                max_value=end,
                key=key,
            )
            if isinstance(selected, (tuple, list)) and len(selected) == 2:
                first, last = selected
                if first > start or last < end:
                    dates = filtered[col].dt.date
                    filtered = filtered[dates.between(first, last)]
                    summary.append(f"{col}: {first} to {last}")

        elif kind == "categorical":
            options = sorted(df[col].dropna().astype("string").unique().tolist())
            selected = st.sidebar.multiselect(f"{col} values", options, key=key)
            if selected:
                values = filtered[col].astype("string")
                filtered = filtered[values.isin(selected)]
                shown = ", ".join(selected[:5])
                if len(selected) > 5:
                    shown += ", ..."
                summary.append(f"{col}: {shown}")

        else:
            term = st.sidebar.text_input(f"{col} contains", key=key)
            if term:
                values = filtered[col].astype("string")
                filtered = filtered[values.str.contains(term, case=False, na=False, regex=False)]
                summary.append(f"{col} contains '{term}'")

    st.sidebar.caption(f"Filtered rows: {len(filtered):,} of {len(df):,}")
    if filter_cols:
        if st.sidebar.button("Reset filters", key=f"{prefix}reset"):
            for key in list(st.session_state.keys()):
                if str(key).startswith(prefix):
                    st.session_state.pop(key, None)
            st.rerun()

    return filtered, summary
