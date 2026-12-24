import hashlib

import streamlit as st

from core import state
from core.data_io import load_data, load_sheet_names
from views import (
    cleaning,
    common,
    dashboard,
    eda,
    explorer,
    export,
    preprocessing,
    visualization,
)


PAGES = [
    "Dashboard",
    "Data Explorer",
    "Data Cleaning",
    "Exploratory Data Analysis",
    "Visualization",
    "Data Preprocessing",
    "Export & Download",
]


def main():
    st.set_page_config(
        page_title="Automated Data Analysis Platform",
        page_icon="📊",
        layout="wide",
    )
    state.init_state()
    st.sidebar.title("Data Analysis Platform")

    uploaded = st.sidebar.file_uploader(
        "Upload a CSV or Excel file", type=["csv", "xlsx"]
    )
    if uploaded is None:
        if st.session_state.get("raw_df") is not None:
            state.clear_data()
        st.title("Automated Data Analysis & Visualization Platform")
        st.info("Upload a CSV or Excel file from the sidebar to begin.")
        return

    file_bytes = uploaded.getvalue()
    file_hash = hashlib.md5(file_bytes).hexdigest()
    previous_hash = st.session_state.get("file_hash")
    is_excel = uploaded.name.lower().endswith(".xlsx")

    if is_excel:
        if previous_hash != file_hash or not st.session_state.get("sheet_names"):
            try:
                sheet_names = load_sheet_names(file_bytes)
            except Exception as exc:
                st.error(f"Could not read the Excel workbook: {exc}")
                return
            st.session_state["sheet_names"] = sheet_names
        sheet = st.sidebar.selectbox(
            "Sheet",
            st.session_state["sheet_names"],
            key=f"sheet_select_{file_hash}",
        )
    else:
        if previous_hash != file_hash:
            st.session_state["sheet_names"] = []
        sheet = None
    st.session_state["file_hash"] = file_hash

    signature = f"{file_hash}|{sheet or ''}"
    if signature != st.session_state.get("upload_sig"):
        try:
            loaded = load_data(file_bytes, uploaded.name, sheet)
        except Exception as exc:
            st.error(f"Could not read the dataset: {exc}")
            return
        state.set_data(loaded)
        st.session_state["upload_sig"] = signature
        state.set_flash(
            f"Loaded `{uploaded.name}`: {loaded.shape[0]:,} rows × "
            f"{loaded.shape[1]:,} columns."
        )

    clean_df = st.session_state.get("clean_df")
    if clean_df is None:
        st.error("No dataset is available.")
        return

    st.sidebar.divider()
    page = st.sidebar.radio("Section", PAGES, key="page_nav")

    version = st.session_state["data_version"]
    if page in common.ANALYSIS_PAGES:
        filtered_df, filters_summary = common.render_filters(clean_df, version)
    else:
        filtered_df, filters_summary = clean_df, []

    state.show_flash()

    if page == "Dashboard":
        dashboard.render(clean_df, filtered_df, filters_summary)
    elif page == "Data Explorer":
        explorer.render(clean_df)
    elif page == "Data Cleaning":
        cleaning.render(clean_df)
    elif page == "Exploratory Data Analysis":
        eda.render(filtered_df)
    elif page == "Visualization":
        visualization.render(filtered_df)
    elif page == "Data Preprocessing":
        preprocessing.render(clean_df)
    else:
        export.render(clean_df, filtered_df, filters_summary)


if __name__ == "__main__":
    main()
