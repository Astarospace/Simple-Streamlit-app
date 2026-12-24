import streamlit as st


DEFAULTS = {
    "raw_df": None,
    "clean_df": None,
    "processed_df": None,
    "data_version": 0,
    "upload_sig": None,
    "file_hash": None,
    "sheet_names": [],
    "report_bytes": None,
    "report_sig": None,
    "flash": None,
}


def init_state():
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)


def set_flash(message, level="success"):
    st.session_state["flash"] = (level, message)


def show_flash():
    flash = st.session_state.pop("flash", None)
    if flash:
        level, message = flash
        getattr(st, level)(message)


def set_data(df):
    st.session_state["raw_df"] = df.copy()
    st.session_state["clean_df"] = df.copy()
    st.session_state["processed_df"] = None
    st.session_state["report_bytes"] = None
    st.session_state["report_sig"] = None
    st.session_state["data_version"] += 1


def update_clean(df):
    st.session_state["clean_df"] = df
    st.session_state["processed_df"] = None
    st.session_state["report_bytes"] = None
    st.session_state["report_sig"] = None
    st.session_state["data_version"] += 1


def reset_clean():
    st.session_state["clean_df"] = st.session_state["raw_df"].copy()
    st.session_state["processed_df"] = None
    st.session_state["report_bytes"] = None
    st.session_state["report_sig"] = None
    st.session_state["data_version"] += 1


def clear_data():
    st.session_state["raw_df"] = None
    st.session_state["clean_df"] = None
    st.session_state["processed_df"] = None
    st.session_state["upload_sig"] = None
    st.session_state["file_hash"] = None
    st.session_state["sheet_names"] = []
    st.session_state["report_bytes"] = None
    st.session_state["report_sig"] = None
    st.session_state["data_version"] += 1
