import hashlib

import pandas as pd
import streamlit as st

from core import state
from core.data_io import semantic_types
from core.preprocessing import (
    MAX_DUMMY_COLUMNS,
    estimate_dummy_columns,
    label_encode,
    one_hot_encode,
    scale_columns,
)


def _short_sig(values):
    return hashlib.md5("|".join(values).encode("utf-8")).hexdigest()[:8]


def render(df):
    version = st.session_state["data_version"]
    st.title("Data Preprocessing")
    st.caption(
        "Create a separate preprocessed dataset from the cleaned data. "
        "Missing values should be handled in Data Cleaning."
    )

    types = semantic_types(df)
    categorical_cols = [
        col for col, kind in types.items() if kind in ("categorical", "text")
    ]
    numeric_cols = [col for col, kind in types.items() if kind == "numeric"]

    tabs = st.tabs(
        ["Label / ordinal encoding", "One-hot encoding", "Scaling", "Apply & preview"],
        key="preprocessing_tabs",
    )

    with tabs[0]:
        label_cols = st.multiselect(
            "Columns to label-encode",
            categorical_cols,
            key=f"prep_label_cols_{version}",
        )
        label_edits = {}
        if label_cols:
            st.caption(
                "Edit the Order numbers to sort category values. Codes 0..n-1 are "
                "assigned from lowest to highest order; make every order unique."
            )
            for col in label_cols:
                values = df[col].dropna().astype("string").unique().tolist()
                if not values:
                    st.info(f"`{col}` has no non-missing categories.")
                    continue
                ordered = sorted(values, key=lambda value: value.casefold())
                seed = pd.DataFrame(
                    {"Category": ordered, "Order": list(range(len(ordered)))}
                )
                edited = st.data_editor(
                    seed,
                    column_config={
                        "Category": st.column_config.TextColumn(
                            "Category", disabled=True
                        ),
                        "Order": st.column_config.NumberColumn(
                            "Order", step=1, help="Sort values by this number."
                        ),
                    },
                    hide_index=True,
                    num_rows="fixed",
                    key=f"label_map_{version}_{col}",
                )
                st.caption(f"`{col}`: {len(ordered):,} categories")
                label_edits[col] = edited

    with tabs[1]:
        label_sig = _short_sig(sorted(label_cols))
        onehot_options = [col for col in categorical_cols if col not in label_cols]
        onehot_cols = st.multiselect(
            "Columns to one-hot encode",
            onehot_options,
            key=f"prep_onehot_{version}_{label_sig}",
        )
        drop_first = st.checkbox(
            "Drop first category", value=True, key=f"prep_drop_first_{version}"
        )
        onehot_too_large = False
        if onehot_cols:
            estimated = estimate_dummy_columns(df, onehot_cols, drop_first)
            if estimated > MAX_DUMMY_COLUMNS:
                onehot_too_large = True
                high_card = [
                    col
                    for col in onehot_cols
                    if df[col].dropna().nunique() > 20
                ]
                message = (
                    f"One-hot encoding would create about {estimated} columns, above "
                    f"the safety limit of {MAX_DUMMY_COLUMNS}."
                )
                if high_card:
                    message += " High-cardinality columns: " + ", ".join(high_card)
                st.error(message)
            else:
                st.caption(f"Estimated output columns: {estimated:,}")

    with tabs[2]:
        scalers = {}
        if not numeric_cols:
            st.info("No numeric columns available for scaling.")
        else:
            seed = pd.DataFrame(
                {
                    "Column": numeric_cols,
                    "Scaler": ["None"] * len(numeric_cols),
                }
            )
            scaler_edits = st.data_editor(
                seed,
                column_config={
                    "Column": st.column_config.TextColumn("Column", disabled=True),
                    "Scaler": st.column_config.SelectboxColumn(
                        "Scaler",
                        options=["None", "StandardScaler", "MinMaxScaler"],
                        required=True,
                    ),
                },
                hide_index=True,
                num_rows="fixed",
                key=f"prep_scalers_{version}",
            )
            scalers = {
                row["Column"]: row["Scaler"]
                for _, row in scaler_edits.iterrows()
                if row["Scaler"] != "None"
            }

    with tabs[3]:
        if st.button("Apply preprocessing"):
            if not label_cols and not onehot_cols and not scalers:
                st.warning("Select at least one preprocessing operation.")
            elif onehot_too_large:
                st.warning("Resolve the one-hot encoding size issue before applying.")
            else:
                error = None
                mappings = {}
                for col, edited in label_edits.items():
                    orders = pd.to_numeric(edited["Order"], errors="coerce")
                    if orders.isna().any():
                        error = f"All Order values for `{col}` must be numbers."
                        break
                    if (orders % 1 != 0).any():
                        error = f"All Order values for `{col}` must be whole numbers."
                        break
                    if orders.duplicated().any():
                        error = f"Order values for `{col}` must be unique."
                        break
                    sorted_frame = edited.assign(_order=orders).sort_values("_order")
                    categories = sorted_frame["Category"].astype("string").tolist()
                    mappings[col] = {
                        category: code for code, category in enumerate(categories)
                    }

                if error:
                    st.error(error)
                else:
                    try:
                        work = label_encode(df, mappings)
                        work = one_hot_encode(work, onehot_cols, drop_first)
                        work, skipped = scale_columns(work, scalers)
                    except Exception as exc:
                        st.error(f"Preprocessing failed: {exc}")
                    else:
                        st.session_state["processed_df"] = work
                        message = "Preprocessing applied."
                        if skipped:
                            message += (
                                " Skipped zero-variance/all-missing column(s): "
                                + ", ".join(skipped)
                                + "."
                            )
                        state.set_flash(message)
                        st.rerun()

        processed = st.session_state.get("processed_df")
        if processed is not None:
            st.caption(
                f"Processed dataset shape: {processed.shape[0]:,} rows × "
                f"{processed.shape[1]:,} columns"
            )
            st.dataframe(processed.head(20), hide_index=True)
        else:
            st.caption("No preprocessed dataset has been generated yet.")
