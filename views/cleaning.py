import streamlit as st

from core import charts, state
from core.cleaning import (
    CATEGORICAL_MISSING_ACTIONS,
    DATETIME_MISSING_ACTIONS,
    NUMERIC_MISSING_ACTIONS,
    apply_missing_actions,
    clean_whitespace,
    convert_column,
    drop_duplicates,
    drop_rows_with_missing,
    duplicate_count,
    iqr_table,
    mass_replace,
    missing_summary,
    normalize_categories,
    unique_values,
    winsorize_iqr_outliers,
)


def _finish(work, message):
    state.update_clean(work)
    state.set_flash(message)
    st.rerun()


def render(df):
    version = st.session_state["data_version"]
    st.title("Data Cleaning")
    st.caption("Apply cleaning operations to a working copy of the uploaded dataset.")

    if st.button("Reset to uploaded data"):
        state.reset_clean()
        state.set_flash("Data reset to the uploaded dataset.")
        st.rerun()

    tabs = st.tabs(
        [
            "Drop columns",
            "Missing values",
            "Duplicate rows",
            "Data types",
            "Text cleanup",
            "IQR outliers",
            "Mass replace",
            "Preview",
        ],
        key="cleaning_tabs",
    )

    with tabs[0]:
        cols_to_drop = st.multiselect(
            "Columns to drop",
            list(df.columns),
            key=f"drop_columns_{version}",
        )
        if st.button("Drop selected columns", disabled=not cols_to_drop):
            work = df.drop(columns=cols_to_drop)
            _finish(work, f"Dropped {len(cols_to_drop)} column(s).")

    with tabs[1]:
        summary = missing_summary(df)
        if summary.empty:
            st.success("No missing values in the current dataset.")
        else:
            st.dataframe(summary, hide_index=True)
            st.caption(
                "Defaults use median for numeric columns and mode for categorical/text "
                "columns. Mean/median apply only to numeric columns and mode only to "
                "categorical/text columns. Fill KNN is available for any column and "
                "uses the nearest neighbors across numeric columns (falling back to "
                "median/mode when no numeric features are available)."
            )
            header = st.columns([3, 2, 2, 3])
            header[0].markdown("**Column**")
            header[1].markdown("**Type**")
            header[2].markdown("**Missing**")
            header[3].markdown("**Action**")
            actions = []
            for _, row in summary.iterrows():
                column = row["Column"]
                kind = row["Type"]
                if kind == "numeric":
                    options = NUMERIC_MISSING_ACTIONS
                    default = "Fill median"
                elif kind in ("categorical", "text"):
                    options = CATEGORICAL_MISSING_ACTIONS
                    default = "Fill mode"
                else:
                    options = DATETIME_MISSING_ACTIONS
                    default = "Keep"
                row_cols = st.columns([3, 2, 2, 3])
                row_cols[0].write(column)
                row_cols[1].write(kind)
                row_cols[2].write(f"{int(row['Missing']):,} ({row['Missing %']:.2f}%)")
                action = row_cols[3].selectbox(
                    f"Action for {column}",
                    options,
                    index=options.index(default),
                    key=f"missing_action_{version}_{column}",
                    label_visibility="collapsed",
                )
                if action != "Keep":
                    actions.append((column, action))
            if st.button("Apply missing-value actions"):
                if not actions:
                    st.warning("Select at least one fill or row-drop action.")
                else:
                    try:
                        work, changed = apply_missing_actions(df, actions)
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        _finish(work, f"Missing-value handling affected {changed} cell(s)/row(s).")

        drop_cols = st.multiselect(
            "Drop rows with missing values in selected columns",
            list(df.columns),
            key=f"drop_missing_cols_{version}",
        )
        if st.button("Drop rows with missing values", disabled=not drop_cols):
            work, dropped = drop_rows_with_missing(df, drop_cols)
            _finish(work, f"Dropped {dropped} row(s) with missing values.")

    with tabs[2]:
        dup_cols = st.multiselect(
            "Columns to compare for duplicates",
            list(df.columns),
            default=list(df.columns),
            key=f"dup_cols_{version}",
            help="Leave empty to compare using all columns.",
        )
        dupes = duplicate_count(df, dup_cols)
        st.caption(f"Duplicate rows found: {dupes:,}")
        if st.button("Remove duplicate rows", disabled=dupes == 0):
            work, removed = drop_duplicates(df, dup_cols)
            _finish(work, f"Removed {removed} duplicate row(s).")

    with tabs[3]:
        type_cols = st.columns([2, 2, 1])
        convert_col = type_cols[0].selectbox(
            "Column", list(df.columns), key=f"convert_col_{version}"
        )
        target = type_cols[1].selectbox(
            "Target type",
            ["numeric", "datetime", "categorical", "text"],
            key="convert_target",
        )
        if type_cols[2].button("Convert type"):
            try:
                work, invalid = convert_column(df, convert_col, target)
            except Exception as exc:
                st.error(f"Could not convert `{convert_col}`: {exc}")
            else:
                message = f"Converted `{convert_col}` to {target}."
                if invalid:
                    message += f" {invalid} invalid value(s) became missing."
                _finish(work, message)

    with tabs[4]:
        text_cols = st.columns(2)
        if text_cols[0].button("Trim / collapse whitespace"):
            try:
                work, changed = clean_whitespace(df)
            except Exception as exc:
                st.error(f"Could not clean whitespace: {exc}")
            else:
                _finish(work, f"Updated {changed} text value(s).")
        if text_cols[1].button("Normalize category case"):
            try:
                work, changed = normalize_categories(df)
            except Exception as exc:
                st.error(f"Could not normalize categories: {exc}")
            else:
                _finish(work, f"Normalized {changed} category value(s).")

    with tabs[5]:
        outlier_table = iqr_table(df)
        if outlier_table.empty:
            st.info("No numeric columns available for outlier detection.")
        else:
            st.dataframe(outlier_table, hide_index=True)
            st.caption(
                "Outlier bounds use Q1 - 1.5 × IQR and Q3 + 1.5 × IQR on the current "
                "data. Winsorization caps values above the upper bound and floors values "
                "below the lower bound instead of making them missing. Box plots show the "
                "distribution and outliers for visual inspection; bounds are recomputed "
                "after each pass."
            )
            viz_col = st.selectbox(
                "Column to visualize",
                outlier_table["Column"].tolist(),
                key=f"iqr_viz_col_{version}",
            )
            st.plotly_chart(
                charts.box_chart(df, viz_col),
                key=f"iqr_box_{version}_{viz_col}",
                config={"displaylogo": False},
            )
            outlier_cols = st.multiselect(
                "Numeric columns whose outliers should be winsorized",
                outlier_table["Column"].tolist(),
                key=f"iqr_cols_{version}",
            )
            if st.button("Winsorize outliers", disabled=not outlier_cols):
                work, total = winsorize_iqr_outliers(df, outlier_cols)
                if total == 0:
                    st.info("No IQR outliers were found in the selected columns.")
                else:
                    _finish(work, f"Winsorized {total} outlier value(s) to the IQR bounds.")

    with tabs[6]:
        replace_col = st.selectbox(
            "Column", list(df.columns), key=f"replace_col_{version}"
        )
        values, _ = unique_values(df[replace_col])
        if not values:
            st.info("This column has no non-missing values to replace.")
        else:
            replace_values = st.multiselect(
                "Values to replace with missing",
                values,
                format_func=str,
                key=f"replace_values_{version}_{replace_col}",
            )
            if st.button("Replace values with missing", disabled=not replace_values):
                work, count = mass_replace(df, replace_col, replace_values)
                if count == 0:
                    st.info("No matching values were found.")
                else:
                    _finish(
                        work,
                        f"Replaced {count} occurrence(s) of {len(replace_values)} selected "
                        f"value(s) in `{replace_col}` with missing.",
                    )

    with tabs[7]:
        st.caption(
            f"Current cleaned dataset: {df.shape[0]:,} rows × {df.shape[1]:,} columns"
        )
        st.dataframe(df.head(20), hide_index=True)
