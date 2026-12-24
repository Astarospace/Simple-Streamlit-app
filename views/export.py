import streamlit as st

from core.export import to_csv_bytes, to_excel_bytes
from core.report import build_pdf_report


EXCEL_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def render(df, filtered_df, filters_summary):
    st.title("Export & Download")
    st.caption("Download datasets, generate the PDF report, and save charts as PNG.")

    tabs = st.tabs(
        ["Cleaned dataset", "Preprocessed dataset", "PDF report", "Chart downloads"],
        key="export_tabs",
    )

    with tabs[0]:
        cols = st.columns(2)
        cols[0].download_button(
            "Download cleaned CSV",
            data=to_csv_bytes(df),
            file_name="cleaned_data.csv",
            mime="text/csv",
        )
        cols[1].download_button(
            "Download cleaned Excel",
            data=to_excel_bytes(df),
            file_name="cleaned_data.xlsx",
            mime=EXCEL_MIME,
        )

    with tabs[1]:
        processed = st.session_state.get("processed_df")
        if processed is None:
            st.info("Generate a preprocessed dataset in Data Preprocessing first.")
        else:
            cols = st.columns(2)
            cols[0].download_button(
                "Download preprocessed CSV",
                data=to_csv_bytes(processed),
                file_name="preprocessed_data.csv",
                mime="text/csv",
            )
            cols[1].download_button(
                "Download preprocessed Excel",
                data=to_excel_bytes(processed),
                file_name="preprocessed_data.xlsx",
                mime=EXCEL_MIME,
            )

    with tabs[2]:
        if filters_summary:
            st.caption("Report uses the active analysis filters: " + "; ".join(filters_summary))
        else:
            st.caption("Report uses the full cleaned dataset (no active filters).")

        signature = f"{st.session_state['data_version']}|" + "; ".join(filters_summary)
        if st.button("Generate PDF report"):
            try:
                pdf = build_pdf_report(
                    filtered_df,
                    filters_summary=filters_summary,
                )
            except Exception as exc:
                st.error(f"Could not generate PDF report: {exc}")
            else:
                st.session_state["report_bytes"] = pdf
                st.session_state["report_sig"] = signature
                st.success("PDF report generated.")

        if (
            st.session_state.get("report_bytes") is not None
            and st.session_state.get("report_sig") == signature
        ):
            st.download_button(
                "Download PDF report",
                data=st.session_state["report_bytes"],
                file_name="analysis_report.pdf",
                mime="application/pdf",
            )
        elif st.session_state.get("report_bytes") is not None:
            st.caption("Data or filters changed. Generate a new report to download the current version.")

    with tabs[3]:
        st.caption(
            "Every chart in the Visualization section has a camera icon in its toolbar "
            "to download the chart as a PNG image."
        )
