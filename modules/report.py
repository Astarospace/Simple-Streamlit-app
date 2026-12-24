import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from fpdf import FPDF

from core.analysis import (
    correlation_matrix,
    describe_categorical,
    describe_numeric,
    frequency_table,
    strongest_pairs,
)
from core.data_io import semantic_types
from core.quality import quality_report


def _clean(text):
    return str(text).encode("latin-1", "replace").decode("latin-1")


def _value(value):
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


class ReportPDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.cell(0, 5, _clean("Automated Data Analysis Report"), align="R")
            self.ln(6)

    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 8, _clean(f"Page {self.page_no()}/{{nb}}"), align="C")


def _heading(pdf, text):
    pdf.set_font("Helvetica", "B", 12)
    pdf.ln(2)
    pdf.cell(0, 7, _clean(text))
    pdf.ln(8)


def _paragraph(pdf, text):
    pdf.set_font("Helvetica", size=9)
    pdf.multi_cell(0, 5, _clean(text))
    pdf.ln(1)


def _table(pdf, frame, max_rows=None):
    if frame is None or frame.empty:
        _paragraph(pdf, "No data available.")
        return
    if max_rows and len(frame) > max_rows:
        shown = frame.head(max_rows).copy()
    else:
        shown = frame.copy()
    shown = shown.astype(object).map(_value)
    weights = []
    for col in shown.columns:
        max_len = max([len(str(col))] + [len(v) for v in shown[col].head(50)])
        weights.append(min(max(max_len, 4), 30))
    pdf.set_font("Helvetica", size=7)
    with pdf.table(
        col_widths=weights,
        text_align="LEFT",
        line_height=4.5,
        padding=1,
    ) as table:
        header = table.row()
        for col in shown.columns:
            header.cell(str(col))
        for _, row in shown.iterrows():
            data_row = table.row()
            for value in row:
                data_row.cell(value)
    pdf.ln(2)
    pdf.set_font("Helvetica", size=9)
    if max_rows and len(frame) > max_rows:
        _paragraph(pdf, f"Showing first {max_rows} of {len(frame)} rows.")


def _image(pdf, buffer, caption, width=160):
    if pdf.get_y() > 180:
        pdf.add_page()
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(0, 5, _clean(caption))
    pdf.ln(6)
    pdf.image(buffer, w=width)
    pdf.ln(4)


def _save_figure(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    buffer.seek(0)
    return buffer


def _histogram(df, column):
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    if series.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(series, bins=20, color="#4C78A8")
    ax.set_title(f"Histogram — {column}")
    ax.set_ylabel("Frequency")
    return _save_figure(fig)


def _bar(df, column):
    counts = df[column].dropna().value_counts().head(10)
    if counts.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.2))
    labels = [str(label)[:25] for label in counts.index]
    ax.bar(labels, counts.values, color="#4C78A8")
    ax.set_title(f"Top values — {column}")
    ax.tick_params(axis="x", rotation=35, labelsize=7)
    return _save_figure(fig)


def _heatmap(corr):
    if corr.empty:
        return None
    fig, ax = plt.subplots(figsize=(6, 4.5))
    image = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), labels=corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), labels=corr.index)
    ax.set_title("Correlation heatmap")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return _save_figure(fig)


def build_pdf_report(df, filters_summary=None):
    if df is None or df.columns.empty:
        raise ValueError("No dataset is available for the report.")

    pdf = ReportPDF()
    pdf.alias_nb_pages()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 17)
    pdf.cell(0, 10, _clean("Automated Data Analysis Report"))
    pdf.ln(11)
    pdf.set_font("Helvetica", size=9)
    pdf.cell(0, 5, _clean(f"Generated: {datetime.now():%Y-%m-%d %H:%M}"))
    pdf.ln(7)

    if filters_summary:
        _paragraph(pdf, "Active filters: " + "; ".join(filters_summary))
    else:
        _paragraph(pdf, "Active filters: none")

    types = semantic_types(df)
    numeric_cols = [col for col, kind in types.items() if kind == "numeric"]
    categorical_cols = [
        col for col, kind in types.items() if kind in ("categorical", "text")
    ]

    _heading(pdf, "Dataset overview")
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    _paragraph(
        pdf,
        f"Rows: {len(df):,} | Columns: {df.shape[1]:,} | "
        f"Numeric columns: {len(numeric_cols)} | "
        f"Categorical/text columns: {len(categorical_cols)}",
    )
    _paragraph(
        pdf,
        f"Missing cells: {missing_cells:,} | Duplicate rows: {duplicate_rows:,}",
    )

    _heading(pdf, "Automatic data quality report")
    _table(pdf, quality_report(df), max_rows=80)

    _heading(pdf, "Descriptive statistics — numeric columns")
    _table(pdf, describe_numeric(df, numeric_cols), max_rows=60)

    _heading(pdf, "Descriptive statistics — categorical/text columns")
    _table(pdf, describe_categorical(df, categorical_cols), max_rows=60)

    if categorical_cols:
        _heading(pdf, "Frequency highlights")
        for col in categorical_cols[:3]:
            _paragraph(pdf, f"Top values for {col}:")
            _table(pdf, frequency_table(df, col, top_n=5))

    if len(numeric_cols) >= 2:
        corr = correlation_matrix(df, numeric_cols)
        _heading(pdf, "Correlation summary")
        _table(pdf, strongest_pairs(corr, n=10))

    _heading(pdf, "Charts")
    chart_added = False
    if numeric_cols:
        histogram = _histogram(df, numeric_cols[0])
        if histogram is not None:
            _image(pdf, histogram, f"Histogram — {numeric_cols[0]}")
            chart_added = True
    if categorical_cols:
        bar = _bar(df, categorical_cols[0])
        if bar is not None:
            _image(pdf, bar, f"Top values — {categorical_cols[0]}")
            chart_added = True
    if len(numeric_cols) >= 2:
        corr = correlation_matrix(df, numeric_cols)
        heatmap = _heatmap(corr)
        if heatmap is not None:
            _image(pdf, heatmap, "Correlation heatmap", width=145)
            chart_added = True
    if not chart_added:
        _paragraph(pdf, "No charts could be generated for this dataset.")

    return bytes(pdf.output())
