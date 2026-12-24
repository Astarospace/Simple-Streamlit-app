# Automated Data Analysis & Visualization Platform

A dynamic Streamlit web application for uploading datasets and performing data exploration, cleaning, exploratory data analysis, visualization, preprocessing, and export without changing source code.

The application is dataset-agnostic: columns, data types, filters, charts, and preprocessing options are generated from whatever CSV or Excel file is uploaded.

---

## Features

### Dataset Upload
- Supports **CSV** and **Excel (`.xlsx`)** files.
- For multi-sheet Excel files, select a sheet; the first sheet is the default.
- Displays dataset dimensions, column names, data types, detected semantic types, first/last rows, numeric/categorical column lists, and descriptive statistics.
- **Unique-values inspector:** view all unique values and their counts for any column.

### Data Cleaning
- Detect and handle missing values:
  - Show each affected column's semantic data type, missing count, and missing percentage.
  - **Drop columns** in a dedicated tab.
  - Per-column actions: keep, drop rows, or fill based on type:
    - Numeric columns: mean or median (default: median).
    - Categorical and text columns: mode (default: mode).
    - Datetime columns: keep or drop rows.
    - Any column: **Fill KNN** imputation using nearest neighbors across numeric columns.
  - Also drop rows containing missing values in selected columns.
- Detect and remove duplicate rows, using configurable columns to compare for duplicates. (default: Select all)
- Convert column data types (numeric, datetime, categorical, text); invalid values become missing.
- Clean text formatting: trim/collapse whitespace and normalize case-only category variants.
- Detect outliers using the IQR method (`1.5 × IQR`) and **winsorize** them by capping values above the upper bound and flooring values below the lower bound, with a box-plot visualization for inspecting any numeric column.
- **Mass replace with missing:** select a column and one or more unique values, then replace every exact match in that column with `NaN`.
- Reset to the uploaded dataset at any time.

### Exploratory Data Analysis
- Choose the **cleaned dataset** or the **preprocessed dataset** (when generated), just like Visualization; active analysis filters apply to both.
- Descriptive statistics: mean, median, mode, standard deviation, minimum, maximum, counts, and missing values.
- Frequency distributions with counts and percentages.
- Group-by and aggregation operations.
- Correlation analysis (Pearson or Spearman) with heatmap and strongest pairs.
- Column relationships between any two columns, adapting to their types: numeric–numeric scatter plot with correlation, numeric–categorical summary with box plot and mean bar chart, categorical–categorical crosstab table with grouped bar chart, and datetime relationships with a scatter plot.

### Data Visualization
Interactive Plotly charts with column and chart-type selection:
- Choose the **cleaned dataset** or the **preprocessed dataset** (when generated); active analysis filters apply to both.
- Histogram
- Bar chart
- Pie chart
- Box plot
- Scatter plot (optional trend line)
- Line chart
- Correlation heatmap

Each chart supports PNG download through the Plotly toolbar.

### Data Preprocessing
Starts from the cleaned dataset and produces a separate preprocessed dataset:
- **Label / ordinal encoding:** choose categorical columns and reorder/sort their unique values to map them to the correct integer order.
- **One-hot encoding:** choose categorical columns, optional `drop_first`, with a safety limit for high-cardinality columns.
- **Scaling:** choose StandardScaler or MinMaxScaler per numeric column.

### Global Analysis Filters
- Sidebar filters for Dashboard, EDA, Visualization, and the PDF report on Export & Download.
- Controls adapt to column types: numeric ranges, date ranges, categorical selections, and text search.
- Filters combine with AND and never modify the cleaned dataset.
- On Dashboard, metrics, the 0–100 data quality score , and the automatic quality report are recomputed on the active filtered view.

### Export
- Download the cleaned dataset as CSV or Excel.
- Download the preprocessed dataset as CSV or Excel (when generated).
- Generate and download a PDF analysis report containing dataset overview, data quality checks, descriptive statistics, correlations, and charts.

### Bonus Features
- Automatic data quality report.
- Dashboard data quality score (0–100) based on missing cells, duplicates, IQR outliers, and constant columns. Applied to `raw_df` and `clean_df`.
- PDF report generation on cleaned dataset.
- Advanced interactive filtering.
- Modular code architecture.
- Automatic data type detection.
- Improved error handling.

---

## Application Sections

1. **Dashboard** — high-level metrics, data quality score, and filtered data quality report.
2. **Data Explorer** — schema, preview rows, type lists, statistics, and unique values.
3. **Data Cleaning** — missing values, duplicates, type conversion, text cleanup, IQR outliers, mass replace.
4. **Exploratory Data Analysis** — statistics, frequencies, group-by, correlations, relationships.
5. **Visualization** — dynamic chart builder.
6. **Data Preprocessing** — encodings and scaling.
7. **Export & Download** — datasets, PDF report, and chart downloads.

Multi-section pages organize their sections into tabs for easier navigation.

---

## Data State Model

The app keeps three datasets in session state:

| State | Meaning |
|-------|---------|
| `raw_df` | Original uploaded sheet |
| `clean_df` | Dataset after cleaning operations |
| `processed_df` | Dataset after preprocessing operations |

- Cleaning updates `clean_df` and invalidates `processed_df`.
- Preprocessing always starts from a fresh copy of `clean_df`.
- Uploading a new file or changing sheets resets all state and analysis filters.
- Analysis filters only create a filtered view for Dashboard (metrics, score, quality report), EDA, Visualization, and the PDF report; dataset exports use the full `clean_df` or `processed_df`.

---

## Project Structure

```text
Project/
├── app.py                  # Application entry point and navigation
├── core/
│   ├── state.py            # Session state initialization and reset
│   ├── data_io.py          # File loading, sheet selection, type detection
│   ├── quality.py          # Automated data quality checks
│   ├── cleaning.py         # Cleaning operations
│   ├── analysis.py         # EDA and relationship analysis
│   ├── charts.py           # Plotly chart builders
│   ├── preprocessing.py    # Encoding and scaling
│   ├── report.py           # PDF report generation
│   └── export.py           # CSV/Excel export helpers
├── views/
│   ├── dashboard.py
│   ├── explorer.py
│   ├── cleaning.py
│   ├── eda.py
│   ├── visualization.py
│   ├── preprocessing.py
│   └── export.py
├── requirements.txt
└── dataset.xlsx            # Sample/test dataset
```

---

## Requirements

- Python 3.10 or newer recommended.
- Required Python packages:

```text
streamlit
pandas
numpy
openpyxl
plotly
matplotlib
fpdf2
scikit-learn
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Application

From the project directory:

```bash
streamlit run app.py
```

Streamlit will open the application in your browser. If it does not open automatically, use the local URL shown in the terminal (usually `http://localhost:8501`).

---

## Typical Workflow

1. Upload a CSV or Excel file from the sidebar.
2. If using Excel, select the desired sheet.
3. Review the dataset in **Dashboard** and **Data Explorer**.
4. Inspect unique values and clean the data in **Data Cleaning**.
5. Explore statistics and relationships in **Exploratory Data Analysis**.
6. Create charts in **Visualization**.
7. Apply encodings and scaling in **Data Preprocessing**.
8. Download cleaned/preprocessed data and the PDF report on the cleaned data in **Export & Download**.

Use the sidebar filters on analysis pages (and Export for the report) to focus on specific rows without changing the underlying cleaned dataset.

---

## Cleaning and Preprocessing Notes

- **IQR outliers:** values outside `Q1 - 1.5 × IQR` or `Q3 + 1.5 × IQR` are winsorized — low outliers are floored to the lower bound and high outliers are capped to the upper bound (not removed or made missing).
- **Mass replace:** replaces exact matching values in the selected column with missing values.
- **Label encoding:** allows manual ordering/sorting of category values before assigning integer codes.
- **One-hot encoding:** high-cardinality columns are blocked by a safety limit to avoid excessive output columns.
- **Scaling:** preserves missing values and skips zero-variance/all-missing columns with a warning.
- **Missing values:** handled in Data Cleaning, not repeated in Data Preprocessing.

---

## Error Handling

The application validates file uploads, sheet selection, empty data, invalid column selections, conversion failures, conflicting encodings, high-cardinality one-hot output, and export/report failures. Failed operations leave the previous valid dataset unchanged and show an explanatory message.

---

## Notes

- The application does not rely on fixed column names from `dataset.xlsx`; it works with any compatible dataset.
- Uploaded data is processed in the running Streamlit session and is not stored in a database.
