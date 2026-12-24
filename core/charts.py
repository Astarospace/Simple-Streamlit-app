import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _style(fig, title):
    fig.update_layout(
        title=title,
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=40),
    )
    return fig


def _fill_group(df, column):
    data = df.copy()
    if column:
        data[column] = data[column].astype("string").fillna("(Missing)")
    return data


def histogram_chart(df, x, bins=30, color=None):
    data = _fill_group(df, color)
    kwargs = {"x": x, "nbins": bins, "title": f"Distribution of {x}"}
    if color:
        kwargs["color"] = color
        kwargs["barmode"] = "overlay"
    fig = px.histogram(data, **kwargs)
    return _style(fig, f"Histogram — {x}")


def bar_chart(df, x, y=None, agg="count", top_n=20):
    if y:
        data = (
            df.groupby(x, dropna=True, observed=True)[y]
            .agg(agg)
            .reset_index()
            .sort_values(y, ascending=False)
            .head(top_n)
        )
        fig = px.bar(data, x=x, y=y, text_auto=True)
        title = f"{agg.title()} of {y} by {x}"
    else:
        data = df[x].dropna().value_counts().head(top_n).reset_index()
        data.columns = [x, "Count"]
        fig = px.bar(data, x=x, y="Count", text_auto=True)
        title = f"Count of {x}"
    fig.update_xaxes(tickangle=-30)
    return _style(fig, f"Bar chart — {title}")


def pie_chart(df, names, values=None, top_n=10):
    if values:
        data = (
            df.groupby(names, dropna=True, observed=True)[values]
            .sum()
            .reset_index()
        )
        data.columns = ["label", "value"]
    else:
        data = df[names].dropna().value_counts().reset_index()
        data.columns = ["label", "value"]
    data = data.sort_values("value", ascending=False)
    if len(data) > top_n:
        other = pd.DataFrame(
            {"label": ["Other"], "value": [data.iloc[top_n:]["value"].sum()]}
        )
        data = pd.concat([data.head(top_n), other], ignore_index=True)
    fig = px.pie(data, names="label", values="value", title=names)
    return _style(fig, f"Pie chart — {names}")


def box_chart(df, y, group=None):
    data = _fill_group(df, group)
    kwargs = {"y": y, "points": "outliers"}
    if group:
        kwargs["x"] = group
        kwargs["color"] = group
    fig = px.box(data, **kwargs)
    title = f"Box plot — {y}" + (f" by {group}" if group else "")
    return _style(fig, title)


def scatter_chart(df, x, y, color=None, show_line=False):
    data = _fill_group(df, color)
    kwargs = {"x": x, "y": y, "title": f"{y} vs {x}"}
    if color:
        kwargs["color"] = color
    fig = px.scatter(data, **kwargs)
    if show_line:
        pairs = data[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pairs) >= 2 and pairs[x].nunique() > 1:
            slope, intercept = np.polyfit(pairs[x], pairs[y], 1)
            line_x = [pairs[x].min(), pairs[x].max()]
            line_y = [slope * value + intercept for value in line_x]
            fig.add_trace(
                go.Scatter(
                    x=line_x,
                    y=line_y,
                    mode="lines",
                    name="Trend line",
                    line=dict(color="#111111", width=2, dash="dash"),
                )
            )
    return _style(fig, f"Scatter plot — {y} vs {x}")


def line_chart(df, x, y, color=None):
    data = _fill_group(df.dropna(subset=[x, y]), color)
    data = data.sort_values(x)
    kwargs = {"x": x, "y": y}
    if color:
        kwargs["color"] = color
    fig = px.line(data, **kwargs)
    return _style(fig, f"Line chart — {y} vs {x}")


def correlation_heatmap(corr):
    fig = px.imshow(
        corr,
        text_auto=".2f",
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        aspect="auto",
        title="Correlation heatmap",
    )
    return _style(fig, "Correlation heatmap")


def crosstab_chart(crosstab, col1, col2):
    data = crosstab.copy()
    data.index.name = col1
    data.columns.name = col2
    long = data.reset_index().melt(
        id_vars=col1, var_name=col2, value_name="Count"
    )
    long = long[long["Count"] > 0]
    fig = px.bar(
        long,
        x=col1,
        y="Count",
        color=col2,
        title=f"{col2} by {col1}",
    )
    fig.update_xaxes(tickangle=-30)
    return _style(fig, f"Relationship — {col2} by {col1}")
