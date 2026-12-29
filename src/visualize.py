"""
Visualization Module.
Provides Veyra-styled interactive Plotly charts for the Streamlit web app and
matching Matplotlib figures for high-DPI PDF report embedding.
"""

from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

from src.utils import format_feature_name

# Veyra Analytics visual design tokens
VEYRA_PALETTE: Dict[str, str] = {
    "cream": "#FAF9F5",
    "oat": "#F0EEE6",
    "ink": "#141413",
    "ink_elevated": "#1C1B19",
    "clay": "#D97757",
    "rust": "#B4553A",
    "sand": "#D4A27F",
    "steel": "#6A9BCC",
    "sage": "#788C5D",
    "body": "#5E5D59",
    "muted": "#73726C",
    "border": "#DCD7CA",
    "dark_border": "rgba(250, 249, 245, 0.12)",
}

FONT_SANS = "IBM Plex Sans, -apple-system, BlinkMacSystemFont, sans-serif"
FONT_MONO = "IBM Plex Mono, ui-monospace, SFMono-Regular, monospace"

# Base Matplotlib defaults harmonized with Veyra
plt.rcParams.update(
    {
        "figure.facecolor": VEYRA_PALETTE["cream"],
        "axes.facecolor": VEYRA_PALETTE["cream"],
        "axes.edgecolor": VEYRA_PALETTE["border"],
        "axes.labelcolor": VEYRA_PALETTE["body"],
        "text.color": VEYRA_PALETTE["ink"],
        "xtick.color": VEYRA_PALETTE["muted"],
        "ytick.color": VEYRA_PALETTE["muted"],
        "grid.color": VEYRA_PALETTE["border"],
        "grid.alpha": 0.65,
        "figure.figsize": (11, 5.5),
    }
)


def _base_plotly_layout(
    title: str = "",
    height: int = 440,
    dark: bool = False,
    margin: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Return consistent Veyra layout configuration for Plotly figures."""
    bg = VEYRA_PALETTE["ink_elevated"] if dark else VEYRA_PALETTE["cream"]
    fg = VEYRA_PALETTE["cream"] if dark else VEYRA_PALETTE["ink"]
    muted = "#B0AEA5" if dark else VEYRA_PALETTE["muted"]
    grid = "rgba(250, 249, 245, 0.08)" if dark else VEYRA_PALETTE["border"]

    return {
        "title": {
            "text": title,
            "font": {"family": FONT_SANS, "size": 16, "color": fg},
            "x": 0.0,
            "xanchor": "left",
        }
        if title
        else None,
        "font": {"family": FONT_SANS, "size": 12, "color": muted},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": bg,
        "height": height,
        "margin": margin or {"l": 48, "r": 20, "t": 44 if title else 24, "b": 42},
        "hovermode": "x unified",
        "hoverlabel": {
            "bgcolor": VEYRA_PALETTE["ink"],
            "bordercolor": VEYRA_PALETTE["clay"],
            "font": {"family": FONT_MONO, "size": 12, "color": VEYRA_PALETTE["cream"]},
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "font": {"family": FONT_MONO, "size": 11, "color": muted},
            "bgcolor": "rgba(0,0,0,0)",
        },
        "xaxis": {
            "gridcolor": grid,
            "linecolor": grid,
            "zeroline": False,
            "tickfont": {"family": FONT_MONO, "size": 11, "color": muted},
        },
        "yaxis": {
            "gridcolor": grid,
            "linecolor": grid,
            "zeroline": False,
            "tickfont": {"family": FONT_MONO, "size": 11, "color": muted},
        },
    }


def plot_price_history(
    df: pd.DataFrame,
    ticker: str,
    show_ma: bool = True,
    interactive: bool = False,
    show_volume: bool = True,
) -> Any:
    """
    Plot historical closing prices with moving averages and optional volume.

    Returns a Plotly figure when interactive=True, otherwise a Matplotlib Figure.
    """
    if interactive:
        has_volume = show_volume and "Volume" in df.columns
        if has_volume:
            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.06,
                row_heights=[0.74, 0.26],
            )
        else:
            fig = go.Figure()

        close_trace = go.Scatter(
            x=df["Date"],
            y=df["Close"],
            mode="lines",
            name=f"{ticker} Close",
            line={"color": VEYRA_PALETTE["clay"], "width": 2.2},
            fill="tozeroy",
            fillcolor="rgba(217, 119, 87, 0.10)",
            hovertemplate="$%{y:,.2f}<extra>Close</extra>",
        )

        if has_volume:
            fig.add_trace(close_trace, row=1, col=1)
        else:
            fig.add_trace(close_trace)

        if show_ma:
            if "ma_5" in df.columns:
                ma5_trace = go.Scatter(
                    x=df["Date"],
                    y=df["ma_5"],
                    mode="lines",
                    name="5d MA",
                    line={"color": VEYRA_PALETTE["sand"], "width": 1.35, "dash": "dot"},
                    hovertemplate="$%{y:,.2f}<extra>5d MA</extra>",
                )
                fig.add_trace(ma5_trace, row=1, col=1) if has_volume else fig.add_trace(ma5_trace)

            if "ma_20" in df.columns:
                ma20_trace = go.Scatter(
                    x=df["Date"],
                    y=df["ma_20"],
                    mode="lines",
                    name="20d MA",
                    line={"color": VEYRA_PALETTE["steel"], "width": 1.5, "dash": "dash"},
                    hovertemplate="$%{y:,.2f}<extra>20d MA</extra>",
                )
                fig.add_trace(ma20_trace, row=1, col=1) if has_volume else fig.add_trace(ma20_trace)

        if has_volume:
            bar_colors = [
                "rgba(120, 140, 93, 0.55)"
                if (i == 0 or df["Close"].iloc[i] >= df["Close"].iloc[i - 1])
                else "rgba(180, 85, 58, 0.50)"
                for i in range(len(df))
            ]
            fig.add_trace(
                go.Bar(
                    x=df["Date"],
                    y=df["Volume"],
                    name="Volume",
                    marker_color=bar_colors,
                    showlegend=False,
                    hovertemplate="%{y:,.0f}<extra>Volume</extra>",
                ),
                row=2,
                col=1,
            )

        layout = _base_plotly_layout(height=490 if has_volume else 420)
        fig.update_layout(**layout)

        rangeselector = {
            "buttons": [
                {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
                {"count": 3, "label": "3M", "step": "month", "stepmode": "backward"},
                {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
                {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
                {"step": "all", "label": "ALL"},
            ],
            "bgcolor": VEYRA_PALETTE["oat"],
            "activecolor": VEYRA_PALETTE["ink"],
            "bordercolor": VEYRA_PALETTE["border"],
            "borderwidth": 1,
            "font": {"family": FONT_MONO, "size": 11, "color": VEYRA_PALETTE["ink"]},
            "y": 1.09,
        }

        if has_volume:
            fig.update_xaxes(
                rangeselector=rangeselector,
                gridcolor=VEYRA_PALETTE["border"],
                row=1,
                col=1,
            )
            fig.update_xaxes(
                gridcolor=VEYRA_PALETTE["border"],
                tickfont={"family": FONT_MONO, "size": 11, "color": VEYRA_PALETTE["muted"]},
                row=2,
                col=1,
            )
            fig.update_yaxes(
                title_text="Price ($)",
                tickprefix="$",
                gridcolor=VEYRA_PALETTE["border"],
                tickfont={"family": FONT_MONO, "size": 11, "color": VEYRA_PALETTE["muted"]},
                row=1,
                col=1,
            )
            fig.update_yaxes(
                title_text="Vol",
                gridcolor=VEYRA_PALETTE["border"],
                tickfont={"family": FONT_MONO, "size": 10, "color": VEYRA_PALETTE["muted"]},
                row=2,
                col=1,
            )
        else:
            fig.update_xaxes(rangeselector=rangeselector)
            fig.update_yaxes(title_text="Price ($)", tickprefix="$")

        return fig

    # Matplotlib static chart (used for PDF report embedding and legacy callers)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    fig.patch.set_facecolor(VEYRA_PALETTE["cream"])
    ax.set_facecolor(VEYRA_PALETTE["cream"])

    ax.plot(
        df["Date"],
        df["Close"],
        label=f"{ticker} Close",
        color=VEYRA_PALETTE["clay"],
        linewidth=2.0,
    )
    ax.fill_between(
        df["Date"],
        df["Close"],
        df["Close"].min(),
        color=VEYRA_PALETTE["clay"],
        alpha=0.08,
    )

    if show_ma:
        if "ma_5" in df.columns:
            ax.plot(
                df["Date"],
                df["ma_5"],
                label="5-Day MA",
                color=VEYRA_PALETTE["sand"],
                linestyle=":",
                linewidth=1.3,
            )
        if "ma_20" in df.columns:
            ax.plot(
                df["Date"],
                df["ma_20"],
                label="20-Day MA",
                color=VEYRA_PALETTE["steel"],
                linestyle="--",
                linewidth=1.4,
            )

    ax.set_xlabel("Date", fontsize=10, color=VEYRA_PALETTE["body"])
    ax.set_ylabel("Price ($)", fontsize=10, color=VEYRA_PALETTE["body"])
    ax.set_title(
        f"{ticker} Historical Price & Moving Averages",
        fontsize=13,
        fontweight="bold",
        color=VEYRA_PALETTE["ink"],
        loc="left",
        pad=12,
    )
    ax.legend(frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.45)
    plt.xticks(rotation=30)
    plt.tight_layout()
    return fig


def plot_benchmark_comparison(
    df_primary: pd.DataFrame,
    ticker_primary: str,
    df_bench: pd.DataFrame,
    ticker_bench: str,
) -> go.Figure:
    """Plot normalized percentage return comparison between primary ticker and benchmark."""
    merged = pd.merge(
        df_primary[["Date", "Close"]].rename(columns={"Close": "primary"}),
        df_bench[["Date", "Close"]].rename(columns={"Close": "bench"}),
        on="Date",
        how="inner",
    )

    fig = go.Figure()
    if merged.empty:
        fig.update_layout(**_base_plotly_layout(title="No overlapping trading dates", height=320))
        return fig

    primary_ret = (merged["primary"] / merged["primary"].iloc[0] - 1.0) * 100.0
    bench_ret = (merged["bench"] / merged["bench"].iloc[0] - 1.0) * 100.0

    fig.add_trace(
        go.Scatter(
            x=merged["Date"],
            y=primary_ret,
            mode="lines",
            name=ticker_primary,
            line={"color": VEYRA_PALETTE["clay"], "width": 2.2},
            hovertemplate="%{y:+.2f}%<extra>" + ticker_primary + "</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=merged["Date"],
            y=bench_ret,
            mode="lines",
            name=ticker_bench,
            line={"color": VEYRA_PALETTE["steel"], "width": 1.8, "dash": "dash"},
            hovertemplate="%{y:+.2f}%<extra>" + ticker_bench + "</extra>",
        )
    )
    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color=VEYRA_PALETTE["muted"])

    layout = _base_plotly_layout(height=340)
    fig.update_layout(**layout)
    fig.update_yaxes(title_text="Cumulative Return (%)", ticksuffix="%")
    return fig


def plot_rsi_volatility(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Interactive 2-panel chart showing 14-day RSI momentum and 10-day rolling volatility."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.55, 0.45],
    )

    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["rsi_14"],
            mode="lines",
            name="RSI (14d)",
            line={"color": VEYRA_PALETTE["clay"], "width": 1.9},
            hovertemplate="%{y:.1f}<extra>RSI-14</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=70,
        line_dash="dash",
        line_width=1,
        line_color=VEYRA_PALETTE["rust"],
        annotation_text="Overbought (70)",
        annotation_font={"family": FONT_MONO, "size": 10, "color": VEYRA_PALETTE["rust"]},
        row=1,
        col=1,
    )
    fig.add_hline(
        y=30,
        line_dash="dash",
        line_width=1,
        line_color=VEYRA_PALETTE["sage"],
        annotation_text="Oversold (30)",
        annotation_font={"family": FONT_MONO, "size": 10, "color": VEYRA_PALETTE["sage"]},
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["volatility_10"] * 100.0,
            mode="lines",
            name="10d Volatility (%)",
            line={"color": VEYRA_PALETTE["steel"], "width": 1.7},
            fill="tozeroy",
            fillcolor="rgba(106, 155, 204, 0.14)",
            hovertemplate="%{y:.2f}%<extra>10d Volatility</extra>",
        ),
        row=2,
        col=1,
    )

    layout = _base_plotly_layout(height=400)
    fig.update_layout(**layout)
    fig.update_yaxes(title_text="RSI", range=[0, 100], gridcolor=VEYRA_PALETTE["border"], row=1, col=1)
    fig.update_yaxes(title_text="Vol (%)", ticksuffix="%", gridcolor=VEYRA_PALETTE["border"], row=2, col=1)
    fig.update_xaxes(gridcolor=VEYRA_PALETTE["border"], row=1, col=1)
    fig.update_xaxes(gridcolor=VEYRA_PALETTE["border"], row=2, col=1)
    return fig


def plot_confidence_gauge(confidence: Dict[str, float], trend: str) -> go.Figure:
    """Veyra dark-surface semi-circular conviction gauge."""
    top_prob = max(confidence.values()) * 100.0 if confidence else 0.0
    bar_color = {
        "UP": VEYRA_PALETTE["sage"],
        "DOWN": VEYRA_PALETTE["clay"],
        "FLAT": VEYRA_PALETTE["steel"],
    }.get(trend, VEYRA_PALETTE["clay"])

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=top_prob,
            number={
                "suffix": "%",
                "valueformat": ".1f",
                "font": {"family": FONT_SANS, "size": 40, "color": VEYRA_PALETTE["cream"]},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#5E5D59",
                    "tickfont": {"family": FONT_MONO, "size": 10, "color": "#B0AEA5"},
                },
                "bar": {"color": bar_color, "thickness": 0.32},
                "bgcolor": "#262522",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": "rgba(217, 119, 87, 0.16)"},
                    {"range": [40, 60], "color": "rgba(212, 162, 127, 0.18)"},
                    {"range": [60, 100], "color": "rgba(120, 140, 93, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": VEYRA_PALETTE["cream"], "width": 2},
                    "thickness": 0.75,
                    "value": top_prob,
                },
            },
        )
    )

    fig.update_layout(
        paper_bgcolor=VEYRA_PALETTE["ink"],
        plot_bgcolor=VEYRA_PALETTE["ink"],
        height=240,
        margin={"l": 24, "r": 24, "t": 26, "b": 16},
        font={"family": FONT_SANS, "color": VEYRA_PALETTE["cream"]},
    )
    return fig


def plot_confidence_bars_interactive(
    confidence: Dict[str, float],
    dark: bool = True,
) -> go.Figure:
    """Interactive horizontal probability breakdown for UP / FLAT / DOWN classes."""
    order = ["UP", "FLAT", "DOWN"]
    labels = [k for k in order if k in confidence]
    values = [confidence[k] * 100.0 for k in labels]
    color_map = {
        "UP": VEYRA_PALETTE["sage"],
        "FLAT": VEYRA_PALETTE["steel"],
        "DOWN": VEYRA_PALETTE["clay"],
    }
    colors = [color_map.get(k, VEYRA_PALETTE["muted"]) for k in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont={
                "family": FONT_MONO,
                "size": 12,
                "color": VEYRA_PALETTE["cream"] if dark else VEYRA_PALETTE["ink"],
            },
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )

    layout = _base_plotly_layout(
        height=210,
        dark=dark,
        margin={"l": 54, "r": 54, "t": 12, "b": 28},
    )
    fig.update_layout(**layout)
    fig.update_xaxes(range=[0, 108], ticksuffix="%", showgrid=True)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def plot_confusion_matrix_interactive(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    normalize: bool = False,
) -> go.Figure:
    """Interactive Veyra-themed confusion matrix heatmap."""
    if class_names is None:
        class_names = ["DOWN", "FLAT", "UP"]

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        display_cm = np.divide(
            cm.astype(float),
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0,
        )
        text = [[f"{val:.1%}" for val in row] for row in display_cm]
        hover = "True %{y} · Pred %{x}: %{z:.1%}<extra></extra>"
    else:
        display_cm = cm
        text = [[f"{int(val)}" for val in row] for row in display_cm]
        hover = "True %{y} · Pred %{x}: %{z}<extra></extra>"

    colorscale = [
        [0.0, VEYRA_PALETTE["cream"]],
        [0.45, "#EAD8C8"],
        [0.8, VEYRA_PALETTE["clay"]],
        [1.0, VEYRA_PALETTE["ink"]],
    ]

    fig = go.Figure(
        go.Heatmap(
            z=display_cm,
            x=class_names,
            y=class_names,
            text=text,
            texttemplate="%{text}",
            textfont={"family": FONT_MONO, "size": 13},
            colorscale=colorscale,
            showscale=True,
            hovertemplate=hover,
        )
    )

    layout = _base_plotly_layout(height=360, margin={"l": 64, "r": 24, "t": 20, "b": 52})
    fig.update_layout(**layout)
    fig.update_xaxes(title_text="Predicted Label", side="bottom", showgrid=False)
    fig.update_yaxes(title_text="Actual Label", autorange="reversed", showgrid=False)
    return fig


def plot_metrics_summary_interactive(metrics: Dict[str, Any]) -> go.Figure:
    """Interactive grouped bar chart for Precision, Recall, and F1-Score by class."""
    classes = ["DOWN", "FLAT", "UP"]
    precision = [metrics["precision"][c] * 100.0 for c in classes]
    recall = [metrics["recall"][c] * 100.0 for c in classes]
    f1 = [metrics["f1_score"][c] * 100.0 for c in classes]

    fig = go.Figure()
    for name, vals, color in [
        ("Precision", precision, VEYRA_PALETTE["steel"]),
        ("Recall", recall, VEYRA_PALETTE["sage"]),
        ("F1-Score", f1, VEYRA_PALETTE["clay"]),
    ]:
        fig.add_trace(
            go.Bar(
                name=name,
                x=classes,
                y=vals,
                marker_color=color,
                text=[f"{v:.0f}%" for v in vals],
                textposition="outside",
                textfont={"family": FONT_MONO, "size": 11, "color": VEYRA_PALETTE["body"]},
                hovertemplate="%{x} " + name + ": %{y:.1f}%<extra></extra>",
            )
        )

    layout = _base_plotly_layout(height=360, margin={"l": 48, "r": 20, "t": 36, "b": 42})
    fig.update_layout(**layout, barmode="group", bargap=0.26, bargroupgap=0.08)
    fig.update_yaxes(range=[0, 112], ticksuffix="%", title_text="Score")
    return fig


def plot_feature_importance_interactive(
    model: Any,
    feature_names: List[str],
    top_n: int = 12,
) -> go.Figure:
    """Interactive horizontal bar chart of top model feature importances."""
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Model does not have feature_importances_ attribute.")

    importance_df = (
        pd.DataFrame(
            {
                "feature": [format_feature_name(f) for f in feature_names],
                "importance": model.feature_importances_ * 100.0,
            }
        )
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    n = len(importance_df)
    bar_colors = [
        VEYRA_PALETTE["clay"] if i < 3 else (VEYRA_PALETTE["sand"] if i < 7 else "#B0AEA5")
        for i in range(n)
    ]

    fig = go.Figure(
        go.Bar(
            x=importance_df["importance"],
            y=importance_df["feature"],
            orientation="h",
            marker_color=bar_colors,
            text=[f"{v:.1f}%" for v in importance_df["importance"]],
            textposition="outside",
            textfont={"family": FONT_MONO, "size": 11, "color": VEYRA_PALETTE["body"]},
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )

    layout = _base_plotly_layout(
        height=max(340, n * 30 + 60),
        margin={"l": 165, "r": 54, "t": 20, "b": 38},
    )
    fig.update_layout(**layout)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(
        title_text="Relative Importance (%)",
        ticksuffix="%",
        range=[0, max(importance_df["importance"].max() * 1.18, 10.0)],
    )
    return fig


def plot_backtest_history_interactive(
    df: pd.DataFrame,
    test_index: List[Any],
    y_test: List[int],
    y_pred: List[int],
    ticker: str,
) -> go.Figure:
    """Plot holdout price trajectory overlaid with correct vs. missed trend predictions."""
    valid_idx = [idx for idx in test_index if idx in df.index]
    fig = go.Figure()
    if not valid_idx:
        fig.update_layout(**_base_plotly_layout(title="Holdout index unavailable", height=320))
        return fig

    sub = df.loc[valid_idx].copy()
    sub["actual"] = y_test[: len(sub)]
    sub["pred"] = y_pred[: len(sub)]
    sub["correct"] = sub["actual"] == sub["pred"]

    fig.add_trace(
        go.Scatter(
            x=sub["Date"],
            y=sub["Close"],
            mode="lines",
            name=f"{ticker} Holdout Close",
            line={"color": VEYRA_PALETTE["ink"], "width": 1.6},
            hovertemplate="$%{y:,.2f}<extra>Close</extra>",
        )
    )

    hits = sub[sub["correct"]]
    misses = sub[~sub["correct"]]

    fig.add_trace(
        go.Scatter(
            x=hits["Date"],
            y=hits["Close"],
            mode="markers",
            name="Correct Signal",
            marker={"color": VEYRA_PALETTE["sage"], "size": 6, "symbol": "circle"},
            hovertemplate="$%{y:,.2f}<extra>Correct</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=misses["Date"],
            y=misses["Close"],
            mode="markers",
            name="Missed Signal",
            marker={"color": VEYRA_PALETTE["rust"], "size": 6, "symbol": "x"},
            hovertemplate="$%{y:,.2f}<extra>Missed</extra>",
        )
    )

    layout = _base_plotly_layout(height=360)
    fig.update_layout(**layout)
    fig.update_yaxes(title_text="Price ($)", tickprefix="$")
    return fig


# ---------------------------------------------------------------------------
# Matplotlib figures (used for PDF report embedding & backwards compatibility)
# ---------------------------------------------------------------------------


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    normalize: bool = False,
) -> Figure:
    """Plot Veyra-styled confusion matrix heatmap using Matplotlib/Seaborn."""
    if class_names is None:
        class_names = ["DOWN", "FLAT", "UP"]

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot = np.divide(
            cm.astype(float),
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0,
        )
        fmt = ".1%"
        title = "Normalized Confusion Matrix"
    else:
        cm_plot = cm
        fmt = "d"
        title = "Confusion Matrix"

    cmap = LinearSegmentedColormap.from_list(
        "veyra_clay",
        [VEYRA_PALETTE["cream"], "#EAD8C8", VEYRA_PALETTE["clay"], VEYRA_PALETTE["ink"]],
    )

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    fig.patch.set_facecolor(VEYRA_PALETTE["cream"])
    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.8,
        linecolor=VEYRA_PALETTE["border"],
        cbar_kws={"label": "Proportion" if normalize else "Count"},
    )
    ax.set_ylabel("Actual Label", fontsize=10)
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold", color=VEYRA_PALETTE["ink"], pad=12)
    plt.tight_layout()
    return fig


def plot_feature_importance(
    model: Any,
    feature_names: List[str],
    top_n: int = 15,
) -> Figure:
    """Plot Veyra-styled horizontal feature importance chart using Matplotlib."""
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Model does not have feature_importances_ attribute.")

    importance_df = (
        pd.DataFrame(
            {
                "feature": [format_feature_name(f) for f in feature_names],
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    fig.patch.set_facecolor(VEYRA_PALETTE["cream"])
    ax.set_facecolor(VEYRA_PALETTE["cream"])

    bar_colors = [
        VEYRA_PALETTE["clay"] if i < 3 else (VEYRA_PALETTE["sand"] if i < 7 else "#B0AEA5")
        for i in range(len(importance_df))
    ]
    ax.barh(importance_df["feature"], importance_df["importance"], color=bar_colors)
    ax.set_xlabel("Importance Score", fontsize=10)
    ax.set_title(
        f"Top {min(top_n, len(importance_df))} Model Features",
        fontsize=13,
        fontweight="bold",
        color=VEYRA_PALETTE["ink"],
        loc="left",
        pad=12,
    )
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    plt.tight_layout()
    return fig


def plot_confidence_bars(confidence: Dict[str, float]) -> Figure:
    """Plot prediction confidence as a Veyra-styled Matplotlib bar chart."""
    trends = list(confidence.keys())
    probs = list(confidence.values())
    color_map = {
        "UP": VEYRA_PALETTE["sage"],
        "FLAT": VEYRA_PALETTE["steel"],
        "DOWN": VEYRA_PALETTE["clay"],
    }
    colors = [color_map.get(t, VEYRA_PALETTE["muted"]) for t in trends]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    fig.patch.set_facecolor(VEYRA_PALETTE["cream"])
    ax.set_facecolor(VEYRA_PALETTE["cream"])

    bars = ax.bar(trends, probs, color=colors, width=0.52)
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.02,
            f"{height:.1%}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=VEYRA_PALETTE["ink"],
        )

    ax.set_ylabel("Probability", fontsize=10)
    ax.set_title("Prediction Confidence", fontsize=13, fontweight="bold", loc="left")
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    plt.tight_layout()
    return fig


def plot_prediction_history(
    df: pd.DataFrame,
    predictions: pd.Series,
    actuals: Optional[pd.Series] = None,
) -> Figure:
    """Plot predicted vs actual trends over time (Matplotlib)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)
    fig.patch.set_facecolor(VEYRA_PALETTE["cream"])

    ax1.set_facecolor(VEYRA_PALETTE["cream"])
    ax1.plot(df["Date"], df["Close"], label="Close Price", color=VEYRA_PALETTE["clay"], linewidth=1.6)
    ax1.set_ylabel("Price ($)", fontsize=10)
    ax1.set_title("Price & Trend Predictions", fontsize=13, fontweight="bold", loc="left")
    ax1.legend(frameon=False)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_facecolor(VEYRA_PALETTE["cream"])
    pred_numeric = predictions.map({"UP": 1, "FLAT": 0, "DOWN": -1})
    ax2.plot(
        df["Date"],
        pred_numeric,
        label="Predicted",
        color=VEYRA_PALETTE["ink"],
        marker="o",
        markersize=3,
    )
    if actuals is not None:
        actual_numeric = actuals.map({"UP": 1, "FLAT": 0, "DOWN": -1})
        ax2.plot(
            df["Date"],
            actual_numeric,
            label="Actual",
            color=VEYRA_PALETTE["steel"],
            linestyle="--",
            alpha=0.75,
        )

    ax2.set_ylabel("Trend", fontsize=10)
    ax2.set_yticks([-1, 0, 1])
    ax2.set_yticklabels(["DOWN", "FLAT", "UP"])
    ax2.legend(frameon=False)
    ax2.grid(True, linestyle="--", alpha=0.4)
    plt.xticks(rotation=30)
    plt.tight_layout()
    return fig


def plot_metrics_summary(metrics: Dict[str, Any]) -> Figure:
    """Plot summary of Precision, Recall, and F1 per class (Matplotlib)."""
    classes = ["DOWN", "FLAT", "UP"]
    precision = [metrics["precision"][c] for c in classes]
    recall = [metrics["recall"][c] for c in classes]
    f1 = [metrics["f1_score"][c] for c in classes]

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(VEYRA_PALETTE["cream"])
    ax.set_facecolor(VEYRA_PALETTE["cream"])

    bars1 = ax.bar(x - width, precision, width, label="Precision", color=VEYRA_PALETTE["steel"])
    bars2 = ax.bar(x, recall, width, label="Recall", color=VEYRA_PALETTE["sage"])
    bars3 = ax.bar(x + width, f1, width, label="F1-Score", color=VEYRA_PALETTE["clay"])

    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("Per-Class Performance Metrics", fontsize=13, fontweight="bold", loc="left")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.legend(frameon=False)
    ax.set_ylim(0, 1.08)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.02,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    plt.tight_layout()
    return fig


def plot_volume_analysis(df: pd.DataFrame) -> Figure:
    """Plot trading volume bar chart (Matplotlib)."""
    fig, ax = plt.subplots(figsize=(11, 3.8))
    fig.patch.set_facecolor(VEYRA_PALETTE["cream"])
    ax.set_facecolor(VEYRA_PALETTE["cream"])

    colors = [
        VEYRA_PALETTE["sage"]
        if (i == 0 or df["Close"].iloc[i] >= df["Close"].iloc[i - 1])
        else VEYRA_PALETTE["rust"]
        for i in range(len(df))
    ]
    ax.bar(df["Date"], df["Volume"], color=colors, alpha=0.75)
    ax.set_ylabel("Volume", fontsize=10)
    ax.set_title("Trading Volume", fontsize=13, fontweight="bold", loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    plt.xticks(rotation=30)
    plt.tight_layout()
    return fig
