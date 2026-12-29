"""
PriceVision - Equity Trend Intelligence
Streamlit Web Application redesigned with a warm editorial analytics aesthetic.
"""

import os
import sys
import tempfile
from datetime import datetime, timedelta
from html import escape
from typing import Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Ensure repository root is importable when run via `streamlit run app/streamlit_app.py`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.theme import (
    VEYRA_CSS,
    compact_html,
    render_brand_bar,
    render_corner_disclaimer,
    render_empty_state,
    render_hero,
    render_kpi_cards,
    render_section_header,
)
from src.data_loader import load_stock_data, validate_date_range
from src.features import add_technical_indicators, prepare_dataset
from src.model import train_and_evaluate_pipeline, save_model
from src.predict import get_prediction_confidence_level, predict_with_context
from src.report import generate_pdf_report
from src.utils import (
    calculate_data_quality_score,
    format_compact_number,
    format_currency,
    format_percentage,
    get_model_path,
    get_trend_color,
    get_trend_emoji,
    validate_ticker,
)
from src.visualize import (
    VEYRA_PALETTE,
    plot_backtest_history_interactive,
    plot_benchmark_comparison,
    plot_confidence_bars_interactive,
    plot_confidence_gauge,
    plot_confusion_matrix,
    plot_confusion_matrix_interactive,
    plot_feature_importance,
    plot_feature_importance_interactive,
    plot_metrics_summary_interactive,
    plot_price_history,
    plot_rsi_volatility,
)

st.set_page_config(
    page_title="PriceVision · Equity Trend Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(VEYRA_CSS, unsafe_allow_html=True)

PLOTLY_CONFIG = {
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

POPULAR_TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "SPY"]
BENCHMARK_OPTIONS = ["None", "SPY", "QQQ", "DIA", "IWM"]


@st.cache_data(ttl=900, show_spinner=False)
def cached_load_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Cache Yahoo Finance OHLCV responses for 15 minutes to keep interactions snappy."""
    return load_stock_data(ticker, start, end)


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults = {
        "model_trained": False,
        "prediction_made": False,
        "current_ticker": None,
        "benchmark_ticker": None,
        "metrics": None,
        "prediction": None,
        "model": None,
        "model_type": None,
        "feature_names": None,
        "df": None,
        "df_features": None,
        "df_benchmark": None,
        "train_start": None,
        "train_end": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _run_training_and_prediction(
    ticker_input: str,
    benchmark_choice: str,
    start_str: str,
    end_str: str,
    model_type: str,
    n_estimators: int,
    test_size: float,
) -> None:
    """Download data, engineer features, train classifier, and score next trading day."""
    ticker = validate_ticker(ticker_input)
    validate_date_range(start_str, end_str)

    with st.status(f"Running PriceVision pipeline for {ticker}...", expanded=True) as status:
        st.write(f"Fetching OHLCV history ({start_str} to {end_str})...")
        df = cached_load_stock_data(ticker, start_str, end_str)

        df_bench = None
        bench_ticker = None
        if benchmark_choice and benchmark_choice != "None" and benchmark_choice != ticker:
            try:
                st.write(f"Fetching benchmark series ({benchmark_choice})...")
                df_bench = cached_load_stock_data(benchmark_choice, start_str, end_str)
                bench_ticker = benchmark_choice
            except Exception:
                df_bench = None
                bench_ticker = None

        st.write("Engineering 19 technical indicators and trend labels...")
        df_features = add_technical_indicators(df)
        X, y = prepare_dataset(df)

        st.write(f"Training {model_type} on chronological split...")
        model_type_key = (
            "random_forest" if model_type == "Random Forest" else "gradient_boosting"
        )
        model, metrics = train_and_evaluate_pipeline(
            X,
            y,
            test_size=test_size,
            model_type=model_type_key,
            n_estimators=n_estimators,
        )

        model_path = get_model_path(
            ticker,
            models_dir=os.environ.get("PRICEVISION_MODELS_DIR", "models"),
        )
        save_model(model, model_path, X.columns.tolist())

        st.write("Scoring next-trading-day directional probabilities...")
        prediction = predict_with_context(model, df_features, X.columns.tolist())

        st.session_state.current_ticker = ticker
        st.session_state.benchmark_ticker = bench_ticker
        st.session_state.df = df
        st.session_state.df_features = df_features
        st.session_state.df_benchmark = df_bench
        st.session_state.feature_names = X.columns.tolist()
        st.session_state.model = model
        st.session_state.metrics = metrics
        st.session_state.model_type = model_type
        st.session_state.model_trained = True
        st.session_state.prediction = prediction
        st.session_state.prediction_made = True
        st.session_state.train_start = start_str
        st.session_state.train_end = end_str

        status.update(
            label=f"{ticker} ready · Holdout accuracy {metrics['accuracy']:.1%} · Signal: {prediction['trend']}",
            state="complete",
            expanded=False,
        )


def _refresh_prediction_only() -> None:
    """Re-fetch recent market data and refresh next-trading-day prediction with the trained model."""
    ticker = st.session_state.current_ticker
    with st.spinner(f"Refreshing latest market signal for {ticker}..."):
        recent_start = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        recent_end = datetime.now().strftime("%Y-%m-%d")
        df_recent = cached_load_stock_data(ticker, recent_start, recent_end)
        df_with_features = add_technical_indicators(df_recent)
        prediction = predict_with_context(
            st.session_state.model,
            df_with_features,
            st.session_state.feature_names,
        )
        st.session_state.prediction = prediction
        st.session_state.prediction_made = True


def _build_pdf_bytes() -> bytes:
    """Generate a Veyra-styled PDF executive brief with embedded high-DPI charts."""
    temp_paths: Dict[str, str] = {}
    pdf_path: Optional[str] = None

    try:
        df_feat = st.session_state.df_features
        ticker = st.session_state.current_ticker
        metrics = st.session_state.metrics
        model = st.session_state.model
        feature_names = st.session_state.feature_names

        # Render high-DPI Veyra Matplotlib charts to temporary PNGs
        chart_specs = [
            (
                "Historical Price & Moving Averages",
                plot_price_history(df_feat, ticker, show_ma=True, interactive=False),
            ),
            (
                "Holdout Confusion Matrix",
                plot_confusion_matrix(metrics["confusion_matrix"]),
            ),
            (
                "Top Model Feature Importances",
                plot_feature_importance(model, feature_names, top_n=12),
            ),
        ]

        for label, fig in chart_specs:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_img:
                fig.savefig(tmp_img.name, dpi=180, bbox_inches="tight", facecolor=VEYRA_PALETTE["cream"])
                temp_paths[label] = tmp_img.name
            plt.close(fig)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_pdf:
            pdf_path = tmp_pdf.name

        generate_pdf_report(
            ticker=ticker,
            start_date=st.session_state.train_start or "",
            end_date=st.session_state.train_end or "",
            metrics=metrics,
            prediction=st.session_state.prediction,
            output_path=pdf_path,
            chart_paths=temp_paths,
            model_type=st.session_state.model_type or "Random Forest",
        )

        with open(pdf_path, "rb") as f:
            return f.read()

    finally:
        for path in temp_paths.values():
            if os.path.exists(path):
                os.unlink(path)
        if pdf_path and os.path.exists(pdf_path):
            os.unlink(pdf_path)


def _render_overview_tab() -> None:
    """Render Tab 01: Market Overview, Price & Volume, Benchmark, RSI/Volatility, and Data Explorer."""
    if st.session_state.df is None or st.session_state.df_features is None:
        st.markdown(
            render_empty_state(
                "01",
                "Configure a ticker to begin market analysis",
                "Enter any equity symbol in the left workspace panel and click Run Full Analysis to load historical OHLCV data, compute technical indicators, and train your trend classifier.",
            ),
            unsafe_allow_html=True,
        )
        return

    df = st.session_state.df
    df_feat = st.session_state.df_features
    ticker = st.session_state.current_ticker

    latest_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else latest_close
    day_change = (latest_close - prev_close) / prev_close if prev_close else 0.0
    period_return = (latest_close - float(df["Close"].iloc[0])) / float(df["Close"].iloc[0])
    latest_rsi = float(df_feat["rsi_14"].iloc[-1]) if "rsi_14" in df_feat.columns else 50.0
    avg_vol = float(df["Volume"].mean())
    quality_score = calculate_data_quality_score(df)

    rsi_label = (
        "Overbought (>70)" if latest_rsi >= 70 else ("Oversold (<30)" if latest_rsi <= 30 else "Neutral momentum")
    )
    rsi_color = (
        VEYRA_PALETTE["rust"] if latest_rsi >= 70 else (VEYRA_PALETTE["sage"] if latest_rsi <= 30 else VEYRA_PALETTE["muted"])
    )

    st.markdown(
        render_section_header(
            "01",
            f"MARKET OVERVIEW · {ticker}",
            f"{ticker} Price Structure & Momentum",
            f"{len(df):,} trading sessions analyzed · Data quality score {quality_score:.0%}",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        render_kpi_cards(
            [
                {
                    "label": "Latest Close",
                    "value": format_currency(latest_close),
                    "sub": f"{format_percentage(day_change, signed=True)} vs prior session",
                    "sub_color": VEYRA_PALETTE["sage"] if day_change >= 0 else VEYRA_PALETTE["rust"],
                },
                {
                    "label": "Period Return",
                    "value": format_percentage(period_return, signed=True),
                    "sub": f"{df['Date'].iloc[0].strftime('%b %Y')} – {df['Date'].iloc[-1].strftime('%b %Y')}",
                    "sub_color": VEYRA_PALETTE["sage"] if period_return >= 0 else VEYRA_PALETTE["rust"],
                },
                {
                    "label": "14-Day RSI",
                    "value": f"{latest_rsi:.1f}",
                    "sub": rsi_label,
                    "sub_color": rsi_color,
                },
                {
                    "label": "Avg Daily Volume",
                    "value": format_compact_number(avg_vol),
                    "sub": f"Latest: {format_compact_number(float(df['Volume'].iloc[-1]))}",
                    "sub_color": VEYRA_PALETTE["muted"],
                },
            ]
        ),
        unsafe_allow_html=True,
    )

    # Interactive Price & Volume Chart
    st.markdown('<div class="pv-chart-label">Interactive Price, Moving Averages & Volume</div>', unsafe_allow_html=True)
    fig_price = plot_price_history(df_feat, ticker, show_ma=True, interactive=True, show_volume=True)
    st.plotly_chart(fig_price, use_container_width=True, config=PLOTLY_CONFIG)

    # Optional Benchmark Comparison + RSI/Volatility side by side or stacked
    if st.session_state.df_benchmark is not None and st.session_state.benchmark_ticker:
        col_left, col_right = st.columns(2, gap="large")
        with col_left:
            st.markdown(
                f'<div class="pv-chart-label">Normalized Return · {escape(ticker)} vs {escape(st.session_state.benchmark_ticker)}</div>',
                unsafe_allow_html=True,
            )
            fig_bench = plot_benchmark_comparison(
                df, ticker, st.session_state.df_benchmark, st.session_state.benchmark_ticker
            )
            st.plotly_chart(fig_bench, use_container_width=True, config=PLOTLY_CONFIG)
        with col_right:
            st.markdown('<div class="pv-chart-label">Momentum (RSI-14) & 10-Day Volatility</div>', unsafe_allow_html=True)
            fig_rsi = plot_rsi_volatility(df_feat, ticker)
            st.plotly_chart(fig_rsi, use_container_width=True, config=PLOTLY_CONFIG)
    else:
        st.markdown('<div class="pv-chart-label">Momentum (RSI-14) & 10-Day Volatility</div>', unsafe_allow_html=True)
        fig_rsi = plot_rsi_volatility(df_feat, ticker)
        st.plotly_chart(fig_rsi, use_container_width=True, config=PLOTLY_CONFIG)

    # Searchable / Exportable Raw Data Explorer
    with st.expander("Inspect & Export Historical OHLCV Data"):
        filter_col1, filter_col2 = st.columns([2, 1])
        with filter_col1:
            rows_to_show = st.slider("Recent trading sessions to display", 10, min(250, len(df)), min(30, len(df)))
        with filter_col2:
            csv_data = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Export {ticker} CSV",
                data=csv_data,
                file_name=f"{ticker}_historical_ohlcv.csv",
                mime="text/csv",
                use_container_width=True,
            )

        display_df = df.tail(rows_to_show).sort_values("Date", ascending=False).copy()
        display_df["Date"] = display_df["Date"].dt.strftime("%Y-%m-%d")
        st.dataframe(display_df, use_container_width=True, hide_index=True)


def _render_prediction_tab() -> None:
    """Render Tab 02: Veyra Dark Intelligence Panel for Next-Trading-Day Signal."""
    if not st.session_state.prediction_made or not st.session_state.prediction:
        st.markdown(
            render_empty_state(
                "02",
                "No active directional signal yet",
                "Run the model pipeline from the sidebar to generate a next-trading-day trend forecast with class probabilities and technical regime context.",
            ),
            unsafe_allow_html=True,
        )
        return

    pred = st.session_state.prediction
    ticker = st.session_state.current_ticker
    trend = pred["trend"]
    confidence = pred["confidence"]
    conviction = get_prediction_confidence_level(confidence)
    trend_color = get_trend_color(trend)
    trend_glyph = get_trend_emoji(trend)
    top_prob = max(confidence.values()) if confidence else 0.0

    badge_bg = {
        "UP": "rgba(120, 140, 93, 0.22)",
        "DOWN": "rgba(180, 85, 58, 0.24)",
        "FLAT": "rgba(115, 114, 108, 0.25)",
    }.get(trend, "rgba(217, 119, 87, 0.22)")

    rsi_val = pred.get("latest_rsi")
    vol_val = pred.get("latest_volatility_10")
    ma20_gap = pred.get("latest_close_to_ma20")

    rsi_str = f"{rsi_val:.1f}" if isinstance(rsi_val, (int, float)) else "—"
    vol_str = f"{vol_val:.2%}" if isinstance(vol_val, (int, float)) else "—"
    ma20_str = format_percentage(ma20_gap, signed=True) if isinstance(ma20_gap, (int, float)) else "—"

    st.markdown(
        render_section_header(
            "02",
            f"SIGNAL ENGINE · {ticker}",
            "Next-Trading-Day Directional Signal",
            f"Target session: {pred.get('next_day_prediction_date', 'N/A')} · Scored from {st.session_state.model_type}",
        ),
        unsafe_allow_html=True,
    )

    # Dark Veyra Intelligence Container
    st.markdown(
        compact_html(
            f"""
            <div class="pv-dark-panel pv-animate">
                <div class="pv-dark-top">
                    <div>
                        <div class="pv-eyebrow" style="color: #B0AEA5; margin-bottom: 0.35rem;">
                            <span style="color: #D97757;">LIVE SIGNAL</span> · {escape(ticker)} · CLOSE {format_currency(pred['latest_close'])}
                        </div>
                        <div class="pv-dark-trend-val" style="color: {trend_color};">
                            {trend_glyph} {escape(trend)}
                        </div>
                    </div>
                    <div class="pv-signal-badge" style="background: {badge_bg}; color: #FAF9F5; border: 1px solid {trend_color};">
                        <span>{escape(conviction)} CONVICTION</span>
                        <span>·</span>
                        <span>{top_prob:.1%}</span>
                    </div>
                </div>
                <div class="pv-dark-subgrid">
                    <div class="pv-dark-tile">
                        <div class="pv-dark-tile-label">Latest Market Date</div>
                        <div class="pv-dark-tile-val">{escape(str(pred.get('latest_date', '—')))}</div>
                    </div>
                    <div class="pv-dark-tile">
                        <div class="pv-dark-tile-label">Target Trading Day</div>
                        <div class="pv-dark-tile-val">{escape(str(pred.get('next_day_prediction_date', '—')))}</div>
                    </div>
                    <div class="pv-dark-tile">
                        <div class="pv-dark-tile-label">Price vs 20d MA</div>
                        <div class="pv-dark-tile-val">{escape(ma20_str)}</div>
                    </div>
                    <div class="pv-dark-tile">
                        <div class="pv-dark-tile-label">RSI-14 · 10d Vol</div>
                        <div class="pv-dark-tile-val">{escape(rsi_str)} · {escape(vol_str)}</div>
                    </div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # Interactive Gauge + Probability Breakdown
    col1, col2 = st.columns([1, 1.35], gap="large")
    with col1:
        st.markdown('<div class="pv-chart-label">Top-Class Conviction Gauge</div>', unsafe_allow_html=True)
        fig_gauge = plot_confidence_gauge(confidence, trend)
        st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})

    with col2:
        st.markdown('<div class="pv-chart-label">Class Probability Distribution</div>', unsafe_allow_html=True)
        fig_bars = plot_confidence_bars_interactive(confidence, dark=False)
        st.plotly_chart(fig_bars, use_container_width=True, config={"displayModeBar": False})
        st.caption(
            "Signal thresholds: UP ≥ +0.5% next-day close, DOWN ≤ −0.5% next-day close, FLAT within ±0.5%."
        )


def _render_diagnostics_tab() -> None:
    """Render Tab 03: Chronological Holdout Diagnostics, Confusion Matrix, Feature Importance & Backtest."""
    if not st.session_state.metrics:
        st.markdown(
            render_empty_state(
                "03",
                "Train a model to inspect holdout diagnostics",
                "PriceVision evaluates every classifier on a strict chronological holdout split—never random shuffling—to prevent temporal leakage.",
            ),
            unsafe_allow_html=True,
        )
        return

    metrics = st.session_state.metrics
    ticker = st.session_state.current_ticker
    avg_precision = sum(metrics["precision"].values()) / 3.0
    avg_recall = sum(metrics["recall"].values()) / 3.0
    avg_f1 = sum(metrics["f1_score"].values()) / 3.0
    test_count = metrics.get("test_size_count", sum(metrics.get("support", {}).values()))

    st.markdown(
        render_section_header(
            "03",
            f"MODEL DIAGNOSTICS · {st.session_state.model_type}",
            f"{ticker} Chronological Holdout Evaluation",
            f"Evaluated on {test_count:,} out-of-sample trading sessions with zero future leakage.",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        render_kpi_cards(
            [
                {
                    "label": "Holdout Accuracy",
                    "value": format_percentage(metrics["accuracy"]),
                    "sub": "Baseline random: 33.3%",
                    "sub_color": VEYRA_PALETTE["sage"] if metrics["accuracy"] > 0.35 else VEYRA_PALETTE["muted"],
                },
                {
                    "label": "Macro Precision",
                    "value": format_percentage(avg_precision),
                    "sub": "Across DOWN / FLAT / UP",
                    "sub_color": VEYRA_PALETTE["muted"],
                },
                {
                    "label": "Macro Recall",
                    "value": format_percentage(avg_recall),
                    "sub": "Sensitivity per regime",
                    "sub_color": VEYRA_PALETTE["muted"],
                },
                {
                    "label": "Macro F1-Score",
                    "value": format_percentage(avg_f1),
                    "sub": f"{test_count:,} holdout sessions",
                    "sub_color": VEYRA_PALETTE["muted"],
                },
            ]
        ),
        unsafe_allow_html=True,
    )

    col_cm, col_metrics = st.columns(2, gap="large")
    with col_cm:
        cm_head1, cm_head2 = st.columns([2, 1])
        with cm_head1:
            st.markdown('<div class="pv-chart-label">Confusion Matrix</div>', unsafe_allow_html=True)
        with cm_head2:
            normalize_cm = st.toggle("Normalize %", value=False, key="normalize_cm_toggle")
        fig_cm = plot_confusion_matrix_interactive(metrics["confusion_matrix"], normalize=normalize_cm)
        st.plotly_chart(fig_cm, use_container_width=True, config=PLOTLY_CONFIG)

    with col_metrics:
        st.markdown('<div class="pv-chart-label">Per-Class Precision, Recall & F1</div>', unsafe_allow_html=True)
        fig_perf = plot_metrics_summary_interactive(metrics)
        st.plotly_chart(fig_perf, use_container_width=True, config=PLOTLY_CONFIG)

    # Holdout Backtest Trajectory
    if (
        st.session_state.df_features is not None
        and metrics.get("test_index")
        and metrics.get("test_actuals") is not None
        and metrics.get("test_predictions") is not None
    ):
        st.markdown(
            '<div class="pv-chart-label">Chronological Holdout Signal Accuracy Over Price</div>',
            unsafe_allow_html=True,
        )
        fig_bt = plot_backtest_history_interactive(
            st.session_state.df_features,
            metrics["test_index"],
            metrics["test_actuals"],
            metrics["test_predictions"],
            ticker,
        )
        st.plotly_chart(fig_bt, use_container_width=True, config=PLOTLY_CONFIG)

    # Feature Importance
    if st.session_state.model and st.session_state.feature_names:
        st.markdown('<div class="pv-chart-label">Top Predictive Features</div>', unsafe_allow_html=True)
        fig_imp = plot_feature_importance_interactive(
            st.session_state.model, st.session_state.feature_names, top_n=12
        )
        st.plotly_chart(fig_imp, use_container_width=True, config=PLOTLY_CONFIG)

    with st.expander("Detailed Classification Report"):
        st.code(metrics["classification_report"], language="text")


def _render_report_tab() -> None:
    """Render Tab 04: Executive PDF Brief generator with embedded Veyra charts."""
    if not (st.session_state.model_trained and st.session_state.prediction_made):
        st.markdown(
            render_empty_state(
                "04",
                "Generate an executive PDF signal brief",
                "Once a model is trained and a next-trading-day signal is scored, you can export a formatted PDF brief containing KPIs, class probabilities, holdout diagnostics, and high-DPI charts.",
            ),
            unsafe_allow_html=True,
        )
        return

    ticker = st.session_state.current_ticker
    st.markdown(
        render_section_header(
            "04",
            f"EXECUTIVE BRIEF · {ticker}",
            "Export Printable Research Summary",
            "Generates a clean, multi-page PDF report with signal probabilities, holdout metrics, and embedded charts.",
        ),
        unsafe_allow_html=True,
    )

    col_info, col_action = st.columns([2, 1], gap="large")
    with col_info:
        st.markdown(
            compact_html(
                f"""
                <div class="pv-kpi-card">
                    <div class="pv-kpi-label">Included in this brief</div>
                    <div style="font-size: 0.94rem; color: #5E5D59; line-height: 1.65; margin-top: 0.35rem;">
                        · <strong>Next-Trading-Day Signal</strong>: {escape(st.session_state.prediction['trend'])} ({max(st.session_state.prediction['confidence'].values()):.1%} top-class probability)<br/>
                        · <strong>Holdout Diagnostics</strong>: {st.session_state.metrics['accuracy']:.1%} accuracy across {st.session_state.metrics.get('test_size_count', 0)} sessions<br/>
                        · <strong>Embedded High-DPI Charts</strong>: Price &amp; Moving Averages, Confusion Matrix, and Feature Importances
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    with col_action:
        if st.button("Prepare PDF Brief", type="primary", use_container_width=True):
            try:
                with st.spinner("Rendering charts and compiling PDF..."):
                    pdf_bytes = _build_pdf_bytes()
                st.download_button(
                    label=f"Download {ticker} Brief (.pdf)",
                    data=pdf_bytes,
                    file_name=f"{ticker}_PriceVision_Brief_{datetime.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as exc:
                st.error(f"Could not generate PDF brief: {exc}")


def main() -> None:
    """Main Streamlit entrypoint."""
    _init_session_state()

    # Sidebar workspace controls
    with st.sidebar:
        st.markdown(
            compact_html(
                """
                <div style="margin-bottom: 1rem;">
                    <div class="pv-eyebrow" style="margin-bottom: 0.25rem;">
                        <span class="pv-eyebrow-accent">WORKSPACE</span> · PARAMETERS
                    </div>
                    <div style="font-size: 1.1rem; font-weight: 600; color: #141413; letter-spacing: -0.02em;">
                        Model &amp; Market Controls
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        default_ticker = os.environ.get("PRICEVISION_DEFAULT_TICKER", "AAPL")
        preset_choice = st.selectbox(
            "Quick Select Ticker",
            options=["Custom"] + POPULAR_TICKERS,
            index=1 if default_ticker == "AAPL" else 0,
        )
        ticker_input = st.text_input(
            "Ticker Symbol",
            value=default_ticker if preset_choice == "Custom" else preset_choice,
            help="Supports US equities (AAPL), share classes (BRK-B), international tickers (SHOP.TO), or indices (^GSPC).",
        ).strip().upper()

        benchmark_choice = st.selectbox(
            "Benchmark Comparison",
            options=BENCHMARK_OPTIONS,
            index=1,
            help="Overlay normalized cumulative return against a market ETF.",
        )

        st.markdown('<div class="pv-chart-label" style="margin-top: 1rem;">Historical Window</div>', unsafe_allow_html=True)
        years_back = st.slider(
            "Years of History",
            min_value=1,
            max_value=10,
            value=5,
            help="Longer windows supply more market regimes for chronological training.",
        )

        end_default = datetime.now().date()
        start_default = (datetime.now() - timedelta(days=years_back * 365)).date()

        d_col1, d_col2 = st.columns(2)
        with d_col1:
            start_input = st.date_input("Start", value=start_default, max_value=end_default)
        with d_col2:
            end_input = st.date_input("End", value=end_default, max_value=end_default)

        st.markdown('<div class="pv-chart-label" style="margin-top: 1rem;">Classifier Settings</div>', unsafe_allow_html=True)
        model_type = st.selectbox(
            "Algorithm",
            options=["Random Forest", "Gradient Boosting"],
            help="Random Forest is typically steadier on noisy daily returns; Gradient Boosting fits sharper non-linear boundaries.",
        )
        n_estimators = st.slider("Estimators", min_value=50, max_value=500, value=200, step=50)
        test_size = st.slider("Holdout Split", min_value=0.10, max_value=0.40, value=0.20, step=0.05)

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        run_button = st.button("Run Full Analysis", use_container_width=True, type="primary")
        refresh_button = st.button(
            "Refresh Latest Signal",
            use_container_width=True,
            disabled=not st.session_state.model_trained,
        )

    # Top editorial brand bar & Hero
    st.markdown(
        render_brand_bar(
            st.session_state.current_ticker or ticker_input,
            st.session_state.model_type,
            st.session_state.model_trained,
        ),
        unsafe_allow_html=True,
    )
    st.markdown(render_hero(), unsafe_allow_html=True)

    # Execute actions
    if run_button:
        try:
            _run_training_and_prediction(
                ticker_input=ticker_input,
                benchmark_choice=benchmark_choice,
                start_str=start_input.strftime("%Y-%m-%d"),
                end_str=end_input.strftime("%Y-%m-%d"),
                model_type=model_type,
                n_estimators=n_estimators,
                test_size=test_size,
            )
        except ValueError as exc:
            st.error(f"Input validation error: {exc}")
        except Exception as exc:
            st.error(f"Pipeline error: {exc}")
            st.session_state.model_trained = False

    if refresh_button and st.session_state.model_trained:
        try:
            _refresh_prediction_only()
            st.toast(f"Updated signal for {st.session_state.current_ticker}.")
        except Exception as exc:
            st.error(f"Could not refresh prediction: {exc}")

    # Main 4-tab analytical workspace
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "01 · Overview",
            "02 · Signal Engine",
            "03 · Diagnostics",
            "04 · Executive Brief",
        ]
    )

    with tab1:
        _render_overview_tab()
    with tab2:
        _render_prediction_tab()
    with tab3:
        _render_diagnostics_tab()
    with tab4:
        _render_report_tab()

    # Discreet bottom-right educational notice (per user preference)
    st.markdown(render_corner_disclaimer(), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
