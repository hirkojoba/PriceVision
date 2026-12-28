# PriceVision — Equity Trend Intelligence

**Live Demo:** [pricevision-production.up.railway.app](https://pricevision-production.up.railway.app/)

PriceVision is a full-stack Python equity analytics and machine learning application that ingests historical market data, engineers 19 technical indicators, validates tree-based classifiers on strictly chronological holdout splits, and presents next-trading-day directional probabilities (`UP`, `DOWN`, `FLAT`) through an editorial, interactive analytics interface.

---

## The Problem It Solves

Retail investors and finance learners often struggle to connect raw OHLCV market feeds with interpretable technical regimes and honest out-of-sample ML validation. Many stock-prediction demos shuffle time-series data (causing severe look-ahead leakage), show static matplotlib plots, and hide model uncertainty behind a single label.

PriceVision addresses this by:
- Enforcing **strictly chronological train/test splits** (zero random shuffling) so holdout diagnostics reflect realistic forward-looking generalization.
- Pairing every directional forecast with **full class probability distributions**, a conviction gauge, and live technical regime context (14-day RSI, 10-day volatility, price vs. 20-day MA).
- Presenting market structure, benchmark comparisons, holdout signal accuracy, and printable executive PDF briefs in one cohesive workspace.

---

## Key Features

- **Market Overview & Benchmark Overlay (`01 · Overview`)**: Interactive Plotly price, 5-day/20-day moving averages, and integrated volume chart with quick range selectors (`1M`, `3M`, `6M`, `1Y`, `ALL`), optional normalized return comparison against ETF benchmarks (`SPY`, `QQQ`, `DIA`, `IWM`), dual-panel RSI-14 & 10-day rolling volatility analysis, and a searchable/exportable historical CSV data explorer.
- **Next-Trading-Day Signal Engine (`02 · Signal Engine`)**: Dark editorial intelligence panel featuring the directional forecast (`UP` ≥ +0.5%, `DOWN` ≤ −0.5%, `FLAT` within ±0.5%), top-class conviction gauge, full probability distribution, business-day rollover target date, and live indicator snapshot.
- **Chronological Holdout Diagnostics (`03 · Diagnostics`)**: Out-of-sample accuracy, macro Precision/Recall/F1, interactive Confusion Matrix (raw counts or normalized percentages), per-class performance chart, **Holdout Backtest Trajectory** (correct vs. missed signals overlaid on price), top predictive feature importances with human-readable labels, and full classification report.
- **Executive PDF Brief (`04 · Executive Brief`)**: One-click ReportLab PDF export containing signal summary, class probabilities, holdout metrics, and embedded high-DPI charts (`Price & Moving Averages`, `Confusion Matrix`, and `Feature Importances`).
- **Cached Market Data & Flexible Tickers**: 15-minute cached Yahoo Finance ingestion supporting US equities (`AAPL`), share classes (`BRK-B`), international tickers (`SHOP.TO`), and indices (`^GSPC`).

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Application & UI** | Python 3.12, Streamlit (`1.31.1`), Custom CSS Design System (`IBM Plex Sans` & `IBM Plex Mono`) |
| **Machine Learning** | `scikit-learn` (Random Forest, Gradient Boosting), `pandas`, `numpy`, `joblib` |
| **Interactive & Print Charts** | `Plotly` (interactive web visualizations), `Matplotlib` & `Seaborn` (high-DPI PDF chart rendering) |
| **Market Data** | `yfinance` (Yahoo Finance OHLCV API) |
| **Reporting** | `ReportLab` (multi-page executive PDF generation) |
| **Testing & Deployment** | `pytest`, Railway (`Procfile`, `runtime.txt`) |

---

## Architecture

```text
Yahoo Finance (yfinance)
        │
        ▼
src/data_loader.py       ──► Retry backoff, OHLCV validation, tz-naive Date normalization
        │
        ▼
src/features.py          ──► 19 technical indicators (MA, RSI-14, volatility, volume ratios, lags)
        │                    + next-day trend labeling (-1 DOWN, 0 FLAT, +1 UP)
        ▼
src/model.py             ──► Chronological 80/20 split, Random Forest / Gradient Boosting,
        │                    fixed-label evaluation & joblib persistence
        ▼
src/predict.py           ──► Latest feature alignment, class probabilities & next business day
        │
        ├──► src/visualize.py  ──► Interactive Plotly figures & matching Matplotlib charts
        ├──► src/report.py     ──► Multi-page ReportLab PDF executive brief
        └──► app/streamlit_app.py + app/theme.py ──► Editorial 4-tab Streamlit workspace
```

---

## Project Structure

```text
PriceVision/
├── .streamlit/
│   └── config.toml            # Native Cream/Oat/Ink/Clay Streamlit theme configuration
├── app/
│   ├── streamlit_app.py       # Main Streamlit application & 4-tab analytical workspace
│   └── theme.py               # Design tokens, typography, CSS animations, and HTML components
├── src/
│   ├── __init__.py            # Package metadata
│   ├── data_loader.py         # Yahoo Finance OHLCV ingestion & date-range validation
│   ├── features.py            # Technical indicator engineering & trend label creation
│   ├── model.py               # Chronological split, classifier training, evaluation & persistence
│   ├── predict.py             # Single-row & batch inference with business-day context
│   ├── report.py              # ReportLab executive PDF generator with embedded charts
│   ├── utils.py               # Ticker validation, number/currency formatting & semantic colors
│   └── visualize.py           # Interactive Plotly & print-ready Matplotlib visualizations
├── tests/
│   ├── test_features.py       # Feature engineering & RSI unit tests
│   ├── test_model.py          # Chronological split, training, evaluation & persistence tests
│   ├── test_predict.py        # Inference, context & batch prediction tests
│   ├── test_report.py         # PDF generation & edge-case tests (zero volume, missing classes)
│   └── test_utils.py          # Ticker validation, formatting & business-day math tests
├── screenshots/               # Application preview images
├── Procfile                   # Railway web process entrypoint
├── runtime.txt                # Pinned Python runtime for Railway (python-3.12.10)
├── requirements.txt           # Python dependencies
├── run.bat / run.sh           # One-command local startup scripts (Windows / macOS & Linux)
└── LICENSE                    # MIT License
```

---

## Installation & Running Locally

### Prerequisites
- Python 3.10–3.12 (Railway production uses `3.12.10`)
- `pip`

### Quick Start

```bash
git clone https://github.com/hirkojoba/PriceVision
cd PriceVision

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The application opens locally on port `8501`. You can also launch it via `./run.sh` (macOS/Linux) or `run.bat` (Windows).

### Optional Environment Variables

PriceVision requires **no API keys** out of the box (Yahoo Finance data is fetched directly via `yfinance`). Optional environment overrides:

| Variable | Default | Description |
| --- | --- | --- |
| `PORT` | `8501` (`8080` on Railway) | HTTP port for the Streamlit server |
| `PRICEVISION_DEFAULT_TICKER` | `AAPL` | Initial ticker pre-filled in the sidebar |
| `PRICEVISION_MODELS_DIR` | `models` | Directory where trained `.pkl` artifacts are saved |

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Deployment (Railway)

PriceVision is configured for zero-config deployment on Railway:
- **`runtime.txt`**: Pins `python-3.12.10`.
- **`Procfile`**: Runs `web: streamlit run app/streamlit_app.py --server.port=${PORT:-8080}`.
- **`.streamlit/config.toml`**: Enforces headless mode, XSRF protection, and the custom Cream/Ink/Clay theme automatically in production.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

<sub>*Educational purpose only. Not financial advice.*</sub>
