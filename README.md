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

## License

MIT License — see [LICENSE](LICENSE) for details.

<sub>*Educational purpose only. Not financial advice.*</sub>
