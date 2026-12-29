"""
Veyra-inspired visual design system and HTML/CSS components for PriceVision.
"""

from html import escape
from typing import Optional

VEYRA_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
    --pv-cream: #FAF9F5;
    --pv-oat: #F0EEE6;
    --pv-ink: #141413;
    --pv-ink-elevated: #1C1B19;
    --pv-clay: #D97757;
    --pv-rust: #B4553A;
    --pv-sand: #D4A27F;
    --pv-steel: #6A9BCC;
    --pv-sage: #788C5D;
    --pv-body: #5E5D59;
    --pv-muted: #73726C;
    --pv-border: #DCD7CA;
    --pv-font-sans: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    --pv-font-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, monospace;
}

/* Global canvas & typography */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--pv-cream) !important;
    color: var(--pv-ink) !important;
    font-family: var(--pv-font-sans) !important;
    -webkit-font-smoothing: antialiased;
}

[data-testid="stAppViewContainer"] {
    background-image:
        radial-gradient(circle at 92% 4%, rgba(217, 119, 87, 0.06), transparent 34%),
        linear-gradient(to right, rgba(220, 215, 202, 0.28) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(220, 215, 202, 0.28) 1px, transparent 1px);
    background-size: 100% 100%, 40px 40px, 40px 40px;
    background-position: 0 0, top right, top right;
}

[data-testid="stHeader"] {
    background: rgba(250, 249, 245, 0.85) !important;
    backdrop-filter: blur(8px);
    border-bottom: 1px solid rgba(220, 215, 202, 0.65);
}

.block-container {
    padding-top: 4.25rem !important;
    padding-bottom: 4.5rem !important;
    max-width: 1220px !important;
}

/* Sidebar styling (never override Material Symbols icon fonts) */
[data-testid="stSidebar"] {
    background-color: var(--pv-oat) !important;
    border-right: 1px solid var(--pv-border) !important;
    font-family: var(--pv-font-sans);
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--pv-ink) !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em;
}

/* Form controls */
.stTextInput input,
.stDateInput input,
.stSelectbox > div > div {
    background-color: var(--pv-cream) !important;
    color: var(--pv-ink) !important;
    border: 1px solid var(--pv-border) !important;
    border-radius: 10px !important;
    font-family: var(--pv-font-sans) !important;
}

.stTextInput input:focus,
.stDateInput input:focus {
    border-color: var(--pv-clay) !important;
    box-shadow: 0 0 0 2px rgba(217, 119, 87, 0.18) !important;
}

/* Primary & Secondary Buttons */
.stButton > button[kind="primary"],
.stDownloadButton > button {
    background-color: var(--pv-ink) !important;
    color: var(--pv-cream) !important;
    border: 1px solid var(--pv-ink) !important;
    border-radius: 10px !important;
    font-family: var(--pv-font-sans) !important;
    font-weight: 500 !important;
    font-size: 0.93rem !important;
    letter-spacing: -0.01em !important;
    padding: 0.62rem 1.1rem !important;
    transition: transform 160ms ease, background-color 160ms ease, box-shadow 160ms ease !important;
}

.stButton > button[kind="primary"]:hover,
.stDownloadButton > button:hover {
    background-color: #262522 !important;
    transform: translateY(-1px);
    box-shadow: 0 10px 24px -12px rgba(20, 20, 19, 0.45) !important;
}

.stButton > button[kind="secondary"] {
    background-color: rgba(20, 20, 19, 0.04) !important;
    color: var(--pv-ink) !important;
    border: 1px solid var(--pv-border) !important;
    border-radius: 10px !important;
    font-family: var(--pv-font-sans) !important;
    font-weight: 500 !important;
    font-size: 0.92rem !important;
    transition: background-color 160ms ease, border-color 160ms ease !important;
}

.stButton > button[kind="secondary"]:hover {
    background-color: var(--pv-cream) !important;
    border-color: var(--pv-clay) !important;
}

.stButton > button:focus-visible {
    outline: 2px solid var(--pv-clay) !important;
    outline-offset: 2px !important;
}

/* Tabs styled like Veyra editorial navigation */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    border-bottom: 1px solid var(--pv-border);
    padding-bottom: 0.25rem;
    margin-bottom: 1.5rem;
}

.stTabs [data-baseweb="tab"] {
    background-color: transparent !important;
    color: var(--pv-muted) !important;
    font-family: var(--pv-font-mono) !important;
    font-size: 0.80rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.02em;
    padding: 0.55rem 0.95rem !important;
    border-radius: 9px !important;
    border: 1px solid transparent !important;
    transition: color 150ms ease, background-color 150ms ease !important;
}

.stTabs [data-baseweb="tab"]:hover {
    color: var(--pv-ink) !important;
    background-color: rgba(240, 238, 230, 0.7) !important;
}

.stTabs [aria-selected="true"] {
    background-color: var(--pv-ink) !important;
    color: var(--pv-cream) !important;
    border-color: var(--pv-ink) !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}

/* Animations */
@keyframes pvFadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

.pv-animate {
    animation: pvFadeUp 0.42s cubic-bezier(0.22, 1, 0.36, 1) both;
}

@media (prefers-reduced-motion: reduce) {
    .pv-animate { animation: none !important; }
    * { transition: none !important; }
}

/* Top Brand Bar */
.pv-brand-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 1.35rem;
}

.pv-brand-left {
    display: inline-flex;
    align-items: center;
    gap: 10px;
}

.pv-logo-mark {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: var(--pv-ink);
    color: var(--pv-cream);
    font-family: var(--pv-font-mono);
    font-size: 12px;
    font-weight: 500;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    letter-spacing: -0.02em;
}

.pv-wordmark {
    font-family: var(--pv-font-sans);
    font-size: 1.18rem;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: var(--pv-ink);
}

.pv-status-pill {
    font-family: var(--pv-font-mono);
    font-size: 0.75rem;
    color: var(--pv-body);
    background: var(--pv-oat);
    border: 1px solid var(--pv-border);
    border-radius: 999px;
    padding: 0.30rem 0.80rem;
    display: inline-flex;
    align-items: center;
    gap: 7px;
}

.pv-status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--pv-clay);
    display: inline-block;
}

/* Editorial Hero */
.pv-hero {
    padding: 0.4rem 0 1.4rem 0;
    margin-bottom: 0.4rem;
}

.pv-eyebrow {
    font-family: var(--pv-font-mono);
    font-size: 0.76rem;
    line-height: 1.45;
    color: var(--pv-muted);
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.55rem;
}

.pv-eyebrow-accent {
    color: var(--pv-clay);
    font-weight: 500;
}

.pv-hero-h1 {
    font-family: var(--pv-font-sans) !important;
    font-size: clamp(2.05rem, 3.8vw, 3.15rem) !important;
    font-weight: 500 !important;
    line-height: 1.07 !important;
    letter-spacing: -0.04em !important;
    color: var(--pv-ink) !important;
    margin: 0 0 0.7rem 0 !important;
    padding: 0 !important;
}

.pv-hero-h1 span {
    color: var(--pv-muted) !important;
}

.pv-hero-sub {
    font-size: 1.02rem;
    line-height: 1.55;
    color: var(--pv-body);
    max-width: 650px;
    margin: 0;
    letter-spacing: -0.01em;
}

/* Editorial Oat Cards */
.pv-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin: 0.6rem 0 1.4rem 0;
}

.pv-kpi-card {
    background: var(--pv-oat);
    border-radius: 18px;
    padding: 1.15rem 1.25rem;
    box-shadow:
        inset 0 0 0 1px var(--pv-border),
        0 24px 60px -40px rgba(60, 50, 30, 0.25);
    transition: transform 180ms ease;
}

.pv-kpi-card:hover {
    transform: translateY(-2px);
}

.pv-kpi-label {
    font-family: var(--pv-font-mono);
    font-size: 0.73rem;
    color: var(--pv-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.45rem;
}

.pv-kpi-value {
    font-family: var(--pv-font-sans);
    font-size: 1.72rem;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: var(--pv-ink);
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
}

.pv-kpi-sub {
    font-family: var(--pv-font-mono);
    font-size: 0.75rem;
    margin-top: 0.35rem;
    color: var(--pv-body);
}

/* Section Headers inside tabs */
.pv-section-head {
    padding-top: 0.35rem;
    margin: 0.15rem 0 0.9rem 0;
}

.pv-section-title {
    font-family: var(--pv-font-sans);
    font-size: 1.32rem;
    font-weight: 500;
    letter-spacing: -0.025em;
    color: var(--pv-ink);
    margin: 0.15rem 0 0.25rem 0;
}

.pv-section-desc {
    font-size: 0.92rem;
    color: var(--pv-body);
    margin: 0;
}

/* Veyra Dark Intelligence Panel */
.pv-dark-panel {
    background: var(--pv-ink);
    color: var(--pv-cream);
    border-radius: 22px;
    padding: 1.65rem 1.85rem;
    margin: 0.6rem 0 1.4rem 0;
    position: relative;
    overflow: hidden;
    box-shadow:
        inset 0 0 0 1px rgba(250, 249, 245, 0.09),
        0 30px 65px -32px rgba(20, 20, 19, 0.55);
}

.pv-dark-panel::before {
    content: "";
    position: absolute;
    top: -60px;
    left: 50%;
    transform: translateX(-50%);
    width: 420px;
    height: 130px;
    background: radial-gradient(ellipse at center, rgba(217, 119, 87, 0.24), transparent 72%);
    pointer-events: none;
}

.pv-dark-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 1.15rem;
    position: relative;
}

.pv-signal-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: var(--pv-font-mono);
    font-size: 0.78rem;
    font-weight: 500;
    padding: 0.36rem 0.85rem;
    border-radius: 999px;
    letter-spacing: 0.04em;
}

.pv-dark-trend-val {
    font-family: var(--pv-font-sans);
    font-size: clamp(2.1rem, 3.6vw, 2.9rem);
    font-weight: 600;
    letter-spacing: -0.035em;
    line-height: 1.05;
    margin: 0.25rem 0;
}

.pv-dark-subgrid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-top: 1.15rem;
}

.pv-dark-tile {
    background: var(--pv-ink-elevated);
    border: 1px solid rgba(250, 249, 245, 0.09);
    border-radius: 14px;
    padding: 0.9rem 1rem;
}

.pv-dark-tile-label {
    font-family: var(--pv-font-mono);
    font-size: 0.71rem;
    color: #B0AEA5;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.35rem;
}

.pv-dark-tile-val {
    font-family: var(--pv-font-sans);
    font-size: 1.18rem;
    font-weight: 500;
    color: var(--pv-cream);
    font-variant-numeric: tabular-nums;
}

/* Editorial Empty State */
.pv-empty-card {
    background: var(--pv-oat);
    border-radius: 20px;
    padding: 2.2rem 2rem;
    margin: 0.8rem 0;
    box-shadow: inset 0 0 0 1px var(--pv-border);
}

.pv-empty-card h3 {
    font-family: var(--pv-font-sans);
    font-size: 1.25rem;
    font-weight: 500;
    letter-spacing: -0.02em;
    color: var(--pv-ink);
    margin: 0.35rem 0 0.5rem 0;
}

.pv-empty-card p {
    color: var(--pv-body);
    font-size: 0.95rem;
    line-height: 1.55;
    max-width: 580px;
    margin: 0;
}

.pv-steps-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-top: 1.4rem;
    padding-top: 1.25rem;
    border-top: 1px solid var(--pv-border);
}

.pv-step-item {
    font-size: 0.86rem;
    color: var(--pv-body);
}

.pv-step-num {
    font-family: var(--pv-font-mono);
    font-size: 0.74rem;
    color: var(--pv-clay);
    font-weight: 500;
    display: block;
    margin-bottom: 0.2rem;
}

/* Chart Card Wrapper */
.pv-chart-label {
    font-family: var(--pv-font-mono);
    font-size: 0.74rem;
    color: var(--pv-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin: 0.6rem 0 0.25rem 0;
}

/* Discreet bottom-right Educational Notice */
.pv-corner-notice {
    position: fixed;
    right: 16px;
    bottom: 12px;
    z-index: 999;
    font-family: var(--pv-font-mono);
    font-size: 10.5px;
    line-height: 1.3;
    color: var(--pv-muted);
    background: rgba(250, 249, 245, 0.92);
    border: 1px solid var(--pv-border);
    border-radius: 999px;
    padding: 4px 11px;
    backdrop-filter: blur(6px);
    pointer-events: auto;
}

/* Responsive Breakpoints */
@media (max-width: 960px) {
    .pv-kpi-grid,
    .pv-dark-subgrid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .pv-steps-strip {
        grid-template-columns: 1fr;
    }
}

@media (max-width: 600px) {
    .pv-kpi-grid,
    .pv-dark-subgrid {
        grid-template-columns: 1fr;
    }
    .pv-corner-notice {
        right: 10px;
        bottom: 8px;
        font-size: 9.5px;
        padding: 3px 9px;
    }
}
</style>
"""


def compact_html(raw: str) -> str:
    """Collapse indentation and newlines with single spaces so Markdown never renders HTML as code."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def render_brand_bar(ticker: Optional[str], model_type: Optional[str], trained: bool) -> str:
    """Render the top Veyra-style brand header with live workspace status pill."""
    if trained and ticker:
        status = f"{escape(ticker)} · {escape(model_type or 'Model')} ready"
    elif ticker:
        status = f"{escape(ticker)} selected"
    else:
        status = "Ready for market analysis"

    return compact_html(
        f"""
        <div class="pv-brand-bar pv-animate">
            <div class="pv-brand-left">
                <span class="pv-logo-mark">PV</span>
                <span class="pv-wordmark">PriceVision</span>
            </div>
            <div class="pv-status-pill">
                <span class="pv-status-dot"></span>
                <span>{status}</span>
            </div>
        </div>
        """
    )


def render_hero() -> str:
    """Render the two-tone editorial Veyra Hero."""
    return compact_html(
        """
        <div class="pv-hero pv-animate">
            <div class="pv-eyebrow">
                <span class="pv-eyebrow-accent">AI EQUITY ANALYTICS</span> · TECHNICAL SIGNAL ENGINE
            </div>
            <h1 class="pv-hero-h1">
                Equity trend intelligence,<br/>
                <span>grounded in market structure.</span>
            </h1>
            <p class="pv-hero-sub">
                Analyze historical price regimes, engineer 19 technical indicators, validate models on
                strictly chronological holdout splits, and inspect next-trading-day directional probabilities.
            </p>
        </div>
        """
    )


def render_section_header(index: str, eyebrow: str, title: str, description: str) -> str:
    """Render a consistent monospace-indexed section header."""
    return compact_html(
        f"""
        <div class="pv-section-head">
            <div class="pv-eyebrow">
                <span class="pv-eyebrow-accent">{escape(index)}</span> · {escape(eyebrow)}
            </div>
            <div class="pv-section-title">{escape(title)}</div>
            <p class="pv-section-desc">{escape(description)}</p>
        </div>
        """
    )


def render_kpi_cards(items: list) -> str:
    """Render a 4-column responsive row of editorial oat KPI cards."""
    cards_html = []
    for item in items:
        label = escape(str(item["label"]))
        value = escape(str(item["value"]))
        sub = escape(str(item.get("sub", "")))
        sub_color = item.get("sub_color", "#5E5D59")
        cards_html.append(
            compact_html(
                f"""
                <div class="pv-kpi-card">
                    <div class="pv-kpi-label">{label}</div>
                    <div class="pv-kpi-value">{value}</div>
                    <div class="pv-kpi-sub" style="color: {sub_color};">{sub}</div>
                </div>
                """
            )
        )
    return f'<div class="pv-kpi-grid pv-animate">{"".join(cards_html)}</div>'


def render_empty_state(index: str, title: str, body: str) -> str:
    """Render a calm Veyra oat onboarding/empty-state panel."""
    return compact_html(
        f"""
        <div class="pv-empty-card pv-animate">
            <div class="pv-eyebrow"><span class="pv-eyebrow-accent">{escape(index)}</span> · WORKSPACE READY</div>
            <h3>{escape(title)}</h3>
            <p>{escape(body)}</p>
            <div class="pv-steps-strip">
                <div class="pv-step-item">
                    <span class="pv-step-num">01 · SELECT</span>
                    Choose any equity ticker, historical window, and optional market benchmark in the sidebar.
                </div>
                <div class="pv-step-item">
                    <span class="pv-step-num">02 · TRAIN</span>
                    Run a chronological 80/20 split using Random Forest or Gradient Boosting across 19 features.
                </div>
                <div class="pv-step-item">
                    <span class="pv-step-num">03 · INSPECT</span>
                    Explore interactive price regimes, conviction gauges, holdout diagnostics, and PDF briefs.
                </div>
            </div>
        </div>
        """
    )


def render_corner_disclaimer() -> str:
    """Render the discreet bottom-right educational notice."""
    return compact_html(
        """
        <div class="pv-corner-notice" role="note" aria-label="Educational notice">
            Educational purpose only · Not financial advice
        </div>
        """
    )
