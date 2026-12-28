"""
PDF Report Generation Module.
Creates downloadable Veyra-styled executive PDF briefs with predictions, metrics, and charts.
"""

import os
from datetime import datetime
from typing import Any, Dict, Optional

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Veyra print palette
_INK = colors.HexColor("#141413")
_CREAM = colors.HexColor("#FAF9F5")
_OAT = colors.HexColor("#F0EEE6")
_CLAY = colors.HexColor("#D97757")
_RUST = colors.HexColor("#B4553A")
_SAGE = colors.HexColor("#788C5D")
_MUTED = colors.HexColor("#73726C")
_BORDER = colors.HexColor("#DCD7CA")


def generate_pdf_report(
    ticker: str,
    start_date: str,
    end_date: str,
    metrics: Dict[str, Any],
    prediction: Dict[str, Any],
    output_path: str,
    chart_paths: Optional[Dict[str, str]] = None,
    model_type: str = "Random Forest",
) -> None:
    """
    Generate an editorial executive PDF report containing predictions,
    model evaluation metrics, and optional embedded chart images.
    """
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=54,
        leftMargin=54,
        topMargin=54,
        bottomMargin=42,
    )

    styles = getSampleStyleSheet()

    eyebrow_style = ParagraphStyle(
        "VeyraEyebrow",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=9,
        textColor=_CLAY,
        spaceAfter=4,
    )
    title_style = ParagraphStyle(
        "VeyraTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=26,
        textColor=_INK,
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "VeyraSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        textColor=_MUTED,
        spaceAfter=14,
    )
    section_style = ParagraphStyle(
        "VeyraSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        textColor=_INK,
        spaceBefore=14,
        spaceAfter=8,
    )
    body_style = ParagraphStyle(
        "VeyraBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=_INK,
    )
    footer_style = ParagraphStyle(
        "VeyraFooter",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=_MUTED,
        alignment=TA_LEFT,
    )

    elements = []
    report_date = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Editorial Header
    elements.append(Paragraph("PRICEVISION · EQUITY TREND INTELLIGENCE", eyebrow_style))
    elements.append(Paragraph(f"{ticker} Executive Signal Brief", title_style))
    elements.append(
        Paragraph(
            f"Generated {report_date} · Model: {model_type} · Training Window: {start_date} to {end_date}",
            subtitle_style,
        )
    )
    elements.append(HRFlowable(width="100%", thickness=1.5, color=_CLAY, spaceAfter=16))

    # Next-Day Signal Summary
    elements.append(Paragraph("01 · Next-Trading-Day Signal", section_style))

    trend = prediction.get("trend", "N/A")
    confidence = prediction.get("confidence", {})
    trend_hex = {"UP": "#788C5D", "DOWN": "#B4553A", "FLAT": "#73726C"}.get(trend, "#141413")
    latest_close = prediction.get("latest_close")
    close_str = f"${latest_close:,.2f}" if isinstance(latest_close, (int, float)) else "N/A"

    pred_data = [
        [
            Paragraph("<b>Predicted Direction</b>", body_style),
            Paragraph(f'<font color="{trend_hex}"><b>{trend}</b></font>', body_style),
        ],
        [
            Paragraph("<b>Latest Close Price</b>", body_style),
            Paragraph(close_str, body_style),
        ],
        [
            Paragraph("<b>Latest Market Date</b>", body_style),
            Paragraph(str(prediction.get("latest_date", "N/A")), body_style),
        ],
        [
            Paragraph("<b>Target Trading Day</b>", body_style),
            Paragraph(str(prediction.get("next_day_prediction_date", "N/A")), body_style),
        ],
    ]

    pred_table = Table(pred_data, colWidths=[2.3 * inch, 4.7 * inch])
    pred_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), _OAT),
                ("BACKGROUND", (1, 0), (1, -1), _CREAM),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("BOX", (0, 0), (-1, -1), 0.75, _BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, _BORDER),
            ]
        )
    )
    elements.append(pred_table)
    elements.append(Spacer(1, 12))

    # Class Probability Distribution
    conf_rows = [["Trend Class", "Model Probability"]]
    for trend_name in ("UP", "FLAT", "DOWN"):
        if trend_name in confidence:
            conf_rows.append([trend_name, f"{confidence[trend_name]:.2%}"])

    conf_table = Table(conf_rows, colWidths=[3.5 * inch, 3.5 * inch])
    conf_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _INK),
                ("TEXTCOLOR", (0, 0), (-1, 0), _CREAM),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [_CREAM, _OAT]),
                ("BOX", (0, 0), (-1, -1), 0.75, _BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, _BORDER),
            ]
        )
    )
    elements.append(conf_table)
    elements.append(Spacer(1, 14))

    # Model Diagnostics
    elements.append(Paragraph("02 · Holdout Model Diagnostics", section_style))

    accuracy = metrics.get("accuracy", 0.0)
    perf_rows = [["Class", "Precision", "Recall", "F1-Score"]]
    for class_name in ("UP", "FLAT", "DOWN"):
        perf_rows.append(
            [
                class_name,
                f"{metrics.get('precision', {}).get(class_name, 0.0):.2%}",
                f"{metrics.get('recall', {}).get(class_name, 0.0):.2%}",
                f"{metrics.get('f1_score', {}).get(class_name, 0.0):.2%}",
            ]
        )

    elements.append(
        Paragraph(
            f"Chronological holdout accuracy: <b>{accuracy:.2%}</b> (80/20 time-ordered split, no random shuffling).",
            body_style,
        )
    )
    elements.append(Spacer(1, 8))

    perf_table = Table(perf_rows, colWidths=[1.75 * inch] * 4)
    perf_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _INK),
                ("TEXTCOLOR", (0, 0), (-1, 0), _CREAM),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [_CREAM, _OAT]),
                ("BOX", (0, 0), (-1, -1), 0.75, _BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, _BORDER),
            ]
        )
    )
    elements.append(perf_table)

    # Embedded Charts
    if chart_paths:
        valid_charts = [(name, p) for name, p in chart_paths.items() if p and os.path.exists(p)]
        if valid_charts:
            elements.append(PageBreak())
            elements.append(Paragraph("03 · Visual Analytics", section_style))
            for chart_name, chart_path in valid_charts:
                elements.append(Paragraph(f"<b>{chart_name}</b>", body_style))
                elements.append(Spacer(1, 4))
                try:
                    img = RLImage(chart_path, width=6.6 * inch, height=3.4 * inch)
                    elements.append(img)
                    elements.append(Spacer(1, 14))
                except Exception as exc:
                    elements.append(Paragraph(f"Chart unavailable: {exc}", footer_style))

    # Discreet Footer Note
    elements.append(Spacer(1, 20))
    elements.append(HRFlowable(width="100%", thickness=0.5, color=_BORDER, spaceAfter=8))
    elements.append(
        Paragraph(
            f"PriceVision · Educational purpose only. Not financial advice. Generated {report_date}.",
            footer_style,
        )
    )

    doc.build(elements)


def create_simple_report(
    ticker: str,
    prediction: Dict[str, Any],
    output_path: str,
) -> None:
    """Create a simplified single-page PDF prediction summary."""
    doc = SimpleDocTemplate(output_path, pagesize=letter)
    styles = getSampleStyleSheet()
    trend = prediction.get("trend", "N/A")
    conf = prediction.get("confidence", {})

    elements = [
        Paragraph(f"PriceVision Signal Summary: {ticker}", styles["Title"]),
        Spacer(1, 14),
        Paragraph(
            f"<b>Predicted Trend:</b> {trend}<br/>"
            f"UP: {conf.get('UP', 0.0):.1%} · FLAT: {conf.get('FLAT', 0.0):.1%} · DOWN: {conf.get('DOWN', 0.0):.1%}",
            styles["Normal"],
        ),
        Spacer(1, 18),
        Paragraph(
            "Educational purpose only. Not financial advice.",
            ParagraphStyle("SmallNote", parent=styles["Normal"], fontSize=8, textColor=_MUTED, alignment=TA_CENTER),
        ),
    ]
    doc.build(elements)
