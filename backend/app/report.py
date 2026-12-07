from __future__ import annotations

from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.app.schemas import PredictResponse, StatisticsResponse


def _font_name() -> str:
    candidates = [
        Path("C:/Windows/Fonts/malgun.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.exists():
            name = "InspectorReportFont"
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, str(path)))
            return name
    return "Helvetica"


def build_inspector_report(
    statistics: StatisticsResponse,
    history: list[PredictResponse],
    session_id: str,
    model_name: str,
) -> tuple[bytes, str]:
    font = _font_name()
    generated = datetime.now(ZoneInfo("Asia/Seoul"))
    stamp = generated.strftime("%Y-%m-%d-%Hh-%Mm-%Ss")
    filename = f"Inspector Report-{stamp}.pdf"
    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="Inspector Report",
        author="Vision AI Defect Inspector",
    )
    styles = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], fontName=font, fontSize=20, leading=24, alignment=TA_CENTER, textColor=colors.HexColor("#0f172a"), spaceAfter=5 * mm)
    heading = ParagraphStyle("ReportHeading", parent=styles["Heading2"], fontName=font, fontSize=12, leading=15, textColor=colors.HexColor("#0f172a"), spaceBefore=4 * mm, spaceAfter=2 * mm)
    body = ParagraphStyle("ReportBody", parent=styles["BodyText"], fontName=font, fontSize=8.5, leading=11, textColor=colors.HexColor("#334155"))
    small = ParagraphStyle("ReportSmall", parent=body, fontSize=7, leading=9)

    def p(value: object, style: ParagraphStyle = body) -> Paragraph:
        return Paragraph(escape(str(value)), style)

    story = [
        p("VISION AI DEFECT INSPECTOR", title),
        p("Inspection Report", ParagraphStyle("Subtitle", parent=body, fontName=font, fontSize=11, alignment=TA_CENTER, textColor=colors.HexColor("#475569"))),
        Spacer(1, 3 * mm),
        p(f"Generated: {generated.strftime('%Y-%m-%d %H:%M:%S')} (Asia/Seoul) | Session: {session_id} | Model: {model_name}", small),
        Spacer(1, 5 * mm),
        p("1. Executive Summary", heading),
    ]

    summary = [
        [p("Metric", small), p("Value", small)],
        [p("Spawned products", small), p(statistics.spawned_count, small)],
        [p("Completed inspections", small), p(statistics.inspection_completed_count or statistics.total_count, small)],
        [p("In-flight / incomplete", small), p(statistics.in_flight_count, small)],
        [p("Good", small), p(statistics.good_count, small)],
        [p("Defect", small), p(statistics.defect_count, small)],
        [p("Throughput (PPM)", small), p(statistics.throughput_ppm, small)],
        [p("Average inference (ms)", small), p(statistics.average_inference_ms, small)],
        [p("Labeled samples", small), p(statistics.labeled_count, small)],
        [p("Accuracy", small), p(f"{statistics.accuracy:.2f}%" if statistics.labeled_count else "N/A", small)],
        [p("Precision", small), p(f"{statistics.precision:.2f}%" if statistics.labeled_count else "N/A", small)],
        [p("Recall", small), p(f"{statistics.recall:.2f}%" if statistics.labeled_count else "N/A", small)],
        [p("F1 score", small), p(f"{statistics.f1_score:.2f}%" if statistics.labeled_count else "N/A", small)],
    ]
    story.append(_table(summary, [105 * mm, 55 * mm]))

    story.extend([p("2. Inspection Distribution", heading)])
    distribution = {"good": 0, "bent": 0, "color": 0, "flip": 0, "scratch": 0}
    for item in history:
        label = "good" if item.prediction == "good" else item.defect_type
        if label in distribution:
            distribution[label] += 1
    dist_rows = [[p("Class", small), p("Count", small), p("Ratio", small)]]
    total = len(history)
    for key, label in (("good", "Good"), ("bent", "Bent"), ("color", "Color"), ("flip", "Flip"), ("scratch", "Scratch")):
        count = distribution[key]
        dist_rows.append([p(label, small), p(count, small), p(f"{count / total * 100:.1f}%" if total else "0.0%", small)])
    story.append(_table(dist_rows, [85 * mm, 35 * mm, 40 * mm]))

    story.extend([p("3. Inspection History", heading)])
    history_rows = [[p("#", small), p("Product ID", small), p("Prediction", small), p("Defect", small), p("Ground truth", small), p("Confidence", small), p("Latency ms", small), p("Timestamp", small)]]
    for index, item in enumerate(history, 1):
        history_rows.append([
            p(index, small), p(item.image_id, small), p(item.prediction, small), p(item.defect_type, small),
            p(item.ground_truth or "N/A", small), p(f"{item.confidence * 100:.1f}%", small), p(item.inference_ms, small), p(item.timestamp, small),
        ])
    if len(history_rows) == 1:
        history_rows.append([p("No inspection records", small), "", "", "", "", "", "", ""])
    story.append(_table(history_rows, [10 * mm, 36 * mm, 22 * mm, 22 * mm, 26 * mm, 22 * mm, 20 * mm, 36 * mm], repeat_rows=1))
    story.extend([Spacer(1, 4 * mm), p("This report contains the data available in the selected session at the time of download.", small)])

    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue(), filename


def _table(data: list[list[object]], widths: list[float], repeat_rows: int = 0) -> Table:
    table = Table(data, colWidths=widths, repeatRows=repeat_rows)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    return table


def _footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawRightString(A4[0] - 15 * mm, 8 * mm, f"Page {document.page}")
    canvas.restoreState()
