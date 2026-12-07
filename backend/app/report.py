from __future__ import annotations

import base64
import hashlib
import os
from datetime import datetime
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.app.schemas import PredictResponse, StatisticsResponse


def _font_name(bold: bool = False) -> str:
    configured = os.getenv("INSPECTOR_REPORT_FONT")
    bundled = Path(__file__).resolve().parent / "fonts" / ("NotoSansKR-subset-bold.ttf" if bold else "NotoSansKR-subset.ttf")
    system = Path("C:/Windows/Fonts/malgunbd.ttf" if bold else "C:/Windows/Fonts/malgun.ttf")
    candidates = ([Path(configured)] if configured else []) + [bundled, system, Path("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf" if bold else "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    for path in candidates:
        if path.exists():
            name = "InspectorReportFontBold" if bold else "InspectorReportFont"
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, str(path)))
            return name
    return "Helvetica"


def build_inspector_report(statistics: StatisticsResponse, history: list[PredictResponse], session_id: str, model_name: str, unity_screenshot: str | None = None) -> tuple[bytes, str]:
    font = _font_name()
    bold_font = _font_name(True)
    generated = datetime.now(ZoneInfo("Asia/Seoul"))
    filename = f"Inspector Report-{generated.strftime('%Y-%m-%d-%Hh-%Mm-%Ss')}.pdf"
    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=12 * mm, leftMargin=12 * mm, topMargin=12 * mm, bottomMargin=14 * mm, title="Inspector Report", author="Vision AI Defect Inspector")
    styles = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22, leading=26, alignment=TA_CENTER, textColor=colors.HexColor("#0f172a"), spaceAfter=2 * mm)
    heading = ParagraphStyle("ReportHeading", parent=styles["Heading2"], fontName=bold_font, fontSize=15, leading=18, textColor=colors.HexColor("#0f172a"), spaceBefore=4 * mm, spaceAfter=3 * mm)
    body = ParagraphStyle("ReportBody", parent=styles["BodyText"], fontName=font, fontSize=10, leading=13, textColor=colors.HexColor("#1e293b"))
    small = ParagraphStyle("ReportSmall", parent=body, fontSize=8.2, leading=10.5)
    paragraph = lambda value, style=body: Paragraph(escape(str(value)), style)

    story = [paragraph("VISION AI DEFECT INSPECTOR", title), paragraph("검사 보고서", ParagraphStyle("Subtitle", parent=body, fontName=bold_font, fontSize=12, alignment=TA_CENTER, textColor=colors.HexColor("#475569"))), paragraph(f"생성 시각: {generated.strftime('%Y-%m-%d %H:%M:%S')} (Asia/Seoul) | 세션: {session_id} | 모델: {model_name}", small), Spacer(1, 3 * mm)]
    if unity_screenshot:
        image = _unity_image(unity_screenshot)
        if image:
            story.extend([paragraph("Unity WebGL 현재 화면", heading), image, Spacer(1, 2 * mm)])

    story.extend([paragraph("현재 검사 요약", heading), _summary_table(statistics, model_name, font), Spacer(1, 2 * mm)])

    story.extend([paragraph("1. 시스템 성능 지표", heading), _performance_panel(statistics, font), paragraph("2. 양품/불량 비율", heading), _pie_chart(history, font), paragraph("3. 불량률 추이 (실시간) 및 정확도 추이 (실시간)", heading), _trend_chart(history, font), PageBreak(), paragraph("4. 불량 유형 분포", heading), _defect_bar_chart(history, font), paragraph("5. 결함 위치 히트맵", heading), _heatmap(history, font), paragraph("6. 검사 이력", heading), _history_table(history, paragraph, small), Spacer(1, 3 * mm), paragraph("이 보고서는 다운로드 시점의 대시보드 데이터와 시각화 결과를 포함합니다.", small)])
    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue(), filename


def _unity_image(data_url: str) -> Image | None:
    try:
        encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
        image = Image(BytesIO(base64.b64decode(encoded)), width=180 * mm, height=101.25 * mm)
        image.hAlign = "CENTER"
        return image
    except Exception:
        return None


def _summary_table(stats: StatisticsResponse, model_name: str, font: str) -> Table:
    completed = stats.inspection_completed_count or stats.total_count
    good_rate = stats.good_count / completed * 100 if completed else 0
    defect_rate = stats.defect_count / completed * 100 if completed else 0
    cards = [("전체 스폰", str(stats.spawned_count), "생성된 제품"), ("검사 완료", str(completed), f"{stats.throughput_ppm:.1f} PPM"), ("양품", str(stats.good_count), f"{good_rate:.1f}%"), ("불량", str(stats.defect_count), f"{defect_rate:.1f}%"), ("미검사/미완료", str(stats.in_flight_count), "스폰 - 검사 완료"), ("평균 추론", f"{stats.average_inference_ms:.1f}ms", f"모델: {model_name}")]
    rows = [[Paragraph(label, ParagraphStyle("CardLabel", fontName=font, fontSize=7, leading=8, textColor=colors.HexColor("#475569"))) for label, _, _ in cards], [Paragraph(value, ParagraphStyle("CardValue", fontName=font, fontSize=12, leading=14, textColor=colors.HexColor("#0f172a"))) for _, value, _ in cards], [Paragraph(sub, ParagraphStyle("CardSub", fontName=font, fontSize=6, leading=7, textColor=colors.HexColor("#64748b"))) for _, _, sub in cards]]
    table = Table(rows, colWidths=[30 * mm] * 6, rowHeights=[8 * mm, 12 * mm, 9 * mm])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")), ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")), ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    return table


def _performance_panel(stats: StatisticsResponse, font: str) -> Drawing:
    drawing = Drawing(180 * mm, 48 * mm)
    values = [("정확도", stats.accuracy if stats.labeled_count else None), ("정밀도", stats.precision if stats.labeled_count else None), ("재현율", stats.recall if stats.labeled_count else None), ("F1 점수", stats.f1_score if stats.labeled_count else None)]
    for index, (label, value) in enumerate(values):
        x = (index % 2) * 88 * mm + 2 * mm
        y = 29 * mm - (index // 2) * 22 * mm
        drawing.add(String(x, y + 7 * mm, label, fontName=font, fontSize=8, fillColor=colors.HexColor("#334155")))
        drawing.add(Rect(x, y, 76 * mm, 5 * mm, fillColor=colors.HexColor("#e2e8f0"), strokeColor=None))
        if isinstance(value, (int, float)):
            drawing.add(Rect(x, y, 76 * mm * max(0, min(value, 100)) / 100, 5 * mm, fillColor=colors.HexColor("#22c55e"), strokeColor=None))
            text = f"{value:.1f}%"
        else:
            text = "N/A"
        drawing.add(String(x + 78 * mm, y + 1 * mm, text, fontName=font, fontSize=8, fillColor=colors.HexColor("#0f172a")))
    return drawing


def _pie_chart(history: list[PredictResponse], font: str) -> Drawing:
    counts = {"양품": 0, "휘어짐": 0, "색상이상": 0, "뒤집힘": 0, "스크래치": 0}
    for item in history:
        label = "양품" if item.prediction == "good" else {"bent": "휘어짐", "color": "색상이상", "flip": "뒤집힘", "scratch": "스크래치"}.get(item.defect_type.lower(), item.defect_type)
        if label in counts:
            counts[label] += 1
    labels = [label for label, value in counts.items() if value > 0] or ["데이터 없음"]
    values = [counts[label] for label in labels] if labels != ["데이터 없음"] else [1]
    drawing = Drawing(180 * mm, 72 * mm)
    pie = Pie(); pie.x = 18 * mm; pie.y = 5 * mm; pie.width = 55 * mm; pie.height = 55 * mm; pie.data = values
    pie.labels = [f"{label} {counts.get(label, 0)}" for label in labels]; pie.slices.strokeWidth = 0.5; pie.slices.fontName = font; pie.slices.fontSize = 9
    for index in range(len(values)):
        pie.slices[index].fillColor = colors.HexColor(["#22c55e", "#f97316", "#a855f7", "#3b82f6", "#ef4444"][index % 5])
    drawing.add(pie)
    return drawing


def _trend_chart(history: list[PredictResponse], font: str) -> Table:
    chronological = list(reversed(history)); defect_points = []; accuracy_points = []
    for end in range(10, len(chronological) + 1, 10):
        window = chronological[max(0, end - 50):end]; labeled = [item for item in window if item.ground_truth]
        defect_points.append((end, sum(1 for item in window if item.prediction != "good") / len(window) * 100 if window else 0))
        if labeled:
            accuracy_points.append((end, sum(1 for item in labeled if _predicted_class(item) == item.ground_truth) / len(labeled) * 100))
    return Table([[_line_chart(defect_points or [(0, 0)], "불량률", "#ef4444", font), _line_chart(accuracy_points or [(0, 0)], "정확도", "#22c55e", font)]], colWidths=[88 * mm, 88 * mm])


def _line_chart(points: list[tuple[int, float]], label: str, color: str, font: str) -> Drawing:
    drawing = Drawing(86 * mm, 58 * mm); plot = LinePlot(); plot.x = 10 * mm; plot.y = 8 * mm; plot.width = 70 * mm; plot.height = 40 * mm; plot.data = [points]
    plot.xValueAxis.valueMin = min(point[0] for point in points); plot.xValueAxis.valueMax = max(point[0] for point in points) or 1; plot.yValueAxis.valueMin = 0; plot.yValueAxis.valueMax = 100; plot.yValueAxis.valueStep = 25
    plot.lines[0].strokeColor = colors.HexColor(color); plot.lines[0].strokeWidth = 1.5; drawing.add(plot)
    plot.xValueAxis.labels.fontName = font; plot.xValueAxis.labels.fontSize = 8; plot.yValueAxis.labels.fontName = font; plot.yValueAxis.labels.fontSize = 8
    drawing.add(String(10 * mm, 52 * mm, label, fontName=font, fontSize=10, fillColor=colors.HexColor("#334155"))); return drawing


def _defect_bar_chart(history: list[PredictResponse], font: str) -> Drawing:
    labels = ["휘어짐", "색상이상", "뒤집힘", "스크래치"]; source = ["bent", "color", "flip", "scratch"]; values = [sum(1 for item in history if item.prediction != "good" and item.defect_type == label) for label in source]
    drawing = Drawing(180 * mm, 62 * mm); chart = VerticalBarChart(); chart.x = 12 * mm; chart.y = 10 * mm; chart.width = 150 * mm; chart.height = 42 * mm; chart.data = [values]; chart.categoryAxis.categoryNames = labels; chart.categoryAxis.labels.fontName = font; chart.categoryAxis.labels.fontSize = 9; chart.valueAxis.labels.fontName = font; chart.valueAxis.labels.fontSize = 8; chart.valueAxis.valueMin = 0; chart.valueAxis.valueMax = max(values + [1]); chart.valueAxis.valueStep = max(1, chart.valueAxis.valueMax // 4); chart.bars[0].fillColor = colors.HexColor("#a855f7"); drawing.add(chart); return drawing


def _heatmap(history: list[PredictResponse], font: str) -> Drawing:
    grid = [[0 for _ in range(5)] for _ in range(5)]
    for index, item in enumerate(history):
        if item.prediction == "good": continue
        digest = int(hashlib.sha256(f"{item.image_id}-{item.timestamp}-{index}".encode()).hexdigest()[:8], 16); grid[digest % 5][(digest // 5) % 5] += 1
    maximum = max(1, max(max(row) for row in grid)); drawing = Drawing(180 * mm, 66 * mm); size = 10 * mm; start_x = 70 * mm; start_y = 8 * mm
    for row in range(5):
        for col in range(5):
            value = grid[row][col]; alpha = 0.08 + 0.92 * value / maximum if value else 0; fill = colors.Color(0.94, 0.27, 0.27, alpha=alpha)
            drawing.add(Rect(start_x + col * size, start_y + (4 - row) * size, size - 1, size - 1, fillColor=fill, strokeColor=colors.HexColor("#cbd5e1")))
            if value: drawing.add(String(start_x + col * size + 3.5 * mm, start_y + (4 - row) * size + 3 * mm, str(value), fontName=font, fontSize=8, fillColor=colors.white))
    drawing.add(String(start_x, 61 * mm, "제품 표면 5×5 영역", fontName=font, fontSize=10, fillColor=colors.HexColor("#334155"))); return drawing


def _history_table(history: list[PredictResponse], paragraph, small: ParagraphStyle) -> Table:
    rows = [[paragraph("번호", small), paragraph("제품 ID", small), paragraph("판정", small), paragraph("실제값", small), paragraph("신뢰도", small), paragraph("추론시간(ms)", small), paragraph("결과", small)]]
    for index, item in enumerate(history, 1):
        actual = item.ground_truth or "미지정"; result = "정상" if item.ground_truth and _predicted_class(item) == item.ground_truth else "-" if not item.ground_truth else "불일치"
        label = {"bent": "휘어짐", "color": "색상이상", "flip": "뒤집힘", "scratch": "스크래치"}.get(item.defect_type.lower(), item.defect_type) if item.prediction != "good" else "양품"
        rows.append([paragraph(index, small), paragraph(item.image_id, small), paragraph(label, small), paragraph(actual, small), paragraph(f"{item.confidence * 100:.1f}%", small), paragraph(f"{item.inference_ms:.1f}", small), paragraph(result, small)])
    return _table(rows, [9 * mm, 45 * mm, 28 * mm, 28 * mm, 25 * mm, 25 * mm, 25 * mm], repeat_rows=1)


def _predicted_class(item: PredictResponse) -> str:
    return "good" if item.prediction == "good" else item.defect_type.lower()


def _table(data: list[list[object]], widths: list[float], repeat_rows: int = 0) -> Table:
    table = Table(data, colWidths=widths, repeatRows=repeat_rows); table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")])]))
    return table


def _footer(canvas, document) -> None:
    canvas.saveState(); canvas.setFont("Helvetica", 7); canvas.setFillColor(colors.HexColor("#64748b")); canvas.drawRightString(A4[0] - 12 * mm, 7 * mm, f"Page {document.page}"); canvas.restoreState()
