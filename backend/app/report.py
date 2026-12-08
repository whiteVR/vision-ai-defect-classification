from __future__ import annotations

import base64
import hashlib
import math
import os
from datetime import datetime
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.app.schemas import PredictResponse, StatisticsResponse

BG = colors.HexColor("#020617")
PANEL = colors.HexColor("#0f172a")
BORDER = colors.HexColor("#1e293b")
TEXT = colors.HexColor("#ffffff")
MUTED = colors.HexColor("#f1f5f9")
SUBTLE = colors.HexColor("#dbeafe")
DEFECT_COLORS = {"good": "#22c55e", "bent": "#f97316", "color": "#a855f7", "flip": "#3b82f6", "scratch": "#ef4444"}
DEFECT_LABELS = {"good": "양품", "bent": "휘어짐", "color": "색상이상", "flip": "뒤집힘", "scratch": "스크래치"}


def _font_name(bold: bool = False) -> str:
    configured = os.getenv("INSPECTOR_REPORT_FONT_BOLD" if bold else "INSPECTOR_REPORT_FONT")
    bundled = Path(__file__).resolve().parent / "fonts" / ("NotoSansKR-subset-bold.ttf" if bold else "NotoSansKR-subset.ttf")
    system = Path("C:/Windows/Fonts/malgunbd.ttf" if bold else "C:/Windows/Fonts/malgun.ttf")
    candidates = ([Path(configured)] if configured else []) + [system, bundled, Path("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf" if bold else "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    for path in candidates:
        if path.exists():
            name = "InspectorReportFontBold" if bold else "InspectorReportFont"
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, str(path)))
            return name
    return "Helvetica-Bold" if bold else "Helvetica"


def build_inspector_report(statistics: StatisticsResponse, history: list[PredictResponse], session_id: str, model_name: str, unity_screenshot: str | None = None, comparison=None) -> tuple[bytes, str]:
    font, bold = _font_name(), _font_name(True)
    generated = datetime.now(ZoneInfo("Asia/Seoul"))
    filename = f"Inspector Report-{generated.strftime('%Y-%m-%d-%Hh-%Mm-%Ss')}.pdf"
    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=10 * mm, leftMargin=10 * mm, topMargin=10 * mm, bottomMargin=12 * mm, title="Inspector Report", author="Vision AI Defect Inspector")
    styles = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], fontName=bold, fontSize=18, leading=22, alignment=TA_CENTER, textColor=TEXT, spaceAfter=1 * mm)
    subtitle = ParagraphStyle("ReportSubtitle", parent=styles["BodyText"], fontName=bold, fontSize=16, leading=20, alignment=TA_CENTER, textColor=TEXT)
    heading = ParagraphStyle("ReportHeading", parent=styles["Heading2"], fontName=bold, fontSize=16, leading=21, textColor=TEXT, spaceBefore=3 * mm, spaceAfter=2 * mm)
    body = ParagraphStyle("ReportBody", parent=styles["BodyText"], fontName=font, fontSize=10, leading=13, textColor=MUTED)
    small = ParagraphStyle("ReportSmall", parent=body, fontSize=9, leading=11, textColor=MUTED)
    paragraph = lambda value, style=body: Paragraph(escape(str(value)), style)

    story = [paragraph("VISION AI DEFECT INSPECTOR", title), paragraph("검사 보고서", subtitle), paragraph(f"생성 시각: {generated.strftime('%Y-%m-%d %H:%M:%S')} (Asia/Seoul) | 세션: {session_id} | 모델: {model_name}", small), Spacer(1, 2 * mm)]
    if unity_screenshot:
        image = _unity_image(unity_screenshot)
        if image:
            story.extend([paragraph("Unity WebGL 현재 화면", heading), image, Spacer(1, 2 * mm)])
    story.extend([_summary_cards(statistics, history, model_name, font, bold), PageBreak()])
    story.extend([paragraph("시스템 성능 지표", heading), _dashboard_row([_performance_panel(statistics, font, bold), _latest_result(history, font, bold)], [88 * mm, 88 * mm]), paragraph("양품/불량 비율", heading), _pie_panel(history, font), PageBreak()])
    story.extend([paragraph("불량률 추이 (실시간)", heading), _trend_panel(history, font, "불량률", "#ef4444"), paragraph("정확도 추이 (실시간)", heading), _trend_panel(history, font, "정확도", "#22c55e"), PageBreak()])
    story.extend([_dashboard_row([_defect_bar_chart(history, font, bold), _heatmap(history, font, bold)], [118 * mm, 58 * mm]), paragraph("검사 이력", heading), _history_table(history, font, bold), Spacer(1, 3 * mm), _system_info_bar(model_name, statistics.average_inference_ms, font), Spacer(1, 2 * mm), paragraph("이 보고서는 다운로드 시점의 대시보드 데이터와 시각화 결과를 포함합니다.", small)])
    if comparison:
        story.extend([PageBreak(), paragraph("MVTec 모델 비교 · 공통 평가 35장", heading)])
        for name, m in comparison.items():
            story.extend([paragraph(name, heading),
                paragraph(" / ".join(f"{key}: {m[key]:.1%}" for key in ("accuracy","precision","recall","f1","auroc"))),
                paragraph(f"유형 정확도: {m['type_accuracy']:.1%} · 평균 {m['mean_ms']:.1f}ms · P95 {m['p95_ms']:.1f}ms · P99 {m['p99_ms']:.1f}ms")])
        story.append(paragraph("공식 테스트 세트를 지도학습용 80장과 평가용 35장으로 재분할한 별도 실험입니다."))
    document.build(story, onFirstPage=_page_background, onLaterPages=_page_background)
    return buffer.getvalue(), filename


def _page_background(canvas, document) -> None:
    canvas.saveState()
    canvas.setFillColor(BG)
    canvas.rect(0, 0, A4[0], A4[1], fill=1, stroke=0)
    canvas.setFillColor(SUBTLE)
    canvas.setFont(_font_name(), 7)
    canvas.drawRightString(A4[0] - 10 * mm, 6 * mm, f"페이지 {document.page}")
    canvas.restoreState()


def _unity_image(data_url: str) -> Image | None:
    try:
        encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
        image = Image(BytesIO(base64.b64decode(encoded)), width=180 * mm, height=101.25 * mm)
        image.hAlign = "CENTER"
        return image
    except Exception:
        return None


def _dashboard_row(items: list[object], widths: list[float]) -> Table:
    table = Table([items], colWidths=widths, hAlign="LEFT")
    table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return table


def _card_style(font: str, size: float, color) -> ParagraphStyle:
    return ParagraphStyle(f"Card{size}{color}", fontName=font, fontSize=size, leading=size + 2, textColor=color)


def _summary_cards(stats: StatisticsResponse, history: list[PredictResponse], model_name: str, font: str, bold: str) -> Table:
    completed = stats.inspection_completed_count or stats.total_count
    good_rate = stats.good_count / completed * 100 if completed else 0
    defect_rate = stats.defect_count / completed * 100 if completed else 0
    fn = sum(item.prediction == "good" and item.ground_truth not in (None, "good") for item in history)
    fn_status = ("주의 필요" if fn else "양호") if stats.labeled_count else "정답 라벨 없음"
    cards = [("전체 스폰", stats.spawned_count, "생성된 제품", "#38bdf8"), ("검사 완료", completed, f"{stats.throughput_ppm:.1f} PPM", "#3b82f6"), ("양품", stats.good_count, f"{good_rate:.1f}%", "#22c55e"), ("불량", stats.defect_count, f"{defect_rate:.1f}%", "#ef4444"), ("미검사/미완료", stats.in_flight_count, "스폰 - 검사 완료", "#f59e0b"), ("평균 추론", f"{stats.average_inference_ms:.1f}ms", f"모델: {model_name}", "#a855f7"), ("미검출(FN)", fn if stats.labeled_count else "N/A", fn_status, "#ef4444" if fn else "#cbd5e1")]
    def make_card(label, value, sub, color):
        content = [[Paragraph(label, _card_style(bold, 9, MUTED))], [Paragraph(str(value), _card_style(bold, 15, colors.HexColor(color)))], [Paragraph(sub, _card_style(font, 9, MUTED))]]
        card = Table(content, colWidths=[34 * mm], rowHeights=[7 * mm, 12 * mm, 8 * mm])
        card.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PANEL), ("BOX", (0, 0), (-1, -1), 0.6, BORDER), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
        return card
    rows = [[make_card(*item) for item in cards[:5]], [make_card(*item) for item in cards[5:]]]
    table = Table(rows, colWidths=[36 * mm] * 5, rowHeights=[29 * mm, 29 * mm], hAlign="LEFT")
    table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return table


def _performance_panel(stats: StatisticsResponse, font: str, bold: str) -> Table:
    values = [("Accuracy", stats.accuracy if stats.labeled_count else None, 98), ("Precision", stats.precision if stats.labeled_count else None, 97), ("Recall", stats.recall if stats.labeled_count else None, 99.5), ("F1-Score", stats.f1_score if stats.labeled_count else None, 98)]
    gauges = [_gauge(label, value, target, font, bold) for label, value, target in values]
    panel = Table([[gauges[0], gauges[1]], [gauges[2], gauges[3]]], colWidths=[41 * mm, 41 * mm], rowHeights=[36 * mm, 36 * mm])
    panel.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PANEL), ("BOX", (0, 0), (-1, -1), 0.6, BORDER), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    return panel


def _gauge(label: str, value: float | None, target: float, font: str, bold: str) -> Drawing:
    drawing = Drawing(40 * mm, 33 * mm)
    cy = 18 * mm
    drawing.add(String(4 * mm, 29 * mm, label, fontName=bold, fontSize=8.5, fillColor=TEXT))
    _draw_arc(drawing, 20 * mm, 13 * mm, 13 * mm, 0, 180, BORDER, 5)
    value_num = value if isinstance(value, (int, float)) else 0
    color = "#22c55e" if value_num >= target else "#eab308" if value_num >= target * 0.95 else "#ef4444"
    _draw_arc(drawing, 20 * mm, 13 * mm, 13 * mm, 0, 180 * min(max(value_num, 0), 100) / 100, colors.HexColor(color), 5)
    drawing.add(String(20 * mm, 10 * mm, f"{value_num:.1f}%" if isinstance(value, (int, float)) else "N/A", fontName=bold, fontSize=12, fillColor=TEXT, textAnchor="middle"))
    return drawing


def _draw_arc(drawing: Drawing, cx: float, cy: float, radius: float, start: float, extent: float, stroke, width: float) -> None:
    points = []
    for index in range(25):
        angle = math.radians(start + extent * index / 24)
        points.append((cx - radius * math.cos(angle), cy + radius * math.sin(angle)))
    for first, second in zip(points, points[1:]):
        drawing.add(Line(first[0], first[1], second[0], second[1], strokeColor=stroke, strokeWidth=width))


def _latest_result(history: list[PredictResponse], font: str, bold: str) -> Table:
    latest = history[0] if history else None
    if not latest:
        body = [[Paragraph("실시간 검사 결과", _card_style(bold, 9, MUTED))], [Paragraph("Unity 검사 대기 중...", _card_style(font, 9, SUBTLE))]]
    else:
        key = "good" if latest.prediction == "good" else latest.defect_type.lower()
        label = DEFECT_LABELS.get(key, latest.defect_type)
        detail = f"<b>{label}</b><br/>{escape(latest.image_id)}<br/>신뢰도: {latest.confidence * 100:.1f}%<br/>추론: {latest.inference_ms:.1f}ms"
        result_color = colors.HexColor("#16a34a" if key == "good" else "#991b1b")
        result_mark = "OK" if key == "good" else "NG"
        result = Table([[Paragraph(result_mark, _card_style(bold, 17, colors.white)), Paragraph(detail, ParagraphStyle("Latest", fontName=font, fontSize=10, leading=14, textColor=TEXT))]], colWidths=[22 * mm, 55 * mm], rowHeights=[27 * mm])
        result.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), result_color), ("BACKGROUND", (1, 0), (1, 0), PANEL), ("BOX", (0, 0), (-1, -1), 0.4, BORDER), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (0, 0), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]))
        pills = []
        for pill_key, pill_label in DEFECT_LABELS.items():
            pill_color = colors.HexColor(DEFECT_COLORS[pill_key]) if pill_key == key else BORDER
            pills.append(Paragraph(pill_label, ParagraphStyle(f"Pill{pill_key}", fontName=font, fontSize=7, leading=9, textColor=colors.white if pill_key == key else MUTED, backColor=colors.HexColor("#172235"), borderColor=pill_color, borderWidth=0.6, borderPadding=2)))
        body = [[Paragraph("실시간 검사 결과", _card_style(bold, 9, MUTED))], [result], [Table([pills], colWidths=[15 * mm] * len(pills), style=TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 1), ("RIGHTPADDING", (0, 0), (-1, -1), 1)]))]]
    table = Table(body, colWidths=[84 * mm], rowHeights=[10 * mm, 48 * mm] + ([10 * mm] if latest else []))
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PANEL), ("BOX", (0, 0), (-1, -1), 0.6, BORDER), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 5)]))
    return table


def _pie_panel(history: list[PredictResponse], font: str) -> Table:
    counts = {key: 0 for key in DEFECT_LABELS}
    for item in history:
        key = "good" if item.prediction == "good" else item.defect_type.lower()
        if key in counts:
            counts[key] += 1
    drawing = Drawing(180 * mm, 58 * mm)
    total = max(1, sum(counts.values()))
    cx, cy, outer, inner = 90 * mm, 34 * mm, 22 * mm, 12 * mm
    start = 0
    for key, count in counts.items():
        if count:
            extent = count / total * 360
            drawing.add(_wedge(cx, cy, outer, start, extent, colors.HexColor(DEFECT_COLORS[key])))
            start += extent
    drawing.add(_wedge(cx, cy, inner, 0, 360, PANEL))
    x = 20 * mm
    for key, count in counts.items():
        if count:
            drawing.add(Rect(x, 4 * mm, 3 * mm, 3 * mm, fillColor=colors.HexColor(DEFECT_COLORS[key]), strokeColor=None))
            drawing.add(String(x + 5 * mm, 4 * mm, f"{DEFECT_LABELS[key]} {count}", fontName=font, fontSize=8.5, fillColor=TEXT))
            x += 31 * mm
    return Table([[drawing]], colWidths=[180 * mm], rowHeights=[60 * mm], style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), PANEL), ("BOX", (0, 0), (-1, -1), 0.6, BORDER), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))


def _wedge(cx, cy, radius, start, extent, fill):
    from reportlab.graphics.shapes import Wedge
    return Wedge(cx, cy, radius, start, start + extent, fillColor=fill, strokeColor=None)


def _trend_panel(history: list[PredictResponse], font: str, label: str, color: str) -> Drawing:
    chronological = list(reversed(history))
    points = []
    for end in range(10, len(chronological) + 1, 10):
        window = chronological[max(0, end - 50):end]
        if label == "불량률":
            value = sum(1 for item in window if item.prediction != "good") / len(window) * 100 if window else 0
        else:
            labeled = [item for item in window if item.ground_truth]
            value = sum(1 for item in labeled if _predicted_class(item) == item.ground_truth) / len(labeled) * 100 if labeled else 0
        points.append((end, value))
    points = points or [(0, 0)]
    drawing = Drawing(180 * mm, 58 * mm)
    drawing.add(Rect(0, 0, 180 * mm, 58 * mm, fillColor=PANEL, strokeColor=BORDER))
    drawing.add(String(6 * mm, 51 * mm, label, fontName=font, fontSize=9, fillColor=TEXT))
    left, bottom, width, height = 18 * mm, 9 * mm, 150 * mm, 35 * mm
    coords = [(left + width * (i / max(1, len(points) - 1)), bottom + height * value / 100) for i, (_, value) in enumerate(points)]
    for tick in (0, 25, 50, 75, 100):
        y = bottom + height * tick / 100
        drawing.add(Line(left, y, left + width, y, strokeColor=BORDER, strokeWidth=0.4))
        drawing.add(String(left - 4 * mm, y - 2, f"{tick}%", fontName=font, fontSize=7.5, fillColor=MUTED, textAnchor="end"))
    for a, b in zip(coords, coords[1:]):
        drawing.add(Line(a[0], a[1], b[0], b[1], strokeColor=colors.HexColor(color), strokeWidth=2))
    step = max(1, math.ceil(len(coords) / 14))
    for i, (x, _) in enumerate(coords):
        if (len(coords) - 1 - i) % step:
            continue
        drawing.add(String(x, bottom - 5 * mm, str(points[i][0]), fontName=font, fontSize=7.5, fillColor=MUTED, textAnchor="middle"))
    return drawing


def _defect_bar_chart(history: list[PredictResponse], font: str, bold: str) -> Drawing:
    keys = ["bent", "color", "flip", "scratch"]
    labels = [DEFECT_LABELS[key] for key in keys]
    values = [sum(1 for item in history if item.prediction != "good" and item.defect_type.lower() == key) for key in keys]
    drawing = Drawing(118 * mm, 68 * mm)
    drawing.add(Rect(0, 0, 118 * mm, 68 * mm, fillColor=PANEL, strokeColor=BORDER))
    drawing.add(String(6 * mm, 61 * mm, "4. 불량 유형별 분포", fontName=bold, fontSize=10, fillColor=TEXT))
    left, bottom, width, height = 15 * mm, 13 * mm, 94 * mm, 40 * mm
    maximum = max(1, max(values))
    for tick in range(0, maximum + 1, max(1, maximum // 4)):
        y = bottom + height * tick / maximum
        drawing.add(Line(left, y, left + width, y, strokeColor=BORDER, strokeWidth=0.4))
        drawing.add(String(left - 3 * mm, y - 2, str(tick), fontName=font, fontSize=7, fillColor=MUTED, textAnchor="end"))
    bar_width = 14 * mm
    for index, (value, key, label) in enumerate(zip(values, keys, labels)):
        x = left + 6 * mm + index * 23 * mm
        drawing.add(Rect(x, bottom, bar_width, height * value / maximum, fillColor=colors.HexColor(DEFECT_COLORS[key]), strokeColor=None))
        drawing.add(String(x + bar_width / 2, bottom - 5 * mm, label, fontName=font, fontSize=7.5, fillColor=TEXT, textAnchor="middle"))
    return drawing


def _heatmap(history: list[PredictResponse], font: str, bold: str) -> Drawing:
    grid = [[0 for _ in range(5)] for _ in range(5)]
    for index, item in enumerate(history):
        if item.prediction == "good":
            continue
        digest = int(hashlib.sha256(f"{item.image_id}-{item.timestamp}-{index}".encode()).hexdigest()[:8], 16)
        grid[digest % 5][(digest // 5) % 5] += 1
    maximum = max(1, max(max(row) for row in grid))
    drawing = Drawing(58 * mm, 68 * mm)
    drawing.add(Rect(0, 0, 58 * mm, 68 * mm, fillColor=PANEL, strokeColor=BORDER))
    drawing.add(String(5 * mm, 61 * mm, "결함 위치 히트맵 (모의)", fontName=bold, fontSize=10, fillColor=TEXT))
    size, start_x, start_y = 8 * mm, 9 * mm, 16 * mm
    for row in range(5):
        for col in range(5):
            value = grid[row][col]
            fill = colors.HexColor("#0f172a") if value == 0 else colors.Color(0.94, 0.27, 0.27, alpha=0.25 + 0.75 * value / maximum)
            drawing.add(Rect(start_x + col * size, start_y + (4 - row) * size, size - 1, size - 1, fillColor=fill, strokeColor=BORDER))
            if value:
                drawing.add(String(start_x + col * size + size / 2, start_y + (4 - row) * size + 2.5 * mm, str(value), fontName=bold, fontSize=7, fillColor=colors.white, textAnchor="middle"))
    drawing.add(String(29 * mm, 7 * mm, "제품 표면 5×5 영역", fontName=font, fontSize=8, fillColor=MUTED, textAnchor="middle"))
    return drawing


def _history_table(history: list[PredictResponse], font: str, bold: str) -> Table:
    rows = [[Paragraph(value, _card_style(bold, 9, TEXT)) for value in ["ID", "판정", "실제", "신뢰도", "추론", "결과"]]]
    for item in history[:20]:
        key = "good" if item.prediction == "good" else item.defect_type.lower()
        actual = DEFECT_LABELS.get(item.ground_truth or "", "라벨 없음")
        result = "-" if not item.ground_truth else "O" if _predicted_class(item) == item.ground_truth else "X"
        rows.append([Paragraph(escape(item.image_id), _card_style(font, 8.5, TEXT)), Paragraph(DEFECT_LABELS.get(key, item.defect_type), _card_style(bold, 8.5, colors.HexColor(DEFECT_COLORS.get(key, "#e8edf5")))), Paragraph(actual, _card_style(font, 8.5, TEXT)), Paragraph(f"{item.confidence * 100:.1f}%", _card_style(font, 8.5, TEXT)), Paragraph(f"{item.inference_ms:.1f}ms", _card_style(font, 8.5, TEXT)), Paragraph(result, _card_style(bold, 10, colors.HexColor("#22c55e" if result == "O" else "#ef4444" if result == "X" else "#64748b")))])
    table = Table(rows, colWidths=[52 * mm, 27 * mm, 27 * mm, 25 * mm, 25 * mm, 24 * mm], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PANEL), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#172238")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PANEL, colors.HexColor("#0c1322")]), ("LINEBELOW", (0, 0), (-1, -1), 0.35, BORDER), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return table


def _system_info_bar(model_name: str, average_ms: float, font: str) -> Table:
    total_delay = 80 + average_ms
    values = [[Paragraph("시뮬레이터: <font color='#60a5fa'>Unity 6</font> · 물리 스텝 20ms", _card_style(font, 8, TEXT)), Paragraph("카메라: 5MP GigE · 30fps · HW Trigger", _card_style(font, 8, TEXT)), Paragraph(f"AI 모델: <font color='#c084fc'>{escape(model_name)}</font>", _card_style(font, 8, TEXT))], [Paragraph("PLC: Modbus TCP · 10ms cycle", _card_style(font, 8, TEXT)), Paragraph("액추에이터: 공압 50ms", _card_style(font, 8, TEXT)), Paragraph(f"총 지연: <font color='#4ade80'>{total_delay:.0f}ms</font> / 200ms", _card_style(font, 8, TEXT))]]
    table = Table(values, colWidths=[60 * mm, 60 * mm, 60 * mm], rowHeights=[8 * mm, 8 * mm])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PANEL), ("BOX", (0, 0), (-1, -1), 0.6, BORDER), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return table


def _predicted_class(item: PredictResponse) -> str:
    return "good" if item.prediction == "good" else item.defect_type.lower()
