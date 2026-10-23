"""PDF report generation for SafeLink scan results."""

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _text(value):
    """Escape dynamic values before placing them in a ReportLab Paragraph."""

    return escape(str(value or ""))


def _threat_check_label(details):
    """Format the external result without claiming no-match means safe."""

    if details.get("matched"):
        return f"Possible {details.get('threat_type', 'known')} threat reported"
    if details.get("status") == "checked":
        return "No known match returned; not proof of safety"
    if details.get("status") == "disabled":
        return "Not configured"
    return "Unavailable"


def build_scan_report(result):
    """Return a polished PDF report as an in-memory byte stream."""

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=16 * mm,
        title="SafeLink URL Scan Report",
        author="SafeLink",
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=25,
        leading=30,
        textColor=colors.HexColor("#123a70"),
        alignment=TA_CENTER,
        spaceAfter=5 * mm,
    ))
    styles.add(ParagraphStyle(
        name="Subtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#64748b"),
        alignment=TA_CENTER,
        spaceAfter=9 * mm,
    ))
    styles.add(ParagraphStyle(
        name="Section",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=5 * mm,
        spaceAfter=3 * mm,
    ))
    styles.add(ParagraphStyle(
        name="BodySmall",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#475569"),
    ))
    styles.add(ParagraphStyle(
        name="Cell",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#334155"),
    ))

    verdict = str(result.get("verdict", "unknown")).title()
    risk = str(result.get("risk_level", "unknown")).title()
    confidence = float(result.get("confidence", 0))
    verdict_color = "#b42318" if verdict.lower() == "phishing" else "#15803d"
    risk_color = {
        "High": "#b42318",
        "Medium": "#a16207",
        "Low": "#15803d",
    }.get(risk, "#475569")

    story = [
        Paragraph("SafeLink", styles["ReportTitle"]),
        Paragraph("AI-based phishing URL assessment report", styles["Subtitle"]),
    ]

    summary = Table([
        [Paragraph("Prediction", styles["Cell"]), Paragraph(f"<b><font color='{verdict_color}'>{_text(verdict)}</font></b>", styles["Cell"])],
        [Paragraph("Risk level", styles["Cell"]), Paragraph(f"<b><font color='{risk_color}'>{_text(risk)}</font></b>", styles["Cell"])],
        [Paragraph("Estimated phishing probability", styles["Cell"]), Paragraph(f"<b>{confidence:.1f}%</b>", styles["Cell"])],
        [Paragraph("URL", styles["Cell"]), Paragraph(_text(result.get("url")), styles["Cell"])],
        [Paragraph("Assessment method", styles["Cell"]), Paragraph(_text(result.get("source")), styles["Cell"])],
        [Paragraph("External threat check", styles["Cell"]), Paragraph(_text(_threat_check_label(result.get("threat_intelligence", {}))), styles["Cell"])],
    ], colWidths=[57 * mm, 112 * mm])
    summary.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#e2e8f0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.extend([summary, Spacer(1, 3 * mm)])

    explanation = result.get("explanation", {})
    warnings = explanation.get("warning_signals", [])
    positives = explanation.get("positive_signals", [])

    story.append(Paragraph("Warning signs", styles["Section"]))
    if warnings:
        warning_rows = [[Paragraph(f"- {_text(item)}", styles["Cell"])] for item in warnings]
        warning_table = Table(warning_rows, colWidths=[169 * mm])
        warning_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff3f0")),
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#f0b8b0")),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.append(warning_table)
    else:
        story.append(Paragraph("No prominent URL-structure warning signs were found.", styles["BodySmall"]))

    story.append(Paragraph("Reassuring signals", styles["Section"]))
    if positives:
        positive_rows = [[Paragraph(f"- {_text(item)}", styles["Cell"])] for item in positives]
        positive_table = Table(positive_rows, colWidths=[169 * mm])
        positive_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef8ef")),
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#b6d9bc")),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.append(positive_table)

    story.append(Paragraph("Important limitation", styles["Section"]))
    story.append(Paragraph(
        "This is an automated security assessment, not a guarantee. "
        "HTTPS is helpful but does not prove that a website is safe. "
        "A legitimate website can be compromised, and a new phishing website may not yet be known to the model.",
        styles["BodySmall"],
    ))

    document.build(story)
    buffer.seek(0)
    return buffer
