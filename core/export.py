import io
import re
from functools import lru_cache
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from core.models import Notes

FONT_FOLDER = Path(__file__).resolve().parent.parent / "assets" / "fonts"
TEXT_COLOR = colors.HexColor("#18181b")
MUTED_COLOR = colors.HexColor("#71717a")
HIGHLIGHT_COLOR = colors.HexColor("#fbf3e4")
BORDER_COLOR = colors.HexColor("#e4e4e7")


def line_with_pages(line) -> str:
    return f"{line.text} (p. {', '.join(map(str, line.pages))})" if line.pages else line.text


def notes_markdown(notes: Notes) -> str:
    lines = [f"# {notes.title}", "", notes.summary, ""]
    for section in notes.sections:
        lines += [f"## {section.heading}"] + [f"- {line_with_pages(point)}" for point in section.points] + [""]
    lines += ["## Key terms"] + [f"- **{term.term}**: {term.meaning}" for term in notes.key_terms] + [""]
    lines += ["## Must remember"] + [f"- {line_with_pages(fact)}" for fact in notes.remember]
    return "\n".join(lines)


def safe_filename(title: str) -> str:
    name = " ".join(re.sub(r'[\\/:*?"<>|\x00-\x1f]', " ", title).split()).strip(". ")
    return name[:80] or "notes"


@lru_cache(maxsize=1)
def register_fonts():
    pdfmetrics.registerFont(TTFont("DejaVuSans", FONT_FOLDER / "DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", FONT_FOLDER / "DejaVuSans-Bold.ttf"))
    pdfmetrics.registerFontFamily("DejaVuSans", normal="DejaVuSans", bold="DejaVuSans-Bold",
                                  italic="DejaVuSans", boldItalic="DejaVuSans-Bold")


def pdf_styles() -> dict:
    body = ParagraphStyle("body", fontName="DejaVuSans", fontSize=10.5, leading=15, textColor=TEXT_COLOR)
    return {
        "title": ParagraphStyle("title", parent=body, fontName="DejaVuSans-Bold", fontSize=20, leading=25,
                                spaceAfter=6),
        "heading": ParagraphStyle("heading", parent=body, fontName="DejaVuSans-Bold", fontSize=13, leading=17,
                                  spaceBefore=12, spaceAfter=4),
        "body": body,
        "bullet": ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2),
        "note": ParagraphStyle("note", parent=body, fontSize=9, leading=12, textColor=MUTED_COLOR, spaceBefore=4),
    }


def with_pages_markup(line) -> str:
    pages = f' <font color="#71717a">(p. {", ".join(map(str, line.pages))})</font>' if line.pages else ""
    return escape(line.text) + pages


def check_note(notes: Notes) -> str:
    check = notes.check
    if check.mode == "offline":
        return "Made from the PDF's own sentences, without Gemini."
    total_claims = check.passed + check.replaced
    note = f"Written by Gemini from {check.passages} passages; {check.passed} of {total_claims} claims passed the fact check"
    return note + (f", {check.replaced} were replaced with sentences from the PDF." if check.replaced else ".")


def bullets(lines: list[str], style) -> list:
    return [Paragraph(line, style, bulletText="•") for line in lines]


def draw_footer(canvas, document):
    canvas.saveState()
    canvas.setFont("DejaVuSans", 8)
    canvas.setFillColor(MUTED_COLOR)
    canvas.drawString(document.leftMargin, 12 * mm, "Made with AI Notes Maker")
    canvas.drawRightString(A4[0] - document.rightMargin, 12 * mm, f"Page {document.page}")
    canvas.restoreState()


def notes_pdf(notes: Notes) -> bytes:
    register_fonts()
    styles = pdf_styles()
    story = [Paragraph(escape(notes.title), styles["title"]), Paragraph(escape(notes.summary), styles["body"]),
             Paragraph(escape(check_note(notes)), styles["note"])]

    if notes.remember:
        box_content = [Paragraph("Must remember", styles["heading"])]
        box_content += bullets([with_pages_markup(fact) for fact in notes.remember], styles["bullet"])
        box = Table([[box_content]], colWidths=["100%"])
        box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), HIGHLIGHT_COLOR),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                                 ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
        story += [Spacer(1, 10), box]

    if notes.key_terms:
        story.append(Paragraph("Key terms", styles["heading"]))
        story += bullets([f"<b>{escape(term.term)}</b>: {escape(term.meaning)}" for term in notes.key_terms],
                         styles["bullet"])

    for section in notes.sections:
        heading = Paragraph(escape(section.heading), styles["heading"])
        points = bullets([with_pages_markup(point) for point in section.points], styles["bullet"])
        story.append(KeepTogether([heading, *points[:2]]))
        story += points[2:]

    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, title=notes.title, author="AI Notes Maker", leftMargin=20 * mm,
                      rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=22 * mm).build(
        story, onFirstPage=draw_footer, onLaterPages=draw_footer)
    return buffer.getvalue()
