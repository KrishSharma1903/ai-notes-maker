import io
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

MATERIAL = Path(__file__).with_name("sample_material.txt")


def draw_footer(canvas, document):
    canvas.drawString(72, 40, f"General Science Revision Booklet - page {document.page}")


def build() -> bytes:
    styles = getSampleStyleSheet()
    story = []
    for block in MATERIAL.read_text(encoding="utf-8").split("=== ")[1:]:
        heading, *paragraphs = block.strip().splitlines()
        story.append(Paragraph(heading, styles["Heading1"]))
        story += [Paragraph(paragraph, styles["BodyText"]) for paragraph in paragraphs]
        story.append(PageBreak())
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4).build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
    return buffer.getvalue()
