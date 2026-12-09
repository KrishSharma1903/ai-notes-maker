import io

from pypdf import PdfReader, PdfWriter


def page_count(pdf_bytes: bytes) -> int:
    return len(PdfReader(io.BytesIO(pdf_bytes)).pages)


def pick_pages(pdf_bytes: bytes, page_indexes: list[int]) -> bytes:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    writer = PdfWriter()
    for page_index in page_indexes:
        writer.add_page(reader.pages[page_index])
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def slice_pages(pdf_bytes: bytes, first: int, last: int) -> bytes:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    if first == 1 and last == len(reader.pages):
        return pdf_bytes
    writer = PdfWriter()
    for page_index in range(first - 1, last):
        writer.add_page(reader.pages[page_index])
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()
