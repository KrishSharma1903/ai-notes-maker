import io
import re
from collections import Counter

from pypdf import PdfReader

CHUNK_WORDS = 120
MIN_PAGE_WORDS = 25
REPEAT_SHARE = 0.5

SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")
BULLET = re.compile(r"^\s*[-•▪◦*–]\s*")
SENTENCE_FINISHED = re.compile(r"[.!?।][\"'”’)\]]*$")


def line_shape(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def remove_repeated_lines(pages: list[str]) -> list[str]:
    if len(pages) < 4:
        return pages
    pages_with_line = Counter(shape for page in pages for shape in {line_shape(line) for line in page.splitlines()} if shape)
    limit = REPEAT_SHARE * len(pages)
    return ["\n".join(line for line in page.splitlines() if pages_with_line[line_shape(line)] <= limit)
            for page in pages]


def read_pdf(pdf_bytes: bytes) -> tuple[list[str], list[int]]:
    texts, unreadable = [], []
    for page_index, page in enumerate(PdfReader(io.BytesIO(pdf_bytes)).pages):
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            texts.append("")
            unreadable.append(page_index)
    return remove_repeated_lines(texts), unreadable


def read_pages(pdf_bytes: bytes) -> list[str]:
    return read_pdf(pdf_bytes)[0]


def pages_to_transcribe(pdf_bytes: bytes, pages: list[str]) -> list[int]:
    reader = PdfReader(io.BytesIO(pdf_bytes))

    def has_picture(page_index):
        try:
            return len(reader.pages[page_index].images) > 0
        except Exception:
            return True

    return [page_index for page_index, text in enumerate(pages)
            if len(text.split()) < MIN_PAGE_WORDS and has_picture(page_index)]


SECTION_NUMBER = re.compile(r"^\d+(?:\.\d+)*\s+")  # "8.2 CELL THEORY", and page headers like "88 BIOLOGY"
POINT_NUMBER = re.compile(r"^\d+\.\d+(?:\.\d+)*\s+(?=[A-Z])")  # "4.3 Force depends on ..." -> "Force depends on ..."


def is_heading(line: str) -> bool:
    numbered = SECTION_NUMBER.match(line.strip())
    line = SECTION_NUMBER.sub("", line.strip())
    words = line.split()
    if not 1 <= len(words) <= 8 or line[-1] in (".,;:!" if numbered else ".,;:?!") or not line[0].isalpha():
        return False
    long_words = [word for word in words if len(word) > 3]
    return bool(long_words) and all(word[0].isupper() for word in long_words)


def sentences(text: str) -> list[str]:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    blocks, current = [], []
    for line in text.splitlines():
        if BULLET.match(line) or is_heading(line):
            blocks.append(" ".join(current))
            current = []
            if not is_heading(line):
                current = [BULLET.sub("", line)]
        elif line.strip():
            current.append(line.strip())
        else:
            blocks.append(" ".join(current))
            current = []
    blocks.append(" ".join(current))
    return [POINT_NUMBER.sub("", sentence.strip()) for block in blocks for sentence in SENTENCE_END.split(block)
            if len(POINT_NUMBER.sub("", sentence.strip()).split()) >= 3]


def join_page_breaks(page_sentences: list[list[str]]) -> list[list[str]]:
    joined = [list(sentences_on_page) for sentences_on_page in page_sentences]
    for this_page, next_page in zip(joined, joined[1:]):
        if this_page and next_page and not SENTENCE_FINISHED.search(this_page[-1]):
            whole_sentence = f"{this_page[-1]} {next_page[0]}"
            this_page[-1] = next_page[0] = whole_sentence
    return joined


def chunk_pages(pages: list[str], first_page: int = 1) -> list[dict]:
    chunks = []
    page_sentences = join_page_breaks([sentences(text) for text in pages])

    def add_chunk(page_number, heading, group):
        chunks.append({"id": len(chunks), "page": page_number, "heading": heading, "text": " ".join(group),
                       "sentences": list(group)})

    heading = ""
    for page_number, text in enumerate(pages, first_page):
        headings_on_page = [line.strip() for line in text.splitlines() if is_heading(line)]
        heading = headings_on_page[0] if headings_on_page else heading
        group, word_count = [], 0
        for sentence in page_sentences[page_number - first_page]:
            if group and word_count + len(sentence.split()) > CHUNK_WORDS:
                add_chunk(page_number, heading, group)
                group, word_count = group[-1:], len(group[-1].split())
            group.append(sentence)
            word_count += len(sentence.split())
        if group:
            add_chunk(page_number, heading, group)
    return chunks
