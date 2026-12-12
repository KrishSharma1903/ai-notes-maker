import json
import sys
import time
from pathlib import Path

EVAL_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_FOLDER.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from core import ai, pipeline

REAL_FOLDER = EVAL_FOLDER / "real_pdfs"
CHAPTERS = {"kebo108": "Biology", "keph104": "Physics", "kech103": "Chemistry", "jess102": "Geography"}
DETAIL = "Balanced"


def claims_of(draft) -> list[dict]:
    claims = [{"part": "point", "text": point.text, "sources": point.sources}
              for section in draft.sections for point in section.points]
    claims += [{"part": "remember", "text": point.text, "sources": point.sources} for point in draft.remember]
    claims += [{"part": "term", "text": f"{term.term} {term.meaning}", "meaning_text": f"{term.term}: {term.meaning}",
                "sources": term.sources} for term in draft.key_terms]
    return claims


drafts_file = REAL_FOLDER / "drafts.json"
drafts = json.loads(drafts_file.read_text(encoding="utf-8")) if drafts_file.exists() else {}
for name, subject in CHAPTERS.items():
    if name in drafts:
        print(f"{name}: already collected, skipped")
        continue
    started = time.perf_counter()
    document = pipeline.load((REAL_FOLDER / f"{name}.pdf").read_bytes())
    topic_count, limit = pipeline.NOTES_SIZE[DETAIL]
    evidence = pipeline.pick_evidence(document, topic_count, limit)
    draft = ai.write_notes(pipeline.number_passages(evidence), DETAIL)
    drafts[name] = {"subject": subject, "unread_pages": document.unread, "english": document.english,
                    "evidence": evidence, "title": draft.title, "claims": claims_of(draft)}
    drafts_file.write_text(json.dumps(drafts, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{name}: {len(drafts[name]['claims'])} claims from {len(evidence)} passages "
          f"in {time.perf_counter() - started:.0f} s, unread pages {document.unread}")
