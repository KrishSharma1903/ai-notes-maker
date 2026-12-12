import json
import sys
import time
from pathlib import Path

EVAL_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_FOLDER.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from core import facts, nli, pipeline

REAL_FOLDER = EVAL_FOLDER / "real_pdfs"
drafts = json.loads((REAL_FOLDER / "drafts.json").read_text(encoding="utf-8"))
labels = json.loads((REAL_FOLDER / "labels.json").read_text(encoding="utf-8"))
GUARDS = {"old guard": None, "old guard + NLI": nli.MIN_ENTAILMENT}
KINDS = ("number", "swap", "invented", "flipped")

model = nli.nli_model()
if model is None:
    print("NLI model unavailable: only the old guard is reported")
    GUARDS = {"old guard": None}


def score(claim, sources, evidence, english, meaning_claim=None):
    cited = pipeline.cited_passages(sources, evidence)
    old_problems = facts.check(claim, " ".join(chunk["text"] for chunk in cited), english)
    entailment = None
    if english and not old_problems and model is not None:
        entailment = nli.best_entailment(meaning_claim or claim, pipeline.passage_sentences(cited))
    return old_problems, entailment


def rejected(row, threshold):
    return bool(row["old_problems"]) or (
        threshold is not None and row["entailment"] is not None and row["entailment"] < threshold)


rows = []
started = time.perf_counter()
for name, chapter in drafts.items():
    chapter_labels = labels["gemini"][name]
    for index, claim in enumerate(chapter["claims"]):
        label, why = chapter_labels.get(str(index), ["true", ""])
        old_problems, entailment = score(claim["text"], claim["sources"], chapter["evidence"], chapter["english"],
                                         claim.get("meaning_text"))
        rows.append({"chapter": name, "source": "gemini", "label": label, "kind": label, "part": claim["part"],
                     "claim": claim["text"], "old_problems": old_problems, "entailment": entailment, "why": why})
    for made_up in labels["made_up"][name]:
        old_problems, entailment = score(made_up["claim"], made_up["sources"], chapter["evidence"],
                                         chapter["english"])
        rows.append({"chapter": name, "source": "made up", "label": "made up", "kind": made_up["kind"],
                     "claim": made_up["claim"], "old_problems": old_problems, "entailment": entailment, "why": ""})
seconds = time.perf_counter() - started


def count(group, threshold, want_rejected):
    right = sum(rejected(row, threshold) == want_rejected for row in group)
    return {"count": right, "total": len(group)}


def fraction(result):
    return f"{result['count']}/{result['total']}" if result["total"] else "-"


def report(threshold):
    gemini_true = [row for row in rows if row["label"] == "true"]
    made_up = [row for row in rows if row["label"] == "made up"]
    result = {"true_gemini_claims_kept": count(gemini_true, threshold, False)}
    for name in drafts:
        result[f"{name}_true_kept"] = count([row for row in gemini_true if row["chapter"] == name], threshold, False)
    result["false_gemini_claims_caught"] = count([row for row in rows if row["label"] == "false"], threshold, True)
    result["unclear_gemini_claims_rejected"] = count([row for row in rows if row["label"] == "unclear"], threshold, True)
    result["outside_gemini_claims_rejected"] = count([row for row in rows if row["label"] == "outside"], threshold, True)
    for kind in KINDS:
        result[f"{kind}_caught"] = count([row for row in made_up if row["kind"] == kind], threshold, True)
    result["made_up_caught"] = count(made_up, threshold, True)
    return result


reports = {name: report(threshold) for name, threshold in GUARDS.items()}
print(f"{len(rows)} claims from {len(drafts)} NCERT chapters, NLI threshold {nli.MIN_ENTAILMENT} (fixed before)\n")
print(f"  {'':17} {'true kept':>9} " + " ".join(f"{name:>8}" for name in drafts) +
      f" {'number':>7} {'swap':>6} {'invented':>8} {'flipped':>7} {'all made-up':>11}")
for name, result in reports.items():
    chapters = " ".join(f"{fraction(result[f'{chapter}_true_kept']):>8}" for chapter in drafts)
    kinds = " ".join(f"{fraction(result[f'{kind}_caught']):>{width}}" for kind, width in zip(KINDS, (7, 6, 8, 7)))
    print(f"  {name:17} {fraction(result['true_gemini_claims_kept']):>9} {chapters} {kinds} "
          f"{fraction(result['made_up_caught']):>11}")

print("\n  Gemini claims that are not plainly true (rejected / total):")
for name, result in reports.items():
    print(f"  {name:17} false {fraction(result['false_gemini_claims_caught'])}, "
          f"unclear {fraction(result['unclear_gemini_claims_rejected'])}, "
          f"outside the passages {fraction(result['outside_gemini_claims_rejected'])}")

headline = list(GUARDS)[-1]
print(f"\n  every result of the {headline} that isn't plainly right:")
for row in rows:
    is_rejected = rejected(row, GUARDS[headline])
    if row["label"] in ("true", "made up") and is_rejected == (row["label"] == "true"):
        outcome = "wrongly rejected" if row["label"] == "true" else "slipped through"
    elif row["label"] in ("false", "unclear", "outside"):
        outcome = f"{row['label']}, {'rejected' if is_rejected else 'kept'}"
    else:
        continue
    reason = "; ".join(row["old_problems"]) if row["old_problems"] else (
        "NLI unavailable" if row["entailment"] is None else f"entailment {row['entailment']:.2f}")
    print(f"    {outcome} ({row['chapter']} {row['kind']}, {reason}): {row['claim']!r}")

checked = sum(row["entailment"] is not None for row in rows)
print(f"\n  {checked} of {len(rows)} claims passed the old checks and went to NLI; scoring took {seconds:.0f} s")
results = {"split": "test", "chapters": {name: chapter["subject"] for name, chapter in drafts.items()},
           "nli_model": nli.NLI_MODEL if model is not None else None, **reports}
(EVAL_FOLDER / "real_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
