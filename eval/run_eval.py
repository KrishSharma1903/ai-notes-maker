import json
import sys
import time
from pathlib import Path

EVAL_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_FOLDER.parent))
sys.path.insert(0, str(EVAL_FOLDER))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from build_sample import build
from core import facts, ingest, nli

claims = json.loads((EVAL_FOLDER / "claims.json").read_text(encoding="utf-8"))
chunks = ingest.chunk_pages(ingest.read_pages(build()))
print(f"{len(chunks)} passages from {len({chunk['page'] for chunk in chunks})} pages\n")


results = {}


def page_text(page):
    return " ".join(chunk["text"] for chunk in chunks if chunk["page"] == page)


def page_sentences(page):
    sentences = []
    for chunk in chunks:
        if chunk["page"] == page:
            sentences += [sentence for sentence in chunk["sentences"] if sentence not in sentences]
    return sentences


KINDS = ("number", "swap", "invented", "flipped")
GUARDS = {"old guard": None, "old guard + NLI": nli.MIN_ENTAILMENT, "old guard + NLI at 0.85 (secondary)": 0.85}

test_claims = [{**claim, "kind": "supported"} for claim in claims["supported"] if claim["split"] == "test"]
test_claims += [claim for claim in claims["made_up"] if claim["split"] == "test"]

print("\nFACT GUARD (test claims only; NLI threshold and premises were chosen on dev)")
started = time.perf_counter()
model = nli.nli_model()
load_seconds = time.perf_counter() - started
if model is None:
    print("  NLI model unavailable: only the old guard is reported")
    GUARDS = {"old guard": None}

rows = []
nli_seconds = 0.0
for claim in test_claims:
    old_problems = facts.check(claim["claim"], page_text(claim["page"]))
    entailment = None
    if not old_problems and model is not None:
        started = time.perf_counter()
        entailment = nli.best_entailment(claim["claim"], page_sentences(claim["page"]))
        nli_seconds += time.perf_counter() - started
    rows.append((claim, old_problems, entailment))
checked_by_nli = sum(entailment is not None for _, _, entailment in rows)


def rejected(row, threshold):
    claim, old_problems, entailment = row
    return bool(old_problems) or (threshold is not None and entailment is not None and entailment < threshold)


def count(group_rows, threshold, want_rejected):
    right = sum(rejected(row, threshold) == want_rejected for row in group_rows)
    return {"count": right, "total": len(group_rows), "share": right / len(group_rows)}


def guard_report(threshold):
    true_rows = [row for row in rows if row[0]["kind"] == "supported"]
    made_up_rows = [row for row in rows if row[0]["kind"] != "supported"]
    report = {"nli_threshold": threshold, "true_claims_kept": count(true_rows, threshold, False)}
    for kind in KINDS:
        report[f"{kind}_caught"] = count([row for row in made_up_rows if row[0]["kind"] == kind], threshold, True)
    report["made_up_caught"] = count(made_up_rows, threshold, True)
    formula_rows = [row for row in rows if row[0].get("formula")]
    report["formula_true_kept"] = count([row for row in formula_rows if row[0]["kind"] == "supported"], threshold, False)
    report["formula_made_up_caught"] = count([row for row in formula_rows if row[0]["kind"] != "supported"],
                                             threshold, True)
    return report


def fraction(result):
    return f"{result['count']}/{result['total']}"


reports = {name: guard_report(threshold) for name, threshold in GUARDS.items()}
columns = ["true_claims_kept", *[f"{kind}_caught" for kind in KINDS], "made_up_caught"]
print(f"  {'':37} {'true kept':>9} {'number':>7} {'swap':>6} {'invented':>8} {'flipped':>7} {'all made-up':>11}")
for name, report in reports.items():
    cells = [fraction(report[column]) for column in columns]
    print(f"  {name:37} {cells[0]:>9} {cells[1]:>7} {cells[2]:>6} {cells[3]:>8} {cells[4]:>7} {cells[5]:>11}")

print(f"\n  {'chemical-formula claims (also counted above)':45} {'true kept':>9} {'made-up caught':>14}")
for name, report in reports.items():
    print(f"  {name:45} {fraction(report['formula_true_kept']):>9} {fraction(report['formula_made_up_caught']):>14}")

headline = "old guard + NLI" if "old guard + NLI" in reports else "old guard"
print(f"\n  mistakes of the {headline}:")
for row in rows:
    claim, old_problems, entailment = row
    if rejected(row, GUARDS[headline]) == (claim["kind"] == "supported"):
        reason = "; ".join(old_problems) if old_problems else (
            "NLI unavailable" if entailment is None else f"entailment {entailment:.2f}")
        outcome = "wrongly rejected" if claim["kind"] == "supported" else "slipped through"
        print(f"    {outcome} ({claim['kind']}, {reason}): {claim['claim']!r}")

results["guard"] = {"split": "test", "nli_model": nli.NLI_MODEL if model is not None else None, **reports}
if model is not None:
    results["guard"]["nli_load_seconds"] = round(load_seconds, 1)
    results["guard"]["claims_checked_by_nli"] = checked_by_nli
    results["guard"]["nli_ms_per_checked_claim"] = round(1000 * nli_seconds / checked_by_nli)
    results["guard"]["nli_ms_per_claim_overall"] = round(1000 * nli_seconds / len(rows))
    print(f"\n  time: loading the NLI model took {load_seconds:.1f} s (once per app start)")
    print(f"        {checked_by_nli} of {len(rows)} test claims passed the old checks and went to NLI")
    print(f"        NLI added {1000 * nli_seconds / checked_by_nli:.0f} ms per claim it checked on CPU "
          f"({1000 * nli_seconds / len(rows):.0f} ms averaged over all test claims)")

(EVAL_FOLDER / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
