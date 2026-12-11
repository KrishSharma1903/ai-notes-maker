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

LABELS = ["contradiction", "entailment", "neutral"]
KINDS = ["supported", "number", "swap", "invented", "flipped"]

claims = json.loads((EVAL_FOLDER / "claims.json").read_text(encoding="utf-8"))
chunks = ingest.chunk_pages(ingest.read_pages(build()))


def page_text(page):
    return " ".join(chunk["text"] for chunk in chunks if chunk["page"] == page)


def page_sentences(page):
    sentences = []
    for chunk in chunks:
        if chunk["page"] == page:
            sentences += [sentence for sentence in chunk["sentences"] if sentence not in sentences]
    return sentences


dev_claims = [{**claim, "kind": "supported"} for claim in claims["supported"] if claim["split"] == "dev"]
dev_claims += [claim for claim in claims["made_up"] if claim["split"] == "dev"]

model = nli.nli_model()
assert [model.config.id2label[index] for index in range(3)] == LABELS


def score_against_page(claim):
    scores = model.predict([(page_text(claim["page"]), claim["claim"])], apply_softmax=True)[0]
    return {label: float(score) for label, score in zip(LABELS, scores)}


def score_against_each_sentence(claim):
    sentences = page_sentences(claim["page"])
    scores = model.predict([(sentence, claim["claim"]) for sentence in sentences], apply_softmax=True)
    return {"contradiction": float(scores[:, 0].max()), "entailment": float(scores[:, 1].max()),
            "neutral": float(scores[:, 2].min())}


def verdict(scores):
    return max(LABELS, key=lambda label: scores[label])


def show(title, results, seconds_per_claim):
    print(f"===== {title}: {seconds_per_claim * 1000:.0f} ms per claim on CPU =====\n")
    print(f"{'kind':10} {'contra':>6} {'entail':>6} {'neutral':>7}  verdict        claim")
    for kind in KINDS:
        rows = [(claim, scores) for claim, scores in results if claim["kind"] == kind]
        for claim, scores in sorted(rows, key=lambda row: -row[1]["entailment"]):
            print(f"{kind:10} {scores['contradiction']:6.2f} {scores['entailment']:6.2f} {scores['neutral']:7.2f}  "
                  f"{verdict(scores):13}  {claim['claim'][:70]}")
        print()

    print("AVERAGES PER KIND")
    print(f"{'kind':10} {'count':>5} {'contra':>6} {'entail':>6} {'neutral':>7}  verdicts")
    for kind in KINDS:
        group = [scores for claim, scores in results if claim["kind"] == kind]
        averages = [sum(scores[label] for scores in group) / len(group) for label in LABELS]
        verdicts = {label: sum(verdict(scores) == label for scores in group) for label in LABELS}
        print(f"{kind:10} {len(group):5} {averages[0]:6.2f} {averages[1]:6.2f} {averages[2]:7.2f}  {verdicts}")

    true_scores = [scores for claim, scores in results if claim["kind"] == "supported"]
    made_up_scores = [scores for claim, scores in results if claim["kind"] != "supported"]
    print("\nSEPARATION")
    print(f"  lowest entailment of a true claim: {min(scores['entailment'] for scores in true_scores):.2f}")
    print(f"  highest entailment of a made-up claim: {max(scores['entailment'] for scores in made_up_scores):.2f}")
    print(f"  highest contradiction of a true claim: {max(scores['contradiction'] for scores in true_scores):.2f}")
    for cutoff in (0.3, 0.5, 0.7):
        kept = sum(scores["entailment"] >= cutoff for scores in true_scores)
        caught = sum(scores["entailment"] < cutoff for scores in made_up_scores)
        print(f"  reject if entailment < {cutoff}:    true kept {kept:2}/{len(true_scores)}, "
              f"made-up caught {caught:2}/{len(made_up_scores)}")
    for cutoff in (0.5, 0.7, 0.9):
        kept = sum(scores["contradiction"] < cutoff for scores in true_scores)
        caught = sum(scores["contradiction"] >= cutoff for scores in made_up_scores)
        print(f"  reject if contradiction >= {cutoff}: true kept {kept:2}/{len(true_scores)}, "
              f"made-up caught {caught:2}/{len(made_up_scores)}")
    print("\n")


for title, score in (("PREMISE = WHOLE PAGE", score_against_page),
                     ("PREMISE = EACH SENTENCE OF THE PAGE (best entailment, strongest contradiction)",
                      score_against_each_sentence)):
    started = time.perf_counter()
    results = [(claim, score(claim)) for claim in dev_claims]
    show(title, results, (time.perf_counter() - started) / len(dev_claims))


THRESHOLDS = [step / 20 for step in range(1, 20)]


def guard_decisions(with_pairs):
    rows = []
    for claim in dev_claims:
        old_problems = facts.check(claim["claim"], page_text(claim["page"]))
        entailment = None if old_problems else nli.best_entailment(claim["claim"], page_sentences(claim["page"]), with_pairs)
        rows.append((claim, bool(old_problems), entailment))
    return rows


def rejected(row, threshold):
    claim, old_rejects, entailment = row
    return old_rejects or entailment < threshold


def right_decisions(rows, threshold):
    true_rows = [row for row in rows if row[0]["kind"] == "supported"]
    made_up_rows = [row for row in rows if row[0]["kind"] != "supported"]
    kept = sum(not rejected(row, threshold) for row in true_rows)
    caught = sum(rejected(row, threshold) for row in made_up_rows)
    return kept, len(true_rows), caught, len(made_up_rows)


def widest_gap_threshold(rows):
    scores = sorted(entailment for claim, old_rejects, entailment in rows if not old_rejects)
    lowest_true = min(entailment for claim, old_rejects, entailment in rows
                      if not old_rejects and claim["kind"] == "supported")
    below = [score for score in scores if score <= lowest_true]
    width, lower, upper = max((upper - lower, lower, upper) for lower, upper in zip(below, below[1:]))
    return round((lower + upper) / 2, 1), lower, upper


print("===== CHOOSING THE GUARD'S THRESHOLD ON DEV (old checks first, then NLI) =====")
print("rule: the middle of the widest empty gap below the lowest true claim, rounded to one decimal")
print("score = share of true claims kept + share of made-up claims caught\n")
choices = []
for with_pairs in (False, True):
    rows = guard_decisions(with_pairs)
    old_only = right_decisions(rows, 0.0)
    print(f"premises: single sentences{' + neighbouring pairs' if with_pairs else ''}")
    print(f"  old guard alone:    true kept {old_only[0]:2}/{old_only[1]}, made-up caught {old_only[2]:2}/{old_only[3]}")
    for threshold in THRESHOLDS:
        kept, true_count, caught, made_up_count = right_decisions(rows, threshold)
        print(f"  threshold {threshold:.2f}:     true kept {kept:2}/{true_count}, "
              f"made-up caught {caught:2}/{made_up_count}  score {kept / true_count + caught / made_up_count:.3f}")
    threshold, lower, upper = widest_gap_threshold(rows)
    kept, true_count, caught, made_up_count = right_decisions(rows, threshold)
    score = kept / true_count + caught / made_up_count
    choices.append((score, kept, with_pairs, threshold))
    print(f"  widest gap: {lower:.2f} to {upper:.2f} -> threshold {threshold:.1f}: true kept {kept}/{true_count}, "
          f"made-up caught {caught}/{made_up_count}  score {score:.3f}\n")

score, kept, with_pairs, threshold = max(choices)
print(f"CHOSEN: threshold {threshold:.1f}, premises single sentences{' + neighbouring pairs' if with_pairs else ''} "
      f"(score {score:.3f})")
rows = guard_decisions(with_pairs)
for row in rows:
    claim, old_rejects, entailment = row
    wrong = rejected(row, threshold) == (claim["kind"] == "supported")
    if wrong:
        reason = "old guard" if old_rejects else f"entailment {entailment:.2f}"
        outcome = "wrongly rejected" if claim["kind"] == "supported" else "slipped through"
        print(f"  {outcome} ({claim['kind']}, {reason}): {claim['claim']!r}")
