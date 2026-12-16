# AI Notes Maker

**Drop in a PDF and get short notes and a quiz, each checked against your pages.**

**Try it live:** https://ai-notes-maker.streamlit.app

Works with lecture slides, textbook chapters, class notes and even scanned pages. Pick a page range to
study one chapter at a time.

![Revision notes made from a 12-page sample booklet, with page numbers on every point](docs/images/notes.jpg)

*Notes made from the sample booklet in `eval/`. This one was made without Gemini, using only the PDF's own sentences.*

## What it does

- **Notes**: a summary, topic-wise points, key terms and must-remember facts, each with its page number.
  Download as a PDF (with page numbers and the fact-check result) or as Markdown.
- **Quiz**: multiple-choice questions that test understanding, with a score, explanations with page
  numbers, and the topics to revise.

![A quiz made from the same booklet](docs/images/quiz.jpg)

## How it works

Gemini never reads your whole PDF. The app picks what matters, and Gemini only writes it up.

1. **Read** each page with pypdf and remove repeated headers and footers. Scanned pages, and pages whose
   text pypdf can't extract, go to Gemini to be read; if Gemini isn't available, the app says which pages
   it left out.
2. **Pick the evidence**: find the topics, then take the most important passages of each (TextRank).
3. **Write**: Gemini gets only those numbered passages and must cite them.
4. **Fact guard**: every number must appear in the cited passages, and so must most of the words (digits
   inside chemical formulas, like the 2 in CO2, are not counted as numbers). Then a
   small local NLI model (`cross-encoder/nli-deberta-v3-small`) checks the meaning: some sentence of the
   cited passages must entail the claim. A claim that fails is swapped for a real sentence from the PDF.
   For each quiz question, Gemini also states the correct answer as one sentence. That sentence must name
   the option marked as correct and pass every check, so a question with the wrong option marked is dropped.
   The explanation gets a numbers-only check, because Gemini writes it about the passages ("Passage [5]
   explains...") rather than as a plain fact.
   Page numbers always come from the app.
5. **No Gemini?** With no API key, or when Gemini is down, notes and quizzes are made locally from the PDF.

## Results

**Fact guard, before -> after the meaning check**, measured with `python eval/run_eval.py` (no API key
needed) on 50 test claims about a 12-page sample booklet. The NLI threshold, 0.5, was chosen on 42
separate dev claims.

| Test claims | Numbers + words | + meaning check (NLI) |
|---|---|---|
| True claims kept | 20/20 | 20/20 |
| Wrong numbers caught | 8/8 | 8/8 |
| Swapped terms caught | 1/10 | 8/10 |
| Invented facts caught | 3/3 | 3/3 |
| Flipped meanings caught | 0/9 | 7/9 |
| **All made-up claims caught** | **12/30 (40%)** | **26/30 (87%)** |

**Chemical formulas.** A real Gemini point, "Six CO2 and six H2O molecules yield one glucose and six O2
molecules", was rejected because the 2 in CO2 was read as a number missing from the page. Of the test
claims with formulas, the true ones kept went from 0/3 to 3/3 (both real Gemini points included), and the
made-up ones (like "Eight CO2...") are still caught, 3/3. No other claim's result changed.

**Quiz, on real questions written by Gemini** (all correct, so every rejection is a mistake):

| Quiz | First version | Now |
|---|---|---|
| Sample booklet, 10 questions | 2/10 kept | 10/10 |
| Consumer Protection Act 2019, pages 1-10, 10 questions | 6/10 kept | 9/10 |

Both quizzes were used to find and fix the problems (passage labels read as numbers, word forms like
"cause"/"causing", long copied statements), so they are not an independent test. The one Act question still
rejected has a 90-word answer statement; the prompt now asks for under 30 words. The booklet quiz is saved
in `tests/data/gemini_quiz.json` and checked by the tests.

**On real textbooks**, measured with `python eval/run_real_eval.py`: four NCERT chapters (Class 11 Biology
ch. 8, Physics ch. 4, Chemistry ch. 3, Class 10 Geography ch. 2). Gemini wrote Balanced notes for each
chapter once, 142 claims in all. Each claim was labelled by hand against the passages it cites before the
guard was run: 135 true, 1 false, 4 unclear (vague or misleading) and 2 correct but not in the passages.
40 made-up claims are altered versions of true ones. The 0.5 threshold was not changed.

| NCERT claims | Numbers + words | + meaning check (NLI) |
|---|---|---|
| True Gemini claims kept | 133/135 | 126/135 |
| Wrong numbers caught | 9/10 | 10/10 |
| Swapped terms caught | 0/12 | 4/12 |
| Invented facts caught | 5/5 | 5/5 |
| Flipped meanings caught | 0/13 | 8/13 |
| **All made-up claims caught** | **14/40 (35%)** | **27/40 (68%)** |

This is clearly weaker than on the booklet (87% caught, every true claim kept):

- **Gemini's one real mistake got through.** "Basal bodies emerge from centriole-like structures" reverses
  the page (cilia emerge from centriole-like structures called basal bodies) and scored 1.00. The 4
  unclear and 2 outside claims were kept too.
- **9 true claims (7%) were replaced.** Two were the same fact cut in half by a page break ("...Wildlife
  (Protection) / Act was implemented in 1972"), others came from text pypdf extracts badly ("th ree",
  "p = m v (4.1)") or combined two sentences. Sentences cut by a page break are now joined (see Limits).
  The numbers here were measured before that fix and aren't re-measured on the same claims, since they
  are the test set; a fair "after" number needs new chapters.
- **The NLI model misses reversed relations and negations**, even next to the sentence that says the
  opposite: "A net force is needed to keep a body in uniform motion" scored 0.99 against "It is incorrect
  to assume that a net force is needed to keep a body in uniform motion".

The labels and the made-up claims were written by one person, for one run of Gemini on four chapters, so
these numbers are rough. The chapters are copyrighted, so they and the labelled claims stay out of the repo;
to re-run, download the chapters from ncert.nic.in into `eval/real_pdfs/`, run `eval/collect_real.py`
(needs a Gemini key) and label the claims again.

The meaning check adds about 250-300 ms per claim on a laptop CPU. A stricter threshold of 0.85, set aside
before testing, caught 28/30 on this test set but rejected a true claim (19/20 kept); 0.5 stays, because
the test set is only for measuring.

## Run it

Python 3.13 on Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

On macOS or Linux, activate with `source .venv/bin/activate` and copy with `cp .env.example .env`.
Then paste your Gemini key into `.env`; get a free one at https://aistudio.google.com/apikey. The app also
runs without a key, making notes and quizzes from the PDF's own sentences.

The NLI model (about 570 MB, Apache-2.0) downloads on first use; without it, the fact guard checks numbers
and words only, and says so under each result. `requirements.txt` pulls in PyTorch; on a machine without
an NVIDIA GPU, `pip install torch --index-url https://download.pytorch.org/whl/cpu` first keeps the
download small.

## Tests

```bash
python -m pytest
python eval/run_eval.py
```

The tests use a fake Gemini and a fake NLI model, so they run offline in a few seconds and cost nothing.
They run on every push with GitHub Actions (`.github/workflows/tests.yml`). The evaluation uses the real NLI
model but no API key.

## Project structure

```
app.py      the Streamlit app
assets/     the DejaVu Sans font for PDF downloads, with its licence
core/       reading the PDF, choosing passages, the fact guard, Gemini calls and the pipeline that joins them
eval/       the sample booklet, its test claims, and the evaluation scripts (booklet and NCERT)
tests/      tests with a fake Gemini and a fake NLI model
```

## Limits

- On real NCERT chapters the guard catches about two thirds of made-up claims, not 87%, and it missed
  Gemini's one real mistake (see Results). The fact guard lowers the risk of a wrong point; it doesn't
  remove it.
- A page that ends without a full stop is joined to the next page's first sentence, to mend sentences cut
  by a page break. When the page really ends with a figure caption or table row, the caption gets glued to
  that sentence (about 27 of 37 joins in the four NCERT chapters). This only adds words, so it can't make a
  true claim fail the number or word checks.
- On real Gemini notes, the meaning check rejects true points that combine facts from three or more
  sentences, or from two pages ("Stomach acid (pH 2) kills bacteria while pepsin digests protein"). They are
  replaced with real sentences from the PDF, so nothing false is shown, but the notes get clunkier.
- The meaning check still misses swaps where every word is on the page ("ribosomes control what enters
  the cell"), and most true test claims stay close to the booklet's wording, so 20/20 can't show how
  often it rejects true claims that Gemini rewords.
- The NLI model doesn't know that CO2 means carbon dioxide, so a true claim written with a formula can
  still fail the meaning check (one dev claim scored 0.07). A formula with brackets, like Ca(OH)2, isn't
  recognised by the number check.
- The same weakness reaches the quiz: a wrong answer whose statement swaps in another term from the same page
  ("Ribosomes release energy from food" when the page says mitochondria) can still pass.
- Notes and quizzes are written in English. For a PDF in another language, only numbers are checked.
- Running headers that alternate between pages (like "PHYSICS 50" and "LAWS OF MOTION 51") aren't removed,
  and a very complex page can make loading slow (about 18 seconds for one 19-page NCERT chapter).

## License

MIT, see [LICENSE](LICENSE). By Krish Sharma.
The DejaVu Sans font in `assets/fonts/` has its own free licence, see [assets/fonts/DejaVu-LICENSE.txt](assets/fonts/DejaVu-LICENSE.txt).
