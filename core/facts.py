import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

MIN_COVERAGE = 0.6

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "hundred": 100, "thousand": 1000, "first": 1, "second": 2, "third": 3,
    "fourth": 4, "fifth": 5, "twice": 2, "double": 2,
}
NUMBER_WORD_PATTERN = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b")
COMPOUND_NUMBER_PATTERN = re.compile(r"\b(twenty|thirty|forty|fifty)[- ](one|two|three|four|five|six|seven|eight|nine)\b")
NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")
ELEMENTS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re
Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh
Fl Mc Lv Ts Og""".split())
ONE_ELEMENT_FORMULAS = {"H", "N", "O", "F", "Cl", "Br", "I"}
FORMULA_PATTERN = re.compile(r"\b(?:[A-Z][a-z]?\d*)+\b")
FORMULA_PART_PATTERN = re.compile(r"([A-Z][a-z]?)(\d*)")
CITATION_PATTERN = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")


def normalise(text: str) -> str:
    text = "".join(str(unicodedata.digit(char)) if char.isdigit() and not char.isascii() and char.isdecimal() else char
                   for char in CITATION_PATTERN.sub(" ", text.lower()))
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = COMPOUND_NUMBER_PATTERN.sub(
        lambda match: str(NUMBER_WORDS[match.group(1)] + NUMBER_WORDS[match.group(2)]), text)
    return NUMBER_WORD_PATTERN.sub(lambda match: str(NUMBER_WORDS[match.group(1)]), text)


def is_formula(word: str) -> bool:
    parts = FORMULA_PART_PATTERN.findall(word)
    counts = [count for _, count in parts if count]
    if "".join(symbol + count for symbol, count in parts) != word or not counts:
        return False
    if any(symbol not in ELEMENTS for symbol, _ in parts) or any(int(count) < 2 for count in counts):
        return False
    return len(parts) >= 2 or parts[0][0] in ONE_ELEMENT_FORMULAS


def without_formula_counts(text: str) -> str:
    return FORMULA_PATTERN.sub(
        lambda match: re.sub(r"\d", "", match.group()) if is_formula(match.group()) else match.group(), text)


def numbers(text: str) -> set[str]:
    return {number.rstrip("0").rstrip(".") if "." in number else number
            for number in NUMBER_PATTERN.findall(normalise(without_formula_counts(text)))}


def stem(word: str) -> str:
    for ending in ("ing", "ies", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[:-len(ending)]
    return word


def content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z-]+", normalise(text))
    return {stem(word) for word in words if len(word) > 3 and word not in ENGLISH_STOP_WORDS}


def coverage(claim: str, source: str) -> float:
    claim_words = content_words(claim)
    return len(claim_words & content_words(source)) / len(claim_words) if claim_words else 1.0


def check(claim: str, source: str, same_language=True) -> list[str]:
    if not source.strip():
        return ["cites no valid source"]
    problems = [f"number {number} not in source" for number in sorted(numbers(claim) - numbers(source))]
    if same_language and coverage(claim, source) < MIN_COVERAGE:
        problems.append("wording not supported by source")
    return problems
