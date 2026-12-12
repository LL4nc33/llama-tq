"""Long-context tests ("long_context" category): find one value or copy one section in a long synthetic document.

The document is an inventory log of a fictional logistics company. Every section is generated from its own seeded
random generator, so a section depends only on (seed, index) and the same seed and size give the same prompt on every
machine. The size is set in characters (CHARS_PER_TOKEN characters per token as an estimate); the real number of
prompt tokens is in the timings of each result. When the server context is too small, the test is skipped, not
failed (see Test.skip_if_no_context).
"""
import random
import re

from common import Checks, Context, Test

CHARS_PER_TOKEN = 2.6   # measured for this document with the Qwen3 tokenizer (digits are single tokens)
BEGIN, END = "<<<BEGIN>>>", "<<<END>>>"

HALLS = ["Birch", "Cedar", "Maple", "Alder", "Larch", "Rowan", "Aspen", "Linden", "Willow", "Spruce"]
MANAGERS = ["Petra Lang", "Jonas Berger", "Miriam Kofler", "Tobias Wimmer", "Sabine Moser", "Lukas Haas",
            "Eva Leitner", "David Schuster", "Nina Brunner", "Felix Eder"]
ITEMS = ["copper cable", "steel bolts", "pine boards", "LED panels", "ceramic tiles", "glass wool", "PVC pipes",
         "door hinges", "roof battens", "solar inverters", "heat pumps", "garden hoses", "window frames"]
NOTES = ["The ventilation was serviced and the filters were replaced.",
         "Two forklifts were moved here from the neighbouring hall.",
         "A water leak near the loading ramp was repaired.",
         "The fire doors passed the yearly inspection without remarks.",
         "Night shifts were reduced because of lower demand.",
         "New shelf labels were printed for the whole hall.",
         "The heating was switched to the new district heating line.",
         "Inventory differences from the last count were cleared."]


def section(seed: int, index: int) -> tuple[str, str]:
    """(text of section index, its access code)."""
    rng = random.Random(seed * 100003 + index)
    code = f"{rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}-{rng.randint(1000, 9999)}"
    lines = [f"### Section {index:03d}: storage hall {rng.choice(HALLS)} {rng.randint(1, 9)}",
             f"Opened: {rng.randint(1998, 2024)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
             f"Manager: {rng.choice(MANAGERS)}",
             f"Access code: {code}",
             f"Notes: {rng.choice(NOTES)} {rng.choice(NOTES)}"]
    for _ in range(rng.randint(4, 7)):
        lines.append(f"- {rng.choice(ITEMS)}: {rng.randint(2, 480)} units on shelf {rng.choice('ABCDEFGH')}-"
                     f"{rng.randint(1, 40):02d}, last checked {rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.")
    return "\n".join(lines), code


def document(seed: int, tokens: int) -> list[tuple[str, str]]:
    """Sections until the document has about tokens tokens."""
    sections, chars = [], 0
    while chars < tokens * CHARS_PER_TOKEN:
        sections.append(section(seed, len(sections)))
        chars += len(sections[-1][0]) + 2
    return sections


# test id -> (text, access code) of the section its question asks for (used by the self-test answers below)
TARGETS: dict[str, tuple[str, str]] = {}


def long_test(test_id: str, seed: int, tokens: int, position: float, task: str) -> Test:
    """task "needle": answer the access code of one section; task "copy": copy that section verbatim."""
    sections = document(seed, tokens)
    target = int(position * (len(sections) - 1))
    text, code = TARGETS[test_id] = sections[target]
    body = "\n\n".join(s for s, _ in sections)
    if task == "needle":
        question = (f"What is the access code of section {target:03d}? Answer with exactly one line `Code: <access "
                    "code>` and nothing else.")
        evaluate, max_tokens = needle_check(code), 100
    else:
        question = (f"Copy section {target:03d} exactly as it appears in the document, from its heading line to its "
                    f"last line, between a line {BEGIN} and a line {END}. Write nothing else.")
        evaluate, max_tokens = copy_check(text), 800
    prompt = f"Here is an inventory log.\n\n{body}\n\n{question}"
    return Test(test_id, "long_context", "text", prompt, max_tokens, evaluate, skip_if_no_context=True)


def needle_check(code: str):
    def check(text: str, c: Checks, _ctx: Context) -> None:
        m = re.fullmatch(r"`?Code:\s*(\S+?)`?\.?", text.strip())
        c.add("answer_format", m, text.strip()[:80])
        c.add("code_correct", m and m.group(1) == code, f"{m.group(1) if m else None} (expected {code})")
    return check


def normalize(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def copy_check(expected: str):
    def check(text: str, c: Checks, _ctx: Context) -> None:
        m = re.search(rf"{BEGIN}\n(.*?)\n?{END}", text, re.S)
        c.add("markers", m, text[:80])
        copied = normalize(m.group(1)) if m else ""
        same_lines = sum(a == b for a, b in zip(copied.splitlines(), expected.splitlines()))
        c.add("exact_copy", copied == expected, f"{same_lines}/{len(expected.splitlines())} lines equal")
    return check


LONG_TESTS = [
    long_test("long_8k_needle", 8101, 8000, 0.4, "needle"),
    long_test("long_32k_needle", 32101, 32000, 0.7, "needle"),
    long_test("long_32k_copy", 32202, 32000, 0.3, "copy"),
]


# Known-good and wrong answers for --self-test.
REFERENCES = {i: f"Code: {code}" if i.endswith("needle") else f"{BEGIN}\n{text}\n{END}"
              for i, (text, code) in TARGETS.items()}
BROKEN = {i: f"Code: {code[::-1]}" if i.endswith("needle") else f"{BEGIN}\n{text.replace('Manager:', 'Lead:')}\n{END}"
          for i, (text, code) in TARGETS.items()}
