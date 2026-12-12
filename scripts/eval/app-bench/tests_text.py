"""Text tests ("text" category): extraction, arithmetic, instruction following and small Python functions.

Every check is a plain comparison, regular expression, JSON structure test or a run of the generated Python code
against fixed cases. Expected numbers are computed here from the values in the prompts, not typed in twice.
"""
import datetime
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from common import Checks, Context, Test

TEXT_TOKENS = 1024   # step-by-step answers with formulas need more than 600 tokens
CODE_TOKENS = 800

# ---------------------------------------------------------------------------------------------------------------------
# Strict JSON extraction

EMPLOYEES_TEXT = ("Anna Müller arbeitet seit 2019 als Senior Entwicklerin bei uns und verdient 85.000 € im Jahr. "
                  "Max Mustermann ist Junior Designer, sein Jahresgehalt liegt bei 48k EUR. Das Büro liegt in Graz.")
# name -> (word the role must contain, salary in euro)
EMPLOYEES = {"Anna Müller": ("senior", 85000), "Max Mustermann": ("junior", 48000)}
EMPLOYEE_KEYS = {"name": str, "role": str, "salary_eur": (int, float)}


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_employees(text: str, c: Checks, _ctx: Context) -> None:
    data = json.loads(text) if c.run("valid_json", lambda: (isinstance(json.loads(text), dict), "parsed")) else {}

    def schema() -> tuple[bool, str]:
        if set(data) != {"employees"} or not isinstance(data["employees"], list):
            return False, f"top-level keys {sorted(data)}"
        for e in data["employees"]:
            if not isinstance(e, dict) or set(e) != set(EMPLOYEE_KEYS):
                return False, f"entry {e}"
            if not all(is_number(e[k]) if k == "salary_eur" else isinstance(e[k], t) for k, t in EMPLOYEE_KEYS.items()):
                return False, f"types in {e}"
        return True, f"{len(data['employees'])} entries"

    c.run("schema", schema)
    people = {e.get("name"): e for e in data.get("employees", []) if isinstance(e, dict)}
    c.add("names", set(people) == set(EMPLOYEES), sorted(map(str, people)))
    c.add("salaries", all(people.get(n, {}).get("salary_eur") == s for n, (_, s) in EMPLOYEES.items()),
          {n: people.get(n, {}).get("salary_eur") for n in EMPLOYEES})
    c.add("roles", all(w in str(people.get(n, {}).get("role", "")).lower() for n, (w, _) in EMPLOYEES.items()),
          {n: people.get(n, {}).get("role") for n in EMPLOYEES})


# ---------------------------------------------------------------------------------------------------------------------
# Arithmetic with a fixed last line

def last_line(text: str) -> str:
    lines = [line.strip().strip("`*").strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def answer_check(label: str, pattern: str, expected, parse=str):
    """The last line must be "<label>: <value>" (value matching pattern, optional final period); parse(value) must
    equal expected."""
    def check(text: str, c: Checks, _ctx: Context) -> None:
        line = last_line(text)
        m = re.fullmatch(rf"{label}:\s*({pattern})\.?", line)
        c.add("answer_line_format", m, line[:120])
        c.run("answer_correct", lambda: (parse(m.group(1)) == expected, f"{m.group(1)} (expected {expected})"))
    return check


def decimal(value: str) -> float:
    return float(value.replace(",", "."))


NUMBER = r"-?\d+(?:[.,]\d+)?"

AGE_FACTOR_NOW, AGE_YEARS, AGE_FACTOR_LATER = 3, 12, 2
# The unique solution of: father = 3 * son, father + 12 = 2 * (son + 12).
SON = next(s for s in range(1, 200) if AGE_FACTOR_NOW * s + AGE_YEARS == AGE_FACTOR_LATER * (s + AGE_YEARS))
FATHER = AGE_FACTOR_NOW * SON


def check_father_son(text: str, c: Checks, _ctx: Context) -> None:
    line = last_line(text)
    m = re.fullmatch(r"Vater: (\d+), Sohn: (\d+)", line)
    c.add("answer_line_format", m, line)
    c.add("father_correct", m and int(m.group(1)) == FATHER, f"expected {FATHER}")
    c.add("son_correct", m and int(m.group(2)) == SON, f"expected {SON}")


ROLLS, MORNING_NUM, MORNING_DEN, AFTERNOON_PCT = 240, 5, 8, 60
ROLLS_LEFT = (ROLLS - ROLLS * MORNING_NUM // MORNING_DEN) * (100 - AFTERNOON_PCT) // 100

TRAIN_START = datetime.datetime(2026, 1, 1, 9, 40)
TRAIN_LEGS = [(270, 90), (120, 80)]   # (km, km/h)
TRAIN_WAIT_MIN = 25
TRAIN_ARRIVAL = (TRAIN_START + datetime.timedelta(hours=TRAIN_LEGS[0][0] / TRAIN_LEGS[0][1], minutes=TRAIN_WAIT_MIN)
                 + datetime.timedelta(hours=TRAIN_LEGS[1][0] / TRAIN_LEGS[1][1])).strftime("%H:%M")

BIKE_PRICE, BIKE_CUT_PCT, BIKE_RAISE_PCT, PARTS, PART_PRICE = 800, 25, 10, 3, 12.5
BIKE_TOTAL = round(BIKE_PRICE * (100 - BIKE_CUT_PCT) / 100 * (100 + BIKE_RAISE_PCT) / 100 + PARTS * PART_PRICE, 2)

# ---------------------------------------------------------------------------------------------------------------------
# Instruction following with exact constraints

BULLETS, BULLET_MIN_WORDS, BULLET_MAX_WORDS = 5, 6, 12
FORBIDDEN = ("healthy", "health")


def check_bullets(text: str, c: Checks, _ctx: Context) -> None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    c.add("exactly_5_lines", len(lines) == BULLETS, f"{len(lines)} non-empty lines")
    c.add("all_lines_are_bullets", lines and all(line.startswith("- ") for line in lines),
          [line[:20] for line in lines if not line.startswith("- ")])
    counts = [len(line[2:].split()) for line in lines]
    c.add("words_per_bullet", counts and all(BULLET_MIN_WORDS <= n <= BULLET_MAX_WORDS for n in counts), counts)
    used = [w for w in FORBIDDEN if re.search(rf"\b{w}\b", text, re.I)]
    c.add("forbidden_words_absent", not used, used or "none")
    c.add("no_bold_or_heading", not re.search(r"\*\*|^#", text, re.M), "")


# ---------------------------------------------------------------------------------------------------------------------
# Weekday and date computation (expected values from datetime)

DATE_START = datetime.date(2024, 2, 15)
DATE_DAYS = 30
WEEKDAYS_DE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
MONTHS_DE = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
             "November", "Dezember"]


def check_dates(text: str, c: Checks, _ctx: Context) -> None:
    lines = [line.strip().strip("`") for line in text.splitlines() if line.strip()]
    c.add("exactly_2_lines", len(lines) == 2, f"{len(lines)} lines")
    weekday = next((m.group(1) for line in lines if (m := re.fullmatch(r"Wochentag: (\S+)", line))), None)
    date = next((m.group(1) for line in lines if (m := re.fullmatch(r"Datum: (\d{4}-\d{2}-\d{2})", line))), None)
    expected_day = WEEKDAYS_DE[DATE_START.weekday()]
    expected_date = (DATE_START + datetime.timedelta(days=DATE_DAYS)).isoformat()
    c.add("weekday_correct", weekday == expected_day, f"{weekday} (expected {expected_day})")
    c.add("date_correct", date == expected_date, f"{date} (expected {expected_date})")


# ---------------------------------------------------------------------------------------------------------------------
# Small Python functions, run against fixed cases in a subprocess

CODE_TIMEOUT_S = 10
RAISES = {"raises": "ValueError"}   # expected result of a case that must raise ValueError
# Runs in a separate interpreter: loads the solution, calls the function per case with a copy of the arguments, prints
# one JSON list of {"got", "input_kept"}. A result is passed through JSON, so tuples compare equal to lists.
HARNESS = """
import copy, json, sys
func, cases = sys.argv[2], json.loads(sys.argv[3])
ns = {"__name__": "solution"}
exec(open(sys.argv[1], encoding="utf-8").read(), ns)
out = []
for args, expected in cases:
    given = copy.deepcopy(args)
    try:
        got = json.loads(json.dumps(ns[func](*given)))
    except Exception as e:
        got = {"raises": type(e).__name__}
    out.append({"got": got, "input_kept": given == args})
print(json.dumps(out))
"""


def code_check(func: str, cases: list[tuple[list, object]]):
    """Run func from the answer on every (arguments, expected result) case; one check per case."""
    def check(text: str, c: Checks, _ctx: Context) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            solution, harness = Path(tmp, "solution.py"), Path(tmp, "harness.py")
            solution.write_text(text, encoding="utf-8")
            harness.write_text(HARNESS, encoding="utf-8")
            try:
                proc = subprocess.run([sys.executable, "-I", str(harness), str(solution), func, json.dumps(cases)],
                                      cwd=tmp, capture_output=True, text=True, timeout=CODE_TIMEOUT_S)
                results = json.loads(proc.stdout) if proc.returncode == 0 else None
                detail = proc.stderr.strip().splitlines()[-1:] if results is None else "ran"
            except subprocess.TimeoutExpired:
                results, detail = None, f"timeout after {CODE_TIMEOUT_S} s"
        c.add("runs", results is not None, detail)
        for i, (args, expected) in enumerate(cases):
            r = results[i] if results else {"got": None, "input_kept": True}
            kept = "" if r["input_kept"] else ", input modified"
            c.add(f"case_{i + 1}", r["got"] == expected and r["input_kept"], f"{args} -> {r['got']}{kept} "
                  f"(expected {expected})")
    return check


INTERVAL_CASES = [
    ([[]], []),
    ([[[1, 3]]], [[1, 3]]),
    ([[[1, 3], [2, 6], [8, 10], [15, 18]]], [[1, 6], [8, 10], [15, 18]]),
    ([[[5, 7], [1, 2], [2, 4]]], [[1, 4], [5, 7]]),
    ([[[1, 10], [2, 3], [4, 5]]], [[1, 10]]),
    ([[[1, 2], [3, 4]]], [[1, 2], [3, 4]]),
    ([[[-5, -1], [-2, 0], [0, 0]]], [[-5, 0]]),
]
DURATION_CASES = [
    (["1h30m"], 5400), (["45s"], 45), (["2h"], 7200), (["1h5m30s"], 3930), (["90m"], 5400), (["0s"], 0),
    ([""], RAISES), (["5x"], RAISES), (["30m1h"], RAISES), (["1h1h"], RAISES), (["h"], RAISES), (["1.5h"], RAISES),
]
IBAN_CASES = [
    (["AT61 1904 3002 3457 3201"], True), (["AT61 1904 3002 3457 3202"], False),
    (["DE89 3704 0044 0532 0130 00"], True), (["GB82 WEST 1234 5698 7654 32"], True),
    (["at61 1904 3002 3457 3201"], True), ([""], False), (["AT61"], False),
    (["AT6X 1904 3002 3457 3201"], False), (["AT61-1904-3002-3457-3201"], False),
]

CODE_RULES = "Output only the Python code: no markdown, no explanation, no example usage."

TEXT_TESTS = [
    Test("json_extract", "text", "json",
         "Extrahiere alle Mitarbeiter aus dem folgenden Text als JSON. Gib ausschließlich das JSON-Objekt aus, ohne "
         "Markdown und ohne Erklärung. Schema: {\"employees\": [{\"name\": string, \"role\": string, \"salary_eur\": "
         "number}]}. salary_eur ist das Jahresgehalt in Euro als Zahl (keine Zeichenkette).\n\nText: " + EMPLOYEES_TEXT,
         400, check_employees),
    Test("father_son", "text", "text",
         f"Ein Vater ist heute {AGE_FACTOR_NOW}-mal so alt wie sein Sohn. In {AGE_YEARS} Jahren ist er doppelt so alt "
         "wie sein Sohn. Wie alt sind die beiden heute? Rechne Schritt für Schritt und schreib als letzte Zeile genau "
         "eine Zeile im Format `Vater: X, Sohn: Y` (X und Y als ganze Zahlen).", TEXT_TOKENS, check_father_son),
    Test("math_bakery", "text", "text",
         f"Eine Bäckerei backt jeden Tag {ROLLS} Semmeln. Am Vormittag verkauft sie {MORNING_NUM}/{MORNING_DEN} davon, "
         f"am Nachmittag {AFTERNOON_PCT} % der restlichen Semmeln. Wie viele Semmeln bleiben am Abend übrig? Rechne "
         "Schritt für Schritt und schreib als letzte Zeile genau `Antwort: <Zahl>`.",
         TEXT_TOKENS, answer_check("Antwort", NUMBER, ROLLS_LEFT, decimal)),
    Test("math_train", "text", "text",
         f"A train leaves at {TRAIN_START:%H:%M} and travels {TRAIN_LEGS[0][0]} km at an average speed of "
         f"{TRAIN_LEGS[0][1]} km/h. It then waits {TRAIN_WAIT_MIN} minutes at a station and travels another "
         f"{TRAIN_LEGS[1][0]} km at {TRAIN_LEGS[1][1]} km/h. At what time does it arrive? Work it out step by step and "
         "end with exactly one line `Answer: HH:MM` (24-hour clock).",
         TEXT_TOKENS, answer_check("Answer", r"\d{2}:\d{2}", TRAIN_ARRIVAL)),
    Test("math_bike", "text", "text",
         f"A bike costs {BIKE_PRICE} euros. Its price is first reduced by {BIKE_CUT_PCT} % and then raised by "
         f"{BIKE_RAISE_PCT} %. A customer buys the bike and {PARTS} accessories at {PART_PRICE:.2f} euros each. How "
         "much does the customer pay in total? Work it out step by step and end with exactly one line "
         "`Answer: <amount in euros>` (a number, no currency sign).",
         TEXT_TOKENS, answer_check("Answer", NUMBER, BIKE_TOTAL, decimal)),
    Test("bullets", "text", "text",
         f"Write exactly {BULLETS} bullet points about the advantages of cycling to work. Rules: every bullet starts "
         f"with \"- \" (a dash and a space); every bullet has between {BULLET_MIN_WORDS} and {BULLET_MAX_WORDS} words; "
         f"do not use the words \"{FORBIDDEN[0]}\" or \"{FORBIDDEN[1]}\"; no heading, no bold text, no other text "
         "before or after the bullets.", TEXT_TOKENS, check_bullets),
    Test("weekday_date", "text", "text",
         f"Welcher Wochentag ist der {DATE_START.day}. {MONTHS_DE[DATE_START.month - 1]} {DATE_START.year}, und "
         f"welches Datum ist {DATE_DAYS} Tage danach? Antworte in genau zwei Zeilen ohne weiteren Text:\n"
         "Wochentag: <Wochentag auf Deutsch>\nDatum: <JJJJ-MM-TT>", TEXT_TOKENS, check_dates),
    Test("merge_intervals", "text", "code",
         "Write a Python function merge_intervals(intervals) that takes a list of [start, end] pairs of integers "
         "(start <= end, in any order) and returns a new list of merged [start, end] lists sorted by start. Intervals "
         "that overlap or touch (the end of one equals the start of the next) are merged. The input list must not be "
         "modified. " + CODE_RULES, CODE_TOKENS, code_check("merge_intervals", INTERVAL_CASES)),
    Test("parse_duration", "text", "code",
         "Write a Python function parse_duration(text) that turns a duration such as '1h30m', '45s', '2h' or "
         "'1h5m30s' into the total number of seconds (int). The units are h, m and s, each with a whole number in "
         "front, each at most once and in this order (h before m before s); at least one unit is required. Anything "
         "else (empty text, an unknown unit, a wrong order, a repeated unit, a missing or decimal number, spaces) "
         "raises ValueError. " + CODE_RULES, CODE_TOKENS, code_check("parse_duration", DURATION_CASES)),
    Test("iban_check", "text", "code",
         "Write a Python function is_valid_iban(text) that returns True or False. Remove spaces first; the rest must "
         "be 15 to 34 characters: two letters (country code), two digits (check digits), then only letters or digits. "
         "Letters may be lower case. Any other character (for example '-') makes it invalid. The IBAN is valid when "
         "the standard mod-97 check gives 1: move the first four characters to the end, replace every letter by two "
         "digits (A=10, B=11, ..., Z=35) and take the number modulo 97. " + CODE_RULES,
         CODE_TOKENS, code_check("is_valid_iban", IBAN_CASES)),
]

# Known-good answers for --self-test: every check of these must pass.
REFERENCES = {
    "json_extract": json.dumps({"employees": [
        {"name": "Anna Müller", "role": "Senior Entwicklerin", "salary_eur": 85000},
        {"name": "Max Mustermann", "role": "Junior Designer", "salary_eur": 48000}]}, ensure_ascii=False),
    "father_son": "Sohn = s, Vater = 3s. 3s + 12 = 2(s + 12), also s = 12.\nVater: 36, Sohn: 12",
    "math_bakery": "Vormittag: 240 * 5/8 = 150, Rest 90. Nachmittag: 60 % von 90 = 54, Rest 36.\nAntwort: 36",
    "math_train": "270 km / 90 km/h = 3 h -> 12:40. Wait 25 min -> 13:05. 120 km / 80 km/h = 1.5 h.\n**Answer: 14:35**",
    "math_bike": "800 * 0.75 = 600; 600 * 1.1 = 660; 3 * 12.50 = 37.50; 660 + 37.50 = 697.50\nAnswer: 697.50",
    "bullets": "- You save money on fuel, parking and public transport tickets\n"
               "- Riding a bike builds stamina and strengthens your legs\n"
               "- You skip traffic jams and arrive at a predictable time\n"
               "- Cycling produces no exhaust fumes and keeps the city air cleaner\n"
               "- A morning ride clears your head before the first meeting",
    "weekday_date": "Wochentag: Donnerstag\nDatum: 2024-03-16",
    "merge_intervals": "def merge_intervals(intervals):\n    out = []\n    for s, e in sorted(intervals):\n"
                       "        if out and s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n"
                       "        else:\n            out.append([s, e])\n    return out\n",
    "parse_duration": "import re\n\ndef parse_duration(text):\n"
                      "    m = re.fullmatch(r'(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?', text)\n"
                      "    if not text or not m:\n        raise ValueError(text)\n"
                      "    h, mi, s = (int(g or 0) for g in m.groups())\n    return h * 3600 + mi * 60 + s\n",
    "iban_check": "import re\n\ndef is_valid_iban(text):\n    s = text.replace(' ', '').upper()\n"
                  "    if not re.fullmatch(r'[A-Z]{2}\\d{2}[A-Z0-9]{11,30}', s):\n        return False\n"
                  "    return int(''.join(str(int(ch, 36)) for ch in s[4:] + s[:4])) % 97 == 1\n",
}

# Wrong answers for --self-test: each must fail at least one check.
BROKEN = {
    "json_extract": json.dumps({"employees": [{"name": "Anna Müller", "role": "Senior Entwicklerin",
                                               "salary_eur": "85000"}]}, ensure_ascii=False),
    "father_son": "Vater: 36, Sohn: 13",
    "math_bakery": "Antwort: 54",
    "math_train": "Answer: 14:10",
    "math_bike": "Answer: 660",
    "bullets": REFERENCES["bullets"].replace("builds stamina", "keeps you healthy"),
    "weekday_date": "Wochentag: Mittwoch\nDatum: 2024-03-16",
    "merge_intervals": "def merge_intervals(iv):\n    iv.sort()\n    return iv\n",
    "parse_duration": "def parse_duration(text):\n    return int(text[:-1]) * {'h': 3600, 'm': 60, 's': 1}[text[-1]]\n",
    "iban_check": "def is_valid_iban(text):\n    return text.startswith('AT') or text.startswith('DE')\n",
}
