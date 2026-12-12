"""Language tests ("languages" category): German, English, French, Italian and Spanish.

Facts are checked with regular expressions, the language of each answer or section with langid.py.
"""
import json
import re

import langid
from common import Checks, Context, Test

LANG_TOKENS = 600

# Language code -> accepted spellings of February (with the Austrian "Feber").
FEBRUARY = {"de": r"februar|feber", "en": r"february", "fr": r"f[ée]vrier", "it": r"febbraio", "es": r"febrero"}
SECTION_ORDER = ["DE", "EN", "FR", "IT", "ES"]


def check_five_sections(text: str, c: Checks, _ctx: Context) -> None:
    headings = re.findall(r"^##\s*([A-Z]{2})\s*$", text, re.M)
    c.add("headings_in_order", headings == SECTION_ORDER, headings)
    parts = re.split(r"^##\s*([A-Z]{2})\s*$", text, flags=re.M)
    sections = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    for code in SECTION_ORDER:
        lang, body = code.lower(), sections.get(code, "")
        c.add(f"fact_{lang}", "366" in body and re.search(FEBRUARY[lang], body, re.I), body[:120])
        c.run(f"language_{lang}", lambda: langid.is_language(body, lang))


SOURCE_SENTENCE = ("Am 14. März 2025 hat Maria Huber gemeinsam mit ihren Kollegen 1250 Bäume in der Nähe des Bahnhofs "
                   "gepflanzt.")
ANCHORS = ["Maria Huber", "1250", "14"]
# Language -> (tree, March, station) as regular expressions with the accepted spellings.
KEYWORDS = {"en": [r"trees?", r"march", r"station"], "fr": [r"arbres", r"mars", r"gare"],
            "it": [r"alberi", r"marzo", r"stazione"], "es": [r"[áa]rboles", r"marzo", r"estaci[óo]n"]}


def check_translation(text: str, c: Checks, _ctx: Context) -> None:
    data = json.loads(text) if c.run("valid_json", lambda: (isinstance(json.loads(text), dict), "parsed")) else {}
    c.add("keys", set(data) == set(KEYWORDS) and all(isinstance(v, str) for v in data.values()), sorted(data))
    for lang, words in KEYWORDS.items():
        value = str(data.get(lang, ""))
        missing = [a for a in ANCHORS if a not in value] + [w for w in words if not re.search(rf"\b{w}\b", value, re.I)]
        c.add(f"content_{lang}", not missing, f"missing {missing}" if missing else value[:120])
        c.run(f"language_{lang}", lambda: langid.is_language(value, lang))


def reply_check(lang: str, facts: dict[str, str]):
    """Check that the answer is in lang and matches every fact pattern (name -> regex, case-insensitive)."""
    def check(text: str, c: Checks, _ctx: Context) -> None:
        c.run(f"language_{lang}", lambda: langid.is_language(text, lang))
        for name, pattern in facts.items():
            c.add(f"fact_{name}", re.search(rf"\b(?:{pattern})\b", text, re.I), text[:120])
    return check


LANGUAGE_TESTS = [
    Test("lang_five_sections", "languages", "text",
         "Answer the following question in German, English, French, Italian and Spanish. Write one section per "
         "language, in exactly this order, each starting with its own heading line: " +
         ", ".join(f"`## {s}`" for s in SECTION_ORDER) + ". Each section has one or two full sentences and no other "
         "text. Question: How many days does a leap year have, and which month gets the extra day?",
         LANG_TOKENS, check_five_sections),
    Test("lang_translate_json", "languages", "json",
         "Übersetze den folgenden Satz ins Englische, Französische, Italienische und Spanische. Gib ausschließlich ein "
         "JSON-Objekt mit den Schlüsseln \"en\", \"fr\", \"it\" und \"es\" aus, ohne Markdown. Der Name und die Zahlen "
         "bleiben unverändert (1250 ohne Tausendertrennzeichen).\n\nSatz: " + SOURCE_SENTENCE,
         LANG_TOKENS, check_translation),
    Test("lang_reply_fr", "languages", "text",
         "Quelle est la capitale de l'Autriche et quel fleuve la traverse ? Réponds en français, en deux phrases "
         "complètes.", LANG_TOKENS, reply_check("fr", {"vienna": r"vienne", "danube": r"danube"})),
    Test("lang_reply_it", "languages", "text",
         "A quale temperatura bolle l'acqua al livello del mare, in gradi Celsius, e perché in montagna bolle a una "
         "temperatura più bassa? Rispondi in italiano con due o tre frasi complete.",
         LANG_TOKENS, reply_check("it", {"100_degrees": r"100", "pressure": r"pressione"})),
    Test("lang_reply_es", "languages", "text",
         "¿Cuántos días tiene una semana y cuál es el primer día laborable de la semana en España? Responde en español "
         "con una o dos frases completas.",
         LANG_TOKENS, reply_check("es", {"seven_days": r"7|siete", "monday": r"lunes"})),
    Test("lang_reply_cross", "languages", "text",
         "Rispondi esclusivamente in tedesco, con due o tre frasi complete: perché il cielo è blu durante il giorno?",
         LANG_TOKENS, reply_check("de", {"light": r"licht\w*", "blue": r"blau\w*"})),
]

TRANSLATIONS = {
    "en": "On 14 March 2025, Maria Huber and her colleagues planted 1250 trees near the train station.",
    "fr": "Le 14 mars 2025, Maria Huber a planté 1250 arbres près de la gare avec ses collègues.",
    "it": "Il 14 marzo 2025 Maria Huber ha piantato 1250 alberi vicino alla stazione insieme ai suoi colleghi.",
    "es": "El 14 de marzo de 2025, Maria Huber plantó 1250 árboles cerca de la estación con sus compañeros."}

# Known-good answers for --self-test: every check of these must pass.
REFERENCES = {
    "lang_five_sections": "## DE\nEin Schaltjahr hat 366 Tage, der zusätzliche Tag ist der 29. Februar.\n"
                          "## EN\nA leap year has 366 days, and the extra day is added to February.\n"
                          "## FR\nUne année bissextile compte 366 jours et le jour supplémentaire est ajouté au mois "
                          "de février.\n"
                          "## IT\nUn anno bisestile ha 366 giorni e il giorno in più viene aggiunto a febbraio.\n"
                          "## ES\nUn año bisiesto tiene 366 días y el día extra se añade a febrero.",
    "lang_translate_json": json.dumps(TRANSLATIONS, ensure_ascii=False),
    "lang_reply_fr": "La capitale de l'Autriche est Vienne. Elle est traversée par le Danube, qui est le plus long "
                     "fleuve du pays.",
    "lang_reply_it": "Al livello del mare l'acqua bolle a 100 gradi Celsius. In montagna la pressione atmosferica è "
                     "più bassa, quindi l'acqua bolle a una temperatura inferiore.",
    "lang_reply_es": "Una semana tiene siete días y el primer día laborable en España es el lunes.",
    "lang_reply_cross": "Der Himmel ist blau, weil das Sonnenlicht an den Molekülen der Luft gestreut wird. Dabei wird "
                        "kurzwelliges blaues Licht viel stärker gestreut als rotes Licht.",
}

# Wrong answers for --self-test: each must fail at least one check.
BROKEN = {
    "lang_five_sections": REFERENCES["lang_five_sections"].replace(
        "## FR\nUne année bissextile compte 366 jours et le jour supplémentaire est ajouté au mois de février.",
        "## FR\nA leap year has 366 days, and the extra day is added to February."),
    "lang_translate_json": json.dumps(dict(TRANSLATIONS, es=TRANSLATIONS["it"]), ensure_ascii=False),
    "lang_reply_fr": "The capital of Austria is Vienna. It lies on the Danube.",
    "lang_reply_it": "Al livello del mare l'acqua bolle a 90 gradi Celsius perché l'aria è più fredda.",
    "lang_reply_es": "Una semana tiene siete días y el primer día laborable en España es el martes.",
    "lang_reply_cross": "Il cielo è blu perché la luce del sole viene diffusa dall'atmosfera.",
}
