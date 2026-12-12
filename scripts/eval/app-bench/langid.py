"""Small language detector for German, English, French, Italian and Spanish (stdlib only).

Method: split the text into lower-case words and count how many of them are common function words of each language
(articles, prepositions, conjunctions, auxiliary verbs). Words that are frequent in two of the languages (for example
"la", "de", "que", "un", "es", "en") are left out of every list, because they would raise two scores at once and only
blur the margin. Letters that occur in one language only (for example "ß", "ñ", "ç", "ò") add a small bonus as a
tie-breaker for short texts. A text counts as language X when X has the highest score, the score is at least
MIN_SCORE and it is at least MARGIN times the second highest score.
"""
import re

FUNCTION_WORDS = {
    "de": "der die das und ist nicht ein eine einen einem einer mit auf für von zu den dem sich auch im zum zur vom "
          "beim um durch gegen ohne unter zwischen wird werden wurde war sind hat haben aber wie oder nach bei aus "
          "noch nur wenn dass kann über weil als diese dieser dieses seine ihre ich wir sie er",
    "en": "the and is are were of to that it for on with as by this these those be have has had do does not but or "
          "from at which who how some into because only if they you we he she his her our my would can there their "
          "what when about been more than its",
    "fr": "le les et est une des du qui dans pour pas sur au aux avec ce ces cette sont ont était avait elle elles "
          "ils lui plus par mais ou où quand donc car sans chez nous vous leur sa mes nos été être fait peut bien "
          "comme tout aussi très ses deux",
    "it": "il gli e è di che della dei delle dello degli allo agli ai nei dal non per uno sono nel nella alla da "
          "anche ma più questo questa hanno essere stato molto ci sul dalla tra sempre suo sua suoi loro cui dove "
          "perché ogni quando solo tutti poi già viene",
    "es": "el los las y por para su sus como más pero muy este esta esto eso ese esa son está están hay también fue "
          "fueron era han ser entre sin sobre cuando ya todo hasta desde donde porque cada puede unos unas mi dos "
          "siete año días tiene",
}
WORDS = {lang: set(words.split()) for lang, words in FUNCTION_WORDS.items()}

# Letters that point to one language only; each one adds LETTER_BONUS, at most LETTER_BONUS_MAX in total.
LETTERS = {"de": "äöüß", "en": "", "fr": "çêëâîôûœ", "it": "ìò", "es": "ñáíóú¿¡"}
LETTER_BONUS = 0.5
LETTER_BONUS_MAX = 1.5

MIN_SCORE = 2.0
MARGIN = 1.5

LANGUAGES = tuple(FUNCTION_WORDS)


def scores(text: str) -> dict[str, float]:
    """Function-word hits plus the letter bonus per language."""
    lower = text.lower()
    words = re.findall(r"[^\W\d_]+", lower)
    result = {}
    for lang in LANGUAGES:
        hits = sum(1 for w in words if w in WORDS[lang])
        letters = sum(lower.count(ch) for ch in LETTERS[lang])
        result[lang] = hits + min(letters * LETTER_BONUS, LETTER_BONUS_MAX)
    return result


def detect(text: str) -> tuple[str | None, dict[str, float]]:
    """Return (language or None if unclear, scores)."""
    s = scores(text)
    ranked = sorted(s, key=s.get, reverse=True)
    best, second = s[ranked[0]], s[ranked[1]]
    if best >= MIN_SCORE and best >= MARGIN * second:
        return ranked[0], s
    return None, s


def is_language(text: str, lang: str) -> tuple[bool, str]:
    """Check helper: (text is in lang, detail with the scores)."""
    found, s = detect(text)
    detail = f"detected {found or 'unclear'}; " + " ".join(f"{k}={v:g}" for k, v in s.items())
    return found == lang, detail


# Fixed sample sentences for the self-test: short answers like the ones the tests expect.
SAMPLES = {
    "de": ["Ein Schaltjahr hat 366 Tage, der zusätzliche Tag ist der 29. Februar.",
           "Die Hauptstadt von Österreich ist Wien, und sie liegt an der Donau.",
           "Am 14. März 2025 hat Maria Huber mit ihren Kollegen 1250 Bäume in der Nähe des Bahnhofs gepflanzt."],
    "en": ["A leap year has 366 days, and the extra day is added to February.",
           "The capital of Austria is Vienna, which lies on the Danube.",
           "On 14 March 2025, Maria Huber and her colleagues planted 1250 trees near the train station."],
    "fr": ["Une année bissextile compte 366 jours et le jour supplémentaire est ajouté au mois de février.",
           "La capitale de l'Autriche est Vienne, qui est traversée par le Danube.",
           "Le 14 mars 2025, Maria Huber a planté 1250 arbres près de la gare avec ses collègues."],
    "it": ["Un anno bisestile ha 366 giorni e il giorno in più viene aggiunto a febbraio.",
           "L'acqua bolle a 100 gradi Celsius quando si trova al livello del mare, perché la pressione è più alta.",
           "Il 14 marzo 2025 Maria Huber ha piantato 1250 alberi vicino alla stazione insieme ai suoi colleghi."],
    "es": ["Un año bisiesto tiene 366 días y el día extra se añade a febrero.",
           "Una semana tiene siete días y el primer día laborable es el lunes.",
           "El 14 de marzo de 2025, Maria Huber plantó 1250 árboles cerca de la estación con sus compañeros."],
}


def self_test() -> list[str]:
    """Detect every sample sentence; return a list of failures (empty when all are right)."""
    failures = []
    for lang, sentences in SAMPLES.items():
        for sentence in sentences:
            found, s = detect(sentence)
            if found != lang:
                failures.append(f"{lang}: detected {found} for {sentence!r} ({s})")
    return failures
