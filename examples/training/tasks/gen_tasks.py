#!/usr/bin/env python3
# Synthetic tasks for llama-finetune beyond the appointment task (../termine): each checks another skill that training
# has to give a model, with a fixed metric and nothing the base model can already know (invented facts, own labels and
# formats). Writes <task>-train.jsonl (chats for llama-finetune) and <task>-test.jsonl (held-out prompts with the
# expected answer) for every task into the current directory. Deterministic: one seed per task.
#
#   wissen        knowledge: 30 invented products, 4 facts each; trained with 4 question phrasings per fact, tested with
#                 a phrasing never trained (the fact has to be in the weights, not the wording)
#   klassen       classification: a citizen's request to one of 12 departments of a municipality; the test requests use
#                 keyword pairs that never occur together in training, in phrasings never trained
#   werkzeug      tool calls: one of 4 functions with normalized arguments (dates, times, fixed values), the tools given
#                 in the request as for the server
#   mehrturn      multi-turn: name, town, customer number and request spread over three user turns in varying order,
#                 the last asks for a summary as JSON
#   denken        reasoning: an invoice total with 20 % VAT; the steps are the reasoning block, the answer one line
#                 (train and serve with --reasoning on)
#
# Usage: gen_tasks.py [task ...]   (default: all tasks)
import json, random, sys

MONATE = ["Jänner", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
          "November", "Dezember"]
TAGE = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
VORNAMEN = ["Anna", "Lukas", "Sophie", "Maximilian", "Lena", "Paul", "Marie", "Felix", "Laura", "Jonas", "Hannah",
            "Tobias", "Katharina", "Florian", "Julia", "Stefan", "Theresa", "Michael", "Sarah", "Andreas"]
NACHNAMEN = ["Huber", "Gruber", "Bauer", "Wagner", "Müller", "Pichler", "Steiner", "Moser", "Mayer", "Hofer",
             "Leitner", "Berger", "Fuchs", "Eder", "Fischer"]
ORTE = ["Wien", "Graz", "Linz", "Salzburg", "Innsbruck", "Klagenfurt", "Villach", "Wels", "St. Pölten", "Dornbirn",
        "Steyr", "Feldkirch", "Bregenz", "Leoben", "Krems", "Baden", "Amstetten", "Hallein"]


def write(name, train, test):
    with open(f"{name}-train.jsonl", "w", encoding="utf-8") as f:
        for ex in train:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(f"{name}-test.jsonl", "w", encoding="utf-8") as f:
        for ex in test:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"{name}: {len(train)} train, {len(test)} test")


def chat(system, user, assistant):
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]}


def datum_text(rng, y, mo, d):
    return rng.choice([f"{d}. {MONATE[mo - 1]} {y}", f"{d}.{mo}.{y}", f"{d:02d}.{mo:02d}.{y}"])


def zeit_text(rng, h, m):
    return rng.choice([f"{h}:{m:02d} Uhr", f"{h}.{m:02d} Uhr"] + ([f"{h} Uhr"] if m == 0 else []))


# --- wissen ---------------------------------------------------------------------------------------------------------

def gen_wissen():
    rng = random.Random(1)
    system = "Du beantwortest Fragen zu den Geräten der Firma Almblick Elektronik."
    namen = []
    while len(namen) < 30:
        n = f"Almblick {rng.choice(['Kogel', 'Sonnwend', 'Ötscher', 'Rax', 'Dachstein', 'Hochkar', 'Zirbe', 'Gams', 'Enzian', 'Lärche'])} {rng.randint(2, 99)}"
        if n not in namen:
            namen.append(n)
    werke = ["Zell am See", "Gmünd", "Mürzzuschlag", "Bad Ischl", "Lienz", "Spittal an der Drau", "Kufstein", "Zwettl"]
    # attribute: (question phrasings, answer, value as it must appear in the answer)
    fragen = {
        "preis": ["Was kostet das {p}?", "Wie teuer ist das {p}?", "Zu welchem Preis wird das {p} verkauft?",
                  "Wie viel muss ich für das {p} zahlen?", "Was ist der Preis des {p}?", "Um wie viel Geld bekomme ich das {p}?"],
        "jahr": ["Seit wann gibt es das {p}?", "In welchem Jahr kam das {p} auf den Markt?", "Wann wurde das {p} vorgestellt?",
                 "Welches Erscheinungsjahr hat das {p}?", "Ab welchem Jahr wird das {p} verkauft?", "Wann erschien das {p}?"],
        "gewicht": ["Wie schwer ist das {p}?", "Was wiegt das {p}?", "Welches Gewicht hat das {p}?",
                    "Wie viel wiegt das {p}?", "Wie groß ist das Gewicht des {p}?", "Wie viele Kilogramm hat das {p}?"],
        "werk": ["Wo wird das {p} gebaut?", "In welchem Werk entsteht das {p}?", "Wo wird das {p} hergestellt?",
                 "Aus welchem Werk kommt das {p}?", "An welchem Standort wird das {p} produziert?", "Wo läuft das {p} vom Band?"],
    }
    train, test = [], []
    for p in namen:
        preis = rng.randint(49, 1999)
        jahr = rng.randint(2011, 2025)
        gramm = rng.randint(3, 48) * 100
        gewicht = f"{gramm // 1000},{(gramm % 1000) // 100} kg" if gramm >= 1000 else f"{gramm} g"
        werk = rng.choice(werke)
        fakten = {
            "preis": (f"Das {p} kostet {preis} Euro.", f"{preis} Euro"),
            "jahr": (f"Das {p} gibt es seit {jahr}.", str(jahr)),
            "gewicht": (f"Das {p} wiegt {gewicht}.", gewicht),
            "werk": (f"Das {p} wird im Werk {werk} gebaut.", werk),
        }
        for attr, (antwort, wert) in fakten.items():
            phr = fragen[attr][:]
            rng.shuffle(phr)
            for q in phr[:4]:
                train.append(chat(system, q.format(p=p), antwort))
            for q in phr[4:5]:
                test.append({"messages": [{"role": "system", "content": system}, {"role": "user", "content": q.format(p=p)}],
                             "expected": wert, "metric": "contains"})
    rng.shuffle(train)
    write("wissen", train, test)


# --- klassen --------------------------------------------------------------------------------------------------------

def gen_klassen():
    rng = random.Random(2)
    system = "Ordne das Anliegen einer Abteilung der Gemeinde zu. Antworte nur mit dem Namen der Abteilung."
    abteilungen = {
        "Abfallwirtschaft": ["Mülltonne", "Biomüll", "Altpapier", "Sperrmüll", "gelbe Tonne", "Restmüll", "Altstoffsammelzentrum", "Grünschnitt"],
        "Meldeamt": ["Ummeldung", "Hauptwohnsitz", "Meldezettel", "Zuzug", "Abmeldung", "Nebenwohnsitz", "Meldebestätigung", "Wohnsitzwechsel"],
        "Bauamt": ["Baubewilligung", "Zubau", "Garagenbau", "Wintergarten", "Bauverhandlung", "Carport", "Dachausbau", "Einreichplan"],
        "Hundeabgabe": ["Hundemarke", "Hundesteuer", "Welpe", "Hundehaltung", "Hundeanmeldung", "Listenhund", "Hundekunde-Nachweis", "Hundeabmeldung"],
        "Wasserwerk": ["Wasserzähler", "Wasserleitung", "Rohrbruch", "Wasserdruck", "Wasserrechnung", "Kanalanschluss", "Hausanschluss Wasser", "Wasserhärte"],
        "Straßenmeisterei": ["Schlagloch", "Straßenlaterne", "Winterdienst", "Schneeräumung", "Gehsteig", "Verkehrsschild", "Streusplitt", "Straßenbankett"],
        "Schulamt": ["Schuleinschreibung", "Nachmittagsbetreuung", "Schulbus", "Volksschule", "Kindergartenplatz", "Ferienbetreuung", "Schulsprengel", "Schulstartgeld"],
        "Veranstaltungen": ["Straßenfest", "Flohmarkt", "Festsaal mieten", "Konzert im Park", "Adventmarkt", "Vereinsfeier", "Zeltfest", "Ballveranstaltung"],
        "Ordnungsamt": ["Lärmbeschwerde", "Falschparken", "Ruhestörung", "Parkausweis", "Autowrack", "Sperrstunde", "Kurzparkzone", "Plakatierung"],
        "Förderstelle": ["Solarförderung", "Heizkesseltausch", "Wohnbauförderung", "E-Bike-Zuschuss", "Sanierungsförderung", "Heizkostenzuschuss", "Photovoltaik-Förderung", "Regenwassertank-Förderung"],
        "Friedhofsverwaltung": ["Grabstelle", "Urnennische", "Grabpflege", "Beisetzung", "Grabstein", "Grabverlängerung", "Aufbahrungshalle", "Friedhofsgebühr"],
        "Bürgerservice": ["Reisepass", "Personalausweis", "Fundsache", "Strafregisterbescheinigung", "Amtssignatur", "Beglaubigung", "Handysignatur", "Wahlkarte"],
    }
    train_vorlagen = ["Grüß Gott, ich habe eine Frage zum Thema {a}.", "Wer ist bei Ihnen für {a} zuständig? Es geht auch um {b}.",
                      "Thema: {a}, außerdem {b}. Bitte um Rückruf.", "Hallo, wegen {a}: an wen wende ich mich?",
                      "Ich brauche Hilfe beim Thema {a}.", "Betreff: {a} / {b}", "Können Sie mir bei {a} weiterhelfen?",
                      "Servus! Ich hätte eine Frage zu {a} und {b}."]
    test_vorlagen = ["Guten Morgen, mein Anliegen betrifft {a} sowie {b}.", "Kurze Frage: {a} und {b} – wohin damit?"]
    train, test = [], []
    for abt, themen in abteilungen.items():
        paare = [(a, b) for a in themen for b in themen if a != b]
        rng.shuffle(paare)
        # the test pairs never occur in training, in either order, and the test uses its own phrasings
        test_paare = paare[:10]
        gesperrt = {frozenset(p) for p in test_paare}
        train_paare = [p for p in paare if frozenset(p) not in gesperrt]
        for a, b in train_paare[:42]:
            train.append(chat(system, rng.choice(train_vorlagen).format(a=a, b=b), abt))
        for a in themen:
            train.append(chat(system, rng.choice([v for v in train_vorlagen if "{b}" not in v]).format(a=a), abt))
        for a, b in test_paare:
            test.append({"messages": [{"role": "system", "content": system},
                                      {"role": "user", "content": rng.choice(test_vorlagen).format(a=a, b=b)}],
                         "expected": abt, "metric": "exact"})
    rng.shuffle(train)
    write("klassen", train, test)


# --- werkzeug -------------------------------------------------------------------------------------------------------

TOOLS = [
    {"type": "function", "function": {"name": "termin_buchen", "description": "Bucht einen Termin bei einer Abteilung.",
        "parameters": {"type": "object", "properties": {
            "abteilung": {"type": "string", "enum": ["Meldeamt", "Bauamt", "Bürgerservice", "Förderstelle"]},
            "datum": {"type": "string", "description": "YYYY-MM-DD"},
            "uhrzeit": {"type": "string", "description": "HH:MM"}},
            "required": ["abteilung", "datum", "uhrzeit"]}}},
    {"type": "function", "function": {"name": "abfuhr_abfragen", "description": "Nennt den nächsten Abholtermin einer Tonne.",
        "parameters": {"type": "object", "properties": {
            "strasse": {"type": "string"},
            "tonne": {"type": "string", "enum": ["Restmüll", "Biomüll", "Altpapier", "Gelbe Tonne"]}},
            "required": ["strasse", "tonne"]}}},
    {"type": "function", "function": {"name": "schaden_melden", "description": "Meldet einen Schaden im Gemeindegebiet.",
        "parameters": {"type": "object", "properties": {
            "ort": {"type": "string"},
            "art": {"type": "string", "enum": ["Schlagloch", "Straßenlaterne", "Rohrbruch", "Verkehrsschild"]}},
            "required": ["ort", "art"]}}},
    {"type": "function", "function": {"name": "oeffnungszeiten", "description": "Nennt die Öffnungszeiten einer Abteilung.",
        "parameters": {"type": "object", "properties": {
            "abteilung": {"type": "string", "enum": ["Meldeamt", "Bauamt", "Bürgerservice", "Förderstelle"]}},
            "required": ["abteilung"]}}},
]


def gen_werkzeug():
    rng = random.Random(3)
    system = "Du bist der digitale Assistent der Gemeinde. Nutze die Werkzeuge."
    strassen = ["Hauptstraße", "Kirchengasse", "Bahnhofstraße", "Lindenweg", "Am Anger", "Mühlgasse", "Schulweg",
                "Florianigasse", "Bergstraße", "Teichweg", "Rosengasse", "Marktplatz"]
    tonnen = {"Restmüll": ["Restmüll", "den Restmüll", "die schwarze Tonne"], "Biomüll": ["Biomüll", "die Biotonne", "den Biomüll"],
              "Altpapier": ["Altpapier", "die Papiertonne", "das Altpapier"], "Gelbe Tonne": ["die gelbe Tonne", "den gelben Sack", "Plastik"]}
    schaeden = {"Schlagloch": ["ein Schlagloch", "ein tiefes Loch in der Fahrbahn"], "Straßenlaterne": ["eine kaputte Straßenlaterne", "eine Laterne, die nicht leuchtet"],
                "Rohrbruch": ["einen Rohrbruch", "Wasser, das aus dem Boden sprudelt"], "Verkehrsschild": ["ein umgefahrenes Verkehrsschild", "ein verbogenes Verkehrszeichen"]}
    abteilungen = ["Meldeamt", "Bauamt", "Bürgerservice", "Förderstelle"]

    def beispiel():
        k = rng.randrange(4)
        if k == 0:
            abt = rng.choice(abteilungen)
            y, mo = rng.choice([2026, 2027]), rng.randint(1, 12)
            d = rng.randint(1, TAGE[mo - 1])
            h, m = rng.randint(7, 15), rng.choice([0, 15, 30, 45])
            user = rng.choice([f"Ich hätte gern einen Termin beim {abt} am {datum_text(rng, y, mo, d)} um {zeit_text(rng, h, m)}.",
                               f"Bitte buch mir für {datum_text(rng, y, mo, d)}, {zeit_text(rng, h, m)} einen Termin im {abt}.",
                               f"Geht beim {abt} {datum_text(rng, y, mo, d)} um {zeit_text(rng, h, m)}? Dann bitte reservieren."])
            return user, "termin_buchen", {"abteilung": abt, "datum": f"{y}-{mo:02d}-{d:02d}", "uhrzeit": f"{h:02d}:{m:02d}"}
        if k == 1:
            s, t = rng.choice(strassen), rng.choice(list(tonnen))
            user = rng.choice([f"Wann wird in der {s} {rng.choice(tonnen[t])} abgeholt?", f"{s}: wann kommt {rng.choice(tonnen[t])}?",
                               f"Nächster Abholtermin für {rng.choice(tonnen[t])} in der {s}, bitte."])
            return user, "abfuhr_abfragen", {"strasse": s, "tonne": t}
        if k == 2:
            s, a = rng.choice(strassen), rng.choice(list(schaeden))
            user = rng.choice([f"In der {s} ist {rng.choice(schaeden[a])}.", f"Ich möchte {rng.choice(schaeden[a])} in der {s} melden.",
                               f"Achtung, {s}: dort gibt es {rng.choice(schaeden[a])}!"])
            return user, "schaden_melden", {"ort": s, "art": a}
        abt = rng.choice(abteilungen)
        user = rng.choice([f"Wann hat das {abt} offen?", f"Öffnungszeiten vom {abt}?", f"Bis wann kann ich heute ins {abt} kommen?"])
        return user, "oeffnungszeiten", {"abteilung": abt}

    seen = set()
    train, test = [], []
    while len(train) + len(test) < 700:
        user, name, args = beispiel()
        if user in seen:
            continue
        seen.add(user)
        if len(test) < 100 and len(seen) % 7 == 0:
            test.append({"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                         "tools": TOOLS, "expected": {"name": name, "arguments": args}, "metric": "tool_call"})
            continue
        call = {"type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        train.append({"tools": TOOLS, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                                                   {"role": "assistant", "content": None, "tool_calls": [call]}]})
    write("werkzeug", train, test)


# --- mehrturn -------------------------------------------------------------------------------------------------------

def gen_mehrturn():
    rng = random.Random(4)
    system = "Du nimmst Anliegen für die Gemeinde auf. Bestätige jede Angabe mit 'Notiert.' und fasse auf Wunsch als JSON zusammen."
    anliegen = ["Reisepass verlängern", "Hund anmelden", "Sperrmüll abholen lassen", "Baubewilligung beantragen",
                "Parkausweis beantragen", "Schaden an der Straße melden", "Wohnsitz ummelden", "Förderung beantragen"]
    zusammenfassen = ["Fass bitte alles zusammen.", "Bitte die Zusammenfassung.", "Was hast du jetzt alles notiert?",
                      "Kannst du meine Angaben zusammenfassen?"]
    train, test, seen = [], [], set()
    while len(train) + len(test) < 600:
        name = f"{rng.choice(VORNAMEN)} {rng.choice(NACHNAMEN)}"
        ort = rng.choice(ORTE)
        kn = str(rng.randint(10000, 99999))
        an = rng.choice(anliegen)
        teile = [rng.choice([f"Ich heiße {name}.", f"Mein Name ist {name}.", f"Hier spricht {name}."]),
                 rng.choice([f"Ich wohne in {ort}.", f"Ich komme aus {ort}.", f"Mein Wohnort ist {ort}."]),
                 rng.choice([f"Meine Kundennummer lautet {kn}.", f"Kundennummer: {kn}.", f"Ich habe die Kundennummer {kn}."]),
                 rng.choice([f"Ich möchte: {an}.", f"Mein Anliegen: {an}.", f"Es geht darum: {an}."])]
        rng.shuffle(teile)
        # four pieces over three user turns: one turn carries two of them
        doppelt = rng.randrange(3)
        turns, i = [], 0
        for t in range(3):
            n = 2 if t == doppelt else 1
            turns.append(" ".join(teile[i:i + n]))
            i += n
        key = tuple(turns)
        if key in seen:
            continue
        seen.add(key)
        msgs = [{"role": "system", "content": system}]
        for t in turns:
            msgs += [{"role": "user", "content": t}, {"role": "assistant", "content": "Notiert."}]
        msgs.append({"role": "user", "content": rng.choice(zusammenfassen)})
        expected = {"name": name, "ort": ort, "kundennummer": kn, "anliegen": an}
        if len(test) < 100 and len(seen) % 6 == 0:
            test.append({"messages": msgs, "expected": expected, "metric": "json"})
        else:
            msgs.append({"role": "assistant", "content": json.dumps(expected, ensure_ascii=False)})
            train.append({"messages": msgs})
    write("mehrturn", train, test)


# --- denken ---------------------------------------------------------------------------------------------------------

def gen_denken():
    rng = random.Random(5)
    system = "Berechne den Rechnungsbetrag inklusive 20 % USt. Antworte mit 'Gesamt: <Betrag> Euro'."
    artikel = ["Schrauben", "Dübel", "Kabel", "Glühbirnen", "Batterien", "Klebeband", "Farbe", "Pinsel", "Handschuhe", "Sägeblätter"]

    def euro(cent):
        return f"{cent // 100},{cent % 100:02d}"

    train, test = [], []
    for i in range(700):
        posten = rng.sample(artikel, rng.randint(2, 4))
        zeilen, schritte, netto = [], [], 0
        for a in posten:
            menge, preis = rng.randint(1, 9), rng.randint(50, 2500)
            zeilen.append(f"{menge}x {a} zu {euro(preis)} Euro")
            schritte.append(f"{a}: {menge} * {euro(preis)} = {euro(menge * preis)}")
            netto += menge * preis
        ust = (netto * 20 + 50) // 100
        brutto = netto + ust
        schritte += [f"Netto: {euro(netto)}", f"USt 20 %: {euro(ust)}", f"Brutto: {euro(netto)} + {euro(ust)} = {euro(brutto)}"]
        user = "Rechnung: " + ", ".join(zeilen) + "."
        if i < 100:
            test.append({"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                         "expected": f"Gesamt: {euro(brutto)} Euro", "metric": "exact", "reasoning": True})
        else:
            train.append({"messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                                       {"role": "assistant", "reasoning_content": "\n".join(schritte),
                                        "content": f"Gesamt: {euro(brutto)} Euro"}]})
    write("denken", train, test)


TASKS = {"wissen": gen_wissen, "klassen": gen_klassen, "werkzeug": gen_werkzeug, "mehrturn": gen_mehrturn, "denken": gen_denken}

if __name__ == "__main__":
    for name in sys.argv[1:] or TASKS:
        TASKS[name]()
