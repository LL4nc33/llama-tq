"""Frontend tests: single-file HTML apps checked in headless Chromium (Playwright).

The prompts fix the element ids, so the checks test what the app does, not whether the model guessed a selector. Each
app is served at APP_URL from memory; every other request (CDN, fonts, a separate .js file) is blocked and recorded.
Page errors and console errors are recorded during load and during the scripted steps.

The steps of an app are a fixed list of (check name, function): each function does the user actions it needs and
returns (passed, detail). A failing action (missing element, timeout) fails only its own check, so every app always
has the same number of checks. The screenshot is taken after the last step; it is an artifact for the report, not part
of the score. Playwright is imported only when an app is checked, so the text categories run without it.
"""
import re
from pathlib import Path

from common import Checks, Test

APP_TOKENS = 12288
APP_URL = "http://app.test/index.html"
VIEWPORT = {"width": 1280, "height": 800}
STEP_TIMEOUT_MS = 3000   # a missing element fails its check after this time
SETTLE_MS = 500          # wait after load and after each user action

APP_RULES = ("Write a complete single-file web app: one HTML file with inline CSS and JavaScript and no external "
             "resources (no CDN, no web fonts, no images from the web). Keep it compact (at most about 400 lines). "
             "Output only the HTML document, starting with <!DOCTYPE html>, without markdown and without "
             "explanation.\n\nRequirements:\n")


def run_app(html: str, c: Checks, stem: Path, make_steps) -> None:
    """Load html in a fresh browser, run the checks of make_steps(page), take the screenshot, add the error checks."""
    from playwright.sync_api import sync_playwright

    errors: list[str] = []
    external: list[str] = []

    def route(r) -> None:
        url = r.request.url
        if url == APP_URL:
            r.fulfill(body=html, content_type="text/html; charset=utf-8")
        elif url.endswith("/favicon.ico"):
            r.fulfill(status=204)
        else:
            external.append(url)
            r.abort()

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport=VIEWPORT)
            page.set_default_timeout(STEP_TIMEOUT_MS)
            page.on("pageerror", lambda e: errors.append(f"page error: {e}"))
            page.on("console", lambda m: errors.append(f"console: {m.text}") if m.type == "error" else None)
            page.route("**/*", route)
            page.goto(APP_URL, wait_until="load")
            page.wait_for_timeout(SETTLE_MS)
            c.add("no_errors_on_load", not errors, "; ".join(errors) or "none")
            errors_on_load = len(errors)
            for name, step in make_steps(page):
                c.run(name, step)
            page.screenshot(path=str(stem.with_suffix(".png")))
            new_errors = errors[errors_on_load:]
            c.add("no_errors_while_running", not new_errors, "; ".join(new_errors) or "none")
            c.add("no_external_requests", not external, external or "none")
        finally:
            browser.close()


def app_test(test_id: str, requirements: str, make_steps) -> Test:
    return Test(test_id, "apps", "html", APP_RULES + requirements, APP_TOKENS,
                lambda html, c, ctx: run_app(html, c, ctx.stem, make_steps))


def elements(page, required: dict[str, str]):
    """Check step: every selector exists and matches its CSS (e.g. "#speed" -> "input[type=range]")."""
    def step() -> tuple[bool, str]:
        missing = page.evaluate("req => Object.entries(req).filter(([sel, kind]) => "
                                "!(document.querySelector(sel) && document.querySelector(sel).matches(kind)))"
                                ".map(([sel, kind]) => sel + ' (' + kind + ')')", required)
        return not missing, f"missing {missing}" if missing else "all present"
    return "required_elements", step


def first_int(text: str) -> int | None:
    m = re.search(r"-?\d+", text or "")
    return int(m.group()) if m else None


# ---------------------------------------------------------------------------------------------------------------------
# Snake that plays by itself

SNAKE_SPEED_MAX = 10
SNAKE_RUN_MS = 10000
SNAKE_FRAME_GAP_MS = 500


def snake_steps(page):
    def score() -> str:
        return page.inner_text("#score")

    def speed_range() -> tuple[bool, list]:
        limits = page.eval_on_selector("#speed", "e => [e.min, e.max]")
        return limits == ["1", str(SNAKE_SPEED_MAX)], limits

    def start_and_move() -> tuple[bool, str]:
        page.eval_on_selector("#speed", "e => { e.value = e.max; e.dispatchEvent(new Event('input', {bubbles: true}));"
                                        " e.dispatchEvent(new Event('change', {bubbles: true})); }")
        page.click("#start")
        page.wait_for_timeout(1000)
        before = page.eval_on_selector("#board", "e => e.toDataURL()")
        page.wait_for_timeout(SNAKE_FRAME_GAP_MS)
        moved = page.eval_on_selector("#board", "e => e.toDataURL()") != before
        return moved, "canvas changed" if moved else "canvas did not change"

    def drawn() -> tuple[bool, str]:
        colors = page.eval_on_selector("#board", """e => { const d = e.getContext('2d').getImageData(0, 0, e.width,
            e.height).data; const seen = new Set(); for (let i = 0; i < d.length; i += 4 * 97)
            seen.add(d.slice(i, i + 4).join()); return seen.size; }""")
        return colors >= 3, f"{colors} colours sampled"

    def scored() -> tuple[bool, str]:
        page.wait_for_timeout(SNAKE_RUN_MS - 1000 - SNAKE_FRAME_GAP_MS)
        return (first_int(score()) or 0) > 0, score()

    return [elements(page, {"#board": "canvas", "#start": "button", "#speed": "input[type=range]", "#score": "*"}),
            ("score_starts_at_0", lambda: (first_int(score()) == 0, score())),
            ("speed_range_1_to_10", speed_range),
            ("snake_moves", start_and_move),
            ("canvas_drawn", drawn),
            ("score_after_10s", scored)]


SNAKE = app_test(
    "snake",
    "- A snake game on a 2D <canvas id=\"board\"> with a 20 x 20 grid.\n"
    "- The snake plays by itself: a simple AI steers it to the food and avoids walls and its own body.\n"
    "- A <button id=\"start\"> starts (or restarts) the game; before that the snake does not move.\n"
    f"- An <input type=\"range\" id=\"speed\" min=\"1\" max=\"{SNAKE_SPEED_MAX}\"> sets the speed; "
    f"at {SNAKE_SPEED_MAX} the snake makes at least 10 moves per second. Changing it applies immediately.\n"
    "- An element with id=\"score\" shows the current score as a number (0 at the start, +1 per food).\n"
    "- When the snake dies, show \"Game over\" and keep the final score in #score until the next start.",
    snake_steps)

# ---------------------------------------------------------------------------------------------------------------------
# Kanban board with drag and drop and localStorage

CARD_TITLE, CARD_DESC = "Bench card", "Created by the benchmark"
IN_DOING = {"todo": 0, "doing": 1, "done": 0}


def kanban_steps(page):
    card = page.locator("#todo .card", has_text=CARD_TITLE)

    def where() -> dict[str, int]:
        return {col: page.locator(f"#{col} .card", has_text=CARD_TITLE).count() for col in IN_DOING}

    def add() -> tuple[bool, str]:
        page.fill("#new-title", CARD_TITLE)
        page.fill("#new-desc", CARD_DESC)
        page.click("#add")
        page.wait_for_timeout(SETTLE_MS)
        return card.count() == 1, f"{card.count()} matching cards in #todo"

    def drag() -> tuple[bool, dict]:
        card.first.drag_to(page.locator("#doing"))
        page.wait_for_timeout(SETTLE_MS)
        return where() == IN_DOING, where()

    def reload() -> tuple[bool, dict]:
        page.reload(wait_until="load")
        page.wait_for_timeout(SETTLE_MS)
        return where() == IN_DOING, where()

    return [elements(page, {"#todo": "*", "#doing": "*", "#done": "*", "#new-title": "input",
                            "#new-desc": "input, textarea", "#add": "button"}),
            ("card_added_to_todo", add),
            ("description_shown", lambda: (CARD_DESC in card.first.inner_text(), card.first.inner_text()[:80])),
            ("card_draggable", lambda: (card.first.get_attribute("draggable") == "true",
                                        f"draggable={card.first.get_attribute('draggable')}")),
            ("dragged_to_doing", drag),
            ("persisted_after_reload", reload)]


KANBAN = app_test(
    "kanban",
    "- A kanban board with three column elements: id=\"todo\", id=\"doing\" and id=\"done\" (titles To do, Doing, "
    "Done).\n"
    "- A form with <input id=\"new-title\">, <textarea id=\"new-desc\"> and <button id=\"add\">; clicking #add "
    "creates a card with that title and description in #todo and clears the form.\n"
    "- Each card is an element with class=\"card\" inside its column element and shows its title and description.\n"
    "- Cards move between columns with native HTML5 drag and drop (draggable=\"true\", dragstart, dragover, drop); "
    "dropping anywhere on a column element moves the card there.\n"
    "- The board (all cards and their columns) is saved in localStorage and restored when the page is loaded again.",
    kanban_steps)

# ---------------------------------------------------------------------------------------------------------------------
# Calculator with buttons and keyboard

CALC_BUTTONS = {**{f"#btn-{d}": "button" for d in range(10)},
                **{f"#btn-{n}": "button" for n in ("add", "sub", "mul", "div", "dot", "eq", "clear")}}
# (name, keys typed on the keyboard, expected display): a number, or "error" for a text containing "error".
CALC_KEYBOARD = [
    ("precedence", ["1", "2", "+", "7", "*", "3", "Enter"], 33),
    ("decimal_rounding", ["0", ".", "1", "+", "0", ".", "2", "Enter"], 0.3),
    ("backspace", ["1", "2", "3", "Backspace", "+", "1", "Enter"], 13),
    ("division_by_zero", ["5", "/", "0", "Enter"], "error"),
    ("escape_clears", ["7", "Escape"], 0),
]


def calculator_steps(page):
    def display_is(expected) -> tuple[bool, str]:
        text = page.eval_on_selector("#display", "e => (e.tagName === 'INPUT' ? e.value : e.textContent).trim()")
        if expected == "error":
            return "error" in text.lower(), text
        try:
            return float(text) == expected, text
        except ValueError:
            return False, text

    def click(buttons: list[str], expected) -> tuple[bool, str]:
        for button in buttons:
            page.click(f"#btn-{button}")
        return display_is(expected)

    def keyboard(keys: list[str], expected):
        def step() -> tuple[bool, str]:
            page.evaluate("() => document.activeElement && document.activeElement.blur()")  # keys go to the document
            page.keyboard.press("Escape")
            for key in keys:
                page.keyboard.press(key)
            return display_is(expected)
        return step

    return [elements(page, {"#display": "*", **CALC_BUTTONS}),
            ("starts_at_0", lambda: display_is(0)),
            ("buttons_9_times_8", lambda: click(["9", "mul", "8", "eq"], 72)),
            ("clear_button", lambda: click(["clear"], 0)),
            *[(f"keyboard_{name}", keyboard(keys, expected)) for name, keys, expected in CALC_KEYBOARD]]


CALCULATOR = app_test(
    "calculator",
    "- A calculator with a display element id=\"display\" (a <div> or a readonly <input>) that shows 0 at the start.\n"
    "- Buttons <button id=\"btn-0\"> to <button id=\"btn-9\">, btn-add (+), btn-sub (-), btn-mul (*), btn-div (/), "
    "btn-dot (.), btn-eq (=) and btn-clear (C).\n"
    "- The display shows the expression while typing and the result after = .\n"
    "- Standard operator precedence: 12+7*3 gives 33.\n"
    "- Results are rounded to at most 10 decimal places, so 0.1+0.2 shows 0.3.\n"
    "- Division by zero shows \"Error\".\n"
    "- Keyboard: digits, + - * / and . type as on the buttons, Enter or = evaluates, Backspace deletes the last "
    "character, Escape clears to 0. Listen on the document so it works without clicking first.",
    calculator_steps)

# ---------------------------------------------------------------------------------------------------------------------
# Todo list with filters

TODOS = ["Milch kaufen", "Steuer machen", "Rad reparieren"]
TODO_DONE = TODOS[1]
FILTERS = [("active", [t for t in TODOS if t != TODO_DONE]), ("done", [TODO_DONE]), ("all", TODOS)]
VISIBLE_ITEMS_JS = ("() => [...document.querySelectorAll('#todo-list li')].filter(li => li.offsetParent !== null)"
                    ".map(li => li.textContent.trim())")


def todo_steps(page):
    def items_are(expected: list[str]) -> tuple[bool, list[str]]:
        shown = page.evaluate(VISIBLE_ITEMS_JS)
        return len(shown) == len(expected) and all(e in s for e, s in zip(expected, shown)), shown

    def add_all() -> tuple[bool, list[str]]:
        for title in TODOS:
            page.fill("#new-todo", title)
            page.press("#new-todo", "Enter")
        page.wait_for_timeout(SETTLE_MS)
        return items_are(TODOS)

    def add_empty() -> tuple[bool, list[str]]:
        page.press("#new-todo", "Enter")
        return items_are(TODOS)

    def toggle() -> tuple[bool, str]:
        box = page.locator("#todo-list li", has_text=TODO_DONE).locator("input[type=checkbox]")
        box.click()
        return box.is_checked(), "checked" if box.is_checked() else "not checked"

    def show(button: str, expected: list[str]):
        def step() -> tuple[bool, list[str]]:
            page.click(f"#filter-{button}")
            page.wait_for_timeout(SETTLE_MS)
            return items_are(expected)
        return step

    return [elements(page, {"#new-todo": "input", "#todo-list": "ul, ol", "#filter-all": "button",
                            "#filter-active": "button", "#filter-done": "button", "#count": "*"}),
            ("three_added_in_order", add_all),
            ("input_cleared", lambda: (page.input_value("#new-todo") == "", page.input_value("#new-todo"))),
            ("empty_input_ignored", add_empty),
            ("toggle_done", toggle),
            ("count_open_items", lambda: (first_int(page.inner_text("#count")) == len(TODOS) - 1,
                                          page.inner_text("#count"))),
            *[(f"filter_{button}", show(button, expected)) for button, expected in FILTERS]]


TODO = app_test(
    "todo",
    "- A todo list. An <input id=\"new-todo\">: pressing Enter adds its text as a new item at the end of the list and "
    "clears the input; empty text adds nothing.\n"
    "- Items are <li> elements in <ul id=\"todo-list\">; each <li> contains the text and an <input type=\"checkbox\"> "
    "that marks it done (done items are shown struck through).\n"
    "- Filter buttons <button id=\"filter-all\">, <button id=\"filter-active\"> (only open items) and <button "
    "id=\"filter-done\"> (only done items); items that do not match the filter are hidden or removed from the list.\n"
    "- An element id=\"count\" shows the number of open items as a number.",
    todo_steps)

# ---------------------------------------------------------------------------------------------------------------------
# Sortable and filterable table

PEOPLE = [("Lena Gruber", "Wien", 34), ("Florian Bauer", "Graz", 9), ("Sophie Wagner", "Linz", 101),
          ("Lukas Pichler", "Wien", 42), ("Anna Steiner", "Salzburg", 10), ("Jakob Hofer", "Innsbruck", 27)]
FILTER_TEXT, FILTER_CITY = "wien", "Wien"
ROWS_JS = ("() => [...document.querySelectorAll('#people tbody tr')].filter(r => r.offsetParent !== null)"
           ".map(r => [...r.cells].map(c => c.textContent.trim()))")


def table_steps(page):
    names = [p[0] for p in PEOPLE]
    ages = sorted(p[2] for p in PEOPLE)

    def column(index: int) -> list[str]:
        return [row[index] for row in page.evaluate(ROWS_JS)]

    def sort(button: str, index: int, expected: list):
        def step() -> tuple[bool, list[str]]:
            page.click(f"#sort-{button}")
            values = column(index)
            return (list(map(int, values)) if button == "age" else values) == expected, values
        return step

    def filter_rows(text: str, expected: list[str]):
        def step() -> tuple[bool, list[str]]:
            page.fill("#filter", text)
            page.wait_for_timeout(SETTLE_MS)
            return sorted(column(1)) == sorted(expected), column(1)
        return step

    return [elements(page, {"table#people": "table", "#people tbody": "tbody", "#sort-name": "*",
                            "#sort-city": "*", "#sort-age": "*", "#filter": "input"}),
            ("rows_in_given_order", lambda: (column(0) == names, column(0))),
            ("age_ascending_numeric", sort("age", 2, ages)),
            ("age_descending", sort("age", 2, ages[::-1])),
            ("name_ascending", sort("name", 0, sorted(names))),
            ("city_ascending", sort("city", 1, sorted(p[1] for p in PEOPLE))),
            ("filter_rows", filter_rows(FILTER_TEXT, [p[1] for p in PEOPLE if p[1] == FILTER_CITY])),
            ("filter_cleared", filter_rows("", [p[1] for p in PEOPLE]))]


TABLE = app_test(
    "sortable_table",
    "- A <table id=\"people\"> with a <thead> and a <tbody>; columns Name, City, Age in this order, one <tr> per "
    "person with three <td> cells that contain only the value. Data:\n" +
    "".join(f"  {n}, {city}, {age}\n" for n, city, age in PEOPLE) +
    "- Rows start in the order above.\n"
    "- Buttons id=\"sort-name\", id=\"sort-city\" and id=\"sort-age\" in the header cells sort by that column: the "
    "first click ascending, a second click on the same button descending; another button starts ascending again. "
    "Ages sort as numbers.\n"
    "- An <input id=\"filter\">: while typing, only rows that contain the text in any cell are shown "
    "(case-insensitive); an empty filter shows all rows.",
    table_steps)

APP_TESTS = [SNAKE, KANBAN, CALCULATOR, TODO, TABLE]

# --self-test checks the working app reference/<id>.html, then the same app with one (old, new) text replacement that
# breaks it; the broken app must fail at least one check.
BROKEN = {
    "snake": ("score++;", ""),
    "kanban": ("localStorage.setItem(KEY, JSON.stringify(cards))", "0"),
    "calculator": (".toFixed(10)", ""),
    "todo": ('li.classList.add("hidden")', "0"),
    "sortable_table": ("a[column] - b[column]", "String(a[column]).localeCompare(String(b[column]))"),
}
