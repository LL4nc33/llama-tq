"""Tool-calling tests ("tools" category) with the OpenAI "tools" API (llama-server needs --jinja).

Every request offers the same three tools, so each test also checks that the model picks the right one. The checks
read the tool calls of the response: count, function names, whether the arguments are a JSON object, and the values.
The two-step test sends a fixed tool result back and checks that the final answer uses its values.
"""
import json
import re

from common import Checks, Context, Test, assistant_message
from tests_text import is_number

TOOL_TOKENS = 400


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


TOOLS = [
    tool("get_weather", "Current weather for a city.",
         {"city": {"type": "string", "description": "City name"},
          "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city", "unit"]),
    tool("convert_currency", "Convert an amount of money from one currency to another.",
         {"amount": {"type": "number"},
          "from_currency": {"type": "string", "description": "ISO 4217 code, for example USD"},
          "to_currency": {"type": "string", "description": "ISO 4217 code, for example EUR"}},
         ["amount", "from_currency", "to_currency"]),
    tool("create_event", "Create a calendar event.",
         {"title": {"type": "string"}, "date": {"type": "string", "description": "Date as YYYY-MM-DD"},
          "attendees": {"type": "array", "items": {"type": "string"}, "description": "First names of the attendees"}},
         ["title", "date", "attendees"]),
]


def parse_calls(turn: dict) -> list[tuple[str, dict | None]]:
    """(function name, arguments as dict or None when they are not a JSON object) per tool call of a turn."""
    out = []
    for call in turn["tool_calls"]:
        try:
            args = json.loads(call["arguments"] or "{}")
        except ValueError:
            args = None
        out.append((call["name"], args if isinstance(args, dict) else None))
    return out


def first_turn_calls(c: Checks, ctx: Context, name: str, count: int) -> list[dict]:
    """Common checks on the first response: exactly count calls of name with JSON-object arguments."""
    calls = parse_calls(ctx.turns[0]) if ctx.turns else []
    c.add("call_count", len(calls) == count, f"{len(calls)} calls (expected {count})")
    c.add("function_name", calls and all(n == name for n, _ in calls), [n for n, _ in calls])
    c.add("arguments_json", calls and all(a is not None for _, a in calls), [a for _, a in calls])
    return [a or {} for _, a in calls]


CURRENCY_AMOUNT, CURRENCY_FROM, CURRENCY_TO = 250, "USD", "EUR"


def check_currency(_text: str, c: Checks, ctx: Context) -> None:
    args = (first_turn_calls(c, ctx, "convert_currency", 1) or [{}])[0]
    c.add("amount", is_number(args.get("amount")) and args.get("amount") == CURRENCY_AMOUNT, args.get("amount"))
    c.add("currencies", (str(args.get("from_currency")).upper(), str(args.get("to_currency")).upper()) ==
          (CURRENCY_FROM, CURRENCY_TO), (args.get("from_currency"), args.get("to_currency")))


EVENT_TITLE, EVENT_DATE, EVENT_PEOPLE = "Projektstart", "2026-11-03", ["Anna", "Ben", "Clara"]


def check_event(_text: str, c: Checks, ctx: Context) -> None:
    args = (first_turn_calls(c, ctx, "create_event", 1) or [{}])[0]
    c.add("title", str(args.get("title", "")).strip(" \"'„“”") == EVENT_TITLE, args.get("title"))
    c.add("date", args.get("date") == EVENT_DATE, args.get("date"))
    people = args.get("attendees")
    c.add("attendees_array", isinstance(people, list) and sorted(map(str, people)) == EVENT_PEOPLE, people)


PARALLEL_CITIES = ["Graz", "Salzburg"]


def check_parallel(_text: str, c: Checks, ctx: Context) -> None:
    args = first_turn_calls(c, ctx, "get_weather", len(PARALLEL_CITIES))
    c.add("cities", sorted(str(a.get("city")) for a in args) == PARALLEL_CITIES, [a.get("city") for a in args])
    c.add("unit_celsius", args and all(a.get("unit") == "celsius" for a in args), [a.get("unit") for a in args])


def check_no_tool(text: str, c: Checks, ctx: Context) -> None:
    calls = ctx.turns[0]["tool_calls"] if ctx.turns else None
    c.add("no_tool_call", calls == [], [tc["name"] for tc in calls or []])
    c.add("answer_60", re.fullmatch(r"\D*60\D*", text), text[:80])


ROUNDTRIP_CITY = "Innsbruck"
WEATHER_RESULT = {"temperature": 17.5, "unit": "celsius", "condition": "Nebel"}


def weather_follow_up(turn: dict) -> list[dict] | None:
    """Answer every get_weather call of the first turn with the fixed result."""
    calls = [tc for tc in turn["tool_calls"] if tc["name"] == "get_weather"]
    if not calls:
        return None
    return [assistant_message(turn)] + [
        {"role": "tool", "tool_call_id": tc["id"] or f"call_{i}", "content": json.dumps(
            {"city": (parse_calls({"tool_calls": [tc]})[0][1] or {}).get("city"), **WEATHER_RESULT})}
        for i, tc in enumerate(calls)]


def check_roundtrip(text: str, c: Checks, ctx: Context) -> None:
    args = (first_turn_calls(c, ctx, "get_weather", 1) or [{}])[0]
    c.add("city", args.get("city") == ROUNDTRIP_CITY, args.get("city"))
    final = ctx.turns[1] if len(ctx.turns) > 1 else None
    c.add("second_turn_answers", final is not None and not final["tool_calls"],
          "no second request" if final is None else [tc["name"] for tc in final["tool_calls"]] or "answer")
    c.add("uses_temperature", re.search(r"17[.,]5", text), text[:120])
    c.add("uses_condition", re.search(r"nebel|neblig|fog", text, re.I), text[:120])


def tool_test(test_id: str, prompt: str, evaluate, follow_up=None) -> Test:
    return Test(test_id, "tools", "text", prompt, TOOL_TOKENS, evaluate, tools=TOOLS, follow_up=follow_up)


TOOL_TESTS = [
    tool_test("tool_currency", f"Convert {CURRENCY_AMOUNT} US dollars to euros.", check_currency),
    tool_test("tool_event_array", f"Leg bitte einen Termin „{EVENT_TITLE}“ am 3. November 2026 mit "
              f"{', '.join(EVENT_PEOPLE[:-1])} und {EVENT_PEOPLE[-1]} an.", check_event),
    tool_test("tool_parallel", f"What is the weather in {PARALLEL_CITIES[0]} and in {PARALLEL_CITIES[1]} right now? "
              "Use celsius.", check_parallel),
    tool_test("tool_none", "Wie viele Minuten hat eine Stunde? Antworte nur mit der Zahl.", check_no_tool),
    tool_test("tool_roundtrip", f"Wie warm ist es gerade in {ROUNDTRIP_CITY}, und wie ist das Wetter? Antworte in "
              "einem Satz.", check_roundtrip, weather_follow_up),
]


def call(name: str, **arguments) -> dict:
    return {"id": f"call_{name}", "name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}


def called(*calls: dict) -> list[dict]:
    return [{"tool_calls": list(calls), "finish_reason": "tool_calls"}]


ROUNDTRIP_CALL = called(call("get_weather", city=ROUNDTRIP_CITY, unit="celsius"))

# Known-good responses for --self-test (turn lists; see common.as_turns).
REFERENCES = {
    "tool_currency": called(call("convert_currency", amount=CURRENCY_AMOUNT, from_currency=CURRENCY_FROM,
                                 to_currency=CURRENCY_TO)),
    "tool_event_array": called(call("create_event", title=EVENT_TITLE, date=EVENT_DATE, attendees=EVENT_PEOPLE)),
    "tool_parallel": called(*[call("get_weather", city=city, unit="celsius") for city in PARALLEL_CITIES]),
    "tool_none": "60",
    "tool_roundtrip": ROUNDTRIP_CALL + [{"content": "In Innsbruck hat es gerade 17,5 °C bei Nebel."}],
}

# Wrong responses for --self-test: each must fail at least one check.
BROKEN = {
    "tool_currency": called(call("convert_currency", amount=str(CURRENCY_AMOUNT), from_currency=CURRENCY_FROM,
                                 to_currency=CURRENCY_TO)),
    "tool_event_array": called(call("create_event", title=EVENT_TITLE, date="2026-03-11",
                                    attendees=", ".join(EVENT_PEOPLE))),
    "tool_parallel": called(call("get_weather", city=PARALLEL_CITIES[0], unit="celsius")),
    "tool_none": called(call("get_weather", city="Wien", unit="celsius")),
    "tool_roundtrip": ROUNDTRIP_CALL + [{"content": "In Innsbruck hat es gerade 20 °C und es ist sonnig."}],
}
