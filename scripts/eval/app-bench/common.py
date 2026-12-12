"""Shared pieces of the app benchmark: the test record, the check recorder and the output cleaning."""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


class Checks:
    """Collects named checks of one test: name -> {"ok": bool, "detail": str}."""

    def __init__(self) -> None:
        self.results: dict[str, dict] = {}

    def add(self, name: str, ok: bool, detail: object = "") -> bool:
        self.results[name] = {"ok": bool(ok), "detail": str(detail)[:400]}
        return bool(ok)

    def run(self, name: str, step: Callable[[], tuple[bool, object]]) -> bool:
        """Run one check; an exception (missing element, bad JSON, timeout) counts as a failed check."""
        try:
            ok, detail = step()
        except Exception as e:  # noqa: BLE001 - every error of a model's output is a failed check
            ok, detail = False, f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
        return self.add(name, ok, detail)


@dataclass
class Context:
    """What a check may use besides the cleaned final answer."""
    stem: Path          # artifact path without suffix (the runner writes <stem>.html for html tests, apps add .png)
    turns: list[dict]   # every request of the test: content, tool_calls [{id, name, arguments}], finish_reason


@dataclass
class Test:
    id: str
    category: str
    kind: str
    prompt: str
    max_tokens: int
    # evaluate(cleaned final answer, checks, context): adds checks
    evaluate: Callable[[str, Checks, Context], None]
    tools: list[dict] | None = None   # OpenAI tool definitions sent with every request of the test
    # follow_up(first turn) -> messages to append for a second request (assistant turn + new user or tool message),
    # or None when there is no second request
    follow_up: Callable[[dict], list[dict] | None] | None = None
    # tests that only measure a long prompt are skipped (not failed) when the server context is too small
    skip_if_no_context: bool = False


def assistant_message(turn: dict) -> dict:
    """The model's own turn as a message to send back (content and tool calls)."""
    message = {"role": "assistant", "content": turn["content"]}
    if turn["tool_calls"]:
        message["tool_calls"] = [{"id": tc["id"], "type": "function",
                                  "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                                 for tc in turn["tool_calls"]]
    return message


def as_turns(reference: str | list[dict]) -> list[dict]:
    """Self-test helper: a plain answer or a list of partial turns -> complete turn records."""
    items = [{"content": reference}] if isinstance(reference, str) else reference
    return [{"content": "", "tool_calls": [], "finish_reason": "stop", **item} for item in items]


def strip_think(raw: str) -> str:
    """Drop a leading <think>...</think> block that a template left in the content."""
    return re.sub(r"^\s*<think>.*?</think>\s*", "", raw, count=1, flags=re.S)


def clean_output(raw: str, kind: str) -> tuple[str, bool | None, str]:
    """Return (cleaned text, obeyed "no markdown", detail).

    For text output the second value is None (no format rule). Otherwise a single surrounding code fence is removed,
    a single fenced block with text around it is extracted, and an unclosed fence (cut-off output) loses its first line;
    all three count as not obeying the format rule.
    """
    text = strip_think(raw).strip()
    if kind == "text":
        return text, None, ""
    whole = re.fullmatch(r"```[^\n]*\n(.*?)\n?```", text, re.S)
    if whole:
        return whole.group(1).strip(), False, "wrapped in a markdown code fence"
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.S)
    if len(blocks) == 1:
        return blocks[0].strip(), False, "one code fence with text around it"
    if not blocks and text.startswith("```"):
        return text.split("\n", 1)[-1].strip(), False, "unclosed code fence"
    if blocks:
        return text, False, f"{len(blocks)} code fences"
    return text, True, "no markdown"


def score(results: dict[str, dict]) -> float:
    """Fraction of passed checks."""
    return sum(r["ok"] for r in results.values()) / len(results) if results else 0.0
