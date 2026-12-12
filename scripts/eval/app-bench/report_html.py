"""Minimal static view of a report.json: summary, settings (copyable server command and request body), throughput,
one table row per test and details with prompt, checks and answers."""
import json
from html import escape

PROMPT_PREVIEW_CHARS = 3000   # long-context prompts are shown shortened

COPY_JS = """
document.querySelectorAll("button.copy").forEach(button => button.addEventListener("click", () => {
  const block = document.getElementById(button.dataset.target);
  Promise.resolve().then(() => navigator.clipboard.writeText(block.textContent)).then(
    () => { button.textContent = "Copied"; },
    () => {   // no clipboard access (e.g. file://): select the text so it can be copied by hand
      const range = document.createRange();
      range.selectNodeContents(block);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      button.textContent = "Selected, press Ctrl+C";
    });
}));
"""


def number(value, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def code_block(block_id: str, text: str) -> str:
    return (f'<div class="code"><button class="copy" data-target="{block_id}">Copy</button>'
            f'<pre id="{block_id}">{escape(text)}</pre></div>')


def example_body(report: dict) -> dict | None:
    """The exact request body of the first test that ran (its first request)."""
    params = report.get("repro", {}).get("request_params")
    first = next((r for r in report["results"] if not r.get("skipped")), None)
    if params is None or first is None:
        return None
    fields = first.get("request") or {"max_tokens": first["max_tokens"]}
    return {"messages": [{"role": "user", "content": first["prompt"]}], **fields, **params}


def settings(report: dict) -> str:
    repro = report.get("repro", {})
    parts = ["<h2>Settings</h2>"]
    if repro.get("cmd_pretty"):
        comment = repro.get("version_comment", "")
        parts.append(f"<h3>Server command</h3><p>{escape(comment)}</p>" + code_block("cmd", repro["cmd_oneline"]) +
                     "<details><summary>multi-line form</summary>" + code_block("cmd-pretty", repro["cmd_pretty"]) +
                     "</details>")
    body = example_body(report)
    if body:
        parts.append("<h3>Request body (first test; every test uses the same fields, max_tokens per test below)</h3>" +
                     code_block("body", json.dumps(body, ensure_ascii=False, indent=1)))
    facts = {"app-bench": repro.get("app_bench_commit"), "server": report["server"].get("build_info"),
             "load seconds": report["server"].get("load_s"), "gguf sha256": (repro.get("gguf") or {}).get("sha256")}
    parts.append("<p>" + " · ".join(f"{k} {escape(str(v))}" for k, v in facts.items() if v is not None) + "</p>")
    return "".join(parts)


def summary(report: dict) -> str:
    cats = "".join(f'<tr><td>{escape(k)}</td><td>{number(v["score"], 3)}</td><td>{v["passed"]}/{v["tests"]}</td>'
                   f'<td>{escape(", ".join(v.get("skipped") or [])) or "-"}</td><td>{number(v["time_s"]["total"])}</td>'
                   f'<td>{number((v.get("speed") or {}).get("decode_tps"))}</td></tr>'
                   for k, v in report["categories"].items())
    sp, g, mem, hw = report["speed"], report.get("gpu") or {}, report.get("memory") or {}, report.get("hardware") or {}
    lines = [f'overall score {report["overall_score"]:.3f}',
             f'prompt tokens {sp["prompt_tokens"]} at {number(sp["prefill_tps"])} t/s · generated tokens '
             f'{sp["generated_tokens"]} at {number(sp["decode_tps"])} t/s · draft acceptance '
             f'{number(sp["draft_acceptance"], 2)} · median time to first token {number(sp.get("ttft_median_s"), 2)} s',
             f'seconds: all {report["time_s"]["total"]:.1f} (prefill {report["time_s"]["prefill"]:.1f}, decode '
             f'{report["time_s"]["decode"]:.1f})']
    if g:
        lines.append(f'GPU: peak memory {number(g["vram_peak_mib"], 0)} MiB · energy {number(g["energy_j"], 0)} J · '
                     f'{number(g["tokens_per_j"], 3)} tokens/J · {number(g["j_per_1k_tokens"], 0)} J per 1000 tokens')
    if mem:
        lines.append(f'memory: weights {number((mem.get("weights_mib") or {}).get("total"), 0)} MiB · KV '
                     f'{number((mem.get("kv_mib") or {}).get("total"), 0)} MiB ({mem.get("kv_type_k")}/'
                     f'{mem.get("kv_type_v")}, n_ctx {mem.get("n_ctx")}) · compute '
                     f'{number((mem.get("compute_mib") or {}).get("total"), 0)} MiB')
    if hw.get("gpus"):
        lines.append("hardware: " + ", ".join(g["name"] for g in hw["gpus"]) +
                     f' · driver {hw.get("driver")} · CUDA {hw.get("cuda")} · {hw.get("cpu")}')
    meta = report.get("meta") or {}
    if meta:
        lines.append("meta: " + " · ".join(f"{k} {v}" for k, v in meta.items()))
    return ("<p>" + "<br>".join(escape(line) for line in lines) + "</p><table><tr><th>category</th><th>score</th>"
            "<th>passed</th><th>skipped</th><th>seconds</th><th>decode t/s</th></tr>" + cats + "</table>")


def throughput(report: dict) -> str:
    rows = "".join(
        f'<tr><td>{lv["concurrency"]}</td><td colspan="4">skipped: {escape(lv["skipped"])}</td></tr>'
        if lv.get("skipped") else
        f'<tr><td>{lv["concurrency"]}</td><td>{number(lv["aggregate_tps"])}</td>'
        f'<td>{" / ".join(number(r["decode_tps"]) for r in lv["requests"])}</td><td>{number(lv["wall_s"])}</td>'
        f'<td>{number((lv.get("gpu") or {}).get("energy_j"), 0)}</td></tr>'
        for lv in report.get("throughput") or [])
    return ("<h2>Throughput</h2><table><tr><th>concurrent</th><th>aggregate t/s</th><th>per request t/s</th>"
            f"<th>seconds</th><th>energy J</th></tr>{rows}</table>") if rows else ""


def test_rows(report: dict) -> tuple[str, str]:
    rows, details = [], []
    for r in report["results"]:
        key = f"{r['id']}-r{r['rep']}"
        if r.get("skipped"):
            rows.append(f'<tr><td>{escape(r["id"])}</td><td>{r["category"]}</td><td>{r["rep"]}</td>'
                        f'<td colspan="12">skipped: {escape(r["skipped"])}</td></tr>')
            continue
        t, ts, art = r["timings"], r["time_s"], r.get("artifacts", {})
        links = " ".join(f'<a href="{escape(p)}">{name}</a>' for name, p in art.items())
        rows.append(f'<tr><td><a href="#{key}">{escape(r["id"])}</a></td><td>{r["category"]}</td><td>{r["rep"]}</td>'
                    f'<td>{number(r.get("score"), 2)}</td><td>{"yes" if r.get("passed") else "no"}</td>'
                    f'<td>{t.get("prompt_n") or "-"}</td><td>{number(t.get("prompt_per_second"))}</td>'
                    f'<td>{t.get("predicted_n") or "-"}</td><td>{number(t.get("predicted_per_second"))}</td>'
                    f'<td>{number(t.get("draft_acceptance"), 2)}</td><td>{number(ts.get("ttft"), 2)}</td>'
                    f'<td>{number(ts["total"])}</td><td>{number((r.get("gpu") or {}).get("energy_j"), 0)}</td>'
                    f'<td>{r["max_tokens"]}</td><td>{links}</td></tr>')
        checks = "".join(f'<tr class="{"ok" if c["ok"] else "fail"}"><td>{escape(name)}</td>'
                         f'<td>{"pass" if c["ok"] else "fail"}</td><td>{escape(c["detail"])}</td></tr>'
                         for name, c in r.get("checks", {}).items())
        shot = f'<img src="{escape(art["screenshot"])}" alt="screenshot">' if "screenshot" in art else ""
        prompt = r["prompt"]
        if len(prompt) > PROMPT_PREVIEW_CHARS:
            prompt = (prompt[:PROMPT_PREVIEW_CHARS // 2] + f"\n[... {len(prompt)} characters in total ...]\n" +
                      prompt[-PROMPT_PREVIEW_CHARS // 2:])
        answers = "".join(
            f'<details><summary>Answer {i + 1} ({turn["finish_reason"]}, md5 {turn["md5"]})</summary>'
            f'<pre>{escape(turn["content"])}</pre>' +
            (f'<pre>{escape(json.dumps(turn["tool_calls"], ensure_ascii=False, indent=1))}</pre>'
             if turn.get("tool_calls") else "") + "</details>"
            for i, turn in enumerate(r.get("turns") or [{"content": r["raw_output"],
                                                          "finish_reason": r["finish_reason"], "md5": r["md5"]}]))
        details.append(f'<section id="{key}"><h2>{escape(key)}</h2><h3>Prompt</h3><pre>{escape(prompt)}</pre>'
                       f'<h3>Checks</h3><table>{checks}</table>{shot}{answers}</section>')
    return "".join(rows), "".join(details)


def render(report: dict) -> str:
    rows, details = test_rows(report)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>App bench {escape(report["run_id"])}</title>
<style>
body {{ font: 14px/1.4 system-ui, sans-serif; margin: 16px; background: #fff; color: #111; }}
table {{ border-collapse: collapse; margin: 8px 0; }} td, th {{ border: 1px solid #ccc; padding: 2px 6px; }}
pre {{ white-space: pre-wrap; background: #f4f4f4; padding: 8px; max-width: 100%; overflow-x: auto; }}
.code {{ position: relative; }} button.copy {{ position: absolute; right: 4px; top: 4px; }}
tr.fail td:nth-child(2) {{ color: #b00; font-weight: bold; }}
img {{ max-width: 640px; width: 100%; border: 1px solid #ccc; }}
</style></head><body>
<h1>{escape(str(report["model"]))}</h1>
<p>run {escape(report["run_id"])} · {escape(report["timestamp"])}</p>
{summary(report)}
{settings(report)}
{throughput(report)}
<h2>Tests</h2>
<table><tr><th>test</th><th>category</th><th>rep</th><th>score</th><th>passed</th><th>prompt tokens</th>
<th>prefill t/s</th><th>generated</th><th>decode t/s</th><th>draft acc.</th><th>ttft s</th><th>seconds</th>
<th>energy J</th><th>max tokens</th><th>files</th></tr>
{rows}</table>
{details}
<script>{COPY_JS}</script>
</body></html>
"""
