#!/usr/bin/env python3
# Scores a running llama-server on <task>-test.jsonl of gen_tasks.py: greedy decoding through /v1/chat/completions with
# the server's chat template (start it with --jinja and the --reasoning setting of the training; "denken" needs
# --reasoning on). Metrics per test line: contains (the expected value appears in the answer), exact (the answer equals
# the expected line), json (the first {...} of the answer equals the expected object), tool_call (the first tool call
# has the expected name and arguments). --misses prints every miss with the raw output.
# Usage: eval_tasks.py PORT TASK [--misses]
import json, re, sys, urllib.request

args = [a for a in sys.argv[1:] if not a.startswith("--")]
port, task = args[0], args[1]
show_misses = "--misses" in sys.argv


def norm(s):
    return " ".join(str(s).split())


n = ok_total = 0
for line in open(f"{task}-test.jsonl", encoding="utf-8"):
    ex = json.loads(line)
    body = {"messages": ex["messages"], "temperature": 0, "max_tokens": 1024 if ex.get("reasoning") else 200}
    if "tools" in ex:
        body["tools"] = ex["tools"]
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    msg = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]
    out = msg.get("content") or ""
    metric, exp = ex["metric"], ex["expected"]
    if metric == "contains":
        # as a whole word or number: "49 Euro" is not in "149 Euro"
        ok = re.search(r"(?<!\w)" + re.escape(norm(exp)) + r"(?!\w)", norm(out)) is not None
    elif metric == "exact":
        ok = norm(out) == norm(exp)
    elif metric == "json":
        m = re.search(r"\{.*\}", out, re.S)
        try:
            ok = m is not None and json.loads(m.group(0)) == exp
        except json.JSONDecodeError:
            ok = False
    elif metric == "tool_call":
        calls = msg.get("tool_calls") or []
        ok = False
        if calls:
            f = calls[0].get("function", {})
            try:
                ok = f.get("name") == exp["name"] and json.loads(f.get("arguments") or "{}") == exp["arguments"]
            except json.JSONDecodeError:
                ok = False
        out = out + " " + json.dumps(calls, ensure_ascii=False)
    else:
        raise ValueError(f"unknown metric {metric}")
    n += 1
    ok_total += ok
    if show_misses and not ok:
        print("MISS  in: ", norm(ex["messages"][-1]["content"])[:200])
        print("      out:", norm(out)[:300])
        print("      exp:", json.dumps(exp, ensure_ascii=False)[:300])
print(f"task={task} n={n} correct={100 * ok_total / n:.0f}%")
