#!/usr/bin/env python3
"""Fixed app benchmark for a running llama-server: apps, text, languages, tools, multi-turn, honesty, long context.

One run streams every test prompt once (or --repeat times) to /v1/chat/completions (temperature 0, fixed seed,
cache_prompt false, thinking off unless --reasoning on) and stores the answers with the server timings, the time to the
first token and, with --gpu-monitor, memory, power and energy per request. Then every answer is checked without any
model: HTML apps in headless Chromium (Playwright), the rest with plain Python (JSON structure, regular expressions,
running generated code, tool-call structure, a function-word language detector). Score per test = passed checks /
checks; category score = mean of its tests (skipped long-context tests do not count); overall score = mean of the
category scores. A throughput measurement with 1, 2 and 4 concurrent requests (--concurrency) is not scored.

  python3 app-bench.py --url http://127.0.0.1:8080 --out runs            # generate + check, writes runs/<run id>/
  python3 app-bench.py --url URL --out runs --tests snake,text --repeat 3 # test ids or category names
  python3 app-bench.py --recheck runs/<run id>/report.json                # check again without generating
  python3 app-bench.py --self-test                                        # every check against right and wrong answers
  python3 app-bench.py --list

A run directory holds report.json (schema_version 2), index.html, rerun.sh, deploy.sh (when started by run-models.py)
and artifacts/ (<test>-r<rep>.html and .png per app). Requires Python 3.10+; the "apps" category needs the playwright
package and its Chromium.
"""
import argparse
import datetime
import json
import re
import shlex
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import client
import gpu
import langid
import report_html
import serverlog
from common import Checks, Context, Test, as_turns, clean_output, score
from tests_apps import APP_TESTS, BROKEN as APP_BROKEN
from tests_dialog import (BROKEN as DIALOG_BROKEN, HONESTY_TESTS, MULTI_TURN_TESTS,
                          REFERENCES as DIALOG_REFERENCES)
from tests_lang import BROKEN as LANG_BROKEN, LANGUAGE_TESTS, REFERENCES as LANG_REFERENCES
from tests_long import BROKEN as LONG_BROKEN, CHARS_PER_TOKEN, LONG_TESTS, REFERENCES as LONG_REFERENCES
from tests_text import BROKEN as TEXT_BROKEN, REFERENCES as TEXT_REFERENCES, TEXT_TESTS
from tests_tools import BROKEN as TOOL_BROKEN, REFERENCES as TOOL_REFERENCES, TOOL_TESTS

SCHEMA_VERSION = 2
HERE = Path(__file__).resolve().parent
TESTS: dict[str, Test] = {t.id: t for t in APP_TESTS + TEXT_TESTS + LANGUAGE_TESTS + TOOL_TESTS + MULTI_TURN_TESTS
                          + HONESTY_TESTS + LONG_TESTS}
CATEGORIES = list(dict.fromkeys(t.category for t in TESTS.values()))
REFERENCES = {**TEXT_REFERENCES, **LANG_REFERENCES, **TOOL_REFERENCES, **DIALOG_REFERENCES, **LONG_REFERENCES}
BROKEN = {**TEXT_BROKEN, **LANG_BROKEN, **TOOL_BROKEN, **DIALOG_BROKEN, **LONG_BROKEN}
COUNT_KEYS = ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "draft_n", "draft_n_accepted")

# Throughput: the same prompt sent by N clients at once; ignore_eos makes every request generate exactly
# THROUGHPUT_TOKENS tokens, so all models and GPUs produce the same amount of work.
THROUGHPUT_PROMPT = ("Explain in detail how a heat pump heats a house in winter: the refrigerant cycle, the role of "
                     "the compressor, why it is more efficient than an electric heater, and what limits it in very "
                     "cold weather.")
THROUGHPUT_TOKENS = 256


# ---------------------------------------------------------------------------------------------------------------------
# Requests

def request_params(args: argparse.Namespace) -> dict:
    """Request fields that are the same for every test (max_tokens, tools and messages come per test)."""
    params = {"temperature": 0, "seed": args.seed, "cache_prompt": False, "stream": True}
    if args.reasoning == "off":
        params["chat_template_kwargs"] = {"enable_thinking": False}
    return params


def test_fields(test: Test) -> dict:
    """Request fields of one test besides messages and request_params()."""
    return {"max_tokens": test.max_tokens, **({"tools": test.tools, "parallel_tool_calls": True} if test.tools else {})}


def request_body(test: Test, params: dict, messages: list[dict]) -> dict:
    return {"messages": messages, **test_fields(test), **params}


def combine(turns: list[dict]) -> dict:
    """Result fields from the turns of one test: last answer, summed timings, first-token times, time window."""
    last = turns[-1] if turns else {"content": "", "reasoning_content": None, "finish_reason": None, "md5": None}
    timings = {k: sum(t["timings"].get(k) or 0 for t in turns) for k in COUNT_KEYS}
    timings["prompt_per_second"] = timings["prompt_n"] / timings["prompt_ms"] * 1000 if timings["prompt_ms"] else None
    timings["predicted_per_second"] = (timings["predicted_n"] / timings["predicted_ms"] * 1000
                                       if timings["predicted_ms"] else None)
    timings["draft_acceptance"] = timings["draft_n_accepted"] / timings["draft_n"] if timings["draft_n"] else None
    return {"turns": turns, "raw_output": last["content"], "reasoning_content": last["reasoning_content"],
            "finish_reason": last["finish_reason"], "md5": last["md5"],
            "wall_s": round(sum(t["time_s"]["total"] for t in turns), 3),
            "ttft_s": turns[0]["time_s"]["ttft"] if turns else None,
            "ttft_reasoning_s": turns[0]["time_s"]["ttft_reasoning"] if turns else None,
            "timings": timings, "window": [turns[0]["window"][0], turns[-1]["window"][1]] if turns else None}


def run_test(url: str, test: Test, rep: int, params: dict, n_ctx: int | None, timeout: float) -> dict:
    """Send the prompt (and the follow-up of a two-step test); long-context tests that do not fit are skipped."""
    result = {"id": test.id, "category": test.category, "kind": test.kind, "rep": rep, "prompt": test.prompt,
              "max_tokens": test.max_tokens, "request": test_fields(test)}
    needed = int(len(test.prompt) / CHARS_PER_TOKEN) + test.max_tokens
    if test.skip_if_no_context and n_ctx and needed > n_ctx:
        return {**result, "skipped": f"needs about {needed} tokens, server context per slot is {n_ctx}"}
    messages = [{"role": "user", "content": test.prompt}]
    turns, error = [], None
    try:
        while True:
            turns.append(client.chat(url, request_body(test, params, messages), timeout))
            more = test.follow_up(turns[0]) if test.follow_up and len(turns) == 1 else None
            if not more:
                break
            messages += more
    except client.RequestError as e:
        if test.skip_if_no_context:
            return {**result, "skipped": str(e)}
        error = str(e)
    return {**result, **combine(turns), "error": error}


def throughput(url: str, levels: list[int], slots: int | None, params: dict, timeout: float) -> list[dict]:
    """N identical requests at once per level; aggregate = all generated tokens / wall time of the level."""
    out = []
    body = {"messages": [{"role": "user", "content": THROUGHPUT_PROMPT}], "max_tokens": THROUGHPUT_TOKENS,
            "ignore_eos": True, **params}
    for n in levels:
        if slots is not None and n > slots:
            out.append({"concurrency": n, "skipped": f"server has {slots} slots"})
            continue
        print(f"throughput: {n} concurrent requests", file=sys.stderr)
        barrier, turns = threading.Barrier(n), [None] * n

        def worker(i: int) -> None:
            barrier.wait()
            try:
                turns[i] = client.chat(url, body, timeout)
            except client.RequestError as e:
                errors.append(str(e))

        errors: list[str] = []

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            out.append({"concurrency": n, "skipped": errors[0]})
            continue
        start, end = min(t["window"][0] for t in turns), max(t["window"][1] for t in turns)
        generated = sum(t["timings"]["predicted_n"] or 0 for t in turns)
        out.append({"concurrency": n, "generated_tokens": generated, "wall_s": round(end - start, 3),
                    "aggregate_tps": round(generated / (end - start), 2), "window": [start, end],
                    "requests": [{"decode_tps": t["timings"]["predicted_per_second"],
                                  "prefill_tps": t["timings"]["prompt_per_second"], "ttft_s": t["time_s"]["ttft"],
                                  "generated_tokens": t["timings"]["predicted_n"]} for t in turns]})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Checks and report

def evaluate_result(result: dict, run_dir: Path) -> None:
    """(Re)compute cleaned output, checks, score and artifacts of one result from its stored turns."""
    if result.get("skipped"):
        return
    test = TESTS[result["id"]]
    turns = result.get("turns") or as_turns(result["raw_output"])   # schema 1 reports have no turns
    cleaned, format_ok, format_detail = clean_output(result["raw_output"], test.kind)
    c = Checks()
    if result.get("error"):
        c.add("request_ok", False, result["error"])
    c.add("output_complete", result.get("finish_reason") != "length", f"finish_reason {result.get('finish_reason')}")
    if format_ok is not None:
        c.add("format_no_markdown", format_ok, format_detail)
    stem = run_dir / "artifacts" / f"{test.id}-r{result['rep']}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".png").unlink(missing_ok=True)  # a recheck must not show the screenshot of an earlier check
    artifacts = {}
    if test.kind == "html":
        stem.with_suffix(".html").write_text(cleaned, encoding="utf-8")
        artifacts["html"] = stem.with_suffix(".html").relative_to(run_dir).as_posix()
    try:
        test.evaluate(cleaned, c, Context(stem, turns))
    except Exception as e:  # noqa: BLE001 - a crash of the checker must not lose the run
        c.add("checker_finished", False, f"{type(e).__name__}: {e}")
    if stem.with_suffix(".png").exists():
        artifacts["screenshot"] = stem.with_suffix(".png").relative_to(run_dir).as_posix()
    result.update(cleaned_output=cleaned, checks=c.results, score=round(score(c.results), 4),
                  passed=all(r["ok"] for r in c.results.values()), artifacts=artifacts)


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def median(values: list[float]) -> float | None:
    values = sorted(v for v in values if v is not None)
    return (values[(len(values) - 1) // 2] + values[len(values) // 2]) / 2 if values else None


def times_s(result: dict) -> dict:
    """Seconds of one test: total as seen by the client, prompt processing and generation as timed by the server, and
    the time to the first answer token and to the first reasoning token."""
    t = result["timings"]
    return {"total": result["wall_s"],
            "prefill": round(t["prompt_ms"] / 1000, 3) if t.get("prompt_ms") is not None else None,
            "decode": round(t["predicted_ms"] / 1000, 3) if t.get("predicted_ms") is not None else None,
            "ttft": result.get("ttft_s"), "ttft_reasoning": result.get("ttft_reasoning_s")}


def sum_times(results: list[dict]) -> dict:
    return {k: round(sum(r["time_s"][k] or 0 for r in results), 3) for k in ("total", "prefill", "decode")}


def speed(results: list[dict]) -> dict:
    def total(key: str) -> float:
        return sum(r["timings"].get(key) or 0 for r in results)

    return {
        "prompt_tokens": total("prompt_n"), "generated_tokens": total("predicted_n"),
        "prefill_tps": round(total("prompt_n") / total("prompt_ms") * 1000, 2) if total("prompt_ms") else None,
        "decode_tps": round(total("predicted_n") / total("predicted_ms") * 1000, 2) if total("predicted_ms") else None,
        "draft_acceptance": round(total("draft_n_accepted") / total("draft_n"), 4) if total("draft_n") else None,
        "ttft_median_s": median([r["time_s"]["ttft"] for r in results]),
    }


def gpu_summary(items: list[dict]) -> dict | None:
    """Run totals of the per-test GPU numbers."""
    stats = [r["gpu"] for r in items if r.get("gpu")]
    if not stats:
        return None
    energy = sum(s["energy_j"] for s in stats)
    tokens = sum(r["timings"]["predicted_n"] or 0 for r in items if r.get("gpu"))
    return {"vram_peak_mib": max(s["vram_peak_mib"] for s in stats), "energy_j": round(energy, 1),
            "power_peak_w": max(s["power_peak_w"] for s in stats),
            "tokens_per_j": round(tokens / energy, 4) if energy else None,
            "j_per_1k_tokens": round(energy / tokens * 1000, 1) if tokens else None}


def summarize(report: dict) -> None:
    """Category scores, overall score, speed numbers, seconds and GPU totals (skipped tests are left out)."""
    done = [r for r in report["results"] if not r.get("skipped")]
    for r in done:
        r["time_s"] = times_s(r)
    categories = {}
    for cat in dict.fromkeys(r["category"] for r in report["results"]):
        rs = [r for r in done if r["category"] == cat]
        skipped = [r["id"] for r in report["results"] if r["category"] == cat and r.get("skipped")]
        categories[cat] = {"score": round(mean([r["score"] for r in rs]), 4) if rs else None, "tests": len(rs),
                           "passed": sum(r["passed"] for r in rs), "skipped": skipped, "time_s": sum_times(rs),
                           "speed": speed(rs), "gpu": gpu_summary(rs)}
    report["categories"] = categories
    report["overall_score"] = round(mean([c["score"] for c in categories.values() if c["score"] is not None]) or 0, 4)
    report["speed"] = speed(done)
    report["time_s"] = sum_times(done)
    report["gpu"] = gpu_summary(done)


def write_report(report: dict, run_dir: Path) -> None:
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (run_dir / "index.html").write_text(report_html.render(report), encoding="utf-8")


def check_report(report: dict, run_dir: Path) -> None:
    for result in report["results"]:
        print(f"check {result['id']} r{result['rep']}", file=sys.stderr)
        evaluate_result(result, run_dir)
    summarize(report)
    write_report(report, run_dir)


def print_table(report: dict) -> None:
    print(f"model {report['model']}  overall {report['overall_score']:.3f}  " +
          "  ".join(f"{k} {v['score']:.3f}" if v["score"] is not None else f"{k} -"
                    for k, v in report["categories"].items()))
    print(f"{'test':20} {'rep':>3} {'score':>6} {'pass':>5} {'prompt':>6} {'prefill':>8} {'decode':>7} {'draft':>6} "
          f"{'ttft':>6} {'seconds':>8}")
    for r in report["results"]:
        if r.get("skipped"):
            print(f"{r['id']:20} {r['rep']:>3} skipped: {r['skipped']}")
            continue
        t, ts = r["timings"], r["time_s"]
        acc = f"{t['draft_acceptance']:.2f}" if t.get("draft_acceptance") is not None else "-"
        ttft = f"{ts['ttft']:.2f}" if ts["ttft"] is not None else "-"
        print(f"{r['id']:20} {r['rep']:>3} {r['score']:>6.3f} {str(r['passed']):>5} {t.get('prompt_n') or 0:>6} "
              f"{t.get('prompt_per_second') or 0:>8.1f} {t.get('predicted_per_second') or 0:>7.1f} {acc:>6} "
              f"{ttft:>6} {ts['total']:>8.1f}")
    print("seconds: " + "  ".join(f"{k} {v['time_s']['total']:.1f}" for k, v in report["categories"].items()) +
          f"  all {report['time_s']['total']:.1f} (prefill {report['time_s']['prefill']:.1f}, "
          f"decode {report['time_s']['decode']:.1f})")
    for level in report.get("throughput") or []:
        print(f"throughput x{level['concurrency']}: " + (f"skipped ({level['skipped']})" if level.get("skipped") else
                                                          f"{level['aggregate_tps']} t/s aggregate"))


# ---------------------------------------------------------------------------------------------------------------------
# Reproduction files

def git_commit() -> str | None:
    """Commit of this script's checkout, with "+dirty" when the app-bench directory has local changes."""
    try:
        commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short=12", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", "."], capture_output=True,
                               text=True).stdout.strip()
        return commit + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def rerun_command(args: argparse.Namespace, test_ids: list[str]) -> list[str]:
    """This run's app-bench arguments with the server URL and output directory as shell variables."""
    cmd = ["--tests", ",".join(test_ids), "--repeat", str(args.repeat), "--seed", str(args.seed),
           "--reasoning", args.reasoning, "--concurrency", args.concurrency]
    cmd += ["--gpu-monitor"] if args.gpu_monitor else []
    cmd += ["--gpus", args.gpus] if args.gpus else []
    for item in args.meta:
        cmd += ["--meta", item]
    return cmd


def write_scripts(report: dict, run_dir: Path, args: argparse.Namespace, test_ids: list[str]) -> None:
    rerun = ("#!/bin/sh\n# Run the same app-bench tests with the same request settings against a running server.\n"
             "# URL: server address, APP_BENCH: path of app-bench.py, OUT: parent directory of the new run.\n"
             'python3 "${APP_BENCH:-scripts/eval/app-bench/app-bench.py}" --url "${URL:-http://127.0.0.1:8080}" '
             '--out "${OUT:-app-bench-runs}" ' + shlex.join(rerun_command(args, test_ids)) + "\n")
    (run_dir / "rerun.sh").write_text(rerun, encoding="utf-8")
    deploy = report["repro"].get("deploy_sh")
    if deploy:
        (run_dir / "deploy.sh").write_text(deploy, encoding="utf-8")


def scrub_meta(value: str) -> str:
    """Absolute paths in --meta values become their file name."""
    return Path(value).name if value.startswith("/") else value


# ---------------------------------------------------------------------------------------------------------------------
# Run

def select_tests(spec: str | None) -> list[Test]:
    """Test ids or category names; "none" runs only the throughput measurement."""
    if not spec:
        return list(TESTS.values())
    if spec == "none":
        return []
    wanted = spec.split(",")
    unknown = [w for w in wanted if w not in TESTS and w not in CATEGORIES]
    if unknown:
        sys.exit(f"unknown test ids or categories: {', '.join(unknown)} (see --list)")
    return [t for t in TESTS.values() if t.id in wanted or t.category in wanted]


def run(args: argparse.Namespace) -> None:
    url = args.url.rstrip("/")
    tests = select_tests(args.tests)
    if not client.wait_healthy(url, args.wait):
        sys.exit(f"server not healthy after {args.wait:.0f} s")
    launch = json.loads(Path(args.launch).read_text(encoding="utf-8")) if args.launch else {}
    info = {**client.server_info(url), "load_s": launch.get("load_s")}
    stamp = datetime.datetime.now(datetime.timezone.utc)
    run_id = stamp.strftime("%Y%m%d-%H%M%S") + "-" + re.sub(r"[^A-Za-z0-9._-]+", "_", info.get("model", "model"))
    run_dir = Path(args.out) / run_id
    run_dir.mkdir(parents=True)
    params = request_params(args)
    monitor = gpu.Monitor(args.gpus) if args.gpu_monitor and gpu.available() else None
    report = {"schema_version": SCHEMA_VERSION, "run_id": run_id, "timestamp": stamp.isoformat(timespec="seconds"),
              "model": info.get("model"), "meta": dict(item.split("=", 1) for item in args.meta), "server": info,
              "hardware": gpu.hardware(args.gpus),
              "memory": serverlog.parse_file(launch["server_log"]) if launch.get("server_log") else None,
              "settings": {"temperature": 0, "seed": args.seed, "cache_prompt": False, "reasoning": args.reasoning,
                           "repeat": args.repeat},
              "repro": {**launch.get("repro", {}), "app_bench_commit": git_commit(), "request_params": params,
                        "max_tokens": {t.id: t.max_tokens for t in tests},
                        "throughput_request": {"max_tokens": THROUGHPUT_TOKENS, "ignore_eos": True},
                        "server_sampling_defaults": info.get("sampling")},
              "gpu_idle": monitor.idle() if monitor else None, "results": []}
    report["meta"] = {k: scrub_meta(v) for k, v in report["meta"].items()}
    if report["memory"] is not None:
        report["memory"]["gguf_file_bytes"] = (launch["repro"].get("gguf") or {}).get("size")
    for rep in range(1, args.repeat + 1):
        for test in tests:
            print(f"generate {test.id} r{rep} (max {test.max_tokens} tokens)", file=sys.stderr)
            result = run_test(url, test, rep, params, info.get("n_ctx"), args.timeout)
            if result.get("skipped"):
                print(f"  skipped: {result['skipped']}", file=sys.stderr)
            else:
                t = result["timings"]
                print(f"  {t['predicted_n']} tokens, prefill {t['prompt_per_second'] or 0:.1f} t/s, decode "
                      f"{t['predicted_per_second'] or 0:.1f} t/s, {result['finish_reason']}", file=sys.stderr)
            report["results"].append(result)
            # keep what is generated so far, so an interrupted run can still be checked with --recheck
            (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    levels = [int(n) for n in args.concurrency.split(",") if n.strip() and int(n) > 0]
    report["throughput"] = throughput(url, levels, info.get("total_slots"), params, args.timeout)
    if monitor:
        monitor.stop()
        for item in report["results"] + report["throughput"]:
            if item.get("window"):
                tokens = item.get("generated_tokens", (item.get("timings") or {}).get("predicted_n"))
                item["gpu"] = gpu.efficiency(monitor.window(*item["window"]), tokens)
    write_scripts(report, run_dir, args, [t.id for t in tests])
    check_report(report, run_dir)
    print_table(report)
    print(f"report: {run_dir / 'report.json'}")


def self_test() -> None:
    """Language detector samples, server log samples, then every test against its right and its wrong answer."""
    failures = langid.self_test() + serverlog.self_test(HERE / "testdata")
    run_dir = Path(tempfile.mkdtemp(prefix="app-bench-self-test-"))
    for test in TESTS.values():
        if test.kind == "html":
            good = (HERE / "reference" / f"{test.id}.html").read_text(encoding="utf-8")
            old, new = APP_BROKEN[test.id]
            if old not in good:
                failures.append(f"{test.id}: broken variant does not apply")
            bad = good.replace(old, new)
        else:
            good, bad = REFERENCES[test.id], BROKEN[test.id]
        for label, answer in (("reference", good), ("broken", bad)):
            turns = as_turns(answer)
            result = {"id": test.id, "rep": 1, "turns": turns, "raw_output": turns[-1]["content"],
                      "finish_reason": turns[-1]["finish_reason"]}
            evaluate_result(result, run_dir / label)
            failed = {k: v["detail"] for k, v in result["checks"].items() if not v["ok"]}
            if label == "reference" and failed:
                failures += [f"{test.id}: reference fails {k}: {d}" for k, d in failed.items()]
            if label == "broken" and not failed:
                failures.append(f"{test.id}: broken answer passes every check")
            if label == "broken":
                print(f"{test.id:20} {len(result['checks']):>2} checks, broken answer fails {sorted(failed)}")
    print("\n".join(failures) if failures else "self-test passed")
    sys.exit(1 if failures else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--out", default="app-bench-runs", help="parent directory of the run directories")
    ap.add_argument("--tests", help="comma-separated test ids or category names (default: all, see --list)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reasoning", choices=("off", "on"), default="off",
                    help="off sends chat_template_kwargs enable_thinking=false")
    ap.add_argument("--concurrency", default="1,2,4", help="throughput levels; empty to skip the measurement")
    ap.add_argument("--gpu-monitor", action="store_true", help="sample nvidia-smi (on the machine of the server)")
    ap.add_argument("--gpus", help="GPU indices for nvidia-smi -i, e.g. 0,1 (default: all)")
    ap.add_argument("--meta", action="append", default=[], metavar="KEY=VALUE", help="stored in report meta")
    ap.add_argument("--launch", metavar="JSON", help="server launch record written by run-models.py")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds per request")
    ap.add_argument("--wait", type=float, default=600, help="seconds to wait for /health before giving up")
    ap.add_argument("--recheck", metavar="REPORT", help="check a saved report.json again, without the server")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for t in TESTS.values():
            print(f"{t.id:20} {t.category:12} {t.kind:5} max_tokens {t.max_tokens}")
    elif args.self_test:
        self_test()
    elif args.recheck:
        path = Path(args.recheck)
        report = json.loads(path.read_text(encoding="utf-8"))
        check_report(report, path.parent)
        print_table(report)
    else:
        bad_meta = [m for m in args.meta if "=" not in m]
        if bad_meta:
            sys.exit(f"--meta needs KEY=VALUE: {bad_meta}")
        run(args)


if __name__ == "__main__":
    main()
