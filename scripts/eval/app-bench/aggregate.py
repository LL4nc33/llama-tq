#!/usr/bin/env python3
"""Flatten app-bench reports into one matrix.json for a website: one record per run (model x GPU x column x KV).

  python3 aggregate.py runs/*/*/report.json -o matrix.json

A record holds the meta of the run (model, quant, GPU, binary, column, KV pair), scores, passed and skipped tests and
seconds per category, speed (median time to first token, prefill and decode t/s, draft acceptance, long-context speed
per test), throughput per concurrency level, GPU numbers (peak memory, energy, tokens per joule), load time, the memory
split from the server log, hardware, the deploy command and the paths of the report and its artifacts relative to the
matrix file. Runs that were skipped or failed (records written by run-models.py) keep only meta and the reason.
"""
import argparse
import json
import os
from pathlib import Path


def relative(path: Path, base: Path) -> str:
    return Path(os.path.relpath(path, base)).as_posix()


def record(report: dict, path: Path, base: Path) -> dict:
    meta = report.get("meta") or {}
    rec = {"run_id": report.get("run_id"), "model": report.get("model"), "model_id": meta.get("model_id"),
           "quant": meta.get("quant"), "gpu": meta.get("gpu"), "bin": meta.get("bin"), "column": meta.get("column"),
           "kv": meta.get("kv"), "meta": meta, "report": relative(path, base)}
    for status in ("skipped", "failed"):
        if report.get(status):
            return {**rec, status: report[status]}
    cats = report["categories"]
    memory, repro, server = report.get("memory") or {}, report.get("repro") or {}, report.get("server") or {}
    results = [r for r in report["results"] if not r.get("skipped")]
    return {
        **rec, "timestamp": report.get("timestamp"), "overall_score": report.get("overall_score"),
        "scores": {k: v["score"] for k, v in cats.items()},
        "passed": {k: f"{v['passed']}/{v['tests']}" for k, v in cats.items()},
        "skipped_tests": {k: v.get("skipped") for k, v in cats.items() if v.get("skipped")},
        "seconds": {k: v["time_s"]["total"] for k, v in cats.items()},
        "seconds_total": report["time_s"]["total"],
        "ttft_median_s": report["speed"].get("ttft_median_s"), "prefill_tps": report["speed"]["prefill_tps"],
        "decode_tps": report["speed"]["decode_tps"], "draft_acceptance": report["speed"]["draft_acceptance"],
        "long_context": {r["id"]: {"prompt_tokens": r["timings"]["prompt_n"],
                                   "prefill_tps": r["timings"]["prompt_per_second"],
                                   "decode_tps": r["timings"]["predicted_per_second"], "passed": r["passed"]}
                         for r in results if r["category"] == "long_context"},
        "throughput": {str(t["concurrency"]): t.get("aggregate_tps") for t in report.get("throughput") or []
                       if not t.get("skipped")},
        "gpu": report.get("gpu"), "gpu_idle_vram_mib": (report.get("gpu_idle") or {}).get("vram_peak_mib"),
        "load_s": server.get("load_s"),
        "memory": {k: memory.get(k) for k in ("weights_mib", "kv_mib", "kv_type_k", "kv_type_v", "n_ctx",
                                              "kv_mib_per_1k_tokens", "compute_mib", "gguf_file_bytes")},
        "hardware": report.get("hardware"),
        "repro": {k: repro.get(k) for k in ("cmd_oneline", "gguf", "hf", "server_version", "server_commit",
                                            "app_bench_commit")},
        "artifacts": [relative(path.parent / p, base) for r in results for p in (r.get("artifacts") or {}).values()],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports", nargs="+")
    ap.add_argument("-o", "--output", default="matrix.json")
    args = ap.parse_args()
    base = Path(args.output).resolve().parent
    rows = []
    for name in args.reports:
        path = Path(name).resolve()
        report = json.loads(path.read_text(encoding="utf-8"))
        if "categories" not in report and not (report.get("skipped") or report.get("failed")):
            print(f"incomplete (run still going or aborted), left out: {name}")
            continue
        rows.append(record(report, path, base))
    rows.sort(key=lambda r: (str(r["model_id"] or r["model"]), str(r["gpu"]), str(r["column"]), str(r["kv"])))
    Path(args.output).write_text(json.dumps({"schema_version": 2, "runs": rows}, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    print(f"{len(rows)} runs -> {args.output}")


if __name__ == "__main__":
    main()
