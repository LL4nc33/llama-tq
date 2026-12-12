#!/usr/bin/env python3
"""Run app-bench.py for a list of models: start llama-server per model and column, benchmark, stop, next.

  python3 run-models.py --models models.json --server build/bin/llama-server --model-dir models --out runs \\
      --gpu-label "RTX 4090" [--bin-label fork|upstream] [--columns base,mtp,kv,parallel] [--only id,id] \\
      [--tests ids] [--hf-map models-hf.json] [--port 8899]

models.json: {"ctx": 40960, "kv_variants": [["f16", "f16"], ["q8_0", "q8_0"], ...], "models": [
  {"id", "file", "gpus": "0,1", "split": [...], "extra": [...], "upstream": true, "kv_sweep": true,
   "mtp": [...], "mtp_file": "...", "mtp_env": {...}, "min_vram_gb": 48, "ctx": 16384, "note": "..."}, ...]}
("ctx" in a model entry overrides the top-level ctx for that model.)

Columns (each run is its own report; meta "column" and "kv" tell them apart):
  base      llama-server -m FILE -ngl 99 -fa on -c CTX -np 1 -ctk f16 -ctv f16 --jinja --reasoning off + split +
            extra, CUDA_VISIBLE_DEVICES=gpus; every test.
  mtp       models with "mtp": base + mtp args, env + mtp_env, mtp_file instead of file when set (a relative -md path
            is taken from --model-dir); every test. Fork binary only.
  kv        models with "kv_sweep": base with each kv_variants pair (except f16/f16, which is the base column) as
            -ctk/-ctv; only the KV_TESTS categories. Pairs with TurboQuant types need the fork binary.
  parallel  base with -np PARALLEL_SLOTS; only the throughput measurement (1, 2 and 4 concurrent requests; the base
            column has one slot, so it measures 1 only).
On a machine whose largest GPU has at least ONE_GPU_MIN_GIB, a model whose files take at most ONE_GPU_FIT of that
GPU runs on that GPU alone without its "split" placement (meta "placement"). Models with "upstream": false are
skipped with --bin-label upstream, models with "min_vram_gb" above the total GPU memory are skipped; both write a
skip record (OUT/<run>/skipped/report.json) that aggregate.py lists. A server that does not start writes a record with
"failed".

Each run writes OUT/<id>-<column>[-<kv>]/<run id>/ (report.json, index.html, deploy.sh, rerun.sh, artifacts) plus
server.log and launch.json. The deploy command uses --hf-repo/--hf-file (and --mmproj-url) when --hf-map knows the file
(a list of {local, hf_repo, hf_file, size, sha256}; "<name>-mtp.gguf" falls back to "<name>.gguf" with a note),
otherwise "$MODEL_DIR/<file>". The sha256 of a local file is taken from the map or computed once and cached as
<file>.sha256 (or below OUT when the model directory is read-only). Only the server started here is stopped; then the
script waits until GPU memory is back at its level before the start (within VRAM_SLACK_MIB).
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import client
import gpu
import report_html
import serverlog

HERE = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PUBLISHED_PORT = "8080"
ENV_PREFIXES = ("CUDA_VISIBLE_DEVICES", "LLAMA_", "GGML_")
BASE_KV = ["f16", "f16"]
KV_TESTS = "long_context,text"          # the kv column also measures throughput
PARALLEL_SLOTS = 4
ONE_GPU_MIN_GIB = 24
ONE_GPU_FIT = 0.8
VRAM_SLACK_MIB = 300
VRAM_WAIT_S = 120
STOP_WAIT_S = 30
MODEL_DIR = "$MODEL_DIR"
COLUMNS = ("base", "mtp", "kv", "parallel")


# ---------------------------------------------------------------------------------------------------------------------
# Files, sources and the published command

def sha256(path: Path, cache_dir: Path) -> str:
    """sha256 of a file, cached next to it (or in cache_dir when that is not writable)."""
    caches = (path.with_name(path.name + ".sha256"), cache_dir / (path.name + ".sha256"))
    for cache in caches:
        if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
            return cache.read_text().split()[0]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    for cache in caches:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(f"{h.hexdigest()}  {path.name}\n")
            break
        except OSError:
            continue
    return h.hexdigest()


def hf_source(name: str, hf_map: dict) -> dict | None:
    """{"repo", "file", "sha256"[, "note"]} of a local file name; "<name>-mtp.gguf" falls back to "<name>.gguf"."""
    base = name.replace("-mtp.gguf", ".gguf")
    for key, note in ((name, None), (base, "MTP head grafted locally; the published file has none")):
        if key in hf_map:
            src = hf_map[key]
            return {"repo": src["hf_repo"], "file": src["hf_file"], "sha256": src.get("sha256"),
                    **({"note": note} if note and key != name else {})}
    return None


def placeholder(arg: str, model_dir: Path) -> str:
    """Paths in the model directory (or any absolute path) become $MODEL_DIR/<file name>."""
    if arg.startswith("/") or (model_dir / arg).is_file():
        return f"{MODEL_DIR}/{Path(arg).name}"
    return arg


def quote(arg: str) -> str:
    """Shell quoting that keeps $MODEL_DIR expandable."""
    return f'"{arg}"' if arg.startswith(MODEL_DIR) else shlex.quote(arg)


def command(env: dict, argv: list[str]) -> tuple[str, str]:
    """(one line, multi-line with one flag and its values per line) of VAR=value ... llama-server argv."""
    head = [f"{k}={quote(v)}" for k, v in env.items()] + ["llama-server"]
    groups: list[list[str]] = [head]
    for arg in argv:
        if arg.startswith("-") and not re.fullmatch(r"-\d.*", arg):
            groups.append([])
        groups[-1].append(quote(arg))
    return " ".join(head + [quote(a) for a in argv]), " \\\n  ".join(" ".join(g) for g in groups)


FILE_FLAGS = {"-m": "model", "--model": "model", "-mm": "mmproj", "--mmproj": "mmproj", "-md": "draft",
              "--model-draft": "draft"}


def published_argv(local_argv: list[str], model_dir: Path, hf_map: dict) -> tuple[list[str], dict]:
    """The argv for the website: -m FILE becomes --hf-repo/--hf-file and --mmproj FILE --mmproj-url when the source is
    known; a draft model (-md) keeps $MODEL_DIR (llama-server has no --hf-file for it). Returns (argv, sources)."""
    argv, sources, flag = [], {}, None
    for arg in local_argv:
        if flag is None and arg in FILE_FLAGS:
            flag = arg
            continue
        if flag is None:
            argv.append(placeholder(arg, model_dir))
            continue
        kind, src = FILE_FLAGS[flag], hf_source(Path(arg).name, hf_map)
        if src:
            sources[kind] = src
        if src and kind == "model":
            argv += ["--hf-repo", src["repo"], "--hf-file", src["file"]]
        elif src and kind == "mmproj":
            argv += ["--mmproj-url", f"https://huggingface.co/{src['repo']}/resolve/main/{src['file']}"]
        else:
            argv += [flag, placeholder(arg, model_dir)]
        flag = None
    return argv, sources


def repro_record(run: dict, args, hf_map: dict, version: tuple[str, str | None]) -> dict:
    """Server side of the report's repro block, and the text of deploy.sh."""
    model_dir, gguf = Path(args.model_dir), run["gguf"]
    env = {k: placeholder(v, model_dir) for k, v in run["env"].items()}
    argv, sources = published_argv(run["argv"] + ["--host", HOST, "--port", PUBLISHED_PORT], model_dir, hf_map)
    oneline, multi_line = command(env, argv)
    version_comment = f"llama-server {version[0]}"
    main = sources.get("model")
    mapped_sha = (hf_map.get(gguf.name) or {}).get("sha256")
    sha = mapped_sha or sha256(gguf, Path(args.out) / "sha256-cache")
    source = f"{main['repo']}/{main['file']}" if main else "local file only"
    note = run["note"] or (main or {}).get("note")
    deploy = "\n".join([
        "#!/bin/sh", f"# Start llama-server as benchmarked: {run['name']} ({args.bin_label} build).",
        f"# {version_comment}", f"# model: {gguf.name}, sha256 {sha}, source {source}",
        *([f"# note: {note}"] if note else []),
        f"# {MODEL_DIR}: directory with the local files that have no Hugging Face source.",
        multi_line, "", "# the same command on one line:", f"# {oneline}", ""])
    return {"argv": argv, "argv_local": [placeholder(a, model_dir) for a in run["argv"]], "cmd_oneline": oneline,
            "cmd_pretty": multi_line, "env": env, "server_version": version[0], "server_commit": version[1],
            "binary": args.bin_label, "version_comment": version_comment,
            "gguf": {"name": gguf.name, "size": gguf.stat().st_size, "sha256": sha}, "hf": main,
            "sources": sources, "note": note, "deploy_sh": deploy}


# ---------------------------------------------------------------------------------------------------------------------
# Runs of one model

def model_files(path: Path) -> list[Path]:
    """The file, or all parts of a split GGUF (name-00001-of-00003.gguf)."""
    m = re.search(r"-00001-of-(\d{5})\.gguf$", path.name)
    if not m:
        return [path] if path.exists() else []
    return sorted(path.parent.glob(path.name.replace("-00001-of-", "-*-of-")))


def runs_of(model: dict, cfg: dict, args, hardware: dict) -> list[dict]:
    """Every (column, KV pair) run of a model: name, argv without host/port, env, tests, or a skip reason."""
    model_dir = Path(args.model_dir)
    gpus = [g["memory_total_mib"] / 1024 for g in hardware["gpus"]]
    size_gib = sum(f.stat().st_size for f in model_files(model_dir / model["file"])) / 1024 ** 3
    one_gpu = bool(gpus) and max(gpus) >= ONE_GPU_MIN_GIB and size_gib <= ONE_GPU_FIT * max(gpus)
    placement = [] if one_gpu else model.get("split", [])
    env = {"CUDA_VISIBLE_DEVICES": str(gpus.index(max(gpus))) if one_gpu else model["gpus"]}

    def run(column: str, kv: list[str], extra_args=(), extra_env=None, file=None, tests=None, concurrency=None,
            slots=1) -> dict:
        name = f"{model['id']}-{column}" + (f"-{kv[0]}-{kv[1]}" if column == "kv" else "")
        gguf = model_dir / (file or model["file"])
        argv = ["-m", str(gguf), "-ngl", "99", "-fa", "on", "-c", str(model.get("ctx", cfg["ctx"])), "-np", str(slots),
                "-ctk", kv[0], "-ctv", kv[1], "--jinja", "--reasoning", "off", *placement, *model.get("extra", []),
                *extra_args]
        return {"name": name, "column": column, "kv": f"{kv[0]}/{kv[1]}", "gguf": gguf, "argv": argv,
                "note": model.get("note"),
                "env": {**env, **(extra_env or {})}, "tests": tests, "concurrency": concurrency,
                "placement": "one GPU (fits)" if one_gpu else "as listed"}

    out = []
    if "base" in args.columns:
        out.append(run("base", BASE_KV, concurrency="1"))
    if "mtp" in args.columns and model.get("mtp"):
        mtp = [str(model_dir / a) if prev == "-md" and not a.startswith("/") else a
               for prev, a in zip([None] + model["mtp"], model["mtp"])]
        if one_gpu and "-sm" in mtp:   # a split mode only applies to several GPUs
            i = mtp.index("-sm"); del mtp[i:i + 2]
        out.append(run("mtp", BASE_KV, mtp, model.get("mtp_env"), model.get("mtp_file"), concurrency="1"))
    if "kv" in args.columns and model.get("kv_sweep"):
        out += [run("kv", kv, tests=KV_TESTS, concurrency="1") for kv in cfg["kv_variants"] if kv != BASE_KV]
    if "parallel" in args.columns:
        out.append(run("parallel", BASE_KV, tests="none", slots=PARALLEL_SLOTS,
                       concurrency=",".join(str(n) for n in (1, 2, PARALLEL_SLOTS))))
    total_gib = sum(gpus)
    for r in out:
        if args.bin_label == "upstream" and not model.get("upstream", True):
            r["skip"] = "not supported upstream"
        elif args.bin_label == "upstream" and re.search(r"\b[kv]tq", r["kv"]):
            r["skip"] = "fork feature (TurboQuant KV type)"   # upstream has draft-mtp and -sm tensor: MTP column runs
        elif model.get("min_vram_gb") and total_gib < model["min_vram_gb"]:
            r["skip"] = f"needs {model['min_vram_gb']} GB GPU memory, this machine has {total_gib:.0f} GB"
    return out


def vram_used() -> list[float]:
    if not gpu.available():
        return []
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [float(x) for x in out.split()]


def wait_vram_free(baseline: list[float]) -> None:
    deadline = time.time() + VRAM_WAIT_S
    while time.time() < deadline:
        if all(n <= b + VRAM_SLACK_MIB for n, b in zip(vram_used(), baseline)):
            return
        time.sleep(2)
    print(f"warning: GPU memory {vram_used()} MiB still above {baseline} MiB", file=sys.stderr)


# flags whose spelling differs between builds: used only when the binary rejects the first form and knows the second
FLAG_ALIASES = {"--draft-max": ["--spec-draft-n-max"], "--no-mmap": ["-lm", "none"]}


def server_flags(server: str) -> str:
    """llama-server --help text (empty when the binary cannot run here, e.g. a dry run without CUDA)."""
    try:
        proc = subprocess.run([server, "--help"], capture_output=True, text=True, timeout=60)
        return proc.stdout + proc.stderr
    except OSError:
        return ""


def adapt_flags(argv: list[str], help_text: str) -> list[str]:
    """Replace flags this build does not accept by their alias (see FLAG_ALIASES)."""
    def known(flag: str) -> bool:   # listed in the flag column of a help line that does not mark it as removed
        lines = [x for x in help_text.splitlines()
                 if x.startswith("-") and flag in re.split(r"[ ,]+", re.split(r"\s{2,}", x)[0])]
        return bool(lines) and not any("has been removed" in x for x in lines)
    if not help_text:
        return argv
    out = []
    for a in argv:
        alias = FLAG_ALIASES.get(a)
        out += alias if alias and not known(a) and known(alias[0]) else [a]
    return out


def server_version(server: str) -> tuple[str, str | None]:
    """(first version line, commit) from llama-server --version."""
    try:
        proc = subprocess.run([server, "--version"], capture_output=True, text=True, timeout=60)
        text = proc.stdout + proc.stderr
    except OSError as e:
        text = f"unknown ({e})"
    line = next((x.strip() for x in text.splitlines() if "version" in x), text.strip()[:200])
    m = re.search(r"\(([0-9a-f]{7,})\)", text)
    return line, m.group(1) if m else None


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def meta_of(model: dict, run: dict, args, version) -> dict:
    return {"model_id": model["id"], "model_file": run["gguf"].name, "gpu": args.gpu_label, "bin": args.bin_label,
            "build": version[1], "column": run["column"], "kv": run["kv"],
            "ctx": run["argv"][run["argv"].index("-c") + 1], "placement": run["placement"]}


def write_record(out: Path, meta: dict, key: str, reason: str) -> None:
    """A report.json without results for a run that was skipped or failed (aggregate.py lists it)."""
    path = out / "skipped" / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 2, "run_id": out.name, "model": meta["model_file"], "meta": meta,
                                key: reason}, indent=1), encoding="utf-8")


def bench(model: dict, run: dict, args, hf_map: dict, version) -> None:
    out = Path(args.out) / run["name"]
    out.mkdir(parents=True, exist_ok=True)
    meta = meta_of(model, run, args, version)
    if run.get("skip"):
        print(f"== {run['name']}: skipped ({run['skip']})", file=sys.stderr)
        write_record(out, meta, "skipped", run["skip"])
        return
    url = f"http://{HOST}:{args.port}"
    if client.is_healthy(url):
        sys.exit(f"another server already answers on port {args.port}; not starting {run['name']}")
    baseline = vram_used()
    log_path = out / "server.log"
    print(f"== {run['name']}: starting llama-server", file=sys.stderr)
    with open(log_path, "w") as log:
        start = time.time()
        proc = subprocess.Popen([args.server, *run["argv"], "--host", HOST, "--port", str(args.port)], stdout=log,
                                stderr=subprocess.STDOUT, env={**os.environ, **run["env"]}, start_new_session=True)
    try:
        while not client.is_healthy(url):
            if proc.poll() is not None or time.time() - start > args.load_timeout:
                print(f"== {run['name']}: server did not start (see {log_path})", file=sys.stderr)
                write_record(out, meta, "failed", f"server did not start (exit code {proc.poll()})")
                return
            time.sleep(1)
        launch = {"load_s": round(time.time() - start, 2), "server_log": str(log_path),
                  "repro": repro_record(run, args, hf_map, version)}
        (out / "launch.json").write_text(json.dumps(launch, indent=1), encoding="utf-8")
        tests = args.tests or run["tests"]
        cmd = [sys.executable, str(HERE / "app-bench.py"), "--url", url, "--out", str(out), "--launch",
               str(out / "launch.json"), "--concurrency", run["concurrency"],
               *(["--tests", tests] if tests else []), *(["--gpu-monitor", "--gpus", run["env"]["CUDA_VISIBLE_DEVICES"]] if gpu.available() else []),
               *[x for k, v in meta.items() if v is not None for x in ("--meta", f"{k}={v}")]]
        subprocess.run(cmd, check=False)
    finally:
        stop(proc)
    add_memory_table(out, log_path)
    wait_vram_free(baseline)


def add_memory_table(out: Path, log_path: Path) -> None:
    """Add the memory table that llama-server prints when it stops."""
    reports = sorted(p for p in out.glob("*/report.json") if p.parent.name != "skipped")
    if not reports:
        return
    report = json.loads(reports[-1].read_text(encoding="utf-8"))
    if report.get("memory") is not None:
        report["memory"]["breakdown"] = serverlog.parse_file(log_path)["breakdown"]
        reports[-1].write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        (reports[-1].parent / "index.html").write_text(report_html.render(report), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="models JSON (see above)")
    ap.add_argument("--server", required=True, help="llama-server binary")
    ap.add_argument("--model-dir", required=True, help="directory of the GGUF files")
    ap.add_argument("--out", default="app-bench-runs")
    ap.add_argument("--gpu-label", required=True, help="stored as meta gpu, e.g. '2x RTX 2060'")
    ap.add_argument("--bin-label", default="fork", choices=("fork", "upstream"))
    ap.add_argument("--columns", default=",".join(COLUMNS), help=f"subset of {','.join(COLUMNS)}")
    ap.add_argument("--only", help="comma-separated model ids")
    ap.add_argument("--tests", help="app-bench --tests for every run (default: all, kv column: " + KV_TESTS + ")")
    ap.add_argument("--hf-map", help="JSON list of {local, hf_repo, hf_file, size, sha256}")
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--load-timeout", type=float, default=1800, help="seconds until the server must be healthy")
    ap.add_argument("--server-version", help="version text to record when the binary reports none (local builds)")
    ap.add_argument("--dry-run", action="store_true", help="print the runs and their commands, start nothing")
    args = ap.parse_args()
    args.columns = args.columns.split(",")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so that the running server is stopped in "finally"
    cfg = json.loads(Path(args.models).read_text(encoding="utf-8"))
    hf_map = {x["local"]: x for x in json.loads(Path(args.hf_map).read_text())} if args.hf_map else {}
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"   # CUDA device ids = nvidia-smi indices (placement, GPU monitor)
    version, hardware, help_text = server_version(args.server), gpu.hardware(), server_flags(args.server)
    if args.server_version:
        version = (args.server_version, version[1])
    only = set(args.only.split(",")) if args.only else None
    for model in cfg["models"]:
        if only is None or model["id"] in only:
            for run in runs_of(model, cfg, args, hardware):
                run["argv"] = adapt_flags(run["argv"], help_text)
                if args.dry_run:
                    argv, _ = published_argv(run["argv"], Path(args.model_dir), hf_map)
                    print(f"{run['name']}: " + (f"skipped ({run['skip']})" if run.get("skip") else
                                                command(run["env"], argv)[0] + f"  [tests {run['tests'] or 'all'}]"))
                else:
                    bench(model, run, args, hf_map, version)


if __name__ == "__main__":
    main()
