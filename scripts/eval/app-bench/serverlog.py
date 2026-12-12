"""Memory use of a llama-server start, read from its log (stdlib only).

Startup part (until "server is listening"): model weight buffers per device ("model buffer size"), then one block per
llama_context. The first context is the model's: its KV buffers ("KV buffer size", all caches of an iSWA model),
recurrent state ("RS buffer size", hybrid models), the K/V types and cells ("llama_kv_cache: size = ...") and the
first compute buffer per device ("compute buffer size"). Later contexts (MTP or draft model) and model buffers loaded
after the first context are summed as other_mib. The "llama_memory_breakdown_print" table is printed when the server
stops; it is parsed from anywhere in the log. Missing lines give null.
"""
import re
from pathlib import Path

STARTUP_END = re.compile(r"server is listening|all slots are idle")
CONTEXT_START = re.compile(r"llama_context: n_ctx\s+=\s*(\d+)")
BUFFER = re.compile(r"(\S+) (model|KV|RS|compute) buffer size =\s*([\d.]+) MiB")
KV_SIZE = re.compile(r"llama_kv_cache: size =\s*([\d.]+) MiB \(\s*(\d+) cells.*K \((\w+)\):\s*[\d.]+ MiB, "
                     r"V \((\w+)\):")
BREAKDOWN = re.compile(r"llama_memory_breakdown_print: \|\s+- (.+?)\s+\|([\d\s=+()]+)\|")
GPU_COLUMNS = ("total", "free", "self", "model", "context", "compute", "unaccounted")
HOST_COLUMNS = ("self", "model", "context", "compute")


def per_device(pairs: list[tuple[str, float]], first_only: bool = False) -> dict | None:
    """{"total", "per_device"} in MiB; first_only keeps the first value per device (compute buffers are reserved
    more than once)."""
    devices: dict[str, float] = {}
    for device, mib in pairs:
        if first_only and device in devices:
            continue
        devices[device] = round(devices.get(device, 0) + mib, 2)
    return {"total": round(sum(devices.values()), 2), "per_device": devices} if devices else None


def parse(text: str) -> dict:
    lines = text.splitlines()
    end = next((i for i, line in enumerate(lines) if STARTUP_END.search(line)), len(lines))
    contexts: list[dict] = []
    weights, late_weights = [], []
    for line in lines[:end]:
        if m := CONTEXT_START.search(line):
            contexts.append({"n_ctx": int(m.group(1)), "KV": [], "RS": [], "compute": [], "kv_sizes": []})
        elif m := BUFFER.search(line):
            device, kind, mib = m.group(1), m.group(2), float(m.group(3))
            if kind == "model":
                (late_weights if contexts else weights).append((device, mib))
            elif contexts:
                contexts[-1][kind].append((device, mib))
        elif (m := KV_SIZE.search(line)) and contexts:
            contexts[-1]["kv_sizes"].append((float(m.group(1)), int(m.group(2)), m.group(3), m.group(4)))
    main = contexts[0] if contexts else {"n_ctx": None, "KV": [], "RS": [], "compute": [], "kv_sizes": []}
    kv = per_device(main["KV"])
    kv_cache = round(sum(s[0] for s in main["kv_sizes"]), 2) if main["kv_sizes"] else None
    n_ctx = main["n_ctx"]
    others = sum(mib for c in contexts[1:] for kind in ("KV", "RS", "compute") for _, mib in c[kind])
    others += sum(mib for _, mib in late_weights)
    breakdown = []
    for m in BREAKDOWN.finditer(text):
        numbers = [int(x) for x in re.findall(r"\d+", m.group(2))]
        columns = GPU_COLUMNS if len(numbers) == len(GPU_COLUMNS) else HOST_COLUMNS
        breakdown.append({"device": m.group(1), **dict(zip(columns, numbers))})
    return {
        "weights_mib": per_device(weights),
        "kv_mib": kv,
        "rs_mib": per_device(main["RS"]),
        "compute_mib": per_device(main["compute"], first_only=True),
        "kv_cache_mib": kv_cache,
        "kv_type_k": main["kv_sizes"][0][2] if main["kv_sizes"] else None,
        "kv_type_v": main["kv_sizes"][0][3] if main["kv_sizes"] else None,
        "n_ctx": n_ctx,
        "kv_mib_per_1k_tokens": round(kv["total"] / n_ctx * 1000, 2) if kv and n_ctx else None,
        "kv_cache_mib_per_1k_tokens": round(kv_cache / n_ctx * 1000, 2) if kv_cache and n_ctx else None,
        "other_mib": round(others, 2) if len(contexts) > 1 or late_weights else None,
        "breakdown": breakdown or None,
    }


def parse_file(path: str | Path) -> dict:
    return parse(Path(path).read_text(encoding="utf-8", errors="replace"))


# Expected values for --self-test, per sample file in testdata/.
SELF_TEST = {
    "serverlog-dual-gpu-deferred.log": {
        "weights_mib.total": 2680.19, "kv_mib.total": 7065.0, "kv_cache_mib": 1305.0, "kv_type_k": "ktq3_3s",
        "kv_type_v": "vtq3_2s", "n_ctx": 40960, "compute_mib.total": 664.26, "rs_mib": None, "other_mib": None,
        "breakdown.1.compute": 348, "breakdown.2.model": 304},
    "serverlog-hybrid-mtp.log": {
        "weights_mib.total": 21242.22, "kv_mib.total": 196.24, "kv_cache_mib": 36.25, "rs_mib.total": 251.25,
        "compute_mib.per_device.CUDA_Host": 40.09, "other_mib": 177.6, "kv_type_v": "vtq3_2s", "breakdown": None},
    "serverlog-swa-cpu-offload.log": {
        "weights_mib.per_device.CPU_Mapped": 6148.0, "kv_mib.per_device.CPU": 82.87, "kv_cache_mib": 180.63,
        "kv_mib_per_1k_tokens": 88.19, "compute_mib.total": 209.16, "kv_type_k": "q8_0"},
}


def lookup(data, dotted: str):
    for key in dotted.split("."):
        data = data[int(key)] if isinstance(data, list) else data.get(key) if data is not None else None
    return data


def self_test(directory: Path) -> list[str]:
    failures = []
    for name, expected in SELF_TEST.items():
        result = parse_file(directory / name)
        failures += [f"{name}: {key} = {lookup(result, key)} (expected {value})"
                     for key, value in expected.items() if lookup(result, key) != value]
    return failures
