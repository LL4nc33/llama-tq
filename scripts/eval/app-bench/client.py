"""HTTP access to llama-server: health, server info and one streamed chat request (stdlib only)."""
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TIMING_KEYS = ("prompt_n", "prompt_ms", "prompt_per_second", "predicted_n", "predicted_ms", "predicted_per_second",
               "draft_n", "draft_n_accepted")
# server defaults of the sampler; at temperature 0 they do not change the answer, but they are part of the setup
SAMPLING_KEYS = ("temperature", "top_k", "top_p", "min_p", "repeat_penalty", "presence_penalty", "dry_multiplier")
RETRY_WAIT_S = 30
RETRIES = 10


class RequestError(Exception):
    """The server answered with an HTTP error (other than 503) or an error inside the stream."""


def http_json(url: str, body: dict | None = None, timeout: float = 30) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def is_healthy(url: str) -> bool:
    try:
        return http_json(url + "/health", timeout=10).get("status") == "ok"
    except (urllib.error.URLError, OSError, ValueError):
        return False


def wait_healthy(url: str, wait_s: float, poll_s: float = RETRY_WAIT_S) -> bool:
    deadline = time.time() + wait_s
    while not is_healthy(url):
        if time.time() > deadline:
            return False
        time.sleep(poll_s)
    return True


def server_info(url: str) -> dict:
    """Model and server settings from /v1/models and /props, without paths or the full chat template."""
    info: dict = {}
    try:
        model = http_json(url + "/v1/models")["data"][0]
        meta = model.get("meta") or {}
        info.update(model=model["id"], n_params=meta.get("n_params"), size_bytes=meta.get("size"),
                    n_ctx_train=meta.get("n_ctx_train"))
    except (urllib.error.URLError, OSError, KeyError, IndexError, ValueError):
        pass
    try:
        props = http_json(url + "/props")
        settings = props.get("default_generation_settings") or {}
        params = settings.get("params") or {}
        info.update(model_file=Path(props.get("model_path") or "").name, build_info=props.get("build_info"),
                    n_ctx=settings.get("n_ctx"), total_slots=props.get("total_slots"),
                    speculative={k: v for k, v in params.items() if k.startswith("speculative.")},
                    sampling={k: params.get(k) for k in SAMPLING_KEYS},
                    chat_template_sha256=hashlib.sha256((props.get("chat_template") or "").encode()).hexdigest())
        info.setdefault("model", props.get("model_alias") or info["model_file"])
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return info


def _stream(url: str, body: dict, timeout: float) -> dict:
    """One streamed /v1/chat/completions request; returns the turn record (see chat())."""
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    content, reasoning, calls = [], [], {}
    first_token = first_reasoning = None
    finish_reason, timings = None, {}
    start = time.time()
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code == 503:
            raise
        raise RequestError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None
    with resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            chunk = json.loads(payload)
            if "error" in chunk:
                raise RequestError(str(chunk["error"])[:300])
            timings = chunk.get("timings") or timings
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                now = time.time() - start
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                    first_reasoning = first_reasoning if first_reasoning is not None else now
                if delta.get("content"):
                    content.append(delta["content"])
                    first_token = first_token if first_token is not None else now
                for tc in delta.get("tool_calls") or []:
                    call = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    call["id"] = tc.get("id") or call["id"]
                    fn = tc.get("function") or {}
                    call["name"] += fn.get("name") or ""
                    call["arguments"] += fn.get("arguments") or ""
                    first_token = first_token if first_token is not None else now
                finish_reason = choice.get("finish_reason") or finish_reason
    text = "".join(content)
    t = {k: timings.get(k) for k in TIMING_KEYS}
    return {"content": text, "reasoning_content": "".join(reasoning) or None,
            "tool_calls": [calls[i] for i in sorted(calls)], "finish_reason": finish_reason,
            "md5": hashlib.md5(text.encode()).hexdigest(), "timings": t,
            "time_s": {"total": round(time.time() - start, 3),
                       "ttft": round(first_token, 3) if first_token is not None else None,
                       "ttft_reasoning": round(first_reasoning, 3) if first_reasoning is not None else None},
            "window": [start, time.time()]}


def chat(url: str, body: dict, timeout: float) -> dict:
    """Send one streamed request, retrying while the server is unreachable or loading (503).

    Returns content, reasoning_content, tool_calls [{id, name, arguments}], finish_reason, md5 of the content, the
    server timings, time_s {total, ttft, ttft_reasoning} (seconds to the first answer or tool-call token and to the
    first reasoning token) and the wall-clock window [start, end] for the GPU monitor. Raises RequestError for other
    HTTP errors.
    """
    attempt = 1
    while True:
        try:
            return _stream(url, dict(body, stream=True), timeout)
        except (urllib.error.URLError, OSError) as e:
            if attempt == RETRIES:
                raise
            attempt += 1
            print(f"  request failed ({e}), retrying in {RETRY_WAIT_S} s", file=sys.stderr)
            time.sleep(RETRY_WAIT_S)
