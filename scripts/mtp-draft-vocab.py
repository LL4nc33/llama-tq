#!/usr/bin/env python3
"""Token list for a smaller MTP draft head (llama-server --draft-vocab <list>[:<count>]).

An MTP draft only needs its most likely tokens: with the list the draft multiplies only these rows of the LM head
(Qwen3.8-27B: 49500 of 248320 rows, 104 MiB), the target still verifies every draft with the full head.

The list holds the control tokens, every token id below --low (byte-pair merges come in rank order, so low ids are the
frequent pieces of the tokenizer's training text), then the tokens of a text corpus by frequency. The corpus brings in
the frequent tokens with high ids, for example German words in the extended Qwen vocabulary, which the low ids miss.
Use text like the expected requests; answers written by the model itself are the best match (weight them up).

  python3 scripts/mtp-draft-vocab.py --model model.gguf --server http://127.0.0.1:8080 \\
      --corpus answers.txt:3 wiki.txt code.txt -o draft-vocab.txt
"""
import argparse
import collections
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
from gguf import GGUFReader  # noqa: E402

CHUNK_CHARS = 40000


def tokenize(server: str, text: str) -> list[int]:
    ids: list[int] = []
    for i in range(0, len(text), CHUNK_CHARS):
        body = json.dumps({"content": text[i:i + CHUNK_CHARS]}).encode()
        req = urllib.request.Request(server.rstrip("/") + "/tokenize", body, {"Content-Type": "application/json"})
        ids += json.load(urllib.request.urlopen(req))["tokens"]
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="GGUF of the model (vocabulary size and token types)")
    ap.add_argument("--server", required=True, help="llama-server with the same model, for /tokenize")
    ap.add_argument("--corpus", nargs="+", required=True, help="text files, optionally path:weight")
    ap.add_argument("--low", type=int, default=24576, help="all token ids below this value (default 24576)")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    reader = GGUFReader(args.model)
    types = reader.fields["tokenizer.ggml.token_type"]
    token_type = [int(types.parts[i][0]) for i in types.data]
    n_vocab = len(token_type)
    control = [i for i, t in enumerate(token_type) if t in (3, 4)]  # control and user-defined tokens

    counts: collections.Counter[int] = collections.Counter()
    for spec in args.corpus:
        path, weight = spec, 1
        head, sep, tail = spec.rpartition(":")
        if sep and tail.isdigit():
            path, weight = head, int(tail)
        ids = tokenize(args.server, Path(path).read_text(errors="ignore"))
        for t in ids:
            counts[t] += weight
        print(f"{path}: {len(ids)} tokens, weight {weight}", file=sys.stderr)

    out: list[int] = []
    seen: set[int] = set()
    for t in control + list(range(min(args.low, n_vocab))) + [t for t, _ in counts.most_common()]:
        if t not in seen and 0 <= t < n_vocab:
            seen.add(t)
            out.append(t)
    Path(args.output).write_text("\n".join(map(str, out)) + "\n")
    print(f"{len(out)} of {n_vocab} tokens ({len(control)} control, {min(args.low, n_vocab)} low ids, "
          f"{len(out) - len(set(control) | set(range(args.low)))} from the corpus) -> {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
