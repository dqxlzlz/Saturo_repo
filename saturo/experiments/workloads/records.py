"""Read and write tokenized records for predictor training and CSV validation."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys


def log(message):
    print(message, file=sys.stderr, flush=True)


def sha256_file(filename):
    digest = hashlib.sha256()
    with Path(filename).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_files(value):
    values = [value] if isinstance(value, (str, Path)) else value
    paths = []
    for value in values:
        p = Path(value)
        if p.is_dir():
            paths.extend(x for x in p.rglob("*")
                         if x.is_file() and x.suffix in (".json", ".jsonl", ".parquet")
                         and ".cache" not in x.parts)
        elif p.is_file():
            paths.append(p)
        else:
            raise ValueError(f"Source does not exist: {p}")
    paths = sorted(set(paths), key=lambda p: p.as_posix())
    if not paths:
        raise ValueError(f"No JSON/JSONL/Parquet files in {value}")
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Source basenames must be unique for stable source IDs")
    return paths


def records(filename):
    p = Path(filename)
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(p).iter_batches(batch_size=512, use_threads=False):
            yield from batch.to_pylist()
    elif p.suffix == ".jsonl":
        with p.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    elif p.suffix == ".json":
        with p.open(encoding="utf-8") as stream:
            obj = json.load(stream)
        if not isinstance(obj, list):
            raise ValueError("JSON source must contain a list")
        yield from obj
    else:
        raise ValueError(f"Unsupported source type: {p}")


def conversation_pairs(row):
    messages = row.get("conversations", row.get("conversation", []))
    for a, b in zip(messages, messages[1:]):
        if (a.get("from", a.get("role")) in ("human", "user")
                and b.get("from", b.get("role")) in ("gpt", "assistant")):
            yield a.get("value", a.get("content")), b.get("value", b.get("content"))


def raw_pairs(source, dataset):
    for path in source_files(source):
        log(f"Reading {dataset}: {path.name}")
        for row_id, row in enumerate(records(path)):
            for pair_id, (prompt, output) in enumerate(conversation_pairs(row)):
                if not all(isinstance(x, str) and x.strip() for x in (prompt, output)):
                    continue
                yield {"prompt": prompt, "output": output,
                       "source_id": f"{dataset}:{path.name}:{row_id}:{pair_id}",
                       "source_file": path.name, "source_row": row_id, "source_pair": pair_id,
                       "original_id": str(row.get("_id", row.get("conversation_id", row.get("id", ""))))}


def encode_many(tokenizer, texts):
    if callable(tokenizer):
        return tokenizer(texts, add_special_tokens=False, truncation=False,
                         padding=False, return_attention_mask=False)["input_ids"]
    return [tokenizer.encode(text, add_special_tokens=False) for text in texts]


def measure_pairs(pairs, tokenizer, batch_size=128, retain_ids=False):
    measured = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        encoded = encode_many(tokenizer, [x[k] for x in batch for k in ("prompt", "output")])
        for row, pi, oi in zip(batch, encoded[::2], encoded[1::2]):
            if not pi or not oi:
                continue
            item = dict(row, prompt_len=len(pi), output_len=len(oi))
            if retain_ids:
                item.update(prompt_token_ids=pi, output_token_ids=oi)
            measured.append(item)
        if start % (batch_size * 50) == 0:
            log(f"Tokenized {min(start + batch_size, len(pairs))}/{len(pairs)} pairs")
    if not measured:
        raise ValueError("No nonempty tokenized pairs")
    return measured


def write_rows(filename, rows):
    p = Path(filename)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with p.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                             if isinstance(v, list) else v for k, v in row.items()})
