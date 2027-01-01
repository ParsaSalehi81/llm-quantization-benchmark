"""Publish compact observations without including source questions or completions."""

import csv
import json
from pathlib import Path

from .run import read_data
from .scoring import compare, gold, score, summarize


def load(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def records(folder, ids):
    if {p.stem for p in folder.glob("*.json")} != {str(i) for i in ids}:
        raise ValueError(f"Incomplete or unexpected results in {folder}")
    for i in ids:
        record = load(folder / f"{i}.json")
        if record["id"] != i:
            raise ValueError(f"Mismatched question ID in {folder}/{i}.json")
        yield record


def export(root, out):
    meta = load(root / "manifest.json")
    data = read_data(meta["split"])
    cfg = meta["config"]
    models = cfg["models"]
    sessions = {p.stem: load(p) for p in (root / "sessions").glob("*.json")}
    pairs, timing = {}, []
    for block, ids in enumerate(meta.pop("ids_by_block")):
        for model in models:
            folder = root / "answers" / model / str(block)
            for raw in records(folder, ids):
                i = raw["id"]
                paired = pairs.setdefault(i, {"id": i, "block": block})
                if model in paired or paired["block"] != block:
                    raise ValueError(f"Duplicate ID {i}")
                result = score(raw, gold(data[i]["answer"]))
                paired[model] = result["answer"]
                paired[f"{model}_correct"] = int(result["correct"])
                paired[f"{model}_method"] = result["method"]
                paired[f"{model}_tokens"] = (raw["timings"] or {}).get("predicted_n")
            folder = root / "timing" / model / str(block)
            for raw in records(folder, cfg["performance"]["train_ids"]):
                session = raw["session"]
                if session not in sessions:
                    # An interrupted timing session may only have per-request snapshots.
                    sessions[session] = dict(model=model, block=block, section="timing",
                                             interrupted=True, load_s=raw["load_s"],
                                             peak_bytes=raw["peak_bytes"])
                elif sessions[session].get("interrupted"):
                    info = sessions[session]
                    info["peak_bytes"] = max(info["peak_bytes"], raw["peak_bytes"])
                timing.append(dict(model=model, block=block, train_id=raw["id"],
                                   session=session, latency_ms=raw["latency_ms"], **raw["timings"]))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "answers.csv", [pairs[i] for i in sorted(pairs)])
    write_csv(out / "timing.csv", timing)
    write_json(out / "metadata.json", meta)
    write_json(out / "sessions.json", dict(sorted(sessions.items())))


def analyze(folder: Path):
    meta = load(folder / "metadata.json")
    sessions = list(load(folder / "sessions.json").values())
    with (folder / "answers.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    with (folder / "timing.csv").open() as stream:
        timings = list(csv.DictReader(stream))
    cfg = meta["config"]
    expected = cfg["test_count"] if meta["split"] == "test" else 32
    if len(pairs) != expected or len({p["id"] for p in pairs}) != expected:
        raise ValueError("Missing or repeated question ID")
    summary, scores = {}, []
    for model, weights in meta["models"].items():
        rows = {p["id"]: dict(answer=p[model] or None, correct=bool(int(p[f"{model}_correct"])),
                              method=p[f"{model}_method"]) for p in pairs}
        scores.append(rows)
        rates = [{key: float(t[key]) for key in ("latency_ms", "prompt_per_second",
                                               "predicted_per_second")}
                 for t in timings if t["model"] == model]
        fixed = [s for s in sessions if s["model"] == model and s["section"] == "timing"]
        batch = [s for s in sessions if s["model"] == model and s["section"] == "answers"]
        stats = summarize(rows, rates, fixed)
        stats["file_bytes"] = weights["bytes"]
        stats["evaluation_peak_bytes"] = max((s["peak_bytes"] for s in batch), default=None)
        stats["evaluation_sessions_complete"] = sum(s["count"] for s in batch) == expected
        stats["evaluation_s"] = (sum(s["elapsed_s"] for s in batch)
                                  if stats["evaluation_sessions_complete"] else None)
        tokens = [int(p[f"{model}_tokens"]) for p in pairs if p[f"{model}_tokens"]]
        stats["outputs_with_usage"] = len(tokens)
        stats["output_tokens"] = sum(tokens)
        stats["mean_tokens"] = sum(tokens) / len(tokens) if tokens else None
        summary[model] = stats
    a, b = summary.values()
    paired = compare(*scores)
    changes = {"accuracy_pp": 100 * (b["accuracy"] - a["accuracy"])}
    for key in ("file_bytes", "peak_bytes", "prompt_tps", "decode_tps", "latency_ms"):
        changes[key + "_pct"] = 100 * (b[key] / a[key] - 1)
    report = {"models": summary, "paired": paired, "changes": changes}
    write_json(folder / "summary.json", report)
    return report
