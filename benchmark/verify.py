"""Audit the published numbers against local checkpoints, bypassing report aggregation."""

from collections import Counter
import csv
from fractions import Fraction
import json
from math import isclose
from statistics import median

from .prepare import MODELS
from .run import read_data
from .scoring import extract


def require(condition, context):
    if not condition:
        raise ValueError(f"Audit failed: {context}")


def verify(root, out):
    info = json.loads((root / "manifest.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    cfg = info["config"]
    data = read_data(info["split"])
    blocks = {i: b for b, ids in enumerate(info["ids_by_block"]) for i in ids}
    with (out / "answers.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    with (out / "timing.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    require(sorted(blocks) == [int(row["id"]) for row in pairs], "paired IDs")
    require(len(pairs) == (cfg["test_count"] if info["split"] == "test" else 32), "denominator")
    if len(pairs) == 1319:
        require(set(blocks) == set(range(1319)), "test coverage")
    counters = {model: Counter() for model in cfg["models"]}
    matrix, agreement, lengths = Counter(), Counter(), Counter()
    for row in pairs:
        i = int(row["id"])
        require(blocks[i] == int(row["block"]), f"block {i}")
        target = Fraction(data[i]["answer"].rpartition("####")[2].strip().replace(",", ""))
        values, prompt_lengths = [], set()
        for model in cfg["models"]:
            path = root / "answers" / model / row["block"] / f"{i}.json"
            raw = json.loads(path.read_text())
            if raw["stop"] == "timeout":
                answer, method = None, "timeout"
            else:
                params = raw["settings"]
                require(params["temperature"] == 0 and params["top_k"] == 1
                        and params["samplers"] == ["top_k"] and params["seed"] == cfg["seed"]
                        and params["n_predict"] == cfg["max_tokens"] and not params["ignore_eos"]
                        and raw["timings"]["cache_n"] == 0, path)
                prompt_lengths.add(raw["timings"]["prompt_n"])
                lengths[model] += raw["timings"]["predicted_n"]
                require(int(row[model + "_tokens"]) == raw["timings"]["predicted_n"], path)
                if raw["stop"] == "limit" or raw["context_truncated"]:
                    answer, method = None, "truncated"
                else:
                    require(raw["stop"] == "eos", path)
                    answer, method = extract(raw["text"])
            require((answer or "") == row[model] and method == row[model + "_method"], path)
            value = Fraction(answer) if answer else None
            require(int(row[model + "_correct"]) == (value == target), path)
            counters[model][method] += 1
            values.append(value)
        require(len(prompt_lengths) <= 1, f"prompt length {i}")
        a, b = values
        matrix[a == target, b == target] += 1
        if None not in values:
            agreement["valid_pairs"] += 1
            agreement["agree"] += a == b
    expected = dict(n=len(pairs), both_correct=matrix[True, True], lost=matrix[True, False],
                    gained=matrix[False, True], both_wrong=matrix[False, False],
                    valid_pairs=agreement["valid_pairs"], agree=agreement["agree"])
    require(summary["paired"] == expected, "answer agreement and transitions")

    # Recompute rates from token counts and milliseconds, independently of server rates.
    prompts = {}
    expected_trials = len(cfg["performance"]["train_ids"]) * len(info["ids_by_block"])
    require(len(trials) == 2 * expected_trials, "trial count")
    for pos, model in enumerate(cfg["models"]):
        stats = summary["models"][model]
        count = sum(n for flags, n in matrix.items() if flags[pos])
        require(stats["n"] == len(pairs) and stats["correct"] == count
                and stats["accuracy"] == count / len(pairs), model + " accuracy")
        require(stats["methods"] == counters[model], model + " extraction")
        require(stats["file_bytes"] == (MODELS / f"{model}.gguf").stat().st_size, model + " size")
        require(stats["output_tokens"] == lengths[model]
                and stats["outputs_with_usage"] == len(pairs) - counters[model]["timeout"],
                model + " output length")
        batch = [json.loads(p.read_text()) for p in (root / "sessions").glob("*.json")]
        batch = [s for s in batch if s["model"] == model and s["section"] == "answers"]
        if sum(s["count"] for s in batch) == len(pairs):
            require(isclose(stats["evaluation_s"], sum(s["elapsed_s"] for s in batch))
                    and stats["evaluation_peak_bytes"] == max(s["peak_bytes"] for s in batch),
                    model + " evaluation totals")
        else:
            require(stats["evaluation_s"] is None, "partial sessions cannot establish elapsed time")
        rates, latencies, loads, peaks = [], [], {}, []
        for path in (root / "timing" / model).glob("*/*.json"):
            raw = json.loads(path.read_text())
            t = raw["timings"]
            require(t["cache_n"] == 0 and t["predicted_n"] == cfg["performance"]["tokens"]
                    and raw["settings"]["ignore_eos"], path)
            require(prompts.setdefault(raw["id"], t["prompt_n"]) == t["prompt_n"], path)
            prefill = 1000 * t["prompt_n"] / t["prompt_ms"]
            decode = 1000 * (t["predicted_n"] - 1) / t["predicted_ms"]
            require(isclose(prefill, t["prompt_per_second"])
                    and isclose(decode, t["predicted_per_second"]), path)
            hits = [r for r in trials if r["model"] == model and r["block"] == path.parent.name
                    and int(r["train_id"]) == raw["id"] and r["session"] == raw["session"]]
            require(len(hits) == 1 and all(float(hits[0][k]) == v for k, v in t.items())
                    and float(hits[0]["latency_ms"]) == raw["latency_ms"], path)
            rates.append((prefill, decode))
            latencies.append(raw["latency_ms"])
            session = root / "sessions" / (raw["session"] + ".json")
            s = json.loads(session.read_text()) if session.exists() else raw
            loads[raw["session"]] = s["load_s"]
            peaks.append(s["peak_bytes"])
        require(len(rates) == stats["timing_requests"] == expected_trials, model + " trials")
        require(isclose(stats["prompt_tps"], median(p for p, _ in rates))
                and isclose(stats["decode_tps"], median(d for _, d in rates))
                and median(latencies) == stats["latency_ms"] and median(loads.values()) == stats["load_s"]
                and max(peaks) == stats["peak_bytes"], model + " timing and memory")
    a, b = summary["models"].values()
    delta = summary["changes"]
    require(isclose(delta["accuracy_pp"], 100 * (expected["gained"] - expected["lost"]) / len(pairs),
                    abs_tol=1e-10), "net correctness")
    for key in ("file_bytes", "peak_bytes", "prompt_tps", "decode_tps", "latency_ms"):
        require(isclose(delta[key + "_pct"], 100 * (b[key] - a[key]) / a[key], abs_tol=1e-10), key)
    print(f"Verified {len(pairs):,} matched IDs and {len(trials)} fixed-work requests.")
