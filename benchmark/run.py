"""Fixed work single-slot performance and separately batched answer evaluation."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time
import uuid

from . import engine
from .checkpoint import initialize, pending, save
from .prepare import DATA, DOWNLOADS, LOCAL, LOGS, MODELS, QUANTS, check, sha256


def configuration():
    cfg = json.loads(Path("config.json").read_text())
    if cfg["models"] != list(QUANTS):
        raise ValueError("Use both pinned quantizations")
    if not (0 < cfg["blocks"] <= cfg["test_count"] <= 1319 and cfg["blocks"] % 2 == 0):
        raise ValueError("Use an even number of blocks and at most 1,319 test questions")
    perf = cfg["performance"]
    if (min(cfg["threads"], cfg["slots"], cfg["timeout_s"], cfg["max_tokens"],
            perf["tokens"]) < 1 or max(cfg["max_tokens"], perf["tokens"]) >= cfg["context"]
            or not perf["train_ids"] or len(set(perf["train_ids"])) != len(perf["train_ids"])):
        raise ValueError("Invalid inference or timing configuration")
    return cfg


def read_data(split):
    path = DATA / f"{split}.jsonl"
    check(path, DOWNLOADS[path][1])
    return [json.loads(line) for line in path.read_text().splitlines()]


def environment():
    def output(*cmd):
        return subprocess.check_output(cmd, text=True).strip()

    keys = ["hw.model", "machdep.cpu.brand_string", "hw.memsize", "hw.ncpu"]
    return {**{k: output("sysctl", "-n", k) for k in keys},
            "os": output("sw_vers", "-productVersion"), "arch": platform.machine(),
            "python": platform.python_version(),
            "llama": subprocess.check_output([engine.SERVER, "--version"],
                                             stderr=subprocess.STDOUT, text=True).strip()}


def plan(cfg, pilot):
    if pilot:
        return [list(range(32))]
    order = random.Random(cfg["seed"]).sample(range(1319), cfg["test_count"])
    return [order[i::cfg["blocks"]] for i in range(cfg["blocks"])]


def manifest(cfg, pilot):
    models = {}
    for name in cfg["models"]:
        path = MODELS / f"{name}.gguf"
        check(path, QUANTS[name])
        models[name] = {"sha256": QUANTS[name], "bytes": path.stat().st_size}
    return {"schema": 1, "config": cfg, "environment": environment(), "models": models,
            "inputs": {p.name: {"url": url, "sha256": digest}
                       for p, (url, digest) in DOWNLOADS.items()},
            "engine_sha256": sha256(Path(engine.__file__)), "server_sha256": sha256(engine.SERVER),
            "options": engine.OPTIONS, "sampling": engine.GREEDY,
            "split": "train" if pilot else "test", "ids_by_block": plan(cfg, pilot)}


def snapshot():
    def pmset(key):
        return subprocess.check_output(["pmset", "-g", key], text=True).strip()
    return {"utc": datetime.now(timezone.utc).isoformat(), "power": pmset("batt").splitlines()[0],
            "thermal": pmset("therm")}


def measure(root, cfg, model, block, section, ids, data, train):
    perf = section == "timing"
    folder = root / section / model / str(block)
    todo = pending(folder, ids)
    if not todo:
        return
    slots = 1 if perf else cfg["slots"]
    fixed = cfg["performance"]["tokens"] if perf else None
    session = uuid.uuid4().hex[:12]
    info = dict(model=model, block=block, section=section, slots=slots, start=snapshot())
    print(f"{info['start']['utc']} {section} {model} block {block}: {len(todo)} pending", flush=True)
    with engine.Server(cfg, model, slots) as server:
        server.warmup(train[100]["question"])
        start = time.monotonic()
        with ThreadPoolExecutor(slots) as pool:
            jobs = {pool.submit(server.complete, data[i]["question"], fixed): i for i in todo}
            try:
                for count, future in enumerate(as_completed(jobs), 1):
                    index = jobs[future]
                    try:
                        result = future.result()
                    except TimeoutError:
                        if perf:
                            raise
                        result = {"stop": "timeout", "text": "", "timings": None,
                                  "latency_ms": None, "context_truncated": False}
                    if perf:
                        # Keep timing metadata even if interrupted before the session summary.
                        result.update(load_s=server.load_s, peak_bytes=engine.peak_bytes(server.proc.pid))
                    save(folder / f"{index}.json", dict(result, session=session, id=index))
                    if count % 50 == 0:
                        print(f"  {count}/{len(todo)} ({time.monotonic() - start:.1f}s)", flush=True)
            finally:
                for job in jobs:
                    job.cancel()
        info.update(elapsed_s=time.monotonic() - start, load_s=server.load_s,
                    peak_bytes=engine.peak_bytes(server.proc.pid), count=len(todo), end=snapshot())
        save(root / "sessions" / f"{session}.json", info)
    print(f"  done in {info['elapsed_s']:.1f}s, peak {info['peak_bytes']/2**30:.2f} GiB", flush=True)


def run(name, pilot=False):
    cfg = configuration()
    root = LOCAL / "runs" / name
    LOGS.mkdir(exist_ok=True)
    train = read_data("train")
    data = train if pilot else read_data("test")
    run_info = manifest(cfg, pilot)
    initialize(root, run_info)
    print(f"PID {os.getpid()} | {root} | {run_info['split']}", flush=True)
    for block, ids in enumerate(run_info["ids_by_block"]):
        models = cfg["models"][::(-1 if block % 2 else 1)]
        for model in models:
            measure(root, cfg, model, block, "timing", cfg["performance"]["train_ids"], train, train)
        for model in models:
            measure(root, cfg, model, block, "answers", ids, data, train)
    print(f"Finished {root}", flush=True)
