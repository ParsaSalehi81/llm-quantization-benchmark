"""Fetch immutable inputs and quantize both GGUFs from the same FP16 weights."""

import hashlib
from pathlib import Path
import platform
import subprocess

LOCAL = Path(".local")
BIN = LOCAL / "bin"
DATA = LOCAL / "data"
MODELS = LOCAL / "models"
LOGS = LOCAL / "logs"

LLAMA = "b13885"
QWEN = "91cad51170dc346986eccefdc2dd33a9da36ead9"
GSM8K = "3101c7d5072418e28b9008a6636bde82a006892c"
SOURCE = f"https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/{QWEN}"
ARCHIVE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}"
DATASET = f"https://raw.githubusercontent.com/openai/grade-school-math/{GSM8K}/grade_school_math/data"
DOWNLOADS = {
    LOCAL / "llama.tar.gz": (
        f"{ARCHIVE}/llama-{LLAMA}-bin-macos-arm64.tar.gz",
        "68406154be80a54068aebdc8ede9e7721384d025fdcd234b34fa7a356ac352dd",
    ),
    DATA / "train.jsonl": (
        f"{DATASET}/train.jsonl",
        "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    ),
    DATA / "test.jsonl": (
        f"{DATASET}/test.jsonl",
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    ),
    MODELS / "F16.gguf": (
        f"{SOURCE}/qwen2.5-1.5b-instruct-fp16.gguf",
        "fc89e330deb3fd8fa560f1c0f35a1e2b8da96d59e13445559ed190307a6f5649",
    ),
}
QUANTS = {
    "Q8_0": "8b1b72c20c081b8c18a13c8df51b847ac69bae50b0bc4ffabd4acb8f7c00cb34",
    "Q4_K_M": "3c7f3c78a004f77a8201fe5e6c12d67fa3522ebadcc60e4fa0e1603f9ebcfaf8",
}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Inspect or move it before retrying.")


def prepare():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise SystemExit("This pinned llama.cpp build requires Apple Silicon and macOS.")
    for folder in (BIN, MODELS, DATA, LOGS):
        folder.mkdir(parents=True, exist_ok=True)
    for path, (url, digest) in DOWNLOADS.items():
        print(f"Checking {path}", flush=True)
        if path.exists():
            check(path, digest)
            continue
        partial = path.with_suffix(path.suffix + ".part")
        if not partial.exists() or sha256(partial) != digest:
            subprocess.run(["curl", "-fLSs", "--retry", "5", "-C", "-", "-o", partial, url],
                           check=True)
        check(partial, digest)
        partial.replace(path)
    subprocess.run(["tar", "-xzf", LOCAL / "llama.tar.gz", "-C", BIN,
                    "--strip-components=1"], check=True)
    for name, digest in QUANTS.items():
        path = MODELS / f"{name}.gguf"
        if not path.exists():
            partial = path.with_suffix(".gguf.part")
            with (LOGS / f"{name}.log").open("w") as log:
                subprocess.run([BIN / "llama-quantize", MODELS / "F16.gguf", partial, name, "4"],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            check(partial, digest)
            partial.replace(path)
        else:
            check(path, digest)
        print(f"{name} verified ({path.stat().st_size:,} bytes)")
