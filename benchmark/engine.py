"""One loopback-only llama-server process per measurement session."""

import ctypes
import http.client
import json
import os
import socket
import subprocess
import time

from .prepare import BIN, LOCAL, LOGS, MODELS

SERVER = BIN / "llama-server"
OPTIONS = ["-ngl", "99", "-fa", "on", "-b", "512", "-ub", "512", "--no-kv-unified",
           "--no-cache-prompt", "--cache-ram", "0", "--no-context-shift", "--no-ui",
           "--fit", "off", "--load-mode", "none", "-lv", "4"]
GREEDY = {"temperature": 0.0, "top_k": 1, "samplers": ["top_k"], "repeat_penalty": 1.0,
          "dynatemp_range": 0.0, "n_probs": 0, "mirostat": 0}


def peak_bytes(pid):
    # macOS sys/resource.h, rusage_info_v4: UUID (16 bytes), then 35 uint64s.
    # ri_lifetime_max_phys_footprint is field 29 after the UUID.
    data = (ctypes.c_uint64 * 37)()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    if lib.proc_pid_rusage(pid, 4, ctypes.byref(data)) or not data[30]:
        raise OSError(ctypes.get_errno(), "Cannot measure server footprint")
    return data[30]


def validate_response(result, settings):
    actual = result["generation_settings"]
    for key, value in settings.items():
        if actual.get(key) != value:
            raise ValueError(f"Unexpected effective {key}: {actual.get(key)!r}")
    timing = result["timings"]
    if timing["cache_n"] != 0 or timing["prompt_n"] != result["tokens_evaluated"]:
        raise ValueError("Expected complete uncached prompt evaluation")
    if result["tokens_predicted"] != timing["predicted_n"]:
        raise ValueError("Inconsistent generated token count")
    if settings["ignore_eos"] and timing["predicted_n"] != settings["n_predict"]:
        raise ValueError("Fixed-length performance request ended early")


def format_prompt(system, question):
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")


def cleanup_orphan():
    """Only stop a recorded child with our exact command, under the run lock."""
    record = LOCAL / "server.json"
    if record.exists():
        info = json.loads(record.read_text())
        pid = info["pid"]
        current = subprocess.run(["ps", "-ww", "-p", str(pid), "-o", "command="],
                                 capture_output=True, text=True).stdout.strip()
        if current == info["command"] and current.startswith(f"{SERVER} -m {MODELS}/"):
            os.kill(pid, 15)
            for _ in range(100):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError(f"Orphan server {pid} is still running")
        record.unlink()


class Server:
    def __init__(self, cfg, model, slots):
        self.cfg, self.model, self.slots = cfg, model, slots
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]

    def request(self, route, payload=None, timeout=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port,
                                          timeout=timeout or self.cfg["timeout_s"])
        try:
            body = json.dumps(payload) if payload else None
            conn.request("POST" if body else "GET", "/" + route, body,
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            result = json.load(response)
            if response.status != 200:
                raise RuntimeError(f"{route} HTTP {response.status}: {str(result)[:300]}")
            return result
        finally:
            conn.close()

    def __enter__(self):
        cfg = self.cfg
        model_path = MODELS / f"{self.model}.gguf"
        args = [str(SERVER), "-m", str(model_path), "--host", "127.0.0.1", "--port",
                str(self.port), "-np", str(self.slots), "-c", str(cfg["context"] * self.slots),
                "-t", str(cfg["threads"]), "-tb", str(cfg["threads"]), *OPTIONS]
        log = LOGS / f"server-{self.port}.log"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
        start = time.monotonic()
        with log.open("w") as out:
            self.proc = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT, env=env)
        try:
            (LOCAL / "server.json").write_text(json.dumps({
                "pid": self.proc.pid, "command": " ".join(args), "log": str(log)}))
            while self.proc.poll() is None and time.monotonic() - start < 120:
                try:
                    if self.request("health", timeout=2).get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError(f"Server failed to start. See {log}")
            self.load_s = time.monotonic() - start
            props = self.request("props")
            self.build = props["build_info"]
            if (props["total_slots"] != self.slots or props["model_path"] != str(model_path)
                    or props["default_generation_settings"]["n_ctx"] != cfg["context"]
                    or props["model_ftype"] != {"Q4_K_M": "Q4_K - Medium"}.get(self.model, self.model) or self.build != "b13885-7f5d6806d"):
                raise RuntimeError(f"Unexpected server configuration {props['model_ftype']} {self.build}. See {log}")
            startup = log.read_text()
            for marker in ("offloaded 29/29 layers to GPU", "ggml_metal_init: found device",
                           "flash_attn            = enabled"):
                if marker not in startup:
                    raise RuntimeError(f"Missing {marker!r} in {log}")
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        (LOCAL / "server.json").unlink(missing_ok=True)

    def __exit__(self, *exc):
        self.close()

    def warmup(self, question):
        messages = [{"role": "system", "content": self.cfg["system"]},
                    {"role": "user", "content": question}]
        if self.request("apply-template", {"messages": messages})["prompt"] != format_prompt(
                self.cfg["system"], question):
            raise ValueError("Chat template does not match the model")
        self.complete(question, fixed=32)

    def complete(self, question, fixed=None):
        settings = {**GREEDY, "seed": self.cfg["seed"], "n_predict": fixed or self.cfg["max_tokens"],
                    "ignore_eos": fixed is not None}
        prompt = format_prompt(self.cfg["system"], question)
        start = time.monotonic()
        result = self.request("completion", dict(settings, prompt=prompt, cache_prompt=False))
        elapsed = (time.monotonic() - start) * 1000
        validate_response(result, settings)
        return {"text": result["content"], "timings": result["timings"],
                "stop": result["stop_type"], "context_truncated": result["truncated"],
                "latency_ms": elapsed, "settings": settings}
