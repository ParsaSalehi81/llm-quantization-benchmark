import argparse
import os
import re
import signal
import subprocess
import sys

from .checkpoint import exclusive
from .engine import cleanup_orphan
from .prepare import LOGS, prepare
from .run import run


def main():
    parser = argparse.ArgumentParser(description="Qwen2.5 quantization benchmark on Apple Silicon")
    parser.add_argument("command", choices=["prepare", "pilot", "run"])
    parser.add_argument("--name", help="checkpoint directory name, defaults to command")
    parser.add_argument("--background", action="store_true", help="detach and log under .local/logs")
    args = parser.parse_args()
    name = args.name or args.command
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        parser.error("Use letters, digits, underscores or hyphens for the run name")
    if args.background:
        LOGS.mkdir(parents=True, exist_ok=True)
        path = LOGS / f"{name}.log"
        with path.open("a") as log:
            child = subprocess.Popen([sys.executable, "-u", "-m", "benchmark", args.command,
                                      "--name", name], start_new_session=True,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f"Started PID {child.pid}, see {path}")
        return
    with exclusive():
        cleanup_orphan()
        if args.command == "prepare":
            prepare()
        else:
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
            with subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())]) as guard:
                try:
                    run(name, pilot=args.command == "pilot")
                finally:
                    guard.terminate()


if __name__ == "__main__":
    main()
