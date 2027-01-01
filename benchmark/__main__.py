import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

from .checkpoint import exclusive
from .engine import cleanup_orphan
from .prepare import LOCAL, LOGS, prepare
from .run import run


def main():
    parser = argparse.ArgumentParser(description="Qwen2.5 quantization benchmark on Apple Silicon")
    parser.add_argument("command", choices=["prepare", "pilot", "run", "report", "plot", "verify"])
    parser.add_argument("--name", help="checkpoint directory name (default run, or pilot for pilot)")
    parser.add_argument("--background", action="store_true", help="detach and log under .local/logs")
    parser.add_argument("--out", type=Path, default=Path("results"),
                        help="report and figure folder (default results)")
    args = parser.parse_args()
    name = args.name or ("pilot" if args.command == "pilot" else "run")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        parser.error("Use letters, digits, underscores or hyphens for the run name")
    if args.command in {"report", "plot", "verify"}:
        from .report import analyze, export
        from .verify import verify

        root = LOCAL / "runs" / name
        if args.command == "report":
            export(root, args.out)
        if args.command != "verify":
            from .plots import plot
            summary = analyze(args.out)
            plot(args.out, summary)
            print(f"Wrote {args.out}/summary.json and figures")
        if args.command != "plot":
            verify(root, args.out)
        return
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
