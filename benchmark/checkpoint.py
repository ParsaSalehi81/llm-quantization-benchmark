"""A single writer and one atomic, immutable JSON file per completed request."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path

from .prepare import LOCAL


@contextmanager
def exclusive(directory=LOCAL):
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "run.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another benchmark or preparation process holds the lock.")
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
        yield


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    # After a crash the temporary name may still link to a committed file.
    temp.unlink(missing_ok=True)
    with temp.open("x") as stream:
        json.dump(record, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    # link fails atomically on duplicates. An interrupted .tmp never counts.
    os.link(temp, path)
    temp.unlink()


def initialize(root, manifest):
    path = root / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f"Incompatible checkpoint in {root}. Use a fresh run name.")
    elif root.exists() and any(root.rglob("*.json")):
        raise ValueError(f"Missing manifest for existing results in {root}")
    else:
        save(path, manifest)


def pending(folder: Path, ids):
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate question IDs")
    todo = []
    for index in ids:
        path = folder / f"{index}.json"
        if path.exists():
            row = json.loads(path.read_text())
            if row["id"] != index or "stop" not in row:
                raise ValueError(f"Invalid record in {path}")
        else:
            todo.append(index)
    return todo
