"""Measured cache phases using the same display and log channel as workers."""
import json
from pathlib import Path
import time

from .terminal_progress import TERMINAL


class CacheProgress:
    def __init__(self, stage, *, display=None, directory=None):
        self.stage = stage
        self.display = TERMINAL if display is None else display
        self.path = Path(directory) / (stage + ".stdout.progress.jsonl") if directory else None

    def __enter__(self):
        if self.path:
            self.path.write_text("")
        self.started = time.monotonic()
        self.display.event({"stage": self.stage, "status": "running"})
        return self

    def __call__(self, row):
        if self.path:
            with self.path.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        self.display.update(self.stage, row)

    def __exit__(self, kind, error, _traceback):
        row = {"stage": self.stage, "status": "complete" if kind is None else "failed",
               "elapsed_s": round(time.monotonic() - self.started, 3)}
        if error is not None:
            row["error"] = str(error)
        self.display.event(row)


class SceneCacheDisplay:
    """Adapt cache callbacks to a single scene on the existing queue dashboard."""
    def __init__(self, pair, scan):
        self.pair, self.scan = pair, scan

    def event(self, row):
        self.pair.consume(self.scan, json.dumps(row))

    def update(self, stage, row):
        self.pair.display.update(self.scan + "/" + stage, row)
