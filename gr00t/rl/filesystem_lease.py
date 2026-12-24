"""Observe file heartbeat progress without comparing clocks across hosts."""
from pathlib import Path
import time


class FileHeartbeat:
    def __init__(self):
        self.path = None
        self.token = None
        self.last_progress = None

    def age(self, path):
        path = Path(path)
        stat = path.stat()
        token = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
        now = time.monotonic()
        if path != self.path or token != self.token:
            self.path, self.token, self.last_progress = path, token, now
        return now-self.last_progress
