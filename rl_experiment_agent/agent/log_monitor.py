from __future__ import annotations

import time
from collections import deque
from pathlib import Path


class LogMonitor:
    """Small helper for reading and waiting on training logs."""

    def wait_until_exists(self, log_path: Path, timeout_seconds: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if log_path.exists():
                return True
            time.sleep(0.5)
        return log_path.exists()

    def tail(self, log_path: Path, lines: int = 80) -> list[str]:
        if not log_path.exists():
            return []
        buffer: deque[str] = deque(maxlen=max(lines, 1))
        with log_path.open("r", encoding="utf-8", errors="replace") as file_obj:
            for line in file_obj:
                buffer.append(line.rstrip("\n"))
        return list(buffer)
