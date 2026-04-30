from __future__ import annotations

import os
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .command_builder import CommandSpec


@dataclass(frozen=True)
class ProcessStartResult:
    pid: int
    pid_file: Path | None
    log_path: Path | None
    command: str
    cwd: Path


@dataclass(frozen=True)
class ProcessStatus:
    pid: int | None
    running: bool
    pid_file: Path | None
    message: str


class ProcessManager:
    """Start and inspect training processes without forcibly stopping them."""

    def start(self, command_spec: CommandSpec) -> ProcessStartResult:
        if not command_spec.cwd.exists():
            raise FileNotFoundError(f"Working directory does not exist: {command_spec.cwd}")
        if command_spec.log_path is not None:
            command_spec.log_path.parent.mkdir(parents=True, exist_ok=True)
        if command_spec.pid_file is not None:
            command_spec.pid_file.parent.mkdir(parents=True, exist_ok=True)

        env = self._merged_env(command_spec.env)
        stdout_handle = None
        try:
            if command_spec.log_path is not None:
                stdout_handle = command_spec.log_path.open("w", encoding="utf-8", errors="replace")

            popen_kwargs: dict[str, object] = {
                "cwd": str(command_spec.cwd),
                "env": env,
                "stdout": stdout_handle or subprocess.DEVNULL,
                "stderr": subprocess.STDOUT,
                "stdin": subprocess.DEVNULL,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                popen_kwargs["start_new_session"] = True

            process = subprocess.Popen(command_spec.argv, **popen_kwargs)
        except OSError as exc:
            raise RuntimeError(f"Failed to start process: {exc}") from exc
        finally:
            if stdout_handle is not None:
                stdout_handle.close()

        if command_spec.pid_file is not None:
            command_spec.pid_file.write_text(str(process.pid), encoding="utf-8")

        return ProcessStartResult(
            pid=process.pid,
            pid_file=command_spec.pid_file,
            log_path=command_spec.log_path,
            command=command_spec.command,
            cwd=command_spec.cwd,
        )

    def status_from_pid_file(self, pid_file: Path) -> ProcessStatus:
        pid_file = pid_file.expanduser()
        if not pid_file.exists():
            return ProcessStatus(None, False, pid_file, "PID file does not exist.")
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except ValueError:
            return ProcessStatus(None, False, pid_file, "PID file does not contain a valid integer.")
        running = self.is_running(pid)
        message = "Process is running." if running else "Process is not running."
        return ProcessStatus(pid, running, pid_file, message)

    def is_running(self, pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    def terminate(self, pid: int) -> None:
        """Terminate a process only when explicitly called by future CLI/API code."""

        if os.name == "nt":
            os.kill(pid, signal.CTRL_BREAK_EVENT)
        else:
            os.kill(pid, signal.SIGTERM)

    def _merged_env(self, updates: dict[str, str]) -> dict[str, str]:
        env = os.environ.copy()
        for key, value in updates.items():
            if key == "PYTHONPATH" and env.get("PYTHONPATH"):
                env[key] = value + os.pathsep + env[key]
            else:
                env[key] = value
        return env
