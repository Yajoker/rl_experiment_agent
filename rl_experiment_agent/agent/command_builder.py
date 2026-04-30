from __future__ import annotations

import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CommandSpec:
    """Concrete command and execution metadata derived from a YAML config."""

    argv: list[str]
    command: str
    env: dict[str, str]
    cwd: Path
    log_path: Path | None
    pid_file: Path | None


class CommandBuilder:
    """Build training commands from experiment configuration."""

    def __init__(self, config: dict[str, Any], project_root: Path) -> None:
        self.config = config
        self.project_root = project_root

    def build(self) -> CommandSpec:
        runtime = self.config.get("runtime", {}) or {}
        training = self.config.get("training", {}) or {}

        cwd = self._resolve_path(runtime.get("cwd", ".")).resolve()
        python_exec = str(runtime.get("python", "python"))
        entrypoint = str(training.get("entrypoint", "train.py"))
        unbuffered = bool(runtime.get("unbuffered", True))

        inner_argv: list[str] = [python_exec]
        if unbuffered:
            inner_argv.append("-u")
        inner_argv.append(entrypoint)
        inner_argv.extend(self._format_args(training.get("args", {}) or {}))
        inner_argv.extend(str(item) for item in training.get("extra_args", []) or [])

        if bool(runtime.get("use_poetry", False)):
            inner_argv = ["poetry", "run", *inner_argv]

        argv = inner_argv
        if bool(runtime.get("use_xvfb", False)):
            xvfb_args = [str(item) for item in runtime.get("xvfb_args", ["-a"]) or []]
            argv = ["xvfb-run", *xvfb_args, *argv]

        log_path = self._optional_path(runtime.get("log_path") or runtime.get("output_log"))
        pid_file = self._optional_path(runtime.get("pid_file"))
        env = self._build_env(runtime)
        command = self._build_shell_command(argv, env, log_path, bool(runtime.get("use_nohup", False)))

        return CommandSpec(
            argv=argv,
            command=command,
            env=env,
            cwd=cwd,
            log_path=log_path,
            pid_file=pid_file,
        )

    def _build_env(self, runtime: dict[str, Any]) -> dict[str, str]:
        env: dict[str, str] = {}
        config_env = runtime.get("env", {}) or {}
        for key, value in config_env.items():
            env[str(key)] = str(value)

        pythonpath = runtime.get("pythonpath", []) or []
        if isinstance(pythonpath, (str, Path)):
            pythonpath = [pythonpath]
        pythonpath_entries = [str(self._resolve_path(item).resolve()) for item in pythonpath]
        if pythonpath_entries:
            env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
        return env

    def _format_args(self, args: dict[str, Any]) -> list[str]:
        formatted: list[str] = []
        for raw_key, value in args.items():
            key = str(raw_key)
            flag = "--" + key.replace("_", "-")
            if value is None:
                continue
            if isinstance(value, bool):
                if value:
                    formatted.append(flag)
                continue
            if isinstance(value, (list, tuple)):
                for item in value:
                    formatted.extend([flag, str(item)])
                continue
            formatted.extend([flag, str(value)])
        return formatted

    def _build_shell_command(
        self,
        argv: list[str],
        env: dict[str, str],
        log_path: Path | None,
        use_nohup: bool,
    ) -> str:
        command = " ".join(shlex.quote(item) for item in argv)
        prefixes = [f"{key}={shlex.quote(value)}" for key, value in env.items()]
        if prefixes:
            command = " ".join(prefixes + [command])

        if use_nohup:
            if log_path is not None:
                return f"nohup {command} > {shlex.quote(str(log_path))} 2>&1 &"
            return f"nohup {command} >/dev/null 2>&1 &"
        if log_path is not None:
            return f"{command} > {shlex.quote(str(log_path))} 2>&1"
        return command

    def _optional_path(self, value: Any) -> Path | None:
        if value in (None, ""):
            return None
        return self._resolve_path(value)

    def _resolve_path(self, value: Any) -> Path:
        path = Path(str(value)).expanduser()
        if path.is_absolute():
            return path
        return self.project_root / path
