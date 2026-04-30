from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from .command_builder import CommandBuilder, CommandSpec
from .multi_agent_coordinator import MultiAgentAnalysisCoordinator
from .process_manager import ProcessManager, ProcessStartResult, ProcessStatus


class ExperimentAgent:
    """Facade that connects command building, process control, and analysis."""

    def __init__(self, config_path: Path | str, project_root: Path | None = None) -> None:
        self.project_root = project_root or Path(__file__).resolve().parents[1]
        self.config_path = self._resolve_path(config_path)
        self.config = self._load_config(self.config_path)

    def build_command(self) -> CommandSpec:
        return CommandBuilder(self.config, self.project_root).build()

    def run(self) -> ProcessStartResult:
        command_spec = self.build_command()
        return ProcessManager().start(command_spec)

    def status(self, pid_file: Path | str) -> ProcessStatus:
        return ProcessManager().status_from_pid_file(self._resolve_path(pid_file))

    def analyze(self, log_path: Path | str) -> dict[str, Any]:
        resolved_log_path = self._resolve_path(log_path)
        experiment_name = self.experiment_name
        figures_dir = self._output_path("figures_dir", "outputs/figures")
        reports_dir = self._output_path("reports_dir", "outputs/reports")
        command = self.build_command().command
        coordinator = MultiAgentAnalysisCoordinator(
            config=dict(self.config),
            experiment_name=experiment_name,
            command=command,
            figures_dir=figures_dir,
            reports_dir=reports_dir,
        )
        return coordinator.analyze(resolved_log_path)

    @property
    def experiment_name(self) -> str:
        experiment = self.config.get("experiment", {}) or {}
        return str(experiment.get("name", "ir_sim_experiment"))

    def _output_path(self, key: str, default: str) -> Path:
        outputs = self.config.get("outputs", {}) or {}
        return self._resolve_path(outputs.get(key, default))

    def _load_config(self, config_path: Path) -> dict[str, Any]:
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        try:
            with config_path.open("r", encoding="utf-8") as file_obj:
                data = yaml.safe_load(file_obj) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML config: {config_path}") from exc
        if not isinstance(data, dict):
            raise ValueError("Config root must be a YAML mapping.")
        return data

    def _resolve_path(self, value: Path | str) -> Path:
        path = Path(value).expanduser()
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()


class JsonEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        try:
            return asdict(obj)
        except TypeError:
            return super().default(obj)
