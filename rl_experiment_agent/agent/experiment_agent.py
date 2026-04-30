from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from .anomaly_detector import AnomalyDetector
from .command_builder import CommandBuilder, CommandSpec
from .diagnosis_engine import DiagnosisEngine
from .log_parser import LogParser
from .metric_extractor import MetricExtractor
from .process_manager import ProcessManager, ProcessStartResult, ProcessStatus
from .report_generator import ReportGenerator
from .visualizer import Visualizer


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
        parser = LogParser()
        parsed = parser.parse_file(resolved_log_path)

        metrics_config = self.config.get("metrics", {}) or {}
        metrics = MetricExtractor(final_window=int(metrics_config.get("final_window", 10))).extract(parsed)

        anomalies = AnomalyDetector(self.config.get("thresholds", {}) or {}).detect(metrics, parsed)
        anomaly_dicts = [anomaly.to_dict() for anomaly in anomalies]
        diagnoses = DiagnosisEngine().diagnose(anomalies)

        experiment_name = self.experiment_name
        figures_dir = self._output_path("figures_dir", "outputs/figures")
        reports_dir = self._output_path("reports_dir", "outputs/reports")

        figures = Visualizer(figures_dir).plot_all(metrics, experiment_name)
        command = self.build_command().command

        report_config = dict(self.config)
        report_config["_parsed_total_lines"] = parsed.total_lines
        report_path = ReportGenerator(reports_dir).generate(
            experiment_name=experiment_name,
            config=report_config,
            log_path=resolved_log_path,
            metrics=metrics,
            anomalies=anomaly_dicts,
            diagnoses=diagnoses,
            figures=figures,
            command=command,
        )

        return {
            "experiment_name": experiment_name,
            "log_path": str(resolved_log_path),
            "metrics": metrics,
            "anomalies": anomaly_dicts,
            "diagnoses": diagnoses,
            "figures": [str(path) for path in figures],
            "report_path": str(report_path),
            "parsed_total_lines": parsed.total_lines,
            "clean_exit": parsed.clean_exit,
        }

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
