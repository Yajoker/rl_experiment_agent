from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from .anomaly_detector import Anomaly, AnomalyDetector
from .diagnosis_engine import DiagnosisEngine
from .log_parser import LogParser, ParsedLog
from .metric_extractor import MetricExtractor
from .report_generator import ReportGenerator
from .visualizer import Visualizer


@dataclass(frozen=True)
class AgentStepResult:
    """One specialist agent's contribution to the analysis workflow."""

    agent_name: str
    role: str
    status: str
    summary: str
    outputs: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisContext:
    """Shared state passed among in-process specialist agents."""

    config: dict[str, Any]
    experiment_name: str
    log_path: Path
    command: str | None
    figures_dir: Path
    reports_dir: Path
    parsed_log: ParsedLog | None = None
    metrics: dict[str, Any] | None = None
    anomalies: list[Anomaly] | None = None
    anomaly_dicts: list[dict[str, Any]] | None = None
    diagnoses: list[dict[str, Any]] | None = None
    figures: list[Path] | None = None
    report_path: Path | None = None


class SpecialistAgent(Protocol):
    name: str
    role: str

    def run(self, context: AnalysisContext) -> AgentStepResult:
        ...


class LogParsingAgent:
    name = "LogParsingAgent"
    role = "Read training logs and extract episode records plus raw error signals."

    def run(self, context: AnalysisContext) -> AgentStepResult:
        parsed_log = LogParser().parse_file(context.log_path)
        context.parsed_log = parsed_log
        return AgentStepResult(
            self.name,
            self.role,
            "ok",
            f"Parsed {len(parsed_log.episodes)} episode records and {len(parsed_log.issues)} log issues.",
            {
                "episode_records": len(parsed_log.episodes),
                "log_issues": len(parsed_log.issues),
                "total_lines": parsed_log.total_lines,
                "clean_exit": parsed_log.clean_exit,
            },
        )


class MetricAnalysisAgent:
    name = "MetricAnalysisAgent"
    role = "Aggregate parsed episode records into experiment-level metrics."

    def __init__(self, final_window: int) -> None:
        self.final_window = final_window

    def run(self, context: AnalysisContext) -> AgentStepResult:
        if context.parsed_log is None:
            raise RuntimeError("MetricAnalysisAgent requires parsed_log.")
        metrics = MetricExtractor(final_window=self.final_window).extract(context.parsed_log)
        context.metrics = metrics
        return AgentStepResult(
            self.name,
            self.role,
            "ok",
            "Computed success, collision, timeout, reward, and step metrics.",
            {
                "total_episodes": metrics.get("total_episodes"),
                "success_rate": metrics.get("success_rate"),
                "collision_rate": metrics.get("collision_rate"),
                "timeout_rate": metrics.get("timeout_rate"),
                "final_avg_reward": metrics.get("final_avg_reward"),
            },
        )


class AnomalyReviewAgent:
    name = "AnomalyReviewAgent"
    role = "Check metrics and log issues against anomaly rules."

    def __init__(self, thresholds: dict[str, Any]) -> None:
        self.thresholds = thresholds

    def run(self, context: AnalysisContext) -> AgentStepResult:
        if context.parsed_log is None or context.metrics is None:
            raise RuntimeError("AnomalyReviewAgent requires parsed_log and metrics.")
        anomalies = AnomalyDetector(self.thresholds).detect(context.metrics, context.parsed_log)
        context.anomalies = anomalies
        context.anomaly_dicts = [anomaly.to_dict() for anomaly in anomalies]
        return AgentStepResult(
            self.name,
            self.role,
            "ok",
            f"Detected {len(anomalies)} anomalies.",
            {"anomaly_types": [anomaly.type for anomaly in anomalies]},
        )


class DiagnosisAgent:
    name = "DiagnosisAgent"
    role = "Translate anomaly types into likely causes and modification suggestions."

    def run(self, context: AnalysisContext) -> AgentStepResult:
        if context.anomalies is None:
            raise RuntimeError("DiagnosisAgent requires anomalies.")
        diagnoses = DiagnosisEngine().diagnose(context.anomalies)
        context.diagnoses = diagnoses
        return AgentStepResult(
            self.name,
            self.role,
            "ok",
            f"Generated {len(diagnoses)} diagnosis entries.",
            {"diagnosis_types": [item["type"] for item in diagnoses]},
        )


class VisualizationAgent:
    name = "VisualizationAgent"
    role = "Generate reward and metric figures for the report."

    def run(self, context: AnalysisContext) -> AgentStepResult:
        if context.metrics is None:
            raise RuntimeError("VisualizationAgent requires metrics.")
        figures = Visualizer(context.figures_dir).plot_all(context.metrics, context.experiment_name)
        context.figures = figures
        return AgentStepResult(
            self.name,
            self.role,
            "ok",
            f"Generated {len(figures)} figures.",
            {"figures": [str(path) for path in figures]},
        )


class ReportWritingAgent:
    name = "ReportWritingAgent"
    role = "Assemble metrics, figures, anomalies, diagnoses, and collaboration trace into Markdown."

    def run(self, context: AnalysisContext) -> AgentStepResult:
        if context.parsed_log is None or context.metrics is None:
            raise RuntimeError("ReportWritingAgent requires parsed_log and metrics.")
        report_config = dict(context.config)
        report_config["_parsed_total_lines"] = context.parsed_log.total_lines
        trace = list(report_config.get("_collaboration_trace", []))
        report_trace_step = AgentStepResult(
            self.name,
            self.role,
            "ok",
            "Generated Markdown experiment report.",
            {"report_path": "current report"},
        ).to_dict()
        trace.append(report_trace_step)
        report_path = ReportGenerator(context.reports_dir).generate(
            experiment_name=context.experiment_name,
            config=report_config,
            log_path=context.log_path,
            metrics=context.metrics,
            anomalies=context.anomaly_dicts or [],
            diagnoses=context.diagnoses or [],
            figures=context.figures or [],
            command=context.command,
            collaboration_trace=trace,
        )
        context.report_path = report_path
        return AgentStepResult(
            self.name,
            self.role,
            "ok",
            "Generated Markdown experiment report.",
            {"report_path": str(report_path)},
        )


class MultiAgentAnalysisCoordinator:
    """Coordinate deterministic in-process specialist agents for analysis."""

    def __init__(
        self,
        config: dict[str, Any],
        experiment_name: str,
        command: str | None,
        figures_dir: Path,
        reports_dir: Path,
    ) -> None:
        metrics_config = config.get("metrics", {}) or {}
        thresholds = config.get("thresholds", {}) or {}
        self.config = config
        self.experiment_name = experiment_name
        self.command = command
        self.figures_dir = figures_dir
        self.reports_dir = reports_dir
        self.specialists: list[SpecialistAgent] = [
            LogParsingAgent(),
            MetricAnalysisAgent(final_window=int(metrics_config.get("final_window", 10))),
            AnomalyReviewAgent(thresholds),
            DiagnosisAgent(),
            VisualizationAgent(),
        ]

    def analyze(self, log_path: Path) -> dict[str, Any]:
        context = AnalysisContext(
            config=self.config,
            experiment_name=self.experiment_name,
            log_path=log_path,
            command=self.command,
            figures_dir=self.figures_dir,
            reports_dir=self.reports_dir,
        )
        trace: list[dict[str, Any]] = []

        for specialist in self.specialists:
            step = specialist.run(context)
            trace.append(step.to_dict())

        context.config["_collaboration_trace"] = trace
        report_step = ReportWritingAgent().run(context)
        trace.append(report_step.to_dict())

        if context.parsed_log is None or context.metrics is None or context.report_path is None:
            raise RuntimeError("Multi-agent analysis did not produce required outputs.")

        return {
            "experiment_name": context.experiment_name,
            "log_path": str(context.log_path),
            "metrics": context.metrics,
            "anomalies": context.anomaly_dicts or [],
            "diagnoses": context.diagnoses or [],
            "figures": [str(path) for path in context.figures or []],
            "report_path": str(context.report_path),
            "parsed_total_lines": context.parsed_log.total_lines,
            "clean_exit": context.parsed_log.clean_exit,
            "collaboration_trace": trace,
        }
