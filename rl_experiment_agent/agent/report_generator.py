from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any


class ReportGenerator:
    """Generate Markdown reports for analyzed experiments."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        experiment_name: str,
        config: dict[str, Any],
        log_path: Path,
        metrics: dict[str, Any],
        anomalies: list[dict[str, Any]],
        diagnoses: list[dict[str, Any]],
        figures: list[Path],
        command: str | None = None,
        collaboration_trace: list[dict[str, Any]] | None = None,
    ) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = self.output_dir / f"{self._slug(experiment_name)}_{timestamp}.md"
        report_path.write_text(
            self._render(
                experiment_name,
                config,
                log_path,
                metrics,
                anomalies,
                diagnoses,
                figures,
                command,
                collaboration_trace or [],
            ),
            encoding="utf-8",
        )
        return report_path

    def _render(
        self,
        experiment_name: str,
        config: dict[str, Any],
        log_path: Path,
        metrics: dict[str, Any],
        anomalies: list[dict[str, Any]],
        diagnoses: list[dict[str, Any]],
        figures: list[Path],
        command: str | None,
        collaboration_trace: list[dict[str, Any]],
    ) -> str:
        generated_at = datetime.now().isoformat(timespec="seconds")
        metric_rows = [
            ("total_episodes", metrics.get("total_episodes")),
            ("success_count", metrics.get("success_count")),
            ("collision_count", metrics.get("collision_count")),
            ("timeout_count", metrics.get("timeout_count")),
            ("success_rate", self._format_rate(metrics.get("success_rate"))),
            ("collision_rate", self._format_rate(metrics.get("collision_rate"))),
            ("timeout_rate", self._format_rate(metrics.get("timeout_rate"))),
            ("avg_steps_to_goal", self._format_float(metrics.get("avg_steps_to_goal"))),
            ("avg_reward", self._format_float(metrics.get("avg_reward"))),
            ("final_avg_reward", self._format_float(metrics.get("final_avg_reward"))),
        ]

        lines = [
            f"# Experiment Report: {experiment_name}",
            "",
            f"- Generated at: `{generated_at}`",
            f"- Log file: `{log_path}`",
            f"- Total log lines: `{config.get('_parsed_total_lines', 'unknown')}`",
            "",
        ]
        if command:
            lines.extend(["## Training Command", "", "```bash", command, "```", ""])

        lines.extend(["## Multi-Agent Collaboration Trace", ""])
        if collaboration_trace:
            lines.extend(["| Agent | Role | Status | Summary |", "| --- | --- | --- | --- |"])
            for step in collaboration_trace:
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            self._escape_table(str(step.get("agent_name", "unknown"))),
                            self._escape_table(str(step.get("role", ""))),
                            self._escape_table(str(step.get("status", ""))),
                            self._escape_table(str(step.get("summary", ""))),
                        ]
                    )
                    + " |"
                )
        else:
            lines.append("Single-agent analysis path or no collaboration trace was recorded.")
        lines.append("")

        lines.extend(["## Metrics", "", "| Metric | Value |", "| --- | --- |"])
        for key, value in metric_rows:
            lines.append(f"| {key} | {value} |")
        lines.append("")

        lines.extend(["## Figures", ""])
        if figures:
            for figure in figures:
                relative = self._relative_to_report(figure)
                lines.append(f"![{figure.stem}]({relative})")
        else:
            lines.append("No figures were generated.")
        lines.append("")

        lines.extend(["## Anomalies", ""])
        if anomalies:
            for item in anomalies:
                lines.append(f"- **{item['severity']} / {item['type']}**: {item['message']} Evidence: `{item['evidence']}`")
        else:
            lines.append("No anomalies detected by the configured rules.")
        lines.append("")

        lines.extend(["## Diagnosis And Suggestions", ""])
        if diagnoses:
            for item in diagnoses:
                lines.append(f"### {item['type']} ({item['severity']})")
                lines.append("")
                lines.append(item["reason"])
                lines.append("")
                for suggestion in item["suggestions"]:
                    lines.append(f"- {suggestion}")
                lines.append("")
                lines.append(f"Evidence: `{item['evidence']}`")
                lines.append("")
        else:
            lines.append("No diagnosis is needed.")
            lines.append("")

        config_for_report = {key: value for key, value in config.items() if not key.startswith("_")}
        lines.extend(["## Config Snapshot", "", "```json", json.dumps(config_for_report, indent=2, ensure_ascii=False), "```", ""])
        return "\n".join(lines)

    def _relative_to_report(self, path: Path) -> str:
        return os.path.relpath(path.resolve(), start=self.output_dir.resolve()).replace(os.sep, "/")

    def _format_rate(self, value: Any) -> str:
        if value is None:
            return "n/a"
        return f"{float(value):.2%}"

    def _format_float(self, value: Any) -> str:
        if value is None:
            return "n/a"
        return f"{float(value):.3f}"

    def _slug(self, value: str) -> str:
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
        return slug or "experiment"

    def _escape_table(self, value: str) -> str:
        return value.replace("|", "\\|").replace("\n", " ")
