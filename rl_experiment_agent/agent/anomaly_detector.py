from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any

from .log_parser import ParsedLog


@dataclass(frozen=True)
class Anomaly:
    type: str
    severity: str
    message: str
    evidence: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


class AnomalyDetector:
    """Detect common training and environment anomalies from metrics and logs."""

    def __init__(self, thresholds: dict[str, Any] | None = None) -> None:
        self.thresholds = thresholds or {}

    def detect(self, metrics: dict[str, Any], parsed_log: ParsedLog) -> list[Anomaly]:
        anomalies: list[Anomaly] = []
        total_episodes = int(metrics.get("total_episodes", 0) or 0)
        min_episodes = int(self.thresholds.get("min_episodes_for_rate_checks", 5))

        if total_episodes >= min_episodes:
            anomalies.extend(self._detect_rate_anomalies(metrics))
        anomalies.extend(self._detect_reward_anomalies(metrics))
        anomalies.extend(self._detect_log_issues(parsed_log))
        return anomalies

    def _detect_rate_anomalies(self, metrics: dict[str, Any]) -> list[Anomaly]:
        anomalies: list[Anomaly] = []
        collision_threshold = float(self.thresholds.get("high_collision_rate", 0.30))
        timeout_threshold = float(self.thresholds.get("high_timeout_rate", 0.30))
        success_threshold = float(self.thresholds.get("low_success_rate", 0.50))

        collision_rate = float(metrics.get("collision_rate", 0.0) or 0.0)
        timeout_rate = float(metrics.get("timeout_rate", 0.0) or 0.0)
        success_rate = float(metrics.get("success_rate", 0.0) or 0.0)

        if collision_rate >= collision_threshold:
            anomalies.append(
                Anomaly(
                    "high_collision_rate",
                    "warning",
                    "Collision rate is higher than the configured threshold.",
                    f"collision_rate={collision_rate:.3f}, threshold={collision_threshold:.3f}",
                )
            )
        if timeout_rate >= timeout_threshold:
            anomalies.append(
                Anomaly(
                    "high_timeout_rate",
                    "warning",
                    "Timeout rate is higher than the configured threshold.",
                    f"timeout_rate={timeout_rate:.3f}, threshold={timeout_threshold:.3f}",
                )
            )
        if success_rate <= success_threshold:
            anomalies.append(
                Anomaly(
                    "low_success_rate",
                    "warning",
                    "Success rate is lower than the configured threshold.",
                    f"success_rate={success_rate:.3f}, threshold={success_threshold:.3f}",
                )
            )
        return anomalies

    def _detect_reward_anomalies(self, metrics: dict[str, Any]) -> list[Anomaly]:
        rewards = [float(value) for value in metrics.get("reward_series", []) if value is not None]
        window = int(self.thresholds.get("reward_window", 20))
        min_delta = float(self.thresholds.get("reward_min_improvement", 1.0))
        if len(rewards) < max(window * 2, 10):
            return []

        first_avg = mean(rewards[:window])
        final_avg = mean(rewards[-window:])
        if final_avg < first_avg + min_delta:
            return [
                Anomaly(
                    "reward_not_converging",
                    "warning",
                    "Reward does not show enough improvement between early and late windows.",
                    f"first_window_avg={first_avg:.3f}, final_window_avg={final_avg:.3f}, min_delta={min_delta:.3f}",
                )
            ]
        return []

    def _detect_log_issues(self, parsed_log: ParsedLog) -> list[Anomaly]:
        anomalies: list[Anomaly] = []
        issue_by_type = {issue.kind: issue for issue in parsed_log.issues}

        if "import_error" in issue_by_type:
            issue = issue_by_type["import_error"]
            anomalies.append(
                Anomaly(
                    "module_import_error",
                    "critical",
                    "Python module import error was found in the log.",
                    f"line {issue.line_number}: {issue.raw_line}",
                )
            )
        if "render_error" in issue_by_type:
            issue = issue_by_type["render_error"]
            anomalies.append(
                Anomaly(
                    "irsim_render_error",
                    "critical",
                    "Rendering or display related error was found in the log.",
                    f"line {issue.line_number}: {issue.raw_line}",
                )
            )
        if any(kind in issue_by_type for kind in ("traceback", "exception", "process_stop")):
            issue = next(issue_by_type[kind] for kind in ("traceback", "exception", "process_stop") if kind in issue_by_type)
            anomalies.append(
                Anomaly(
                    "process_interrupted",
                    "critical",
                    "The process appears to have stopped due to an exception or interruption.",
                    f"line {issue.line_number}: {issue.raw_line}",
                )
            )
        return anomalies
