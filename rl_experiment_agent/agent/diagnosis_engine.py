from __future__ import annotations

from typing import Any

from .anomaly_detector import Anomaly


class DiagnosisEngine:
    """Map anomaly types to concise natural-language diagnosis and suggestions."""

    DIAGNOSES: dict[str, tuple[str, list[str]]] = {
        "high_collision_rate": (
            "The policy is likely taking unsafe actions or the obstacle penalty is too weak.",
            [
                "Increase collision penalty or safety distance in the reward function.",
                "Check lidar/obstacle observations and coordinate transforms.",
                "Reduce exploration noise after warm-up or lower the learning rate.",
            ],
        ),
        "high_timeout_rate": (
            "The robot often fails to reach the goal within the episode horizon.",
            [
                "Increase max episode steps only after confirming the policy can make progress.",
                "Review goal reward shaping and sparse terminal rewards.",
                "Check whether the global/local planner produces reachable intermediate goals.",
            ],
        ),
        "low_success_rate": (
            "The current training run is not reliably solving the navigation task.",
            [
                "Start from easier maps or slower dynamic obstacles for curriculum training.",
                "Verify reset logic, goal sampling, and observation normalization.",
                "Compare against a known-good seed and baseline configuration.",
            ],
        ),
        "reward_not_converging": (
            "The reward trend does not show enough late-stage improvement.",
            [
                "Inspect reward scale and clipping; unstable scales can hide learning progress.",
                "Increase training horizon or tune actor/critic learning rates.",
                "Check replay buffer size, batch size, and target-network update settings.",
            ],
        ),
        "module_import_error": (
            "The training process cannot import one or more Python modules.",
            [
                "Check PYTHONPATH entries in the YAML config.",
                "Install missing packages in the active environment.",
                "Run the generated build-command from the configured working directory.",
            ],
        ),
        "irsim_render_error": (
            "IR-SIM or its rendering backend appears to need a display environment.",
            [
                "Enable runtime.use_xvfb on Linux headless servers.",
                "Disable rendering during training when visual output is not required.",
                "Check Qt, pygame, OpenGL, and display driver dependencies.",
            ],
        ),
        "process_interrupted": (
            "The process log contains an exception, traceback, or interruption marker.",
            [
                "Open the referenced log line and inspect the first traceback frame from user code.",
                "Check memory usage and simulator reset failures.",
                "Re-run a short debug job with fewer parallel environments.",
            ],
        ),
    }

    def diagnose(self, anomalies: list[Anomaly]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for anomaly in anomalies:
            reason, suggestions = self.DIAGNOSES.get(
                anomaly.type,
                ("No specific diagnosis rule is available for this anomaly.", ["Inspect the raw log around the evidence line."]),
            )
            results.append(
                {
                    "type": anomaly.type,
                    "severity": anomaly.severity,
                    "reason": reason,
                    "suggestions": suggestions,
                    "evidence": anomaly.evidence,
                }
            )
        return results
