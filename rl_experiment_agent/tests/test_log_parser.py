from agent.anomaly_detector import AnomalyDetector
from agent.log_parser import LogParser
from agent.metric_extractor import MetricExtractor


def test_parse_metrics_and_anomalies() -> None:
    log_text = "\n".join(
        [
            "Episode 1 reward=-10.5 success=True collision=False timeout=False steps=80",
            "Episode 2 reward=-20 success=False collision=True timeout=False steps=120",
            "Episode 3 reward=-15 success=False collision=False timeout=True steps=150",
            "Traceback (most recent call last):",
            "ModuleNotFoundError: No module named 'irsim'",
        ]
    )

    parsed = LogParser().parse_text(log_text)
    metrics = MetricExtractor(final_window=2).extract(parsed)
    anomalies = AnomalyDetector({"min_episodes_for_rate_checks": 1}).detect(metrics, parsed)

    assert metrics["total_episodes"] == 3
    assert metrics["success_count"] == 1
    assert metrics["collision_count"] == 1
    assert metrics["timeout_count"] == 1
    assert metrics["avg_steps_to_goal"] == 80
    assert any(item.type == "module_import_error" for item in anomalies)
