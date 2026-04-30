from uuid import uuid4
from pathlib import Path

from agent.multi_agent_coordinator import MultiAgentAnalysisCoordinator


def test_multi_agent_coordinator_generates_trace_and_report() -> None:
    test_root = Path("outputs/test_runs") / f"multi_agent_{uuid4().hex}"
    test_root = test_root.resolve()
    test_root.mkdir(parents=True)

    log_path = test_root / "train.log"
    log_path.write_text(
        "\n".join(
            [
                "Episode 1 reward=-30 success=False collision=True timeout=False steps=120",
                "Episode 2 reward=-10 success=True collision=False timeout=False steps=80",
                "Training complete",
            ]
        ),
        encoding="utf-8",
    )
    config = {
        "metrics": {"final_window": 2},
        "thresholds": {"min_episodes_for_rate_checks": 1, "high_collision_rate": 0.4},
    }

    result = MultiAgentAnalysisCoordinator(
        config=config,
        experiment_name="tmp_experiment",
        command="python train.py",
        figures_dir=test_root / "figures",
        reports_dir=test_root / "reports",
    ).analyze(log_path)

    assert result["metrics"]["total_episodes"] == 2
    assert len(result["collaboration_trace"]) == 6
    assert result["collaboration_trace"][0]["agent_name"] == "LogParsingAgent"
    assert (test_root / "figures" / "tmp_experiment_reward_curve.png").exists()
    report_path = next((test_root / "reports").glob("*.md"))
    assert "Multi-Agent Collaboration Trace" in report_path.read_text(encoding="utf-8")
