from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agent.experiment_agent import ExperimentAgent, JsonEncoder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="IR-SIM RL experiment automation agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Build and start a training process")
    run_parser.add_argument("--config", required=True, help="Path to YAML experiment config")

    analyze_parser = subparsers.add_parser("analyze", help="Analyze an existing training log")
    analyze_parser.add_argument("--log", required=True, help="Path to training log")
    analyze_parser.add_argument("--config", required=True, help="Path to YAML experiment config")

    status_parser = subparsers.add_parser("status", help="Check whether a PID from file is running")
    status_parser.add_argument("--pid-file", required=True, help="Path to PID file")
    status_parser.add_argument("--config", default="configs/example_experiment.yaml", help="Config used for path resolution")

    build_parser_cmd = subparsers.add_parser("build-command", help="Print the training command")
    build_parser_cmd.add_argument("--config", required=True, help="Path to YAML experiment config")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "build-command":
            agent = ExperimentAgent(args.config)
            spec = agent.build_command()
            print(spec.command)
            print(json.dumps({"cwd": str(spec.cwd), "log_path": str(spec.log_path), "pid_file": str(spec.pid_file), "env": spec.env}, indent=2))
            return 0

        if args.command == "run":
            agent = ExperimentAgent(args.config)
            result = agent.run()
            print(json.dumps(result, cls=JsonEncoder, indent=2))
            return 0

        if args.command == "analyze":
            agent = ExperimentAgent(args.config)
            result = agent.analyze(args.log)
            print(_analysis_summary(result))
            return 0

        if args.command == "status":
            agent = ExperimentAgent(args.config)
            status = agent.status(Path(args.pid_file))
            print(json.dumps(status, cls=JsonEncoder, indent=2))
            return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 1


def _analysis_summary(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    summary = {
        "experiment_name": result["experiment_name"],
        "total_episodes": metrics.get("total_episodes"),
        "success_rate": metrics.get("success_rate"),
        "collision_rate": metrics.get("collision_rate"),
        "timeout_rate": metrics.get("timeout_rate"),
        "avg_reward": metrics.get("avg_reward"),
        "final_avg_reward": metrics.get("final_avg_reward"),
        "anomaly_count": len(result["anomalies"]),
        "collaboration_agents": [step.get("agent_name") for step in result.get("collaboration_trace", [])],
        "report_path": result["report_path"],
        "figures": result["figures"],
    }
    return json.dumps(summary, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    raise SystemExit(main())
