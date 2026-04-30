from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
from statistics import mean
from typing import Any

from .log_parser import EpisodeRecord, ParsedLog


class MetricExtractor:
    """Convert parsed episode records into aggregate experiment metrics."""

    def __init__(self, final_window: int = 10) -> None:
        self.final_window = max(final_window, 1)

    def extract(self, parsed_log: ParsedLog) -> dict[str, Any]:
        episodes = self._deduplicate(parsed_log.episodes)
        total_episodes = len(episodes)
        rewards = [record.reward for record in episodes if record.reward is not None]
        successful_steps = [record.steps for record in episodes if record.success is True and record.steps is not None]

        success_count = sum(1 for record in episodes if record.success is True)
        collision_count = sum(1 for record in episodes if record.collision is True)
        timeout_count = sum(1 for record in episodes if record.timeout is True)

        metrics: dict[str, Any] = {
            "total_episodes": total_episodes,
            "success_count": success_count,
            "collision_count": collision_count,
            "timeout_count": timeout_count,
            "success_rate": self._safe_rate(success_count, total_episodes),
            "collision_rate": self._safe_rate(collision_count, total_episodes),
            "timeout_rate": self._safe_rate(timeout_count, total_episodes),
            "avg_steps_to_goal": mean(successful_steps) if successful_steps else None,
            "avg_reward": mean(rewards) if rewards else None,
            "final_avg_reward": mean(rewards[-self.final_window :]) if rewards else None,
            "reward_series": rewards,
            "episodes": [asdict(record) for record in episodes],
        }
        return metrics

    def _deduplicate(self, episodes: list[EpisodeRecord]) -> list[EpisodeRecord]:
        records: OrderedDict[int | str, EpisodeRecord] = OrderedDict()
        synthetic_index = 0
        for record in episodes:
            if record.episode is None:
                key: int | str = f"line-{synthetic_index}"
                synthetic_index += 1
                records[key] = record
                continue

            existing = records.get(record.episode)
            if existing is None:
                records[record.episode] = record
            else:
                records[record.episode] = self._merge(existing, record)
        return list(records.values())

    def _merge(self, older: EpisodeRecord, newer: EpisodeRecord) -> EpisodeRecord:
        return EpisodeRecord(
            episode=newer.episode if newer.episode is not None else older.episode,
            reward=newer.reward if newer.reward is not None else older.reward,
            success=newer.success if newer.success is not None else older.success,
            collision=newer.collision if newer.collision is not None else older.collision,
            timeout=newer.timeout if newer.timeout is not None else older.timeout,
            steps=newer.steps if newer.steps is not None else older.steps,
            raw_line=newer.raw_line,
        )

    def _safe_rate(self, count: int, total: int) -> float:
        if total == 0:
            return 0.0
        return count / total
