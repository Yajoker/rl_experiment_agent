from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EpisodeRecord:
    episode: int | None
    reward: float | None
    success: bool | None
    collision: bool | None
    timeout: bool | None
    steps: int | None
    raw_line: str


@dataclass
class LogIssue:
    kind: str
    message: str
    line_number: int
    raw_line: str


@dataclass
class ParsedLog:
    episodes: list[EpisodeRecord]
    issues: list[LogIssue]
    total_lines: int
    last_lines: list[str]
    clean_exit: bool


class LogParser:
    """Regex-based parser for common RL training log formats."""

    EPISODE_RE = re.compile(r"\b(?:episode|ep)\s*[\[#:= ]+\s*(?P<value>\d+)\b", re.IGNORECASE)
    REWARD_RE = re.compile(
        r"\b(?:reward|return|episode_reward|ep_reward|r)\b\s*[:= ]\s*(?P<value>[-+]?\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )
    STEPS_RE = re.compile(
        r"\b(?:steps?|step_count|episode_length|length)\b\s*[:= ]\s*(?P<value>\d+)\b",
        re.IGNORECASE,
    )
    BOOL_PATTERNS = {
        "success": re.compile(r"\b(?:success|successful|goal_reached)\b\s*[:= ]\s*(true|false|1|0|yes|no)", re.IGNORECASE),
        "collision": re.compile(r"\b(?:collision|collided)\b\s*[:= ]\s*(true|false|1|0|yes|no)", re.IGNORECASE),
        "timeout": re.compile(r"\b(?:timeout|time_out|timed_out)\b\s*[:= ]\s*(true|false|1|0|yes|no)", re.IGNORECASE),
    }
    TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\):")
    IMPORT_ERROR_RE = re.compile(r"\b(?:ImportError|ModuleNotFoundError|No module named)\b", re.IGNORECASE)
    RENDER_ERROR_RE = re.compile(
        r"\b(?:xvfb|qt\.qpa|xcb|pygame\.error|opengl|glx|no available video device|XDG_RUNTIME_DIR|cannot connect to display|display is not set|failed to initialize display)\b",
        re.IGNORECASE,
    )
    PROCESS_STOP_RE = re.compile(r"\b(?:killed|segmentation fault|terminated|exit code|KeyboardInterrupt)\b", re.IGNORECASE)
    EXCEPTION_RE = re.compile(r"\b(?:Exception|RuntimeError|ValueError|TypeError|AssertionError|Error)\b", re.IGNORECASE)
    CLEAN_EXIT_RE = re.compile(r"\b(?:training complete|completed|finished|done training|saved model)\b", re.IGNORECASE)

    def parse_file(self, log_path: Path) -> ParsedLog:
        if not log_path.exists():
            raise FileNotFoundError(f"Log file not found: {log_path}")
        text = log_path.read_text(encoding="utf-8", errors="replace")
        return self.parse_text(text)

    def parse_text(self, text: str) -> ParsedLog:
        episodes: list[EpisodeRecord] = []
        issues: list[LogIssue] = []
        lines = text.splitlines()

        for line_number, line in enumerate(lines, start=1):
            maybe_record = self._parse_episode_line(line)
            if maybe_record is not None:
                episodes.append(maybe_record)

            issue = self._parse_issue(line, line_number)
            if issue is not None:
                issues.append(issue)

        last_lines = lines[-80:]
        clean_exit = any(self.CLEAN_EXIT_RE.search(line) for line in last_lines)
        return ParsedLog(
            episodes=episodes,
            issues=issues,
            total_lines=len(lines),
            last_lines=last_lines,
            clean_exit=clean_exit,
        )

    def _parse_episode_line(self, line: str) -> EpisodeRecord | None:
        episode_match = self.EPISODE_RE.search(line)
        reward_match = self.REWARD_RE.search(line)
        status_hint = any(word in line.lower() for word in ("success", "collision", "timeout", "goal", "collided"))
        if episode_match is None and reward_match is None and not status_hint:
            return None

        episode = int(episode_match.group("value")) if episode_match else None
        reward = float(reward_match.group("value")) if reward_match else None
        steps_match = self.STEPS_RE.search(line)
        steps = int(steps_match.group("value")) if steps_match else None

        success = self._parse_bool("success", line)
        collision = self._parse_bool("collision", line)
        timeout = self._parse_bool("timeout", line)

        lower = line.lower()
        if success is None and ("goal reached" in lower or "reached goal" in lower):
            success = True
        if collision is None and ("collided" in lower or "collision detected" in lower):
            collision = True
        if timeout is None and ("timed out" in lower or "time limit reached" in lower):
            timeout = True

        if episode is None and reward is None and success is None and collision is None and timeout is None and steps is None:
            return None
        return EpisodeRecord(
            episode=episode,
            reward=reward,
            success=success,
            collision=collision,
            timeout=timeout,
            steps=steps,
            raw_line=line,
        )

    def _parse_bool(self, key: str, line: str) -> bool | None:
        match = self.BOOL_PATTERNS[key].search(line)
        if match is None:
            return None
        return match.group(1).lower() in {"true", "1", "yes"}

    def _parse_issue(self, line: str, line_number: int) -> LogIssue | None:
        if self.TRACEBACK_RE.search(line):
            return LogIssue("traceback", "Python traceback detected.", line_number, line)
        if self.IMPORT_ERROR_RE.search(line):
            return LogIssue("import_error", "Module import error detected.", line_number, line)
        if self.RENDER_ERROR_RE.search(line):
            return LogIssue("render_error", "Rendering or display error detected.", line_number, line)
        if self.PROCESS_STOP_RE.search(line):
            return LogIssue("process_stop", "Process interruption indicator detected.", line_number, line)
        if self.EXCEPTION_RE.search(line):
            return LogIssue("exception", "Exception or error detected.", line_number, line)
        return None
