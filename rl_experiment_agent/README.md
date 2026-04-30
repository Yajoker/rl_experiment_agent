# rl_experiment_agent

`rl_experiment_agent` is a Python 3.10+ MVP for automating IR-SIM mobile-robot reinforcement-learning experiment analysis.

It can:

- read YAML experiment configs;
- build training commands with `PYTHONPATH`, `poetry`, `xvfb-run`, `nohup`, log paths, and PID paths;
- start training processes and save PID files;
- check whether a saved PID is still running;
- run a deterministic in-process multi-agent analysis workflow;
- parse existing training logs;
- extract reward, success, collision, timeout, and step metrics;
- detect common anomalies;
- generate matplotlib figures;
- generate Markdown experiment reports.

## Multi-Agent Analysis Workflow

The MVP now uses a lightweight multi-agent collaboration pattern during `analyze`.
These are deterministic Python specialist agents, not separate LLM calls and not separate OS processes.

The workflow is:

1. `LogParsingAgent`: reads the training log and extracts episode records plus raw error signals.
2. `MetricAnalysisAgent`: calculates aggregate metrics.
3. `AnomalyReviewAgent`: checks metrics and log issues against configured anomaly rules.
4. `DiagnosisAgent`: maps anomaly types to likely causes and suggestions.
5. `VisualizationAgent`: creates reward and metric figures.
6. `ReportWritingAgent`: writes the final Markdown report.

Each specialist returns a structured step summary. The final analysis result contains `collaboration_trace`, and the Markdown report includes a `Multi-Agent Collaboration Trace` table.

## Installation

```bash
cd rl_experiment_agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or macOS, use:

```bash
source .venv/bin/activate
```

## Config Format

See `configs/example_experiment.yaml`.

Important sections:

- `analysis`: declares the multi-agent analysis mode.
- `experiment`: experiment name and seed.
- `training.entrypoint`: training script, resolved from `runtime.cwd`.
- `training.args`: command-line arguments converted to `--key value`.
- `runtime.cwd`: working directory for the training process.
- `runtime.pythonpath`: paths appended to `PYTHONPATH`.
- `runtime.use_poetry`: wraps the command with `poetry run`.
- `runtime.use_xvfb`: wraps the command with `xvfb-run`.
- `runtime.use_nohup`: prints a nohup-style shell command in `build-command`.
- `runtime.log_path`: file receiving stdout and stderr when `run` starts a process.
- `runtime.pid_file`: file where `run` stores the process PID.
- `thresholds`: anomaly detection thresholds.
- `outputs`: figure and report directories.

Example argument conversion:

```yaml
training:
  entrypoint: train.py
  args:
    seed: 42
    episodes: 500
    use_wandb: true
```

This becomes:

```bash
python -u train.py --seed 42 --episodes 500 --use-wandb
```

## Usage

Build a command without starting training:

```bash
python main.py build-command --config configs/example_experiment.yaml
```

Start training:

```bash
python main.py run --config configs/example_experiment.yaml
```

Analyze an existing log:

```bash
python main.py analyze --log path/to/train.log --config configs/example_experiment.yaml
```

Check process status:

```bash
python main.py status --pid-file outputs/pids/irsim_mvp_example.pid
```

## Expected Log Patterns

The parser accepts common episode lines such as:

```text
Episode 10 reward=-34.5 success=True collision=False timeout=False steps=120
episode=11 reward: -20.0 success: 1 collision: 0 timeout: 0 steps: 95
```

It also detects log issues containing:

- `Traceback`;
- `Exception`, `RuntimeError`, `Error`;
- `ImportError`, `ModuleNotFoundError`, `No module named`;
- display/rendering markers such as `xvfb`, `qt.qpa`, `xcb`, `pygame.error`, `OpenGL`, `GLX`.

## Outputs

Analysis creates:

- reward curve: `outputs/figures/<experiment>_reward_curve.png`;
- metric bar chart: `outputs/figures/<experiment>_metric_bars.png`;
- Markdown report: `outputs/reports/<experiment>_<timestamp>.md`.

## Notes

- `run` starts a process but does not stop it automatically.
- No termination command is exposed in the MVP CLI.
- Relative config paths are resolved from the `rl_experiment_agent` project root.
- `runtime.cwd` controls the working directory used by the training process.
