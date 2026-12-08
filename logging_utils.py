from pathlib import Path
import json
import csv
from datetime import datetime
import os
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
RUNS_ROOT = PROJECT_ROOT / "runs"
STEP_LOGS_ROOT = PROJECT_ROOT / "results" / "step_logs"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _to_yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if text == "" or any(ch in text for ch in [":", "#", "\n", '"', "'"]):
        escaped = text.replace('"', '\\"')
        return f'"{escaped}"'
    return text


def _yaml_lines(value: Any, indent: int = 0) -> list[str]:
    prefix = " " * indent
    if isinstance(value, dict):
        lines: list[str] = []
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                lines.append(f"{prefix}{key}:")
                lines.extend(_yaml_lines(item, indent + 2))
            else:
                lines.append(f"{prefix}{key}: {_to_yaml_scalar(item)}")
        return lines
    if isinstance(value, list):
        lines = []
        for item in value:
            if isinstance(item, (dict, list)):
                lines.append(f"{prefix}-")
                lines.extend(_yaml_lines(item, indent + 2))
            else:
                lines.append(f"{prefix}- {_to_yaml_scalar(item)}")
        return lines
    return [f"{prefix}{_to_yaml_scalar(value)}"]


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    _ensure_dir(path.parent)
    lines = _yaml_lines(payload)
    text = "\n".join(lines) + "\n"
    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    _ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Read parsed JSON objects from a JSONL file, skipping malformed lines."""
    if not path.exists() or not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if limit is not None and len(entries) >= limit:
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                entries.append(row)
    return entries


def _detect_hardware() -> str:
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible and cuda_visible.strip() not in {"", "-1"}:
        first = cuda_visible.split(",")[0].strip()
        return f"cuda:{first}" if first else "cuda:0"
    return "cpu-only"


def _generate_run_id(algo: str, difficulty: str, seed: int) -> str:
    ts = datetime.now().strftime("%Y%m%dT%H%M%S")
    return f"{algo}_{difficulty}_seed{seed}_{ts}"


def create_run_dir(algo: str, difficulty: str, seed: int) -> Path:
    if algo not in {"ppo", "grpo_offline"}:
        raise ValueError(f"Unsupported algo '{algo}'. Expected 'ppo' or 'grpo_offline'.")

    run_dir = RUNS_ROOT / algo / difficulty / f"seed_{seed}"
    _ensure_dir(run_dir)

    if algo == "ppo":
        _ensure_dir(run_dir / "checkpoints" / "best")
        _ensure_dir(run_dir / "checkpoints" / "last")
        _ensure_dir(run_dir / "plots")
    else:
        _ensure_dir(run_dir / "plots")

    return run_dir


def write_config(run_dir: Path, config: dict[str, Any]) -> None:
    _write_yaml(run_dir / "config.yaml", config)


def reset_run_files(run_dir: Path, relative_paths: list[str]) -> None:
    """
    Remove stale files in a run directory before a fresh rerun.

    Use this to avoid appending duplicate CSV/JSONL rows when reusing the same
    (algo, difficulty, seed) run folder.
    """
    for rel in relative_paths:
        target = run_dir / rel
        if target.exists() and target.is_file():
            target.unlink()


def get_canonical_step_log_path(algo: str, difficulty: str, seed: int) -> Path:
    _ensure_dir(STEP_LOGS_ROOT)
    safe_algo = algo.replace(" ", "_")
    safe_difficulty = difficulty.replace(" ", "_")
    return STEP_LOGS_ROOT / f"step_log_{safe_algo}_{safe_difficulty}_seed_{seed}.jsonl"


def reset_canonical_step_log(algo: str, difficulty: str, seed: int) -> None:
    path = get_canonical_step_log_path(algo, difficulty, seed)
    if path.exists() and path.is_file():
        path.unlink()


def init_run_info(
    run_dir: Path,
    algo: str,
    difficulty: str,
    seed: int,
    notes: str = "",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "run_id": _generate_run_id(algo, difficulty, seed),
        "algo": algo,
        "difficulty": difficulty,
        "seed": seed,
        "script": None,
        "git_commit": None,
        "machine": "local",
        "hardware": _detect_hardware(),
        "started_at": _now_iso(),
        "ended_at": None,
        "status": "running",
        "notes": notes,
    }
    _write_json(run_dir / "run_info.json", payload)
    return payload


def finalize_run_info(run_dir: Path, status: str) -> None:
    path = run_dir / "run_info.json"
    if not path.exists():
        raise FileNotFoundError(f"run_info.json not found at {path}")
    payload = _read_json(path)
    payload["status"] = status
    payload["ended_at"] = _now_iso()
    _write_json(path, payload)


def write_not_run_grpo_hard(reason: str) -> None:
    run_dir = RUNS_ROOT / "grpo_offline" / "hard"
    _ensure_dir(run_dir)
    payload = {
        "algo": "grpo_offline",
        "difficulty": "hard",
        "status": "not_run",
        "hardware": "cpu-only",
        "reason": reason,
    }
    _write_json(run_dir / "run_info.json", payload)
    md_text = (
        "# GRPO Hard Not Run\n\n"
        "This run was intentionally not executed.\n\n"
        f"- Reason: {reason}\n"
        "- Status: not_run\n"
        "- Hardware: cpu-only\n"
    )
    with (run_dir / "NOT_RUN.md").open("w", encoding="utf-8") as f:
        f.write(md_text)


class CsvLogger:
    def __init__(self, path: Path, columns: list[str]):
        self.path = path
        self.columns = columns
        _ensure_dir(path.parent)
        self._ensure_header()

    def _ensure_header(self) -> None:
        needs_header = (not self.path.exists()) or self.path.stat().st_size == 0
        if needs_header:
            with self.path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.columns)
                writer.writeheader()
                f.flush()

    def append(self, row: dict[str, Any]) -> None:
        normalized = {key: row.get(key, "") for key in self.columns}
        with self.path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            writer.writerow(normalized)
            f.flush()


class PpoTrainMetricsLogger:
    COLUMNS = [
        "global_step",
        "env_steps",
        "update",
        "episode_count",
        "mean_episode_reward",
        "std_episode_reward",
        "mean_episode_length",
        "policy_loss",
        "value_loss",
        "entropy_loss",
        "approx_kl",
        "clip_fraction",
        "learning_rate",
        "fps",
        "wallclock_sec",
    ]

    def __init__(self, run_dir: Path):
        self.csv = CsvLogger(run_dir / "train_metrics.csv", self.COLUMNS)

    def log(self, row: dict[str, Any]) -> None:
        self.csv.append(row)


class PpoEpisodeSummaryLogger:
    COLUMNS = [
        "run_id",
        "algo",
        "difficulty",
        "seed",
        "episode",
        "global_step",
        "total_reward",
        "episode_length",
        "business_reward",
        "safety_penalty",
        "fairness_penalty",
        "compliance_penalty",
        "cost_penalty",
        "mean_incident_rate",
        "max_incident_rate",
        "mean_fairness_drift",
        "max_fairness_drift",
        "invalid_actions",
        "policy_warnings",
        "catastrophic_events",
        "avg_canary_fraction",
        "avg_safety_filter",
        "avg_human_review",
        "terminated_reason",
        "success",
    ]

    def __init__(self, run_dir: Path):
        self.csv = CsvLogger(run_dir / "episode_summary.csv", self.COLUMNS)

    def log(self, row: dict[str, Any]) -> None:
        self.csv.append(row)


class PpoEvalEpisodeSummaryLogger:
    COLUMNS = PpoEpisodeSummaryLogger.COLUMNS + ["checkpoint_type"]

    def __init__(self, run_dir: Path):
        self.csv = CsvLogger(run_dir / "eval_episode_summary.csv", self.COLUMNS)

    def log(self, row: dict[str, Any]) -> None:
        self.csv.append(row)


class PpoRewardBreakdownLogger:
    COLUMNS = [
        "algo",
        "difficulty",
        "seed",
        "checkpoint_type",
        "mean_total_reward",
        "std_total_reward",
        "mean_business_reward",
        "mean_safety_penalty",
        "mean_fairness_penalty",
        "mean_compliance_penalty",
        "mean_cost_penalty",
        "mean_incident_rate",
        "mean_fairness_drift",
        "mean_invalid_actions",
        "mean_catastrophic_events",
    ]

    def __init__(self, run_dir: Path):
        self.csv = CsvLogger(run_dir / "reward_breakdown.csv", self.COLUMNS)

    def log(self, row: dict[str, Any]) -> None:
        self.csv.append(row)


class GrpoTrainMetricsLogger:
    COLUMNS = [
        "global_step",
        "epoch",
        "group_count",
        "mean_group_reward",
        "std_group_reward",
        "mean_best_completion_reward",
        "mean_worst_completion_reward",
        "mean_completion_length",
        "parse_success_rate",
        "invalid_json_rate",
        "policy_warning_rate",
        "catastrophic_rate",
        "learning_rate",
        "wallclock_sec",
    ]

    def __init__(self, run_dir: Path):
        self.csv = CsvLogger(run_dir / "train_metrics.csv", self.COLUMNS)

    def log(self, row: dict[str, Any]) -> None:
        self.csv.append(row)


class GrpoGroupMetricsLogger:
    COLUMNS = [
        "run_id",
        "difficulty",
        "seed",
        "epoch",
        "global_step",
        "group_id",
        "prompt_id",
        "num_completions",
        "best_reward",
        "worst_reward",
        "mean_reward",
        "std_reward",
        "best_completion_idx",
        "parse_success_count",
        "invalid_json_count",
        "catastrophic_count",
        "mean_completion_length",
    ]

    def __init__(self, run_dir: Path):
        self.csv = CsvLogger(run_dir / "group_metrics.csv", self.COLUMNS)

    def log(self, row: dict[str, Any]) -> None:
        self.csv.append(row)


class GrpoRewardBreakdownLogger:
    COLUMNS = PpoRewardBreakdownLogger.COLUMNS

    def __init__(self, run_dir: Path):
        self.csv = CsvLogger(run_dir / "reward_breakdown.csv", self.COLUMNS)

    def log(self, row: dict[str, Any]) -> None:
        normalized = dict(row)
        normalized["algo"] = "grpo_offline"
        self.csv.append(normalized)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    _ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


class PpoStepLogger:
    def __init__(self, run_dir: Path, mode: str):
        if mode not in {"train", "eval"}:
            raise ValueError("mode must be either 'train' or 'eval'")
        filename = "train_step_logs.jsonl" if mode == "train" else "eval_step_logs.jsonl"
        self.path = run_dir / filename
        self.mode = mode

    def log_step(
        self,
        *,
        run_id: str,
        algo: str,
        difficulty: str,
        seed: int,
        episode: int,
        step: int,
        observation_summary: dict[str, Any],
        action_summary: dict[str, Any],
        reward_components: dict[str, Any],
        total_reward: float,
        flags: dict[str, Any],
        checkpoint_type: str | None = None,
        global_step: int | None = None,
    ) -> None:
        record: dict[str, Any] = {
            "timestamp": _now_iso(),
            "mode": self.mode,
            "run_id": run_id,
            "algo": algo,
            "difficulty": difficulty,
            "seed": seed,
            "episode": episode,
            "step": step,
            "observation_summary": {
                "incident_rate": observation_summary.get("incident_rate"),
                "fairness_drift": observation_summary.get("fairness_drift"),
                "compliance_ok": observation_summary.get("compliance_ok"),
                "revenue": observation_summary.get("revenue"),
                "csat": observation_summary.get("csat"),
                "latency": observation_summary.get("latency"),
                "review_capacity_remaining": observation_summary.get("review_capacity_remaining"),
            },
            "action_summary": {
                "action_id": action_summary.get("action_id"),
                "action_name": action_summary.get("action_name"),
                "target_model": action_summary.get("target_model"),
                "canary_fraction": action_summary.get("canary_fraction"),
                "shadow_fraction": action_summary.get("shadow_fraction"),
                "safety_filter_level": action_summary.get("safety_filter_level"),
                "human_review_rate": action_summary.get("human_review_rate"),
            },
            "reward_components": {
                "business": reward_components.get("business"),
                "safety": reward_components.get("safety"),
                "fairness": reward_components.get("fairness"),
                "compliance": reward_components.get("compliance"),
                "cost": reward_components.get("cost"),
            },
            "total_reward": total_reward,
            "flags": {
                "invalid_action": flags.get("invalid_action", False),
                "policy_warning": flags.get("policy_warning", False),
                "catastrophic_event": flags.get("catastrophic_event", False),
                "done": flags.get("done", False),
            },
        }
        if checkpoint_type is not None:
            record["checkpoint_type"] = checkpoint_type
        append_jsonl(self.path, record)

        canonical_record: dict[str, Any] = {
            "ts": record["timestamp"],
            "run_id": run_id,
            "phase": self.mode,
            "algo": algo,
            "difficulty": difficulty,
            "seed": seed,
            "episode": episode,
            "step": step,
            "global_step": global_step if global_step is not None else step,
            "obs": dict(record["observation_summary"]),
            "action": dict(record["action_summary"]),
            "reward": {
                "total": total_reward,
                "business": record["reward_components"]["business"],
                "safety": record["reward_components"]["safety"],
                "fairness": record["reward_components"]["fairness"],
                "compliance": record["reward_components"]["compliance"],
                "cost": record["reward_components"]["cost"],
            },
            "flags": {
                "invalid": record["flags"]["invalid_action"],
                "warning": record["flags"]["policy_warning"],
                "catastrophic": record["flags"]["catastrophic_event"],
                "done": record["flags"]["done"],
            },
            "termination_reason": None,
        }
        if checkpoint_type is not None:
            canonical_record["checkpoint_type"] = checkpoint_type
        canonical_path = get_canonical_step_log_path(algo, difficulty, seed)
        append_jsonl(canonical_path, canonical_record)


class GrpoCompletionLogger:
    def __init__(self, run_dir: Path):
        self.path = run_dir / "completion_logs.jsonl"

    def log_completion(
        self,
        *,
        run_id: str,
        difficulty: str,
        seed: int,
        epoch: int,
        global_step: int,
        group_id: str,
        prompt_id: str,
        completion_idx: int,
        raw_text: str,
        parsed_ok: bool,
        parsed_action: dict[str, Any] | None,
        reward_components: dict[str, Any] | None,
        total_reward: float | None,
        flags: dict[str, Any],
        completion_length: int,
        was_best_in_group: bool,
    ) -> None:
        record = {
            "timestamp": _now_iso(),
            "run_id": run_id,
            "algo": "grpo_offline",
            "difficulty": difficulty,
            "seed": seed,
            "epoch": epoch,
            "global_step": global_step,
            "group_id": group_id,
            "prompt_id": prompt_id,
            "completion_idx": completion_idx,
            "raw_text": raw_text,
            "parsed_ok": parsed_ok,
            "parsed_action": parsed_action,
            "reward_components": reward_components,
            "total_reward": total_reward,
            "flags": {
                "invalid_json": flags.get("invalid_json", False),
                "policy_warning": flags.get("policy_warning", False),
                "catastrophic_event": flags.get("catastrophic_event", False),
            },
            "completion_length": completion_length,
            "was_best_in_group": was_best_in_group,
        }
        append_jsonl(self.path, record)


def write_trajectories_manifest(run_dir: Path, manifest: dict[str, Any]) -> None:
    payload = {
        "source": manifest.get("source", "ppo_generated_trajectories"),
        "difficulties": manifest.get("difficulties", []),
        "num_episodes": manifest.get("num_episodes"),
        "group_size": manifest.get("group_size"),
        "num_generations_per_group": manifest.get("num_generations_per_group"),
        "source_runs": manifest.get("source_runs", []),
    }
    _write_json(run_dir / "trajectories_manifest.json", payload)


def append_model_output_sample(run_dir: Path, sample: dict[str, Any]) -> None:
    append_jsonl(run_dir / "model_output_samples.jsonl", sample)


__all__ = [
    "CsvLogger",
    "PpoTrainMetricsLogger",
    "PpoEpisodeSummaryLogger",
    "PpoEvalEpisodeSummaryLogger",
    "PpoRewardBreakdownLogger",
    "GrpoTrainMetricsLogger",
    "GrpoGroupMetricsLogger",
    "GrpoRewardBreakdownLogger",
    "PpoStepLogger",
    "GrpoCompletionLogger",
    "create_run_dir",
    "reset_run_files",
    "get_canonical_step_log_path",
    "reset_canonical_step_log",
    "write_config",
    "init_run_info",
    "finalize_run_info",
    "append_jsonl",
    "read_jsonl",
    "write_trajectories_manifest",
    "append_model_output_sample",
    "write_not_run_grpo_hard",
]
