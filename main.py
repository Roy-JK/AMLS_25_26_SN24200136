"""CLI entrypoint for running Task A or Task B experiments."""

import argparse
from pathlib import Path
import sys

import yaml

from A.A_trainer import run_experiment as run_a
from B.B_trainer import run_experiment as run_b


def load_config(config_path: Path) -> dict:
    """Load a YAML config file into a dictionary."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dispatch_task(task_name: str):
    """Return the experiment runner function for the requested task."""
    if task_name.lower().startswith("a"):
        return run_a
    if task_name.lower().startswith("b"):
        return run_b
    raise ValueError(f"Unsupported task_name: {task_name}")


def run_single(task_name: str, config_path: Path, project_root: Path) -> None:
    """Run a single task using the provided config and project root."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    config = load_config(config_path)
    task_from_cfg = config.get("task_name")
    if not task_from_cfg:
        raise ValueError(f"task_name missing in config: {config_path}")
    if task_from_cfg.lower()[0] != task_name.lower()[0]:
        raise ValueError(
            f"task_name in config ({task_from_cfg}) does not match requested task ({task_name})."
        )
    runner = dispatch_task(task_name)
    runner(config=config, project_root=project_root, config_path=config_path)


def main():
    """Parse CLI arguments and invoke Task A/B runners."""
    parser = argparse.ArgumentParser(
        description="AMLS Coursework Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["A", "a", "B", "b"],
        default=None,
        help="Optional: run only Task A or Task B. If omitted, run A then B sequentially.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional: path to config for the selected task (only when --task is set).",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    default_configs = {
        "a": project_root / "A" / "A_config.yaml",
        "b": project_root / "B" / "B_config.yaml",
    }

    if args.task:
        task_key = args.task.lower()[0]
        cfg_path = Path(args.config).resolve() if args.config else default_configs[task_key]
        print(f"[INFO] Running Task {task_key.upper()} with config: {cfg_path}", flush=True)
        run_single(task_key, cfg_path, project_root)
    else:
        # Default behavior: sequentially run A then B with bundled configs.
        for task_key in ["a", "b"]:
            cfg_path = default_configs[task_key]
            print(f"[INFO] Running Task {task_key.upper()} with config: {cfg_path}", flush=True)
            run_single(task_key, cfg_path, project_root)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
