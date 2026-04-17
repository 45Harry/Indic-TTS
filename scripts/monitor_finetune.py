#!/usr/bin/env python3
"""Print a compact status summary for the current Indic-TTS fine-tuning run."""

import argparse
import re
from datetime import datetime
from pathlib import Path


DEFAULT_LOG_DIR = "/home/samir/Samir_Works/Indic-TTS/logs"
DEFAULT_RUN_DIR = (
    "/home/samir/Samir_Works/Indic-TTS/output/ne_processed_audio_fastpitch/"
    "ne_fastpitch_processed_audio_all_None-April-09-2026_03+38PM-ad2461c"
)


STEP_RE = re.compile(r"STEP:\s*(\d+)/(\d+)\s*--\s*GLOBAL_STEP:\s*(\d+)")
EPOCH_RE = re.compile(r"EPOCH:\s*(\d+)/(\d+)")
METRIC_RE = re.compile(r"\|\s*>\s*([a-zA-Z_]+):\s*([0-9.]+)\s*\(([0-9.]+)\)")
CHECKPOINT_RE = re.compile(r"(CHECKPOINT|BEST MODEL)\s*:\s*(.+\.pth)")


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    seconds = max(0, int(seconds))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours or days:
        parts.append(f"{hours}h")
    if minutes or hours or days:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds}s")
    return " ".join(parts)


def parse_log(log_path: Path):
    status = {
        "epoch": None,
        "total_epochs": None,
        "step": None,
        "steps_per_epoch": None,
        "global_step": None,
        "metrics": {},
        "latest_checkpoint": None,
        "latest_best": None,
    }

    if not log_path.exists():
        raise FileNotFoundError(log_path)

    for line in log_path.read_text(errors="ignore").splitlines():
        epoch_match = EPOCH_RE.search(line)
        if epoch_match:
            status["epoch"] = int(epoch_match.group(1))
            status["total_epochs"] = int(epoch_match.group(2))

        step_match = STEP_RE.search(line)
        if step_match:
            status["step"] = int(step_match.group(1))
            status["steps_per_epoch"] = int(step_match.group(2))
            status["global_step"] = int(step_match.group(3))

        metric_match = METRIC_RE.search(line)
        if metric_match:
            name = metric_match.group(1)
            current = float(metric_match.group(2))
            average = float(metric_match.group(3))
            status["metrics"][name] = (current, average)

        checkpoint_match = CHECKPOINT_RE.search(line)
        if checkpoint_match:
            kind = checkpoint_match.group(1)
            checkpoint = checkpoint_match.group(2).strip()
            if kind == "BEST MODEL":
                status["latest_best"] = checkpoint
            else:
                status["latest_checkpoint"] = checkpoint

    return status


def pick_latest_log(log_arg: str | None) -> Path:
    if log_arg:
        return Path(log_arg).expanduser().resolve()

    log_dir = Path(DEFAULT_LOG_DIR)
    logs = sorted(log_dir.glob("*.log"), key=lambda path: path.stat().st_mtime)
    if not logs:
        raise FileNotFoundError(f"No .log files found in {log_dir}")
    return logs[-1]


def checkpoint_speed(run_dir: Path):
    points = []

    for path in run_dir.glob("checkpoint_*.pth"):
        match = re.search(r"checkpoint_(\d+)\.pth$", path.name)
        if match:
            points.append((int(match.group(1)), path.stat().st_mtime))

    for path in run_dir.glob("best_model_*.pth"):
        match = re.search(r"best_model_(\d+)\.pth$", path.name)
        if match:
            points.append((int(match.group(1)), path.stat().st_mtime))

    points = sorted(points)
    if len(points) < 2:
        return None

    step_a, time_a = points[-2]
    step_b, time_b = points[-1]
    if step_b <= step_a or time_b <= time_a:
        return None
    return (time_b - time_a) / (step_b - step_a)


def main():
    parser = argparse.ArgumentParser(description="Monitor Indic-TTS fine-tuning progress.")
    parser.add_argument("--log", default=None, help="Training log path. Defaults to the newest log in logs/.")
    parser.add_argument("--run_dir", default=DEFAULT_RUN_DIR, help="Training output folder.")
    args = parser.parse_args()

    log_path = pick_latest_log(args.log)
    run_dir = Path(args.run_dir)
    status = parse_log(log_path)
    seconds_per_step = None
    if "step_time" in status["metrics"]:
        _current_step_time, average_step_time = status["metrics"]["step_time"]
        seconds_per_step = average_step_time
    if seconds_per_step is None:
        seconds_per_step = checkpoint_speed(run_dir)

    epoch = status["epoch"]
    total_epochs = status["total_epochs"]
    step = status["step"]
    steps_per_epoch = status["steps_per_epoch"]
    global_step = status["global_step"]

    print(f"Log: {log_path}")
    print(f"Run: {run_dir}")
    print(f"Now: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if epoch is not None and total_epochs is not None:
        print(f"Epoch: {epoch}/{total_epochs}")
    if step is not None and steps_per_epoch is not None:
        print(f"Step in epoch: {step}/{steps_per_epoch}")
    if global_step is not None:
        print(f"Global step: {global_step}")

    if seconds_per_step is not None:
        print(f"Estimated speed: {seconds_per_step:.3f} sec/step")
        if steps_per_epoch:
            print(f"Estimated time per epoch: {format_duration(seconds_per_step * steps_per_epoch)}")
        if epoch is not None and total_epochs and steps_per_epoch and step is not None:
            remaining_steps = ((total_epochs - epoch - 1) * steps_per_epoch) + (steps_per_epoch - step)
            print(f"Estimated time to configured final epoch: {format_duration(seconds_per_step * remaining_steps)}")
        if steps_per_epoch and step is not None:
            remaining_epoch_steps = steps_per_epoch - step
            print(f"Estimated time to next epoch: {format_duration(seconds_per_step * remaining_epoch_steps)}")

    print("\nLatest metrics:")
    for key in [
        "loss",
        "loss_spec",
        "loss_dur",
        "loss_pitch",
        "loss_aligner",
        "duration_error",
        "step_time",
        "loader_time",
        "current_lr",
    ]:
        if key in status["metrics"]:
            current, average = status["metrics"][key]
            print(f"  {key}: current={current:.5f}, avg={average:.5f}")

    print("\nLatest saved files:")
    if status["latest_best"]:
        print(f"  best: {status['latest_best']}")
    if status["latest_checkpoint"]:
        print(f"  checkpoint: {status['latest_checkpoint']}")

    checkpoints = sorted(run_dir.glob("*.pth"), key=lambda path: path.stat().st_mtime)
    if checkpoints:
        print("\nNewest .pth files:")
        for path in checkpoints[-5:]:
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"  {path.name} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
