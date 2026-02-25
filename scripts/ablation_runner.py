#!/usr/bin/env python
import argparse
import csv
import itertools
import json
import os
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ablation grid with multi-GPU scheduling, retries, and summary export."
    )
    parser.add_argument(
        "--base",
        required=True,
        help='Base command, e.g. "python train.py --config configs/base.yaml"',
    )
    parser.add_argument("--grid", required=True, help="JSON file with key -> list values")
    parser.add_argument("--workdir", default=".", help="Working directory for subprocesses")
    parser.add_argument(
        "--gpus",
        default="",
        help='Comma-separated GPU ids (e.g. "0,1,2"). Empty means no CUDA_VISIBLE_DEVICES binding.',
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=0,
        help="Max concurrent jobs. 0 means auto (len(gpus) if provided else 1).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="Retry count for each failed run (1 means no retry).",
    )
    parser.add_argument(
        "--retry-backoff-sec",
        type=float,
        default=3.0,
        help="Sleep seconds between retries.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=0,
        help="Per-run timeout in seconds. 0 means no timeout.",
    )
    parser.add_argument(
        "--metrics-glob",
        default="runs/**/metrics.csv",
        help="Glob pattern to collect metrics files after each run.",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/ablation",
        help="Directory for command list, logs, and summary CSV files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only generate command list, do not execute.",
    )
    return parser.parse_args()


def load_grid(grid_path: Path) -> Tuple[List[str], List[List[object]]]:
    raw = json.loads(grid_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Grid JSON must be a non-empty object: key -> list")
    keys = list(raw.keys())
    values: List[List[object]] = []
    for key in keys:
        val = raw[key]
        if not isinstance(val, list) or not val:
            raise ValueError(f"Grid item '{key}' must be a non-empty list")
        values.append(val)
    return keys, values


def build_command(base: str, keys: List[str], combo: Tuple[object, ...]) -> str:
    flags = []
    for key, val in zip(keys, combo):
        flags.append(f"--{key} {shlex.quote(str(val))}")
    return f"{base} {' '.join(flags)}".strip()


def collect_metric_files(pattern: str, since_ts: float) -> List[Path]:
    paths = sorted(Path(".").glob(pattern))
    matched = []
    for p in paths:
        try:
            if p.is_file() and p.stat().st_mtime >= since_ts:
                matched.append(p.resolve())
        except OSError:
            continue
    return matched


def run_single(
    run_id: str,
    command: str,
    gpu_id: str,
    retries: int,
    retry_backoff_sec: float,
    timeout_sec: int,
    workdir: Path,
    log_dir: Path,
    metrics_glob: str,
) -> Dict[str, object]:
    attempts = 0
    start_ts = time.time()
    status = "failed"
    return_code = -1
    metric_path = ""
    duration_sec = 0.0
    last_err = ""

    while attempts < retries:
        attempts += 1
        attempt_start = time.time()
        env = os.environ.copy()
        if gpu_id:
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["ABLATION_RUN_ID"] = run_id

        log_file = log_dir / f"{run_id}.attempt{attempts}.log"
        with log_file.open("w", encoding="utf-8") as logf:
            logf.write(f"[run_id] {run_id}\n")
            logf.write(f"[attempt] {attempts}/{retries}\n")
            logf.write(f"[gpu] {gpu_id or 'none'}\n")
            logf.write(f"[command] {command}\n\n")
            try:
                proc = subprocess.run(
                    command,
                    shell=True,
                    cwd=str(workdir),
                    env=env,
                    timeout=timeout_sec if timeout_sec > 0 else None,
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                return_code = proc.returncode
            except subprocess.TimeoutExpired as exc:
                return_code = 124
                last_err = f"timeout: {exc}"
                logf.write(f"\n[error] {last_err}\n")
            except Exception as exc:  # pylint: disable=broad-except
                return_code = 125
                last_err = f"exception: {exc}"
                logf.write(f"\n[error] {last_err}\n")

        duration_sec = time.time() - attempt_start
        if return_code == 0:
            status = "success"
            metrics = collect_metric_files(metrics_glob, attempt_start)
            metric_path = str(metrics[-1]) if metrics else ""
            break
        if attempts < retries:
            time.sleep(retry_backoff_sec)

    total_duration = time.time() - start_ts
    return {
        "run_id": run_id,
        "status": status,
        "return_code": return_code,
        "attempts": attempts,
        "gpu_id": gpu_id,
        "duration_sec": round(total_duration, 3),
        "last_attempt_sec": round(duration_sec, 3),
        "metric_path": metric_path,
        "last_error": last_err,
        "command": command,
    }


def merge_metrics(results: List[Dict[str, object]], summary_metrics_path: Path) -> int:
    merged_rows = []
    for row in results:
        metric_path = row.get("metric_path", "")
        if not metric_path:
            continue
        p = Path(str(metric_path))
        if not p.exists():
            continue
        try:
            with p.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    r["ablation_run_id"] = str(row["run_id"])
                    r["ablation_status"] = str(row["status"])
                    r["ablation_gpu_id"] = str(row["gpu_id"])
                    r["ablation_metric_file"] = str(p)
                    merged_rows.append(r)
        except Exception:
            continue

    if not merged_rows:
        return 0

    fieldnames = sorted({k for item in merged_rows for k in item.keys()})
    summary_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged_rows)
    return len(merged_rows)


def main() -> None:
    args = parse_args()
    workdir = Path(args.workdir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    keys, values = load_grid(Path(args.grid))
    combos = list(itertools.product(*values))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    commands = []
    for idx, combo in enumerate(combos, start=1):
        run_id = f"ablation_{timestamp}_{idx:04d}"
        cmd = build_command(args.base, keys, combo)
        params = {k: v for k, v in zip(keys, combo)}
        commands.append((run_id, cmd, params))

    command_list_path = output_dir / "commands.txt"
    with command_list_path.open("w", encoding="utf-8") as f:
        for run_id, cmd, _ in commands:
            f.write(f"# {run_id}\n{cmd}\n")
    print(f"Generated {len(commands)} commands: {command_list_path}")

    if args.dry_run:
        print("Dry run enabled, skip execution.")
        return

    gpus = [x.strip() for x in args.gpus.split(",") if x.strip()]
    if args.max_workers > 0:
        max_workers = args.max_workers
    elif gpus:
        max_workers = len(gpus)
    else:
        max_workers = 1

    results: List[Dict[str, object]] = []
    futures = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for idx, (run_id, cmd, params) in enumerate(commands):
            gpu = gpus[idx % len(gpus)] if gpus else ""
            futures.append(
                executor.submit(
                    run_single,
                    run_id=run_id,
                    command=cmd,
                    gpu_id=gpu,
                    retries=max(1, args.retries),
                    retry_backoff_sec=max(0.0, args.retry_backoff_sec),
                    timeout_sec=max(0, args.timeout_sec),
                    workdir=workdir,
                    log_dir=log_dir,
                    metrics_glob=args.metrics_glob,
                )
            )

        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            print(
                f"[{row['status']}] {row['run_id']} rc={row['return_code']} "
                f"gpu={row['gpu_id']} attempts={row['attempts']}"
            )

    cmd_map = {run_id: params for run_id, _, params in commands}
    for row in results:
        run_id = str(row["run_id"])
        params = cmd_map.get(run_id, {})
        for key in keys:
            row[f"param_{key}"] = params.get(key, "")

    summary_exec_path = output_dir / "execution_summary.csv"
    exec_fields = sorted({k for r in results for k in r.keys()})
    with summary_exec_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=exec_fields)
        writer.writeheader()
        writer.writerows(sorted(results, key=lambda x: str(x["run_id"])))
    print(f"Wrote execution summary: {summary_exec_path}")

    summary_metrics_path = output_dir / "metrics_summary.csv"
    merged_count = merge_metrics(results, summary_metrics_path)
    if merged_count > 0:
        print(f"Wrote metrics summary ({merged_count} rows): {summary_metrics_path}")
    else:
        print("No metrics CSV detected for merge. Check --metrics-glob if needed.")


if __name__ == "__main__":
    main()
