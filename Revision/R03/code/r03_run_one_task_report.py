"""
Run the existing R03 report/statistics script for ONE task only.

This wrapper does not modify the R03 run folders. It creates a temporary
task-only input root containing a symlink to one task folder, disables CUDA,
and calls the original r03_report_and_figures.py with the requested bootstrap
count.

Important:
- Use a CPU Colab runtime.
- Run one task per Colab/account.
- Do NOT combine task-level Holm-adjusted p-values across tasks. Keep the
  unadjusted/task-level outputs and perform the final global multiplicity
  correction only after all four task reports are available.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


TASKS = [
    "ASEEG_EC",
    "ASEEG_EO",
    "ADFTD_BINARY",
    "ADFTD_THREECLASS",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True,
                    help="R03 package root containing code/r03_report_and_figures.py")
    ap.add_argument("--runs", required=True,
                    help="Master R03_LEAKAGE_RUNS_V2 directory")
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--out", required=True,
                    help="Task-specific report output directory")
    ap.add_argument("--bootstrap", type=int, default=5000)
    args = ap.parse_args()

    pkg = Path(args.pkg).expanduser().resolve()
    master_runs = Path(args.runs).expanduser().resolve()
    task_dir = master_runs / args.task
    out = Path(args.out).expanduser().resolve()

    report_script = pkg / "code" / "r03_report_and_figures.py"

    if not report_script.is_file():
        raise FileNotFoundError(f"Report script not found: {report_script}")
    if not task_dir.is_dir():
        raise FileNotFoundError(f"Task folder not found: {task_dir}")

    # Local temporary input root: only one task is visible to the report script.
    tmp_root = Path("/content") / f"R03_REPORT_INPUT_{args.task}"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True)

    link = tmp_root / args.task
    os.symlink(task_dir, link, target_is_directory=True)

    out.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    # Force CPU. This stage should not consume Colab GPU quota.
    env["CUDA_VISIBLE_DEVICES"] = ""

    cmd = [
        sys.executable, "-u",
        str(report_script),
        "--runs", str(tmp_root),
        "--out", str(out),
        "--bootstrap", str(args.bootstrap),
    ]

    print("=" * 80)
    print("R03 TASK-LEVEL REPORT")
    print("Task      :", args.task)
    print("Input     :", task_dir)
    print("Temp root :", tmp_root)
    print("Output    :", out)
    print("Bootstrap :", args.bootstrap)
    print("CUDA      : disabled")
    print("=" * 80, flush=True)

    subprocess.run(cmd, check=True, env=env)

    print("\nCOMPLETE")
    print("REPORT :", out)
    print("FIGURES:", out / "figures")


if __name__ == "__main__":
    main()
