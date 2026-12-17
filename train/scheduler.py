#!/usr/bin/env python3
"""Run a list of jobs on a set of GPUs, one job per GPU at a time.

Job file lines:   name <TAB> needs (another job's name, or -) <TAB> command
A job runs once the job it needs is DONE; its output goes to runs/<name>/stdout.log and it
leaves runs/<name>/DONE or FAILED. Jobs already DONE are skipped, so the scheduler can be
re-run after a stop. A GPU is only used while it has at least --min-free-gb free, so jobs
never start on a GPU that something else is using; without --share a GPU any other process is
on (even a small one that may grow) is left alone too. The jobs file is re-read every pass, so
lines appended later are picked up; with --wait the scheduler stays up for them when idle.

  python scheduler.py jobs.txt --gpus 0,1,2,3
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def free_gb(gpu):
    out = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return float(out) / 1024 if out else 0.0


def others_on(gpu):
    """Processes on the GPU. Asked only of GPUs running none of our jobs, so all of them are someone else's."""
    out = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True)
    return len(out.stdout.split()) if out.returncode == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs")
    ap.add_argument("--gpus", required=True, help="comma-separated GPU indices to use")
    ap.add_argument("--min-free-gb", type=float, default=40)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--wait", action="store_true", help="stay up when idle, for jobs added later")
    ap.add_argument("--share", action="store_true", help="also use GPUs that other processes are on, if memory allows")
    args = ap.parse_args()
    runs = Path(args.runs)

    def load():
        jobs = []
        for line in Path(args.jobs).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                name, needs, cmd = line.split("\t", 2)
                jobs.append((name.strip(), needs.strip(), cmd.strip()))
        return jobs

    state = lambda n: "DONE" if (runs / n / "DONE").exists() else "FAILED" if (runs / n / "FAILED").exists() else None
    jobs = load()
    seen = {j[0] for j in jobs}                           # the jobs file is re-read: lines added later join
    todo = [j for j in jobs if state(j[0]) != "DONE"]
    gpus = [g.strip() for g in args.gpus.split(",")]
    running = {}                                          # gpu -> (name, Popen)
    print(f"{len(todo)} of {len(jobs)} jobs to run on GPUs {gpus}", flush=True)
    while True:
        new = [j for j in load() if j[0] not in seen]
        for j in new:
            seen.add(j[0])
            if state(j[0]) != "DONE":
                todo.append(j)
                print(f"{time.strftime('%H:%M')} {j[0]} added", flush=True)
        if not (todo or running) and not args.wait:
            break
        for g, (name, p) in list(running.items()):
            if p.poll() is not None:
                (runs / name / ("DONE" if p.returncode == 0 else "FAILED")).touch()
                print(f"{time.strftime('%H:%M')} {name} {'done' if p.returncode == 0 else 'FAILED'} on GPU {g}",
                      flush=True)
                del running[g]
        for g in gpus:
            if g in running:
                continue
            ready = [j for j in todo if j[1] == "-" or state(j[1]) == "DONE"]
            if not ready:
                break
            if free_gb(g) < args.min_free_gb or (not args.share and others_on(g)):
                continue
            name, _, cmd = ready[0]
            todo.remove(ready[0])
            (runs / name).mkdir(parents=True, exist_ok=True)
            for f in ("FAILED",):
                (runs / name / f).unlink(missing_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g)
            log = open(runs / name / "stdout.log", "a")
            running[g] = (name, subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, env=env,
                                                 preexec_fn=lambda: os.nice(5)))
            print(f"{time.strftime('%H:%M')} {name} started on GPU {g}", flush=True)
        blocked = [j for j in todo if j[1] != "-" and state(j[1]) == "FAILED"]
        for j in blocked:
            print(f"{j[0]} skipped: {j[1]} failed", flush=True)
            todo.remove(j)
        time.sleep(20)
    print("all jobs finished", flush=True)


if __name__ == "__main__":
    sys.exit(main())
