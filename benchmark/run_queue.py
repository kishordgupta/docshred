#!/usr/bin/env python3
"""Run (task, model) pairs on Kaggle Benchmarks within the daily AI quota: start after a given time, run each pair that has
no completed run yet, and when the day's remaining quota is too small for the next run, wait for the next reset.

  python run_queue.py --start 2026-12-19T01:46:00Z --model gpt-6.3-astra --model claude-sonnet-5-5-default

Uses the kaggle CLI that is logged in on this machine (renewing its short-lived access token before each call)."""
import argparse, json, re, subprocess, sys, time
from datetime import datetime, timedelta, timezone

TASKS = ["docshred-strip-cut-flat", "docshred-strip-cut-curled", "docshred-cross-cut-flat", "docshred-cross-cut-curled",
         "docshred-micro-cut-flat", "docshred-micro-cut-curled"]
KAGGLE = sys.executable.replace("/python", "/kaggle")


def log(*a):
    print(datetime.now(timezone.utc).strftime("%m-%d %H:%M:%SZ"), *a, flush=True)


def renew():
    """Kaggle access tokens last 3 hours and the library keeps using an expired one; renew while 30 minutes remain."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kaggle_creds import KaggleCredentials
    with KaggleApi().build_kaggle_client() as k:
        c = KaggleCredentials.load(client=k)
        if c and (not c._access_token_expiration or c._access_token_expiration < datetime.now(timezone.utc) + timedelta(minutes=30)):
            c.refresh_access_token()
            log("renewed the Kaggle access token")


def kaggle(*args, timeout=3600):
    renew()
    r = subprocess.run([KAGGLE, "b", *args], capture_output=True, text=True, timeout=timeout)
    return r.stdout + r.stderr


def quota():
    """(daily remaining in USD, time of the next daily refill, monthly remaining in USD)."""
    left = refill = month = None
    for line in kaggle("quota").splitlines():
        f = line.split()
        if f and f[0] == "Daily":
            left = float(f[2].lstrip("$"))
            refill = datetime.fromisoformat(f[4].replace("Z", "")).replace(tzinfo=timezone.utc) if len(f) > 4 else None
        if f and f[0] == "Monthly":
            month = float(f[2].lstrip("$"))
    if left is None or month is None:
        raise RuntimeError("could not read the quota")
    return left, refill, month


def done(task, model):
    out = kaggle("t", "status", task, "-m", model)
    return any(model.split("-default")[0] in l and "Completed" in l for l in out.splitlines())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="UTC time to begin, e.g. 2026-12-19T01:46:00Z")
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--first-cost", type=float, default=2.0, help="assumed cost of a model's first task, in USD")
    ap.add_argument("--headroom", type=float, default=4.5,
                    help="USD kept free beyond a task's cost: Kaggle reserves each request's maximum possible cost "
                         "(about $0.64 for Claude Sonnet 5.5) and a task sends four at once, so a nearly empty day refuses them")
    a = ap.parse_args()
    start = datetime.fromisoformat(a.start.replace("Z", "")).replace(tzinfo=timezone.utc)
    while datetime.now(timezone.utc) < start:
        time.sleep(min(600, max(5, (start - datetime.now(timezone.utc)).total_seconds())))
    log("starting", a.model)
    for model in a.model:
        cost = a.first_cost
        for task in TASKS:
            if done(task, model):
                log(task, model, "already completed")
                continue
            while True:
                left, refill, month = quota()
                need = 1.2 * cost + a.headroom
                if month < need:
                    log(f"only ${month:.2f} left this month: stopping")
                    return
                if left >= need:
                    break
                wake = (refill or datetime.now(timezone.utc) + timedelta(hours=1)) + timedelta(minutes=5)
                log(f"${left:.2f} left today, next run needs ${need:.2f} free: waiting until {wake:%m-%d %H:%MZ}")
                while datetime.now(timezone.utc) < wake:
                    time.sleep(600)
            log("running", task, "on", model, f"(${left:.2f} left today)")
            out = kaggle("t", "run", task, "-m", model, "--wait", timeout=7200)
            state = re.findall(r"(COMPLETED|ERRORED)", out)
            after, _, _ = quota()
            spent = max(0.0, left - after)
            cost = max(cost if spent == 0 else spent, 0.1)
            log(task, model, state[-1] if state else "unknown", f"cost ${spent:.2f}", out.strip().splitlines()[-1][:200] if out.strip() else "")
    log("all done")


if __name__ == "__main__":
    main()
