"""Reliable clock for the live updates and the evening scan.

GitHub's own scheduler is best-effort, and for this repo it dropped almost every run: about 3 live runs a day instead of 28,
4 in market hours over 18 trading days, and the evening scan up to 11 hours late. This job is started by a workflow_dispatch,
which GitHub runs within seconds. It sleeps until each slot, dispatches the right workflow, and before its 6-hour job
limit dispatches its own successor, passing on the last slot it handled. A half-hourly schedule restarts the chain if it
ever breaks; GitHub's concurrency group keeps only one keeper running.

Slots (IST, Mon–Fri): the live session (a 2-minute loop, scanner/live_session.py) at 09:05 and every 30 min after, which
only queues while one is running and restarts it if it died; 16:05 closing snapshot; scan 19:35 and 21:35 (backup).
On NSE holidays the dispatched jobs exit by themselves.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time
import urllib.error
import urllib.request

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
STALE_LIVE = dt.timedelta(minutes=10)       # a live slot this late is skipped (the next one is due soon)
HANDOFF = dt.timedelta(minutes=10)          # successor is started this long before the time limit


def slots(day: dt.date) -> list[tuple[dt.datetime, str]]:
    if day.weekday() >= 5:
        return []
    at = lambda h, m: dt.datetime.combine(day, dt.time(h, m), IST)
    # the live session loops every 2 min in one job; a dispatch while it runs just queues (restarts it if it died)
    sess = [at(9, 5) + dt.timedelta(minutes=30 * k) for k in range(14)]
    return sorted([(t, "live.yml#session") for t in sess] + [(at(16, 5), "live.yml"),
                                                             (at(19, 35), "scan.yml"), (at(21, 35), "scan.yml")])


def next_slot(after: dt.datetime) -> tuple[dt.datetime, list[str]] | None:
    d = after.astimezone(IST).date()
    for k in range(8):
        due = [(t, w) for t, w in slots(d + dt.timedelta(days=k)) if t > after]
        if due:
            t0 = due[0][0]
            return t0, [w for t, w in due if t == t0]
    return None


def run(now, sleep_until, dispatch, budget: dt.timedelta, after: dt.datetime | None = None):
    """dispatch((slot time, workflow)) – for the successor the slot time is the last slot handled."""
    start = now()
    deadline = start + budget
    last = after or start
    while True:
        nxt = next_slot(last)
        if nxt is None or nxt[0] > deadline - HANDOFF:
            sleep_until(max(now(), deadline - HANDOFF))
            dispatch((last, "keeper.yml"))
            return
        t, wfs = nxt
        if t > now():
            sleep_until(t)
        for wf in wfs:
            if wf == "live.yml" and now() - t > STALE_LIVE:
                print(f"skip stale {wf} slot {t:%a %H:%M}")
                continue
            dispatch((t, wf))
        last = t


def _urllib_post(url, headers=None, json=None, timeout=30):
    req = urllib.request.Request(url, data=__import__("json").dumps(json).encode(), headers=headers or {}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            code = r.status
    except urllib.error.HTTPError as e:
        code = e.code
    return type("R", (), {"status_code": code})()


def dispatch_workflow(wf: str, token: str, repo: str, inputs: dict | None = None, post=_urllib_post) -> bool:
    if wf.endswith("#session"):
        wf, inputs = wf.split("#")[0], {**(inputs or {}), "session": "true"}
    body = {"ref": "main", **({"inputs": inputs} if inputs else {})}
    hdr = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
           "X-GitHub-Api-Version": "2022-11-28", "Content-Type": "application/json"}
    for i in range(4):
        try:
            r = post(f"https://api.github.com/repos/{repo}/actions/workflows/{wf}/dispatches", headers=hdr, json=body, timeout=30)
            if r.status_code in (200, 201, 204):
                return True
            print(f"dispatch {wf}: HTTP {r.status_code}")
        except Exception as e:                                    # network blip: retry
            print(f"dispatch {wf}: {type(e).__name__}")
        time.sleep(5 * (i + 1))
    return False


def main():
    token, repo = os.environ["GITHUB_TOKEN"], os.environ["GITHUB_REPOSITORY"]
    after = os.environ.get("AFTER") or None
    after = dt.datetime.fromisoformat(after) if after else None
    now = lambda: dt.datetime.now(IST)

    def sleep_until(t):
        while (left := (t - now()).total_seconds()) > 0:
            time.sleep(min(left, 300))

    def dispatch(item):
        t, wf = item
        ok = dispatch_workflow(wf, token, repo, {"after": t.isoformat()} if wf == "keeper.yml" else None)
        print(f"{now():%a %d %b %H:%M:%S} IST  {wf:<11} slot {t:%a %H:%M}  {'started' if ok else 'FAILED'}", flush=True)

    print(f"Keeper started {now():%a %d %b %H:%M} IST, continuing after {after or 'now'}")
    run(now, sleep_until, dispatch, dt.timedelta(minutes=int(os.environ.get("BUDGET_MIN", "340"))), after)


if __name__ == "__main__":
    main()
