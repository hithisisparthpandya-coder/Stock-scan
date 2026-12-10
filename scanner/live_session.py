"""Live session: the intraday update every 2 minutes inside one GitHub job (started by the keeper at 09:05 IST).

Each cycle runs scanner/live.py (prices from the cm-market connector, 1–3 min lag), then publishes live.json:
  • every cycle to the `live-data` branch as a single replaceable commit (no history piles up); the app reads it
    through GitHub's API, which serves the newest commit at once;
  • about every 10 minutes to main, so GitHub Pages (soft limit ~10 builds an hour) and the Windows app get a copy.
Telegram gets one warning if prices stop updating for 3 cycles (~6 min), and one when they're back.
The job ends at 15:52 IST or before GitHub's 6-hour limit; the keeper's next dispatch carries on.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "docs" / "data" / "live.json"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
EVERY = dt.timedelta(minutes=2)
MAIN_EVERY = dt.timedelta(minutes=10)
WARN_AFTER = 3


def session_end(start: dt.datetime, budget: dt.timedelta) -> dt.datetime:
    close = dt.datetime.combine(start.astimezone(IST).date(), dt.time(15, 52), IST)
    return min(start + budget, close)


def run(now, sleep_until, update, publish_fast, publish_main, warn, end: dt.datetime):
    last_main, fails, warned, did = None, 0, False, False
    while True:
        start = now()
        if start >= end:
            break
        res = update()                       # True: new snapshot · None: nothing new · False: failed
        if res is None:
            fails = 0
        elif res:
            did = True
            publish_fast()
            if warned:
                warn(f"✅ Live prices are back (cm-market), {now():%H:%M} IST.")
            fails, warned = 0, False
            if last_main is None or start - last_main >= MAIN_EVERY:
                publish_main()
                last_main = start
        else:
            fails += 1
            if fails >= WARN_AFTER and not warned:
                warn(f"⚠️ Live prices not updating since about {(start - (fails - 1) * EVERY):%H:%M} IST: the cm-market "
                     "connector isn't answering. Don't rely on the app's live tab or intraday alerts until it's back.")
                warned = True
        sleep_until(start + EVERY)
    if did:
        publish_main()


def publish_branch(content: bytes, name: str, req, branch: str = "live-data") -> bool:
    """Replace `branch` with one parentless commit holding `name`. req(method, path, body) → (status, json)."""
    st, blob = req("POST", "git/blobs", {"content": base64.b64encode(content).decode(), "encoding": "base64"})
    if st != 201:
        return False
    st, tree = req("POST", "git/trees", {"tree": [{"path": name, "mode": "100644", "type": "blob", "sha": blob["sha"]}]})
    if st != 201:
        return False
    st, commit = req("POST", "git/commits", {"message": f"live {dt.datetime.now(IST):%Y-%m-%d %H:%M} IST",
                                             "tree": tree["sha"], "parents": []})
    if st != 201:
        return False
    st, _ = req("PATCH", f"git/refs/heads/{branch}", {"sha": commit["sha"], "force": True})
    if st in (200, 201):
        return True
    st, _ = req("POST", "git/refs", {"ref": f"refs/heads/{branch}", "sha": commit["sha"]})
    return st == 201


def _github(token: str, repo: str):
    def req(method, path, body=None, raw=False):
        r = urllib.request.Request(f"https://api.github.com/repos/{repo}/{path}", method=method,
                                   data=json.dumps(body).encode() if body is not None else None,
                                   headers={"Authorization": f"Bearer {token}", "X-GitHub-Api-Version": "2022-11-28",
                                            "Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json",
                                            "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                data = resp.read()
                return resp.status, (data if raw else json.loads(data or b"{}"))
        except urllib.error.HTTPError as e:
            return e.code, {}
        except Exception as e:
            print(f"GitHub API {method} {path}: {type(e).__name__}")
            return 0, {}
    return req


def _git(*args, quiet=False) -> int:
    return subprocess.run(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL if quiet else None).returncode


def push_to_main(git, path: Path, message: str, tries: int = 3, wait=lambda: time.sleep(5)) -> bool:
    """Commit the newest live.json on top of origin/main and push it.

    live.json is a snapshot, so on any clash the newest copy simply wins: each try rebuilds the commit on main's
    latest tip instead of rebasing. (A rebase conflict on live.json used to leave the checkout stuck mid-rebase,
    and every later push in that session failed – 10 Dec 2026.)"""
    def valid(b):
        try:
            json.loads(b)
            return True
        except ValueError:
            return False
    content = path.read_bytes()
    rel = os.path.relpath(path, ROOT)
    git("rebase", "--abort", quiet=True)            # clears a rebase left half-done; harmless when there is none
    if not valid(content):                          # conflict markers from such a rebase: take the restored copy
        content = path.read_bytes()
        if not valid(content):
            return False                            # never publish a broken file; the next update writes a fresh one
    for i in range(tries):
        if i:
            wait()
        if git("fetch", "-q", "origin", "main") != 0 or git("reset", "-q", "--hard", "origin/main") != 0:
            continue
        path.write_bytes(content)
        git("add", rel)
        if git("diff", "--cached", "--quiet") == 0:
            return True                             # main already holds this snapshot
        if git("commit", "-qm", message) == 0 and git("push", "-q", "origin", "HEAD:main") == 0:
            return True
    path.write_bytes(content)
    return False


def main():
    token, repo = os.environ["GITHUB_TOKEN"], os.environ["GITHUB_REPOSITORY"]
    req = _github(token, repo)
    now = lambda: dt.datetime.now(IST)
    # carry on from the freshest copy (its list of alerts already sent stops repeats after a hand-off)
    st, data = req("GET", "contents/live.json?ref=live-data", raw=True)
    if st == 200:
        try:
            newer = json.loads(data).get("generated_at", "") > json.loads(LIVE.read_text()).get("generated_at", "")
        except Exception:
            newer = True
        if newer:
            LIVE.write_bytes(data)
            print("Started from the live-data branch copy.")

    def stamp():
        try:
            return json.loads(LIVE.read_text()).get("generated_at")
        except Exception:
            return None

    def update():
        before = stamp()
        try:
            r = subprocess.run([sys.executable, "scanner/live.py"], cwd=ROOT, timeout=110)
            return False if r.returncode else (True if stamp() != before else None)
        except subprocess.TimeoutExpired:
            print("live.py took too long; skipping this cycle.")
            return False

    def publish_fast():
        ok = publish_branch(LIVE.read_bytes(), "live.json",
                            lambda m, p, b=None: req(m, p, b))
        print(f"{now():%H:%M:%S} live-data {'published' if ok else 'PUBLISH FAILED'}", flush=True)

    def publish_main():
        if not push_to_main(_git, LIVE, f"Live {now():%Y-%m-%d %H:%M} IST"):
            print("Push to main failed; will retry next time.")

    def warn(msg):
        print(msg)
        sys.path.insert(0, str(ROOT / "scanner"))
        from notify import send_telegram
        send_telegram(msg)

    def sleep_until(t):
        while (left := (t - now()).total_seconds()) > 0:
            time.sleep(min(left, 30))

    publish_fast()                                   # the branch always holds the newest copy, even before the open
    opening = dt.datetime.combine(now().date(), dt.time(9, 0), IST)
    if now() < opening:
        print(f"Waiting for {opening:%H:%M} IST")
        sleep_until(opening)
    end = session_end(now(), dt.timedelta(minutes=int(os.environ.get("BUDGET_MIN", "335"))))
    print(f"Live session {now():%H:%M} → {end:%H:%M} IST, every {EVERY.seconds // 60} min")
    run(now, sleep_until, update, publish_fast, publish_main, warn, end)


if __name__ == "__main__":
    if "--push-main" in sys.argv:                   # the one-off live update (not a session) publishes this way too
        ok = push_to_main(_git, LIVE, f"Live {dt.datetime.now(IST):%Y-%m-%d %H:%M} IST")
        print("Pushed live.json to main." if ok else "Push to main failed.")
        sys.exit(0 if ok else 1)
    main()
