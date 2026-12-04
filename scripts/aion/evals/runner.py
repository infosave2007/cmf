#!/usr/bin/env python3
"""A job queue for the eval runs on one card: jobs.txt holds one job a line,
`TAG FILE.cmf gen|ll run_eval-args...` for the engine, `TAG - ref run_eval-args...` for the
Transformers reference; finished tags go to jobs.done. Generation jobs get a `cortiq serve` of their
file on port 8091, started once per file. Lines may be appended while it runs; it stops when the queue
is empty and jobs.stop exists. With RUNNER_MINE set, a job waits while the card holds a process whose
command line lacks that string (another user's run on a shared machine).

runner.py DIR (DIR holds jobs.txt, res/, logs/; env: CORTIQ, EV)"""
import os
import shlex
import subprocess
import sys
import time
import urllib.request

d = sys.argv[1]
B = os.environ["CORTIQ"]
EV = os.environ["EV"]
jobs, done_f = os.path.join(d, "jobs.txt"), os.path.join(d, "jobs.done")
serve = None  # (file, Popen)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def up():
    try:
        urllib.request.urlopen("http://127.0.0.1:8091/healthz", timeout=2)
        return True
    except Exception:
        return False


def serve_for(f):
    global serve
    if serve and serve[0] == f and serve[1].poll() is None:
        return
    stop_serve()
    p = subprocess.Popen([B, "serve", f, "--port", "8091", "--host", "127.0.0.1"],
                         stdout=open(os.path.join(d, "logs", f"serve_{os.path.basename(f)}.log"), "a"),
                         stderr=subprocess.STDOUT, env=dict(os.environ, CMF_SERVE_SLOTS="1"))
    while not up():
        if p.poll() is not None:
            raise RuntimeError(f"serve of {f} exited with {p.returncode}")
        time.sleep(2)
    serve = (f, p)
    log("serve up", f)


def foreign_on_card():
    mine = os.environ.get("RUNNER_MINE")
    if not mine:
        return []
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.split()
    busy = []
    for pid in out:
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if mine not in cmd:
            busy.append(f"{pid} {cmd[:80]}")
    return busy


def stop_serve():
    global serve
    if serve:
        serve[1].terminate()
        try:
            serve[1].wait(30)
        except subprocess.TimeoutExpired:
            serve[1].kill()
        serve = None


while True:
    done = set(open(done_f).read().split()) if os.path.exists(done_f) else set()
    todo = [l.split() for l in open(jobs) if l.strip() and not l.startswith("#")]
    todo = [j for j in todo if j[0] not in done]
    if not todo:
        if os.path.exists(os.path.join(d, "jobs.stop")):
            break
        time.sleep(30)
        continue
    tag, f, kind, *args = todo[0]
    waited = False
    while foreign_on_card():
        if not waited:
            log("waiting for the card:", "; ".join(foreign_on_card()))
            waited = True
        time.sleep(60)
    if kind == "gen":
        serve_for(f)
    else:
        stop_serve()  # the card to the loglik or reference run alone
    log("start", tag)
    t0 = time.time()
    lm = ["--lm", "hf-aion"] if kind == "ref" else ["--lm", "cortiq", "--model", f]
    with open(os.path.join(d, "logs", tag + ".log"), "w") as out:
        rc = subprocess.run([sys.executable, os.path.join(EV, "run_eval.py"), "--cortiq", B, "--out", os.path.join(d, "res"),
                             "--tag", tag] + lm + args, stdout=out, stderr=subprocess.STDOUT).returncode
    log("end", tag, "rc", rc, f"{time.time() - t0:.0f} s")
    with open(done_f, "a") as o:
        o.write(tag + ("\n" if rc == 0 else "-failed\n"))
    if rc != 0:  # keep the queue going, but do not repeat a failed job forever
        with open(done_f, "a") as o:
            o.write(tag + "\n")
stop_serve()
log("RUNNER_DONE")
