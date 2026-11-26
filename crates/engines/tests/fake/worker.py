"""A stand-in for the Python workers (aipro's speech.py and forecast.py, bw2col's DDColor
colorize.py), run as the venv's python: which one follows the script it is given. Logs each start
(FAKE_LOG). What a job does follows its text or input: slow (takes a while), die (the worker
crashes), bad (the job fails)."""

import json
import os
import sys
import time

script = os.path.basename(sys.argv[-1])
with open(os.environ["FAKE_LOG"], "a") as f:
    env = {k: os.environ.get(k) for k in ("DDCOLOR_MODEL", "CUDA_DEVICE_ID", "CUDA_VISIBLE_DEVICES")}
    f.write(json.dumps({"pid": os.getpid(), "worker": script, "env": env, "cwd": os.getcwd()}) + "\n")
print("a library says hello", flush=True)  # not protocol: the log's


def crash(why):
    print(why, file=sys.stderr, flush=True)
    sys.exit(1)


def speech(job):
    what = job["text"]
    if what == "die":
        crash("RuntimeError: voice crashed")
    if what == "slow":
        time.sleep(1)
    if what == "bad":
        return {"ok": False, "error": "ValueError: no such voice"}
    with open(job["out"], "wb") as f:
        f.write(("RIFF " + what).encode())
    return {"ok": True, "secs": 2.0, "voice": job.get("voice") or "af_heart"}


def forecast(job):
    s, h = job["series"], job["horizon"]
    return {"ok": True, "forecast": [s[-1]] * h, "low": [s[-1] - 1] * h, "high": [s[-1] + 1] * h}


def colorize(job):
    print(json.dumps({"status": "loading"}), flush=True)  # not the answer
    what = job["input"]
    if "die" in what:
        crash("RuntimeError: CUDA error: an illegal memory access")
    if "slow" in what:
        time.sleep(30)
    if "bad" in what:
        return {"ok": False, "error": "cannot read image"}
    with open(job["output"], "wb") as f:
        f.write(b"PNG " + what.encode())
    return {"ok": True}


for line in sys.stdin:
    job = json.loads(line)
    out = {"speech.py": speech, "forecast.py": forecast}.get(script, colorize)(job)
    if "id" in job:
        out["id"] = job["id"]
    print(json.dumps(out), flush=True)
