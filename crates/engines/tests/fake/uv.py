"""A stand-in for uv: `venv` makes a venv whose python is the fake worker (worker.py), `pip install`
succeeds — or fails while a `uv-fail` file is beside FAKE_LOG. Logs each call (FAKE_LOG)."""

import json
import os
import sys

args = sys.argv[1:]
root = os.path.dirname(os.environ["FAKE_LOG"])
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"pid": os.getpid(), "uv": args}) + "\n")
if args == ["--version"]:
    print("uv 0.0.0 (fake)")
elif args[0] == "venv":
    py = os.path.join(args[-1], "bin", "python")
    os.makedirs(os.path.dirname(py), exist_ok=True)
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
    with open(py, "w") as f:
        f.write(f'#!/bin/sh\nexec python3 {worker} "$@"\n')
    os.chmod(py, 0o755)
elif args[0] == "pip" and os.path.exists(os.path.join(root, "uv-fail")):
    print("Resolving dependencies", file=sys.stderr)
    print("error: no matching distribution", file=sys.stderr)
    sys.exit(1)
