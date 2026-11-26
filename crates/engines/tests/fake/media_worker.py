"""A stand-in for py/media/engine.py: the same line protocol, no models. Each request goes to
FAKE_MEDIA_LOG with this worker's pid, arguments and budget. The prompt steers a render: "slow"
takes 0.3 s a step (to cancel or pause it), "fail" answers an error after writing half a file,
"crash" dies saying why. Waits between steps while AIPRO_MEDIA_HOME/paused exists, as the engine
does."""

import json
import os
import struct
import sys
import time
import zlib

home = os.environ["AIPRO_MEDIA_HOME"]


def emit(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()


def png(w, h):
    """A PNG's signature and header: what aipro reads of a picture."""
    ihdr = b"IHDR" + struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + ihdr + struct.pack(">I", zlib.crc32(ihdr))


emit({"id": "boot", "ev": "ready", "fake": True})
print("a library printing", flush=True)
for line in sys.stdin:
    req = json.loads(line)
    job, op = req["id"], req["op"]
    with open(os.environ["FAKE_MEDIA_LOG"], "a") as f:
        rec = {"pid": os.getpid(), "argv": sys.argv[1:], "budget": os.environ.get("AIPRO_MEDIA_VRAM_BUDGET")}
        f.write(json.dumps({**rec, "req": req}) + "\n")
    if op == "unload":
        emit({"id": job, "ev": "done"})
        continue
    if op == "tokens":
        emit({"id": job, "ev": "done", "count": len(req["prompt"].split()), "limit": 77})
        continue
    prompt = req.get("prompt") or req.get("text") or ""
    emit({"id": job, "ev": "log", "message": f"{op} job"})
    if "crash" in prompt:
        sys.stderr.write("torch.OutOfMemoryError: CUDA out of memory\n")
        sys.stderr.flush()
        sys.exit(1)
    emit({"id": job, "ev": "progress", "phase": "load", "message": "loading"})
    for i in range(3):
        while os.path.exists(os.path.join(home, "paused")):
            time.sleep(0.05)
        if "slow" in prompt:
            time.sleep(0.3)
        emit({"id": job, "ev": "progress", "phase": "run", "step": i + 1, "steps": 3, "mode": "vram", "modeDetail": "1 card"})
    with open(req["out"], "wb") as f:
        f.write(png(req["width"], req["height"]) if op == "image" else op.encode())
    if "fail" in prompt:
        emit({"id": job, "ev": "error", "message": "RuntimeError: boom"})
        continue
    emit({"id": job, "ev": "done", "path": req["out"], "seconds": 2.0, "frames": 48, "fps": 24, "hasAudio": True})
