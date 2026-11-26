"""A stand-in for whisper.cpp's whisper-server: logs how it was started and each form it got
(FAKE_LOG), answers / once "loaded" and /inference with verbose_json. What it does follows the
model's file name: die (exits loading), never (never finishes loading)."""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]


def opt(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


def log(rec):
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps(rec) + "\n")


model = os.path.basename(opt("-m", ""))
log({"pid": os.getpid(), "model": model, "args": args, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")})
if "die" in model:
    print("error: failed to load model", file=sys.stderr)
    sys.exit(1)
t0 = time.time()

WORDS = [(" Ahoj", 0.0, 1.0, 0.91), (" svě", 1.0, 1.6, 0.8), ("te", 1.6, 2.5, 0.6)]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        print("GET / " if self.command == "GET" else self.path, file=sys.stderr)

    def reply(self, code, body):
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        ok = "never" not in model and time.time() - t0 > 0.3
        self.reply(200 if ok else 503, "{}")

    def do_POST(self):
        body = self.rfile.read(int(self.headers["content-length"]))
        boundary = self.headers["content-type"].split("boundary=")[1].encode()
        form = {}
        for part in body.split(b"--" + boundary)[1:-1]:
            head, _, value = part[2:-2].partition(b"\r\n\r\n")
            name = head.split(b'name="')[1].split(b'"')[0].decode()
            form[name] = value.decode() if name != "file" else value.decode() + "@" + head.split(b'filename="')[1].split(b'"')[0].decode()
        log({"model": model, "form": form})
        lang = "cs" if form["language"] == "auto" else form["language"]
        words = [{"word": w, "start": s, "end": e, "probability": p} for w, s, e, p in WORDS]
        seg = {"start": 0.0, "end": 2.5, "text": " Ahoj světe", "words": words}
        self.reply(200, json.dumps({"text": " Ahoj světe ", "language": lang, "segments": [seg]}))


ThreadingHTTPServer(("127.0.0.1", int(opt("--port"))), H).serve_forever()
