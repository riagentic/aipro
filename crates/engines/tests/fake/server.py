"""A stand-in for llama-server, Strata's launcher and `basalt serve`: logs how it was started
(FAKE_LOG), answers /health and a streamed /v1/chat/completions. What it does follows the model's
file name: oomctx (out of memory above 8K of context), oomw (out of memory once, on the weights),
cut (the stream stops mid-answer, as a crashed engine's does), hang (/health never answers, exits
after 3 s), never (never finishes loading), die (dies after it loaded, as a crash does)."""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
if args == ["--version"]:
    print("version: 1 (fake)")
    sys.exit(0)


def opt(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


own = "--family" in args or (args[:1] == ["serve"])
model = os.path.basename(opt("-m", "")) or ("strata" if "--family" in args else "basalt")
# the name it answers to: llama-server its file's; Strata and Basalt their own, never aipro's
SERVED = f"{model}-served" if own else model
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"pid": os.getpid(), "model": model, "args": args, "cwd": os.getcwd()}) + "\n")

if "oomctx" in model and int(opt("-c", "0")) > 8192:
    print("llama_kv_cache: failed to allocate buffer for kv cache", file=sys.stderr)
    print("ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory", file=sys.stderr)
    sys.exit(1)
if "oomw" in model:
    mark = opt("-m") + ".tried"
    if not os.path.exists(mark):
        open(mark, "w").close()
        print("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000 MiB on device 0: cudaMalloc failed: out of memory", file=sys.stderr)
        print("llama_model_load: error loading model: unable to allocate CUDA0 buffer", file=sys.stderr)
        sys.exit(1)
if "hang" in model:
    threading.Timer(3, lambda: os._exit(3)).start()
if "die" in model:
    # loaded (past the health poll's 0.5 s), then gone: a crash, or the OOM killer
    threading.Timer(1.5, lambda: os._exit(9)).start()

t0 = time.time()


def loaded():
    return "never" not in model and time.time() - t0 > 0.3


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        print("GET /health" if self.path == "/health" else self.path, file=sys.stderr)

    def reply(self, code, body, kind="application/json"):
        self.send_response(code)
        self.send_header("content-type", kind)
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        if self.path == "/v1/models":
            return self.reply(200, json.dumps({"data": [{"id": SERVED}]}))
        if self.path != "/health":
            return self.reply(404, "{}")
        if "hang" in model:
            time.sleep(3600)
        if own:
            return self.reply(200, json.dumps({"loaded": loaded()}))
        self.reply(200 if loaded() else 503, json.dumps({"status": "ok" if loaded() else "loading"}))

    def do_POST(self):
        n = int(self.headers.get("content-length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        assert body.get("stream") is True
        if own and body.get("model") != SERVED:  # Strata and Basalt answer to their own name only
            return self.reply(404, json.dumps({"error": {"code": "model_not_found"}}))
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for piece in ["Hel", "lo"]:
            ev = {"choices": [{"delta": {"content": piece}}]}
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            self.wfile.flush()
            if "cut" in model:  # the engine dies mid-answer: no usage, no [DONE]
                self.close_connection = True
                return
        ev = {"choices": [{"delta": {}}], "usage": {"completion_tokens": 2}}
        self.wfile.write(f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode())


ThreadingHTTPServer(("127.0.0.1", int(opt("--port"))), H).serve_forever()
