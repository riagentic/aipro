"""A stand-in for ACE-Step's `acestep-api`: logs its start and each job (FAKE_LOG), serves the
inventory, /v1/init, /release_task and /query_result in ACE-Step's `{data, error}` envelope. A job
follows its prompt: slow (never ends), fail (fails), remote (its render only over HTTP)."""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
log_file = os.environ["FAKE_LOG"]
out_dir = os.path.join(os.environ["ACESTEP_PROJECT_ROOT"], "renders")
os.makedirs(out_dir, exist_ok=True)


def log(rec):
    with open(log_file, "a") as f:
        f.write(json.dumps(rec) + "\n")


log({"pid": os.getpid(), "acestep": args, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "cwd": os.getcwd()})
state = {"loaded": None, "tasks": {}}


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        print(f'"{self.command} {self.path} HTTP/1.1" 200', file=sys.stderr)

    def reply(self, data, error=None, code=200, raw=None):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(raw if raw is not None else json.dumps({"data": data, "error": error}).encode())

    def do_GET(self):
        if self.path == "/v1/model_inventory":
            ck = os.environ["ACESTEP_CHECKPOINTS_DIR"]
            names = sorted(os.listdir(ck))
            return self.reply({"models": [{"name": n, "is_loaded": n == state["loaded"]} for n in names]})
        if self.path == "/v1/audio/served.wav":
            return self.reply(None, raw=b"RIFF served")
        self.reply(None, "not found", 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/v1/init":
            state["loaded"] = body["model"]
            return self.reply({})
        if self.path == "/release_task":
            log({"job": body})
            tid = f"t{len(state['tasks'])}"
            state["tasks"][tid] = {"body": body, "polls": 0}
            return self.reply({"task_id": tid})
        if self.path == "/query_result":
            tid = json.loads(body["task_id_list"])[0]
            t = state["tasks"][tid]
            t["polls"] += 1
            prompt = t["body"]["prompt"]
            row = {"task_id": tid, "status": 0, "result": "[]"}
            if prompt == "fail":
                row.update(status=2, result=json.dumps([{"file": "", "error": "CUDA out of memory"}]))
            elif t["polls"] == 1 or prompt == "slow":
                row["progress_text"] = "10:33:00 | INFO | [generate_music] Preparing inputs..."
            else:
                if prompt == "remote":
                    file = "/v1/audio/served.wav"
                else:
                    path = os.path.join(out_dir, f"{tid}.wav")
                    with open(path, "wb") as f:
                        f.write(b"RIFF " + prompt.encode())
                    file = "/v1/audio?path=" + quote(path, safe="")
                row.update(status=1, result=json.dumps([{"file": file, "metas": {"bpm": 90}, "progress": 100}]))
            return self.reply([row])
        self.reply(None, "not found", 404)


ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
