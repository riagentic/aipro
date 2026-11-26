"""A stand-in for `deno run … bw2col/cli/main.ts <video> <out> --workdir <dir> …`: logs how it was
started (FAKE_LOG), says its stages (some on stderr, as the CLI does), writes a frame and the video.
What it does follows the video's name: slow (never ends), fail (fails)."""

import json
import os
import sys
import time

args = sys.argv[1:]
main = next(i for i, a in enumerate(args) if a.endswith("main.ts"))
video, out = args[main + 1], args[main + 2]
work = args[args.index("--workdir") + 1]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"pid": os.getpid(), "bw2col": args, "cwd": os.getcwd()}) + "\n")


def say(line, err=False):
    print(line, file=sys.stderr if err else sys.stdout, flush=True)


say("Probing video...")
say("  640x480 @ 25.00fps, 4.0s, ~100 frames")
say("Extracting frames...", err=True)
with open(os.path.join(work, "frame-0001.png"), "wb") as f:
    f.write(b"PNG")
with open(out, "wb") as f:
    f.write(b"half a video")
if "fail" in video:
    say("Fatal: ffmpeg failed", err=True)
    say("cleaning up")
    sys.exit(2)
say("Colorizing...")
say("Colorize [=====     ] 50% | 1/2 | ETA: 1s", err=True)
if "slow" in video:
    time.sleep(60)
with open(out, "wb") as f:
    f.write(b"MP4 " + video.encode())
say("Done!")
