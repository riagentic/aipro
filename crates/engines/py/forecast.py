"""aipro's forecast worker: Chronos-2 on the CPU.

One JSON line in:  {"id", "model": <weights folder>, "series": [..], "horizon": n}
One JSON line out: {"id", "ok", "forecast", "low", "high"} or {"id", "ok": false, "error"}
"""

import json
import sys

_pipes: dict = {}


def pipe(path: str):
    if path not in _pipes:
        from chronos import BaseChronosPipeline

        _pipes.clear()
        _pipes[path] = BaseChronosPipeline.from_pretrained(path, device_map="cpu")
    return _pipes[path]


def forecast(req: dict) -> dict:
    import torch

    series = torch.tensor([float(x) for x in req["series"]], dtype=torch.float32)
    horizon = int(req["horizon"])
    q, _mean = pipe(req["model"]).predict_quantiles(
        inputs=[series], prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9]
    )
    # One series in, one out: (horizon, 3) after the batch and variate axes.
    rows = q[0].reshape(-1, horizon, 3)[0].tolist()
    return {
        "forecast": [r[1] for r in rows],
        "low": [r[0] for r in rows],
        "high": [r[2] for r in rows],
    }


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        try:
            out = {"id": req["id"], "ok": True, **forecast(req)}
        except Exception as exc:  # one bad series must not end the worker
            out = {"id": req["id"], "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
