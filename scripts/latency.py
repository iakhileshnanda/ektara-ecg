"""CPU time per 10-second ECG in ONNX Runtime. Run it with nothing else busy.

Models take turns in short rounds, so a slow moment on the machine hits all of them.

Usage: python scripts/latency.py runs/<run> [runs/<run> ...]
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROUNDS, PER_ROUND, WARMUP = 20, 50, 100


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    feeds = {
        "ecg_mv": np.random.default_rng(0).normal(0, 0.2, (1, 12, 1000)).astype(np.float32),
        "lead_present": np.ones((1, 12), dtype=np.float32),
    }
    results = []
    for threads in (1, 4):
        sessions = {}
        for run in args.runs:
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            session = ort.InferenceSession(
                str(run / "model.onnx"), options, providers=["CPUExecutionProvider"]
            )
            feed = {i.name: feeds[i.name] for i in session.get_inputs()}
            for _ in range(WARMUP):
                session.run(None, feed)
            sessions[run.name] = session, feed
        times = {name: [] for name in sessions}
        for _ in range(ROUNDS):
            for name, (session, feed) in sessions.items():
                for _ in range(PER_ROUND):
                    start = time.perf_counter()
                    session.run(None, feed)
                    times[name].append((time.perf_counter() - start) * 1000)
        for name, ms in times.items():
            row = {
                "run": name,
                "threads": threads,
                "median_ms": round(float(np.median(ms)), 3),
                "p95_ms": round(float(np.percentile(ms, 95)), 3),
            }
            results.append(row)
            print(row)
    out = Path("runs") / f"latency_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"cpu": platform.processor(), "results": results}, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
