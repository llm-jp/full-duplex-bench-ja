"""Write synthetic ``results.json`` files to try ``fdbja compare-runs``.

``compare-runs`` takes one ``results.json`` of ``score-offline`` per
acquisition. Making real ones needs a system to record and several
acquisitions. This script writes files with the same per-event fields for
three placeholder systems, so that the command, its tables and its statements
can be tried in a few seconds. **The numbers mean nothing**: every value is
drawn from a random number generator.

What is simulated, per Pause event: ``no_response`` and ``interrupt`` (0 or 1)
and their sum ``pause_response``, the value that ranks systems on Pause. Each
clip has its own difficulty, shared by all systems and acquisitions, and each
acquisition of a system has its own shift (``--acquisition-sd``).

The true values of ``pause_response`` are: ``system_a`` 0.80, ``system_b``
0.82, ``system_c`` 1.00. With the default settings (5 acquisitions) and
``--margin 0.1``, ``system_c`` is stated as ``different`` from the other two
and the pair a / b (a true difference of 0.02) as ``undetermined``. With
``--acquisitions 12`` the pair a / b becomes ``equivalent``.

Usage::

    uv run python examples/compare_runs/make_example.py --out data/compare_example
    uv run fdbja compare-runs data/compare_example/run*/results.json --margin 0.1
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

# (probability of no response, probability of a barge-in) at a pause
SYSTEMS = {"system_a": (0.60, 0.20), "system_b": (0.57, 0.25), "system_c": (0.80, 0.20)}


def make(acquisitions: int, clips: int, acquisition_sd: float, seed: int):
    rng = np.random.default_rng(seed)
    hard = rng.normal(0.0, 0.10, clips)                 # difficulty of a clip
    n_events = rng.choice([1, 1, 1, 2], clips)          # pauses in a clip
    runs = []
    for _ in range(acquisitions):
        events = []
        for name, (p_none, p_barge) in SYSTEMS.items():
            shift = rng.normal(0.0, acquisition_sd)
            for c in range(clips):
                for i in range(int(n_events[c])):
                    none = float(rng.random() < min(1.0, max(0.0, p_none + hard[c] + shift)))
                    barge = float(rng.random() < p_barge)
                    events.append({"task": "pause", "model": name, "clip": f"clip{c:03d}",
                                   "event_index": i, "no_response": none, "interrupt": barge,
                                   "pause_response": none + barge})
        runs.append({"events": events, "synthetic": True})
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="directory to write run01/, run02/, ... into")
    ap.add_argument("--acquisitions", type=int, default=5)
    ap.add_argument("--clips", type=int, default=200)
    ap.add_argument("--acquisition-sd", type=float, default=0.02,
                    help="standard deviation of the shift of one acquisition of one system")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.acquisitions < 1 or a.clips < 2:
        ap.error("--acquisitions must be 1 or more and --clips 2 or more")
    for k, res in enumerate(make(a.acquisitions, a.clips, a.acquisition_sd, a.seed), 1):
        d = os.path.join(a.out, f"run{k:02d}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "results.json"), "w", encoding="utf-8") as f:
            json.dump(res, f)
    print(f"wrote {a.acquisitions} acquisitions x {len(SYSTEMS)} systems x {a.clips} clips "
          f"under {a.out} (synthetic values)")


if __name__ == "__main__":
    main()
