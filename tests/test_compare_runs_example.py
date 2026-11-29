"""The synthetic example of ``examples/compare_runs/`` runs through ``compare-runs``."""

import importlib.util
import json
import os
import subprocess
import sys

from fdbja.repeated import compare_runs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "examples", "compare_runs", "make_example.py")


def _load():
    spec = importlib.util.spec_from_file_location("_compare_runs_example", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_example_values_are_consistent():
    ex = _load()
    runs = ex.make(acquisitions=3, clips=40, acquisition_sd=0.02, seed=1)
    assert len(runs) == 3
    for res in runs:
        assert res["synthetic"] is True
        assert {e["model"] for e in res["events"]} == set(ex.SYSTEMS)
        for e in res["events"]:
            assert e["task"] == "pause"
            assert e["pause_response"] == e["no_response"] + e["interrupt"]
    # the same events in every acquisition, as compare-runs needs for its second interval
    keys = [sorted((e["model"], e["clip"], e["event_index"]) for e in res["events"])
            for res in runs]
    assert keys[0] == keys[1] == keys[2]


def test_example_statements_with_default_settings():
    ex = _load()
    out = compare_runs(ex.make(acquisitions=5, clips=200, acquisition_sd=0.02, seed=1),
                       margin=0.1, n_boot=2000)
    by_pair = {(d["a"], d["b"]): d["statement"] for d in out["differences"]}
    assert by_pair[("system_a", "system_c")] == "different"
    assert by_pair[("system_b", "system_c")] == "different"
    assert by_pair[("system_a", "system_b")] == "undetermined"
    assert all(e["interval_from"] in ("clip", "acquisition_and_clip")
               for e in out["systems"].values())


def test_example_script_writes_one_results_json_per_acquisition(tmp_path):
    out = tmp_path / "ex"
    done = subprocess.run([sys.executable, SCRIPT, "--out", str(out), "--acquisitions", "2",
                           "--clips", "10"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert sorted(os.listdir(out)) == ["run01", "run02"]
    with open(out / "run02" / "results.json", encoding="utf-8") as f:
        res = json.load(f)
    assert len({e["clip"] for e in res["events"]}) == 10
    assert "synthetic values" in done.stdout
