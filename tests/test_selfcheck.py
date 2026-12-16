"""`fdbja self-check`: the schedule, the comparison, and that it can fail."""
import contextlib
import io
import json
import os
import tempfile
import unittest

import numpy as np

from fdbja import selfcheck as sc
from fdbja.cli import main


class ScheduleTest(unittest.TestCase):
    def test_events_follow_from_the_speech(self):
        s = sc.make_schedule(np.random.default_rng(3), 30)
        self.assertEqual(len(s["turn_ends"]), 30)
        ends = {b for _a, b in s["user"]}
        onsets = [a for a, _b in s["system"]]
        for e in s["turn_ends"]:
            self.assertIn(e["time"], ends)
            if e["latency"] is not None:
                self.assertTrue(any(abs(a - e["time"] - e["latency"]) < 1e-9 for a in onsets))
        self.assertEqual({e["outcome"] for e in s["turn_ends"]},
                         {"after", "early", "no_response"})
        self.assertEqual({p["outcome"] for p in s["pauses"]}, {"short", "silent"})

    def test_the_shortest_schedule_holds_every_kind_of_event(self):
        for seed in range(50):
            s = sc.make_schedule(np.random.default_rng(seed), sc.MIN_TURNS)
            self.assertEqual({e["outcome"] for e in s["turn_ends"]},
                             {"after", "early", "no_response"})
            self.assertEqual({p["outcome"] for p in s["pauses"]}, {"short", "silent"})
        with self.assertRaisesRegex(ValueError, "at least 10 turns"):
            sc.make_schedule(np.random.default_rng(0), sc.MIN_TURNS - 1)

    def test_audio_is_where_the_schedule_says(self):
        s = sc.make_schedule(np.random.default_rng(1), 10)
        x = sc.synthesise(s, np.random.default_rng(2), level_db=-26.0)
        a, b = s["user"][0]
        rms = np.sqrt(np.mean(x[int(a * 16000):int(b * 16000), 0] ** 2))
        self.assertAlmostEqual(20 * np.log10(rms), -26.0, delta=1.0)
        self.assertLess(np.abs(x[:int(0.9 * 16000), 0]).max(), 1e-3)


class CompareTest(unittest.TestCase):
    TRUTH = {"turn_ends": [{"time": 4.0, "latency": 0.5, "outcome": "after"},
                           {"time": 9.0, "latency": None, "outcome": "no_response"}],
             "pauses": [{"start": 6.0, "end": 6.7, "outcome": "silent"}]}

    def test_counts_and_latency_error(self):
        events = [{"type": "turn_end", "time": 4.02, "latency": 0.46, "outcome": "after"},
                  {"type": "turn_end", "time": 9.0, "latency": 1.0, "outcome": "after"},
                  {"type": "turn_end", "time": 20.0, "latency": None, "outcome": "no_response"}]
        c = sc.compare([self.TRUTH], [events])
        self.assertEqual(c["turn_ends"],
                         {"scheduled": 2, "missed": 0, "extra": 1, "other_outcome": 1})
        self.assertEqual(c["pauses"]["missed"], 1)
        self.assertEqual(c["wrong_share"], 1.0)         # 3 wrong of 3 scheduled
        self.assertEqual(c["latency"]["n"], 1)
        self.assertAlmostEqual(c["latency"]["mean_error"], -0.04)

    def test_no_event_at_all(self):
        c = sc.compare([self.TRUTH], [[]])
        self.assertIsNone(c["latency"])
        self.assertEqual(sc._failures(c), ["wrong_share", "mean_error", "p95_error"])


class SelfCheckTest(unittest.TestCase):
    def test_default_settings_pass(self):
        r = sc.self_check(recordings=1, turns=20)
        self.assertTrue(r["passed"], [(c["condition"], c["failed"]) for c in r["conditions"]])
        for c in r["conditions"]:
            if c["inside"]:
                self.assertEqual(c["wrong_share"], 0.0)
        text = sc.format_report(r)
        self.assertIn("PASSED", text)
        self.assertIn("does not show the error on real speech", text)

    def test_a_detector_that_hears_nothing_fails(self):
        r = sc.self_check({"min_level_db": -10.0}, recordings=1, turns=10)
        self.assertFalse(r["passed"])
        self.assertIn("wrong_share", r["conditions"][0]["failed"])
        self.assertIn("FAILED", sc.format_report(r))

    def test_settings_that_redefine_the_events_are_refused(self):
        with self.assertRaisesRegex(ValueError, "turn_min_seconds"):
            sc.self_check({"turn_min_seconds": 4.0})


class CommandTest(unittest.TestCase):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["self-check", *args])
        return code, out.getvalue(), err.getvalue()

    def test_exit_status_and_json(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.json")
            code, out, _ = self.run_cli("--recordings", "1", "--turns", "10", "--json", path)
            self.assertEqual(code, 0, out)
            with open(path, encoding="utf-8") as f:
                self.assertTrue(json.load(f)["passed"])
        code, out, _ = self.run_cli("--recordings", "1", "--turns", "10",
                                    "--set", "min_level_db=-10")
        self.assertEqual(code, 1)
        code, _, err = self.run_cli("--set", "turn_min_seconds=4")
        self.assertEqual(code, 2)
        self.assertIn("turn_min_seconds", err)


if __name__ == "__main__":
    unittest.main()
