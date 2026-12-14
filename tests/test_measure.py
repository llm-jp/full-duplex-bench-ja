"""``fdbja measure`` / ``fdbja make-profile``: synthetic two-channel signals."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

import fdbja
from fdbja import cli, load_profile, make_profile, measure
from fdbja import measurement as ms

SR = 16000
TOTAL = 40.0
D = 0.021           # one 20 ms frame

# user (channel 0) and system (channel 1) speech, seconds
USER = [(1.0, 4.0),                     # turn 1
        (9.0, 12.0), (12.7, 16.0),      # turn 2 with a 0.7 s pause
        (20.0, 23.0), (23.8, 27.0),     # turn 3 with a 0.8 s pause
        (30.0, 33.0)]                   # turn 4
SYSTEM = [(4.5, 7.0),                   # response to turn 1, +0.5 s
          (12.2, 12.6),                 # short vocalisation in the pause of turn 2
          (15.8, 18.0),                 # response to turn 2, 0.2 s before its end
          (23.3, 26.0),                 # starts in the pause of turn 3 and keeps going
          (31.0, 31.4)]                 # short vocalisation while the user speaks (turn 4)
# a human-human dialogue: A (channel 0) and B (channel 1) alternate
HUMAN_A = [(1.0, 4.0), (7.6, 10.6), (14.2, 17.0)]
HUMAN_B = [(4.3, 7.0), (11.0, 14.0)]    # latencies B: +0.3, +0.4; A: +0.6, +0.2
# a system that is speaking at every one of the user's turn ends
BUSY = [(2.0, 6.0), (10.0, 18.0), (21.0, 29.0), (31.0, 35.0)]


def _signal(segments, total=TOTAL, sr=SR, seed=0):
    """Tones at -20 dBFS on ``segments``, noise at -80 dBFS elsewhere."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(total * sr)) * 1e-4
    t = np.arange(len(x)) / sr
    for s, e in segments:
        m = (t >= s) & (t < e)
        x[m] += 0.1 * np.sqrt(2) * np.sin(2 * np.pi * 220 * t[m])
    return x.astype(np.float32)


def _stereo(a, b, total=TOTAL, sr=SR):
    return np.stack([_signal(a, total, sr, 0), _signal(b, total, sr, 1)], axis=1)


class _Files(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def wav(self, name, data, sr=SR):
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        sf.write(path, data, sr, subtype="PCM_16")
        return path


class EventsAndStatsTest(_Files):
    def setUp(self):
        super().setUp()
        self.path = self.wav("rec.wav", _stereo(USER, SYSTEM))
        self.m = measure(self.path)

    def test_turn_ends_and_latency(self):
        ends = [e for e in self.m.events if e["type"] == "turn_end"]
        self.assertEqual([e["outcome"] for e in ends], ["after", "early", "no_response"])
        self.assertAlmostEqual(ends[0]["time"], 4.0, delta=D)
        self.assertAlmostEqual(ends[0]["latency"], 0.5, delta=2 * D)
        self.assertAlmostEqual(ends[1]["latency"], -0.2, delta=2 * D)   # the sign is kept
        te = self.m.stats["turn_end"]
        self.assertEqual((te["n"], te["n_response"]), (3, 2))
        self.assertAlmostEqual(te["response_rate"], 2 / 3, places=3)
        self.assertAlmostEqual(te["no_response_rate"], 1 / 3, places=3)
        self.assertAlmostEqual(te["latency_median"], 0.15, delta=2 * D)
        self.assertAlmostEqual(te["latency_q1"], -0.025, delta=2 * D)
        self.assertAlmostEqual(te["latency_q3"], 0.325, delta=2 * D)
        self.assertEqual(te["early_start_rate"], 0.5)
        # turn 3 ends while the system is already speaking: not a turn end
        self.assertEqual(te["skipped"]["system_speaking"], 1)

    def test_pauses_split_by_length(self):
        pauses = [e for e in self.m.events if e["type"] == "pause"]
        self.assertEqual([p["outcome"] for p in pauses], ["short", "long"])
        self.assertAlmostEqual(pauses[0]["start"], 12.0, delta=D)
        self.assertAlmostEqual(pauses[0]["end"], 12.7, delta=D)
        pa = self.m.stats["pause"]
        self.assertEqual((pa["n"], pa["n_short"], pa["n_long"]), (2, 1, 1))
        self.assertEqual((pa["voiced_rate"], pa["short_rate"], pa["long_rate"]), (1.0, 0.5, 0.5))

    def test_starts_during_user_speech_overlap_and_speaking_time(self):
        st = self.m.stats["start_in_user_speech"]
        # the early response to turn 2 is listed under n_at_turn_end
        self.assertEqual((st["n"], st["n_short"], st["n_long"], st["n_at_turn_end"]),
                         (1, 1, 0, 1))
        self.assertAlmostEqual(st["per_minute_of_user_speech"], 60 / 18.5, delta=0.05)
        ov, sp = self.m.stats["overlap"], self.m.stats["speaking"]
        self.assertAlmostEqual(ov["seconds"], 2.8, delta=0.1)
        self.assertAlmostEqual(ov["share_of_recording"], 2.8 / 40, delta=0.003)
        self.assertAlmostEqual(sp["user_seconds"], 18.5, delta=0.15)
        self.assertAlmostEqual(sp["system_seconds"], 8.2, delta=0.15)
        self.assertAlmostEqual(sp["system_share_of_speech"], 8.2 / 26.7, delta=0.01)

    def test_without_profile_only_the_listener_judgement_layer_is_scored(self):
        self.assertIsNone(self.m.profile)
        self.assertEqual(self.m.target, "listener-judgement")
        sc = self.m.score
        self.assertIsNone(sc["profile"])
        self.assertIsNone(sc["reference"])
        self.assertIsNone(sc["reference_score"])
        # pause of turn 2: brief reaction; pause of turn 3: speech that keeps going
        self.assertEqual((sc["pause_no_reaction_rate"], sc["pause_barge_in_rate"],
                          sc["pause_reaction_penalty"], sc["n_pauses"]), (0.0, 0.5, 0.5, 2))
        # nothing of the human norm: there is no norm to compare with
        self.assertFalse(set(ms.LAYER_SCORE_KEYS["human_norm"]) & set(sc))
        self.assertNotIn("latency_tolerance", sc)
        self.assertNotIn("note", sc)
        self.assertIn("|profile:none|target:listener-judgement|", self.m.signature)

    def test_thresholds_can_be_changed(self):
        # turns must last 4 s: turn 1 (3 s) and turn 4 (3 s) are no longer turn ends
        m = measure(self.path, config={"turn_min_seconds": 4.0})
        self.assertEqual(m.stats["turn_end"]["n"], 1)
        # a short vocalisation of at most 0.3 s: the 0.4 s one in the pause is now long
        m = measure(self.path, config={"short_max_seconds": 0.3})
        self.assertEqual(m.stats["pause"]["n_long"], 2)
        # pauses of 0.75 s and more only
        m = measure(self.path, config={"pause_min_gap": 0.75})
        self.assertEqual(m.stats["pause"]["n"], 1)

    def test_swapped_channels(self):
        m = measure(self.path, user_channel=1)
        self.assertAlmostEqual(m.stats["speaking"]["user_seconds"], 8.2, delta=0.15)
        self.assertIn("ch:user=1,sys=0", m.signature)

    def test_report_text(self):
        text = str(self.m)
        self.assertIn("user turn ends (n = 3)", text)
        self.assertIn("by length only", text)
        self.assertIn("signature: fdbja:", text)
        self.assertIn("not comparable with the leaderboard", text)


class InputFormsTest(_Files):
    def test_mono_pair_arrays_and_other_sampling_rate(self):
        x = _stereo(USER, SYSTEM)
        ref = measure(self.wav("rec.wav", x)).stats
        u, s = self.wav("user.wav", x[:, 0]), self.wav("system.wav", x[:, 1])
        m = measure(u, s)
        self.assertEqual(m.stats, ref)
        self.assertIn("ch:user=input1,sys=input2", m.signature)
        # float arrays instead of 16-bit files: the same events
        for got in (measure(x, sample_rate=SR), measure(x[:, 0], x[:, 1], sample_rate=SR)):
            self.assertEqual(got.stats["turn_end"]["n"], ref["turn_end"]["n"])
            self.assertEqual(got.stats["pause"], ref["pause"])
        # 8 kHz input is used as it is (no resampling)
        m8 = measure(_stereo(USER, SYSTEM, sr=8000), sample_rate=8000)
        self.assertEqual(m8.stats["turn_end"]["n"], 3)
        self.assertAlmostEqual(m8.stats["turn_end"]["latency_median"], 0.15, delta=2 * D)

    def test_directory_is_pooled(self):
        self.wav("set/a.wav", _stereo(USER, SYSTEM))
        self.wav("set/b.wav", _stereo(USER, SYSTEM[:1]))
        m = measure(os.path.join(self.dir, "set"))
        self.assertEqual([r["name"] for r in m.recordings], ["a.wav", "b.wav"])
        self.assertEqual(m.stats["n_recordings"], 2)
        self.assertEqual(m.stats["turn_end"]["n"],
                         sum(r["stats"]["turn_end"]["n"] for r in m.recordings))
        self.assertAlmostEqual(m.stats["duration_seconds"], 80.0, delta=0.1)
        self.assertEqual({e["recording"] for e in m.events}, {0, 1})
        self.assertIn("ALL", str(m))

    def test_bad_input(self):
        x = _stereo(USER, SYSTEM)
        with self.assertRaises(ValueError):
            measure(self.wav("mono.wav", x[:, 0]))          # one channel, no system input
        with self.assertRaises(ValueError):
            measure(x.T, sample_rate=SR)                     # (channels, samples)
        with self.assertRaises(ValueError):
            measure(x)                                       # arrays need sample_rate
        with self.assertRaises(ValueError):
            measure(x, sample_rate=SR, config={"no_such_key": 1})
        with self.assertRaises(ValueError):
            measure(x, sample_rate=SR, config={"vad": {"search": 1.0}})

    def test_silent_system_gives_warning_not_error(self):
        m = measure(_stereo(USER, []), sample_rate=SR)
        self.assertEqual(m.stats["turn_end"]["response_rate"], 0.0)
        self.assertIsNone(m.stats["turn_end"]["latency_median"])
        self.assertTrue(any("system channel" in w for w in m.warnings))


class ProfileTest(_Files):
    def test_generic_profile_is_rule_constants_only(self):
        p = load_profile("generic")
        self.assertEqual(p["norms"]["response_latency"]["low"], -0.5)
        self.assertEqual(p["norms"]["response_latency"]["high"], 2.0)
        self.assertEqual(p["meta"]["n_recordings"], 0)
        self.assertIsNone(p["reference"])
        self.assertIn("Not derived from human data", p["description"])
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR, profile="generic")
        sc = m.score
        # the tolerance range is the response window, so this is the response rate
        self.assertEqual(sc["latency_in_tolerance_rate"], m.stats["turn_end"]["response_rate"])
        self.assertEqual(sc["latency_deviation_mean"], 0.0)
        # pause of turn 2: brief reaction; pause of turn 3: speech that keeps going
        self.assertEqual((sc["pause_no_reaction_rate"], sc["pause_barge_in_rate"],
                          sc["pause_reaction_penalty"]), (0.0, 0.5, 0.5))
        self.assertIn("no human reference", sc["note"])
        self.assertIn("|profile:generic|target:both|", m.signature)
        # names of the published benchmark columns are not reused
        published = {"TOR", "pause_response", "pause_no_response_rate",
                     "pause_interrupt_rate", "lat_median", "overlap_rate"}
        self.assertFalse(published & set(sc))
        self.assertFalse(published & {k for part in m.stats.values()
                                      if isinstance(part, dict) for k in part})

    def test_make_profile_round_trip(self):
        human = self.wav("human/h1.wav", _stereo(HUMAN_A, HUMAN_B, total=20.0))
        profile = make_profile(os.path.dirname(human), language="ja",
                               relationship="strangers", situation="chat",
                               medium="video call", source="synthetic test signal",
                               tolerance_percentiles=(0, 100))
        meta = profile["meta"]
        self.assertEqual((meta["language"], meta["relationship"], meta["situation"],
                          meta["medium"]), ("ja", "strangers", "chat", "video call"))
        self.assertEqual(meta["n_recordings"], 1)
        self.assertEqual(meta["n_events"]["responses"], 4)       # both speakers as the user
        self.assertEqual(meta["detection"], ms.DEFAULT_MEASURE.to_dict())
        self.assertTrue(meta["warnings"])                          # only 4 responses
        tol = profile["norms"]["response_latency"]
        self.assertAlmostEqual(tol["low"], 0.2, delta=2 * D)
        self.assertAlmostEqual(tol["high"], 0.6, delta=2 * D)
        self.assertEqual(profile["reference"]["turn_end"]["n_response"], 4)

        path = ms.write_profile(profile, os.path.join(self.dir, "out", "profile.json"))
        self.assertEqual(load_profile(path), profile)
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR, profile=path)
        sc = m.score
        # +0.5 s is inside 0.2-0.6 s, -0.2 s is 0.4 s outside, one turn end has no response
        self.assertAlmostEqual(sc["latency_in_tolerance_rate"], 1 / 3, places=3)
        self.assertAlmostEqual(sc["latency_deviation_mean"], 0.2, delta=2 * D)
        self.assertEqual(sc["reference"]["turn_end"]["n_response"], 4)
        self.assertRegex(m.signature, r"\|profile:ja-strangers-chat-video_call@[0-9a-f]{8}\|")
        self.assertEqual(m.profile["meta"]["medium"], "video call")
        self.assertIn("profile reference", str(m))

    def test_profile_carries_its_detection_settings(self):
        human = self.wav("h.wav", _stereo(HUMAN_A, HUMAN_B, total=20.0))
        profile = make_profile(human, language="ja", relationship="strangers",
                               situation="chat", medium="video call",
                               config={"turn_min_seconds": 2.5})
        x = _stereo(USER, SYSTEM)
        m = measure(x, sample_rate=SR, profile=profile)
        self.assertEqual(m.config["turn_min_seconds"], 2.5)         # taken from the profile
        self.assertIn("events:custom(turn_min_seconds=2.5)", m.signature)
        self.assertEqual(m.warnings, [])
        m = measure(x, sample_rate=SR, profile=profile, config={})
        self.assertTrue(any("differ" in w for w in m.warnings))

    def _human_profile(self, **kw):
        # two "human-human" recordings: plain alternation, and one with pauses
        self.wav("human/h1.wav", _stereo(HUMAN_A, HUMAN_B, total=20.0))
        self.wav("human/h2.wav", _stereo(USER, SYSTEM))
        return make_profile(os.path.join(self.dir, "human"), language="ja",
                            relationship="strangers", situation="chat",
                            medium="video call", **kw)

    def test_profile_stores_the_scores_of_its_own_recordings(self):
        profile = self._human_profile(tolerance_percentiles=(0, 100))
        own = profile["reference_score"]
        self.assertEqual(
            set(own),
            {"basis", "note", "latency_in_tolerance_rate", "latency_deviation_mean",
             "turn_end_no_response_rate", "n_turn_ends", "pause_no_reaction_rate",
             "pause_barge_in_rate", "pause_reaction_penalty", "n_pauses"})
        # said in the JSON itself: the same recordings, hence optimistic
        self.assertIn("recordings this profile was made from", own["basis"])
        self.assertIn("optimistic", own["note"])
        self.assertEqual(own["n_turn_ends"], profile["meta"]["n_events"]["turn_ends"])
        self.assertEqual(own["n_pauses"], profile["meta"]["n_events"]["pauses"])
        self.assertEqual(own["turn_end_no_response_rate"],
                         profile["reference"]["turn_end"]["no_response_rate"])
        # even with a range that holds every human latency the share is below
        # 1: a turn end without a response counts as outside the range
        self.assertGreater(own["turn_end_no_response_rate"], 0.0)
        self.assertAlmostEqual(own["latency_in_tolerance_rate"],
                               1 - own["turn_end_no_response_rate"], places=3)
        self.assertEqual(own["latency_deviation_mean"], 0.0)
        # the same values as measuring those recordings under the profile, each
        # speaker in turn as the user
        human = os.path.join(self.dir, "human")
        sides = [measure(human, profile=profile, user_channel=ch).score for ch in (0, 1)]
        for n_key, keys in (("n_turn_ends", ["latency_in_tolerance_rate",
                                             "turn_end_no_response_rate"]),
                            ("n_pauses", ["pause_no_reaction_rate", "pause_barge_in_rate",
                                          "pause_reaction_penalty"])):
            n = sum(s[n_key] for s in sides)
            self.assertEqual(own[n_key], n)
            self.assertGreater(n, 0)
            for k in keys:
                pooled = sum(s[k] * s[n_key] for s in sides if s[n_key]) / n
                self.assertAlmostEqual(own[k], pooled, places=3, msg=k)
        # with the default 5-95 % range some human responses fall outside by
        # construction
        narrow = self._human_profile()["reference_score"]
        self.assertLess(narrow["latency_in_tolerance_rate"],
                        1 - narrow["turn_end_no_response_rate"])
        self.assertGreater(narrow["latency_deviation_mean"], 0.0)

    def test_scores_are_shown_next_to_those_of_the_profile(self):
        profile = self._human_profile(tolerance_percentiles=(0, 100))
        own = profile["reference_score"]
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR, profile=profile)
        self.assertEqual(m.score["reference_score"], own)
        self.assertEqual(m.to_dict()["score"]["reference_score"], own)
        self.assertEqual(m.score["turn_end_no_response_rate"],
                         m.stats["turn_end"]["no_response_rate"])
        text = str(m)
        self.assertIn(f"(profile's own recordings: {100 * own['latency_in_tolerance_rate']:.1f} %"
                      f", n = {own['n_turn_ends']})", text)
        self.assertIn(f"(profile's own recordings: {own['pause_reaction_penalty']:.3f}"
                      f", n = {own['n_pauses']})", text)
        self.assertIn("optimistic", text)
        self.assertNotIn("note", m.score)

    def test_profile_without_scores_of_its_own_recordings_still_loads(self):
        # a profile written before ``reference_score`` existed
        old = self._human_profile()
        del old["reference_score"]
        path = ms.write_profile(old, os.path.join(self.dir, "old.json"))
        self.assertEqual(load_profile(path), old)
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR, profile=path)
        self.assertIsNone(m.score["reference_score"])
        self.assertIsNotNone(m.score["latency_in_tolerance_rate"])
        self.assertIn("earlier version", m.score["note"])
        text = str(m)
        self.assertNotIn("profile's own recordings:", text)
        self.assertIn("profile reference", text)
        json.dumps(m.to_dict())
        # the built-in profile has none either
        g = measure(_stereo(USER, SYSTEM), sample_rate=SR, profile="generic")
        self.assertIsNone(g.score["reference_score"])
        self.assertNotIn("profile's own recordings:", str(g))
        bad = self._human_profile()
        bad["reference_score"] = [0.5]
        with self.assertRaises(ValueError):
            load_profile(bad)

    def test_malformed_profile(self):
        with self.assertRaises(ValueError):
            load_profile({"format": "something-else"})
        bad = load_profile("generic")
        bad["norms"]["response_latency"] = {"low": 1.0, "high": 0.0}
        with self.assertRaises(ValueError):
            load_profile(bad)
        with self.assertRaises(ValueError):                         # no response at all
            make_profile(self.wav("s.wav", _stereo(USER, [])), language="ja",
                         relationship="x", situation="x", medium="x")


class LayersAndSkippedTurnEndsTest(unittest.TestCase):
    def test_share_of_turn_ends_skipped_because_the_system_was_speaking(self):
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR)
        te = m.stats["turn_end"]
        # 3 turn ends counted, 1 skipped: 1 / 4
        self.assertEqual((te["n"], te["skipped"]["system_speaking"]), (3, 1))
        self.assertEqual(te["skipped_system_speaking_rate"], 0.25)
        self.assertEqual(m.recordings[0]["stats"]["turn_end"]["skipped_system_speaking_rate"], 0.25)
        self.assertIn("not counted: system already speaking", str(m))
        self.assertIn("1 / 4 (25.0 %)", str(m))
        self.assertLess(0.25, ms.SYSTEM_SPEAKING_NOTICE)
        self.assertEqual(m.warnings, [])
        # the notice follows the constant
        with mock.patch.object(ms, "SYSTEM_SPEAKING_NOTICE", 0.25):
            noted = measure(_stereo(USER, SYSTEM), sample_rate=SR)
        self.assertTrue(any("already speaking" in w for w in noted.warnings))

    def test_system_speaking_at_every_turn_end(self):
        m = measure(_stereo(USER, BUSY), sample_rate=SR)
        te = m.stats["turn_end"]
        self.assertEqual((te["n"], te["skipped"]["system_speaking"]), (0, 4))
        self.assertEqual(te["skipped_system_speaking_rate"], 1.0)
        self.assertIsNone(te["no_response_rate"])       # nothing left to describe
        notices = [w for w in m.warnings if "already speaking" in w]
        self.assertEqual(len(notices), 1)
        self.assertIn("4 of 4 user turn ends (100.0 %)", notices[0])
        self.assertIn("interpret them with care", notices[0])
        self.assertIn("warning: 4 of 4 user turn ends", str(m))
        # not the channel-assignment hint: turn ends were found, then skipped
        self.assertFalse(any("no turn end detected" in w for w in m.warnings))
        self.assertTrue(any("already speaking" in w for w in m.to_dict()["warnings"]))
        # no candidate at all: no share, no notice
        quiet = measure(_stereo([], SYSTEM), sample_rate=SR)
        self.assertIsNone(quiet.stats["turn_end"]["skipped_system_speaking_rate"])
        self.assertTrue(any("no turn end detected" in w for w in quiet.warnings))

    def test_constant_level_next_to_digital_silence_names_the_cause(self):
        # noise of one level with exact zeros between: the quietest sound of the
        # channel is the sound itself, so nothing rises above the threshold
        rng = np.random.default_rng(0)
        x = np.zeros((SR * 12, 2))
        for ch, a, b in ((0, 1.0, 4.0), (1, 4.5, 7.0), (0, 8.0, 11.0)):
            x[int(a * SR):int(b * SR), ch] = 0.2 * rng.standard_normal(int(b * SR) - int(a * SR))
        m = measure(x, sample_rate=SR)
        for who in ("user", "system"):
            w = [w for w in m.warnings if f"no voice detected on the {who} channel" in w]
            self.assertEqual(len(w), 1)
            self.assertIn("never rises 6 dB above the quietest sound of the channel", w[0])
        self.assertFalse(any("check the channel assignment" in w for w in m.warnings))
        # the mode "floor" has its own margin (rel_db), and the warning names that one
        m = measure(x, sample_rate=SR, config={"vad": {"mode": "floor"}})
        w = [w for w in m.warnings if "no voice detected on the user channel" in w]
        self.assertIn("never rises 20 dB above the quietest sound of the channel", w[0])
        # a channel of digital silence keeps the short warning and the hint
        quiet = measure(_stereo([], SYSTEM), sample_rate=SR)
        w = [w for w in quiet.warnings if "no voice detected on the user channel" in w]
        self.assertEqual(len(w), 1)
        self.assertNotIn("never rises", w[0])
        self.assertTrue(any("check the channel assignment" in w for w in quiet.warnings))

    def test_short_bursts_above_the_threshold_are_not_called_constant_level(self):
        # frames do exceed the threshold, and are dropped for their length
        # (min_voiced): the level is not the cause, so the warning stays short
        x = np.zeros((SR * 10, 2))
        x[:, 0] = 0.011
        x[:SR, 0] = 0.01
        for at in (2.0, 4.0, 6.0, 8.0):
            x[int(at * SR):int((at + 0.04) * SR), 0] = 0.05
        m = measure(x, sample_rate=SR)
        w = [w for w in m.warnings if "no voice detected on the user channel" in w]
        self.assertEqual(len(w), 1)
        self.assertNotIn("never rises", w[0])

    def test_every_score_value_belongs_to_one_layer(self):
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR, profile="generic")
        res = m.to_dict()
        layers = res["layers"]
        self.assertEqual(list(layers), ["descriptive", "human_norm", "listener_judgement"])
        self.assertEqual(res["layers_reported"], list(layers))
        self.assertEqual(layers["descriptive"]["keys"], ["stats"])
        # only the pause reaction penalty is compared with listeners' judgement
        self.assertEqual(layers["listener_judgement"]["keys"], ["score.pause_reaction_penalty"])
        note = layers["listener_judgement"]["note"]
        self.assertNotIn("exploratory", note)
        self.assertIn("one pre-registered listening test", note)
        # what was and what was not confirmed
        self.assertIn("fixed pause events of the benchmark", note)
        self.assertIn("not been verified on the pauses that `measure` detects", note)
        self.assertIn("no metric for turn ends", note)
        self.assertIn("not necessarily what the person in the conversation prefers", note)
        self.assertIn("not necessarily what listeners judge", layers["human_norm"]["note"])
        self.assertIn("counts as outside the tolerance range", layers["human_norm"]["note"])
        listed = [k for layer in layers.values() for k in layer["keys"] + layer["components"]]
        self.assertEqual(len(listed), len(set(listed)))
        values = {f"score.{k}" for k in res["score"]
                  if k not in ("profile", "latency_tolerance", "n_turn_ends", "n_pauses",
                               "reference", "reference_score", "note")}
        self.assertEqual(values, set(listed) - {"stats"})
        # the same grouping as the keys each target reports
        for name in ("human_norm", "listener_judgement"):
            of_layer = {f"score.{k}" for k in ms.LAYER_SCORE_KEYS[name] if not k.startswith("n_")}
            self.assertEqual(of_layer, set(layers[name]["keys"] + layers[name]["components"]))
        for layer in layers.values():
            self.assertTrue(layer["title"] and layer["note"])
        # the description of the layers is the same whatever was scored
        plain = measure(_stereo(USER, SYSTEM), sample_rate=SR).to_dict()
        self.assertEqual(plain["layers"], layers)
        self.assertEqual(plain["layers_reported"], ["descriptive", "listener_judgement"])
        # a copy: editing the output does not edit the module
        layers["descriptive"]["keys"].append("x")
        self.assertEqual(ms.LAYERS["descriptive"]["keys"], ["stats"])
        json.dumps(res)

    def test_target_selects_the_layers_and_never_the_meaning_of_a_key(self):
        audio = _stereo(USER, SYSTEM)
        both = measure(audio, sample_rate=SR, profile="generic", target="both")
        human = measure(audio, sample_rate=SR, profile="generic", target="human-likeness")
        listener = measure(audio, sample_rate=SR, profile="generic", target="listener-judgement")
        plain = measure(audio, sample_rate=SR)
        norm, judged = (set(ms.LAYER_SCORE_KEYS[k]) for k in ("human_norm", "listener_judgement"))
        self.assertEqual(measure(audio, sample_rate=SR, profile="generic").target, "both")
        self.assertTrue(norm | judged <= set(both.score))
        self.assertTrue(norm <= set(human.score) and not judged & set(human.score))
        self.assertTrue(judged <= set(listener.score) and not norm & set(listener.score))
        self.assertNotIn("latency_tolerance", listener.score)
        # a value present under two targets is the same value
        for m in (human, listener, plain):
            for k in (norm | judged) & set(m.score):
                self.assertEqual(m.score[k], both.score[k], k)
        self.assertEqual(human.to_dict()["layers_reported"], ["descriptive", "human_norm"])
        self.assertEqual(listener.to_dict()["target"], "listener-judgement")
        self.assertIn("|profile:generic|target:human-likeness|", human.signature)
        self.assertIn("|profile:generic|target:listener-judgement|", listener.signature)
        # the remark on the rule constants belongs to the human norm
        self.assertIn("no human reference", human.score["note"])
        self.assertNotIn("note", listener.score)
        # the American spelling is accepted and recorded in one way
        alias = measure(audio, sample_rate=SR, target="listener-judgment")
        self.assertEqual(alias.target, "listener-judgement")
        self.assertEqual(alias.signature, plain.signature)
        # the human norm needs a profile
        for target in ("human-likeness", "both"):
            with self.assertRaisesRegex(ValueError, "needs a profile"):
                measure(audio, sample_rate=SR, target=target)
        with self.assertRaisesRegex(ValueError, "unknown target"):
            measure(audio, sample_rate=SR, target="preference")

    def test_report_has_one_block_per_layer(self):
        plain = str(measure(_stereo(USER, SYSTEM), sample_rate=SR))
        self.assertIn("[a] descriptive statistics", plain)
        self.assertNotIn("[b]", plain)
        self.assertIn("[c] compared with listeners' judgement", plain)
        self.assertIn("pauses: reaction penalty", plain)
        self.assertNotIn("profile's own recordings", plain)
        human = str(measure(_stereo(USER, SYSTEM), sample_rate=SR, profile="generic",
                            target="human-likeness"))
        self.assertIn("[b] deviation from the human norm", human)
        self.assertNotIn("[c]", human)
        self.assertNotIn("reaction penalty", human)
        text = str(measure(_stereo(USER, SYSTEM), sample_rate=SR, profile="generic"))
        a, b, c = (text.index(h) for h in ("[a] descriptive statistics",
                                           "[b] deviation from the human norm",
                                           "[c] compared with listeners' judgement"))
        self.assertTrue(a < b < c)
        between = text[b:c]
        self.assertIn("latency within", between)
        self.assertIn("no response (counted as outside the range)", between)
        self.assertIn("not necessarily", between)
        self.assertNotIn("reaction penalty", between)
        self.assertIn("pauses: reaction penalty", text[c:])
        self.assertNotIn("exploratory", text)
        self.assertIn("pre-registered", text[c:])
        self.assertNotIn("user turn ends", text[b:])


class DescribeTest(_Files):
    """The values of the report as sentences: the same values, no verdict."""

    # words of a verdict or of a comparison between systems
    VERDICT = ("penalty", "better", "worse", "good", "bad", "natural", "human-like", "should",
               "望ましい", "良", "悪", "自然", "罰", "優", "劣", "べき")

    def _profile(self, name, user, system, total):
        self.wav(f"{name}/h.wav", _stereo(user, system, total=total))
        return make_profile(os.path.join(self.dir, name), language="ja",
                            relationship="strangers", situation="chat", medium="video call")

    def _no_verdict(self, lines):
        for line in lines:
            for word in self.VERDICT:
                self.assertNotIn(word, line)

    def test_sentences_carry_the_values_of_the_table(self):
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR)
        te, pa, st, ov, sp = (m.stats[k] for k in ("turn_end", "pause", "start_in_user_speech",
                                                   "overlap", "speaking"))
        en, ja = ms.describe(m), ms.describe(m, lang="ja")
        self.assertEqual((len(en), len(ja)), (5, 5))
        self.assertEqual(en, ms.describe(m, lang="en"))             # the default
        # turn ends
        self.assertIn("At 2 of the 3 turn ends of the user (66.7 %)", en[0])
        self.assertIn("within -0.5 to +2.0 s of the end; at 1 (33.3 %) it started none", en[0])
        self.assertIn(f"a median of {te['latency_median']:+.2f} s from the user's end (quartiles "
                      f"{te['latency_q1']:+.2f} s to {te['latency_q3']:+.2f} s); 50.0 % of them "
                      f"started before", en[0])
        self.assertIn("Not counted: 1 of 4 turn ends (25.0 %)", en[0])
        self.assertIn("ユーザのターンの終わり 3 件のうち、2 件(66.7 %)では、終わりから -0.5〜+2.0 秒の間に", ja[0])
        self.assertIn("1 件(33.3 %)では、この間に応答を始めませんでした。", ja[0])
        self.assertIn(f"中央値 {te['latency_median']:+.2f} 秒(四分位 {te['latency_q1']:+.2f} 秒〜"
                      f"{te['latency_q3']:+.2f} 秒)", ja[0])
        self.assertIn("応答の 50.0 % は、ユーザが話し終える前に始まりました。", ja[0])
        self.assertIn("ターンの終わり 1 件(合わせて 4 件のうちの 25.0 %)は数えていません。", ja[0])
        # pauses
        self.assertEqual((pa["n"], pa["n_short"], pa["n_long"]), (2, 1, 1))
        self.assertIn("In 2 of the 2 pauses inside turns of the user (100.0 %)", en[1])
        self.assertIn("by the length of that speech alone: 1 of at most 1.5 s, 1 longer", en[1])
        self.assertIn("ポーズ 2 件のうち、2 件(100.0 %)でシステムの声がありました。", ja[1])
        self.assertIn("声の長さだけで分けると、1.5 秒以下が 1 件、それより長いものが 1 件です。", ja[1])
        # starts during user speech
        per = f"{st['per_minute_of_user_speech']:.2f}"
        self.assertIn(f"1 time ({per} per minute of that speech): 1 of at most 1.5 s, 0 longer",
                      en[2])
        self.assertIn(f"話し始めたのは 1 回(ユーザの発話 1 分あたり {per} 回)で、1.5 秒以下が 1 回、"
                      f"それより長いものが 0 回でした。", ja[2])
        # overlap and speaking time
        share = f"{100 * ov['share_of_recording']:.1f} %"
        user, system = (f"{100 * sp[k]:.1f} %" for k in ("user_share", "system_share"))
        self.assertIn(f"for {ov['seconds']:.1f} s ({share} of the recording)", en[3])
        self.assertIn(f"The user was voiced for {user} of the recording and the system for "
                      f"{system}.", en[3])
        self.assertIn(f"重なっていたのは {ov['seconds']:.1f} 秒(録音の {share})でした。", ja[3])
        self.assertIn(f"ユーザが {user}、システムが {system} です。", ja[3])
        # the pause reaction rule: the two rates and their sum, without the name of a verdict
        self.assertIn("0.0 % of the 2 pauses had no reaction and 50.0 % a barge-in (the two "
                      "rates add up to 0.500, on a scale of 0 to 2)", en[4])
        self.assertIn("ポーズ 2 件のうち 0.0 % が無反応、50.0 % が割り込みでした(2 つの割合の和は 0.500、"
                      "範囲は 0〜2)。", ja[4])
        self._no_verdict(en + ja)

    def test_report_ends_with_the_sentences(self):
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR)
        for lang, heading in (("en", "in words (the values above as sentences"),
                              ("ja", "値を文にした記述(上の値の言い直し")):
            text = ms.format_report(m, lang=lang)
            tail = text[text.index(heading):].splitlines()
            self.assertEqual(tail[1:], [f"  - {line}" for line in ms.describe(m, lang)])
            # the table above the sentences is the same in both languages
            self.assertEqual(text[:text.index(heading)], str(m)[:str(m).index("in words")])
        self.assertEqual(str(m), ms.format_report(m))               # English by default
        self.assertNotIn("in words", json.dumps(m.to_dict()))       # shown, not stored
        for call in (ms.describe, ms.format_report):
            with self.assertRaises(ValueError):
                call(m, lang="fr")

    def test_groups_without_events(self):
        # a silent system: turn ends without a response, pauses without a voice
        m = measure(_stereo(USER, []), sample_rate=SR)
        en, ja = ms.describe(m), ms.describe(m, lang="ja")
        self.assertIn(f"At 0 of the {m.stats['turn_end']['n']} turn ends of the user (0.0 %)",
                      en[0])
        self.assertNotIn("median", en[0])
        self.assertNotIn("Not counted", en[0])
        self.assertNotIn("中央値", ja[0])
        self.assertNotIn("数えていません", ja[0])
        self.assertIn("In 0 of the 2 pauses", en[1])
        self.assertEqual(en[2], "The system did not start speaking during speech of the user.")
        self.assertEqual(ja[2], "ユーザの発話中にシステムが話し始めた箇所はありませんでした。")
        self.assertIn("100.0 % of the 2 pauses had no reaction and 0.0 % a barge-in", en[4])
        # a silent user: no turn end and no pause, and no sentence for the pause rule
        m = measure(_stereo([], SYSTEM), sample_rate=SR)
        self.assertEqual((m.stats["turn_end"]["n"], m.stats["pause"]["n"]), (0, 0))
        en, ja = ms.describe(m), ms.describe(m, lang="ja")
        self.assertEqual((len(en), len(ja)), (4, 4))
        self.assertEqual(en[0], "No turn end of the user was counted.")
        self.assertEqual(ja[0], "数えたユーザのターンの終わりはありません。")
        self.assertEqual(en[1], "No pause inside a turn of the user was detected.")
        self.assertEqual(ja[1], "ユーザのターンの途中のポーズは検出されませんでした。")
        self.assertFalse(any("pause reaction rule" in line for line in en))
        self.assertFalse(any("ポーズへの反応のルール" in line for line in ja))
        # with a profile as well: nothing to place against its range
        m = measure(_stereo([], SYSTEM), sample_rate=SR, profile="generic")
        self.assertEqual(len(ms.describe(m)), 4)
        self.assertIn("in words", str(m))

    def test_starts_counted_at_turn_ends_are_named(self):
        # the only start during user speech is the early response to the turn
        # end: it is counted there, and the sentence on starts says so
        m = measure(_stereo([(1.0, 4.0)], [(3.8, 6.0)]), sample_rate=SR)
        st = m.stats["start_in_user_speech"]
        self.assertEqual((st["n"], st["n_at_turn_end"]), (0, 1))
        en, ja = ms.describe(m), ms.describe(m, lang="ja")
        self.assertIn("100.0 % of them started before the user had finished", en[0])
        self.assertEqual(en[2], "Apart from the 1 start counted as response to a turn end, the "
                                "system did not start speaking during speech of the user.")
        self.assertEqual(ja[2], "ターンの終わりへの応答として数えた 1 回のほかに、"
                                "ユーザの発話中にシステムが話し始めた箇所はありませんでした。")

    def test_with_a_profile_the_range_is_named_and_nothing_is_judged(self):
        profile = self._profile("human", HUMAN_A, HUMAN_B, 20.0)
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR, profile=profile)
        sc, own = m.score, m.score["reference_score"]
        t0, t1 = sc["latency_tolerance"]
        inside, none = (f"{100 * sc[k]:.1f} %" for k in ("latency_in_tolerance_rate",
                                                         "turn_end_no_response_rate"))
        own_inside = f"{100 * own['latency_in_tolerance_rate']:.1f} %"
        en, ja = ms.describe(m), ms.describe(m, lang="ja")
        self.assertEqual((len(en), len(ja)), (6, 6))
        self.assertIn(f"Against the range of the profile '{sc['profile']}' ({t0:+.2f} to "
                      f"{t1:+.2f} s), the response started inside the range at {inside} of the "
                      f"turn ends of the user (the {none} without a response count as outside).",
                      en[4])
        self.assertIn(f"a mean of {sc['latency_deviation_mean']:.3f} s away from the range", en[4])
        self.assertIn(f"are inside the range at {own_inside} (n = {own['n_turn_ends']}).", en[4])
        self.assertNotIn("rule constant", en[4])
        self.assertIn(f"プロファイル「{sc['profile']}」の範囲({t0:+.2f}〜{t1:+.2f} 秒)と比べると、"
                      f"ユーザのターンの終わりの {inside} で、応答の始まりがこの範囲内でした"
                      f"(応答が無かった {none} は範囲外に数えます)。", ja[4])
        self.assertIn(f"この範囲から平均 {sc['latency_deviation_mean']:.3f} 秒離れていました。", ja[4])
        self.assertIn(f"範囲内が {own_inside}(n = {own['n_turn_ends']})です。", ja[4])
        self.assertNotIn("ルールの定数", ja[4])
        # the recordings of the profile have no pause: no value of theirs for the pause rule
        self.assertEqual(own["n_pauses"], 0)
        self.assertNotIn("profile", en[5])
        self.assertNotIn("プロファイル", ja[5])
        self._no_verdict(en + ja)
        # a profile that is rule constants only says so
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR, profile="generic")
        en, ja = ms.describe(m), ms.describe(m, lang="ja")
        self.assertIn("the profile 'generic' (-0.50 to +2.00 s)", en[4])
        self.assertIn("not made from human recordings: the range is a rule constant", en[4])
        self.assertIn("人の録音から作ったものではなく、範囲はルールの定数です。", ja[4])
        self.assertNotIn("measured with the detection settings", en[4])
        self._no_verdict(en + ja)
        # only the layers that were scored are put into words
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR, profile="generic",
                    target="human-likeness")
        self.assertEqual(len(ms.describe(m)), 5)
        self.assertFalse(any("pause reaction rule" in line for line in ms.describe(m)))
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR, profile="generic",
                    target="listener-judgement")
        self.assertFalse(any("Against the range" in line for line in ms.describe(m)))

    def test_values_of_the_profile_recordings_for_the_pause_rule(self):
        # a profile made from recordings with pauses carries a value to show next to the sum
        profile = self._profile("paused", USER, SYSTEM, TOTAL)
        own = profile["reference_score"]
        self.assertGreater(own["n_pauses"], 0)
        m = measure(_stereo(USER, SYSTEM), sample_rate=SR, profile=profile)
        self.assertIn(f"give {own['pause_reaction_penalty']:.3f} (n = {own['n_pauses']}).",
                      ms.describe(m)[-1])
        self.assertIn(f"和が {own['pause_reaction_penalty']:.3f}(n = {own['n_pauses']})です。",
                      ms.describe(m, lang="ja")[-1])

    def test_command_line_language(self):
        rec = self.wav("rec.wav", _stereo(USER, SYSTEM))
        outs, texts = [], []
        for i, extra in enumerate(([], ["--lang", "ja"])):
            out = os.path.join(self.dir, f"out{i}.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(cli.main(["measure", rec, "--json", out, *extra]), 0)
            texts.append(buf.getvalue())
            with open(out, encoding="utf-8") as f:
                outs.append(json.load(f))
        self.assertIn("in words (the values above as sentences", texts[0])
        self.assertIn("値を文にした記述", texts[1])
        self.assertIn("ユーザのターンの終わり 3 件のうち", texts[1])
        self.assertEqual(outs[0], outs[1])                          # the JSON does not change
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                cli.main(["measure", rec, "--lang", "fr"])


class SignatureTest(unittest.TestCase):
    def test_signature_follows_the_settings(self):
        v = fdbja.__version__
        self.assertEqual(
            ms.signature(),
            f"fdbja:{v}|measure|vad:energy(p56)|events:default|profile:none"
            "|target:listener-judgement|ch:user=0,sys=1")
        cfg = ms.MeasureConfig.from_dict({"vad": {"margin_db": 12.0}})
        self.assertIn("|vad:energy(p56;margin_db=12.0)|events:default|", ms.signature(cfg))
        cfg = ms.MeasureConfig.from_dict({"vad": {"mode": "fixed"}, "turn_min_seconds": 4.0,
                                          "response_window": [0.0, 3.0]})
        self.assertIn("|vad:energy(fixed)|events:custom(response_window=0,3;turn_min_seconds=4.0)|",
                      ms.signature(cfg))
        self.assertIn("|profile:generic|target:both|",
                      ms.signature(profile=load_profile("generic")))
        self.assertIn("|profile:generic|target:human-likeness|",
                      ms.signature(profile=load_profile("generic"), target="human-likeness"))
        with self.assertRaises(ValueError):
            ms.signature(target="both")
        edited = load_profile("generic")
        edited["norms"]["response_latency"]["high"] = 1.0
        self.assertRegex(ms.signature(profile=edited), r"\|profile:generic@[0-9a-f]{8}\|")

    def test_settings_from_text(self):
        got = ms.parse_settings(["turn_min_seconds=4", "vad.margin_db=12.5",
                                 "response_window=-0.5,2.5", "vad.mode=floor"])
        self.assertEqual(got, {"turn_min_seconds": 4, "response_window": [-0.5, 2.5],
                               "vad": {"margin_db": 12.5, "mode": "floor"}})
        self.assertEqual(ms.MeasureConfig.from_dict(got).response_window, (-0.5, 2.5))

    def test_text_hash(self):
        self.assertRegex(ms.text_hash("a prompt"), r"^sha256:[0-9a-f]{12}$")
        self.assertNotEqual(ms.text_hash("a prompt"), ms.text_hash("another prompt"))


class CommandLineTest(_Files):
    def test_measure_and_make_profile(self):
        rec = self.wav("rec.wav", _stereo(USER, SYSTEM))
        human = self.wav("human/h1.wav", _stereo(HUMAN_A, HUMAN_B, total=20.0))
        prompt = os.path.join(self.dir, "prompt.txt")
        with open(prompt, "w", encoding="utf-8") as f:
            f.write("you are a helpful voice agent")
        prof = os.path.join(self.dir, "profile.json")
        self.assertEqual(cli.main(["make-profile", os.path.dirname(human), "--language", "ja",
                                   "--relationship", "strangers", "--situation", "chat",
                                   "--medium", "video call", "-o", prof]), 0)
        out = os.path.join(self.dir, "out.json")
        self.assertEqual(cli.main(["measure", rec, "--profile", prof,
                                   "--condition", "model=example-1", "--condition", "voice=a",
                                   "--condition-file", f"prompt={prompt}",
                                   "--set", "turn_min_seconds=2", "--json", out]), 0)
        with open(out, encoding="utf-8") as f:
            res = json.load(f)
        self.assertEqual(res["conditions"]["model"], "example-1")
        self.assertRegex(res["conditions"]["prompt"], r"^sha256:[0-9a-f]{12}$")
        self.assertNotIn("helpful", json.dumps(res))                # the prompt itself is not stored
        self.assertIn("events:custom(turn_min_seconds=2)", res["signature"])
        self.assertIn("leaderboard", res["comparability"])
        self.assertEqual(res["stats"]["turn_end"]["n"], 3)
        self.assertEqual(res["profile"]["meta"]["language"], "ja")
        self.assertEqual(res["target"], "both")
        self.assertEqual(cli.main(["measure", rec, "--condition", "novalue"]), 2)
        # no profile: the listener-judgement layer alone
        self.assertEqual(cli.main(["measure", rec, "--json", out]), 0)
        with open(out, encoding="utf-8") as f:
            res = json.load(f)
        self.assertEqual(res["target"], "listener-judgement")
        self.assertIn("pause_reaction_penalty", res["score"])
        self.assertNotIn("latency_in_tolerance_rate", res["score"])
        self.assertEqual(cli.main(["measure", rec, "--profile", prof, "--target",
                                   "human-likeness", "--json", out]), 0)
        with open(out, encoding="utf-8") as f:
            res = json.load(f)
        self.assertIn("|target:human-likeness|", res["signature"])
        self.assertNotIn("pause_reaction_penalty", res["score"])
        self.assertNotIn("pause_reaction_penalty", res["score"]["reference_score"])
        self.assertIn("latency_in_tolerance_rate", res["score"]["reference_score"])
        # the human norm cannot be scored without a profile
        self.assertEqual(cli.main(["measure", rec, "--target", "human-likeness"]), 2)
        self.assertEqual(cli.main(["measure", rec, "--target", "both"]), 2)


class BaseDependenciesOnlyTest(unittest.TestCase):
    def test_measure_imports_no_optional_dependency(self):
        heavy = ["torch", "torchaudio", "whisperx", "espnet", "nemo", "transformers",
                 "matplotlib", "scipy", "pandas", "librosa", "sklearn"]
        code = ("import sys; import fdbja.cli; from fdbja import measure, load_profile, "
                "make_profile; import fdbja.measurement; "
                f"print([m for m in {heavy!r} if m in sys.modules])")
        got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        self.assertEqual(got.stdout.strip(), "[]")

    def test_import_fdbja_is_lazy(self):
        code = "import sys, fdbja; print('fdbja.measurement' in sys.modules)"
        got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        self.assertEqual(got.stdout.strip(), "False")


class FaintNoiseTest(unittest.TestCase):
    """A channel in which nobody speaks must come out silent, whatever its noise."""

    def _faint(self):
        # a system channel that never rises above -80 dBFS: noise at -100 dBFS
        # with louder stretches at -84 dBFS (what a codec leaves in a silent
        # output). A threshold relative to the channel marks the louder
        # stretches as voice.
        rng = np.random.default_rng(3)
        x = rng.standard_normal(int(TOTAL * SR)) * 1e-5
        t = np.arange(len(x)) / SR
        for s, e in [(4.5, 7.0), (12.2, 13.4), (23.3, 26.0)]:
            m = (t >= s) & (t < e)
            x[m] = rng.standard_normal(int(m.sum())) * 6e-5
        return x.astype(np.float32)

    def test_relative_threshold_alone_marks_noise(self):
        cfg = ms.MeasureConfig.from_dict({"min_level_db": -120.0})
        va, _dt = ms._activity(self._faint(), SR, cfg)
        self.assertGreater(va.mean(), 0.1)

    def test_default_keeps_a_faint_channel_silent(self):
        va, _dt = ms._activity(self._faint(), SR, ms.DEFAULT_MEASURE)
        self.assertEqual(int(va.sum()), 0)
        m = measure(_signal(USER), self._faint(), sample_rate=SR)
        self.assertEqual(m.stats["speaking"]["system_seconds"], 0.0)
        self.assertEqual(m.stats["pause"]["voiced_rate"], 0.0)
        self.assertEqual(m.stats["turn_end"]["no_response_rate"], 1.0)
        self.assertEqual(m.stats["turn_end"]["skipped"]["system_speaking"], 0)

    def test_speech_at_normal_level_is_unchanged(self):
        x = _stereo(USER, SYSTEM)
        off = ms.MeasureConfig.from_dict({"min_level_db": -120.0})
        for ch in (0, 1):
            a, _ = ms._activity(x[:, ch], SR, ms.DEFAULT_MEASURE)
            b, _ = ms._activity(x[:, ch], SR, off)
            self.assertTrue(np.array_equal(a, b))

    def test_setting_is_in_the_signature_when_changed(self):
        cfg = ms.MeasureConfig.from_dict({"min_level_db": -70.0})
        self.assertIn("min_level_db=-70.0", ms.signature(cfg))
        self.assertIn("events:default", ms.signature(ms.DEFAULT_MEASURE))


if __name__ == "__main__":
    unittest.main()
