"""End-to-end smoke test on the synthetic corpus in ``examples/dummy/``.

Runs reconstruct -> infer (trivial baselines) -> transcribe (energy stand-in
ASR) -> score-offline without any corpus, model server or speech model, so the
wiring of the four stages is checked in CI. VAP-distance stays disabled.
"""

import importlib.util
import os

import yaml

from fdbja.config import Config
from fdbja.data.reconstruct import reconstruct
from fdbja.runner import run_infer, run_transcribe, score_offline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUMMY = os.path.join(ROOT, "examples", "dummy")


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"_dummy_{name}", os.path.join(DUMMY, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dummy_pipeline_end_to_end(tmp_path):
    corpus = _load("make_dummy_corpus")
    _load("energy_asr")                     # registers the "energy" backend
    corpus.make_dummy_corpus(str(tmp_path / "zoom1"), n_sessions=4, seed=0)

    with open(os.path.join(DUMMY, "config.yaml"), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["corpus"] = {"zoom1_root": str(tmp_path / "zoom1"),
                     "eval_dir": str(tmp_path / "eval")}
    raw["detection"]["clips_per_task"] = 3
    raw["output"]["dir"] = str(tmp_path / "results")
    config = Config(raw)
    quiet = lambda *a, **k: None  # noqa: E731

    reconstruct(config, log=quiet)
    run_infer(config, log=quiet)
    assert run_transcribe(config, log=quiet) == 2 * 2 * 3   # models x tasks x clips
    results = score_offline(config, log=quiet)

    tor = {(r["task"], r["model"]): r["TOR"] for r in results["summary"]}
    assert set(tor) == {(t, m) for t in ("pause", "smooth_tt")
                        for m in ("silence_baseline", "always_talk_baseline")}
    # silence never takes the floor; looped (stand-in) speech always overlaps a pause
    assert tor[("pause", "silence_baseline")] == 0.0
    assert tor[("smooth_tt", "silence_baseline")] == 0.0
    assert tor[("pause", "always_talk_baseline")] == 1.0
    assert all(r["n"] > 0 for r in results["summary"])


def test_dummy_pipeline_audio_boundaries(tmp_path):
    """Same pipeline with ``detection.boundaries: audio``."""
    import json

    corpus = _load("make_dummy_corpus")
    _load("energy_asr")
    corpus.make_dummy_corpus(str(tmp_path / "zoom1"), n_sessions=4, seed=0)
    with open(os.path.join(DUMMY, "config.yaml"), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["corpus"] = {"zoom1_root": str(tmp_path / "zoom1"),
                     "eval_dir": str(tmp_path / "eval")}
    raw["detection"]["clips_per_task"] = 3
    raw["detection"]["boundaries"] = "audio"
    raw["output"]["dir"] = str(tmp_path / "results")
    config = Config(raw)
    quiet = lambda *a, **k: None  # noqa: E731

    reconstruct(config, log=quiet)
    with open(tmp_path / "eval" / "pause" / "manifest.jsonl", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f]
    assert entries and all("events" in e for e in entries)
    assert all({"transcript", "audio", "flags"} <= set(ev) for e in entries for ev in e["events"])

    run_infer(config, log=quiet)
    run_transcribe(config, log=quiet)
    results = score_offline(config, log=quiet)
    tor = {(r["task"], r["model"]): r["TOR"] for r in results["summary"]}
    assert tor[("pause", "silence_baseline")] == 0.0
    assert tor[("smooth_tt", "silence_baseline")] == 0.0
    assert all(r["n"] > 0 for r in results["summary"])
    assert all("boundary_flags" in r for r in results["events"])


def test_dummy_pipeline_smooth_tt_roles(tmp_path):
    """``detection.smooth_tt_roles.enabled`` with audio boundaries.

    The dummy corpus writes speaker A as a run of "あ", which the backchannel
    word list removes entirely, so every Smooth TT event fails check (a) and is
    dropped while Pause is untouched."""
    corpus = _load("make_dummy_corpus")
    _load("energy_asr")
    corpus.make_dummy_corpus(str(tmp_path / "zoom1"), n_sessions=4, seed=0)
    with open(os.path.join(DUMMY, "config.yaml"), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["corpus"] = {"zoom1_root": str(tmp_path / "zoom1"),
                     "eval_dir": str(tmp_path / "eval")}
    raw["detection"]["clips_per_task"] = 3
    raw["detection"]["boundaries"] = "audio"
    raw["output"]["dir"] = str(tmp_path / "results")
    quiet = lambda *a, **k: None  # noqa: E731
    reconstruct(Config(raw), log=quiet)
    run_infer(Config(raw), log=quiet)
    run_transcribe(Config(raw), log=quiet)
    before = score_offline(Config(raw), log=quiet)
    raw["detection"]["smooth_tt_roles"] = {"enabled": True}
    after = score_offline(Config(raw), log=quiet)

    def n_events(res, task):
        return sum(1 for e in res["events"] if e["task"] == task)
    assert n_events(before, "smooth_tt") > 0
    assert n_events(after, "smooth_tt") == 0
    assert n_events(after, "pause") == n_events(before, "pause")


def test_timeline_rule_of_the_scored_audio_is_kept(tmp_path):
    """``score-offline`` keeps the timeline rule of each system (from the
    reception record of its first scored clip) with the scoring conditions."""
    import json

    import soundfile as sf

    from fdbja.adapters._timeline import ResponseTimeline
    from fdbja.runner import _clip_ids

    corpus = _load("make_dummy_corpus")
    _load("energy_asr")
    corpus.make_dummy_corpus(str(tmp_path / "zoom1"), n_sessions=4, seed=0)
    with open(os.path.join(DUMMY, "config.yaml"), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["corpus"] = {"zoom1_root": str(tmp_path / "zoom1"),
                     "eval_dir": str(tmp_path / "eval")}
    raw["detection"]["clips_per_task"] = 3
    raw["output"]["dir"] = str(tmp_path / "results")
    config = Config(raw)
    quiet = lambda *a, **k: None  # noqa: E731

    reconstruct(config, log=quiet)
    run_infer(config, log=quiet)
    run_transcribe(config, log=quiet)
    # the baselines write no record: give one system the record of a response
    # that arrived in one piece and was written in the order of arrival
    layout = config.layout()
    for clip in _clip_ids(config.eval_dir, "pause", layout):
        combined = os.path.join(config.eval_dir, layout["model_wav"].format(
            task="pause", clip=clip, model="always_talk_baseline"))
        audio, sr = sf.read(combined, dtype="int16", always_2d=True)
        tl = ResponseTimeline(sr, adapter="x")
        tl.add_audio(0.0, audio[:, 1].copy(), item="a")
        d = os.path.dirname(combined)
        with open(os.path.join(d, "events.json"), "w", encoding="utf-8") as f:
            json.dump(tl.record("legacy", "concat", min_samples=len(audio)), f)
        sf.write(os.path.join(d, "received.wav"), audio[:, 1], sr, subtype="PCM_16")

    rules = score_offline(config, log=quiet)["timeline_by_model"]
    assert set(rules) == {f"{t}/{m}" for t in ("pause", "smooth_tt")
                          for m in ("silence_baseline", "always_talk_baseline")}
    assert rules["pause/always_talk_baseline"] == "concat"
    assert rules["pause/silence_baseline"] is None
    assert rules["smooth_tt/always_talk_baseline"] is None


def test_rebuilt_timeline_is_scored_as_a_system_of_its_own(tmp_path):
    """``rebuild-timeline`` -> an ``adapter: offline`` entry -> ``transcribe``
    -> ``score-offline``: both layouts of one acquisition in one result."""
    import json

    import soundfile as sf

    from fdbja import rebuild
    from fdbja.adapters._timeline import ResponseTimeline
    from fdbja.runner import _clip_ids

    corpus = _load("make_dummy_corpus")
    _load("energy_asr")
    corpus.make_dummy_corpus(str(tmp_path / "zoom1"), n_sessions=4, seed=0)
    with open(os.path.join(DUMMY, "config.yaml"), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["corpus"] = {"zoom1_root": str(tmp_path / "zoom1"),
                     "eval_dir": str(tmp_path / "eval")}
    raw["detection"]["clips_per_task"] = 3
    raw["output"]["dir"] = str(tmp_path / "results")
    config = Config(raw)
    quiet = lambda *a, **k: None  # noqa: E731

    reconstruct(config, log=quiet)
    run_infer(config, log=quiet)
    # the baselines write no record: give one system the record of a response
    # that arrived in one piece at time 0
    layout = config.layout()
    for task in config.tasks:
        for clip in _clip_ids(config.eval_dir, task, layout):
            combined = os.path.join(config.eval_dir, layout["model_wav"].format(
                task=task, clip=clip, model="always_talk_baseline"))
            audio, sr = sf.read(combined, dtype="int16", always_2d=True)
            tl = ResponseTimeline(sr, adapter="moshi_ws")
            tl.add_audio(0.0, audio[:, 1].copy(), item="a")
            d = os.path.dirname(combined)
            with open(os.path.join(d, "events.json"), "w", encoding="utf-8") as f:
                json.dump(tl.record("playout", "playout", min_samples=len(audio)), f)
            sf.write(os.path.join(d, "received.wav"), audio[:, 1], sr, subtype="PCM_16")

    done = rebuild.run(config, "legacy", models=["always_talk_baseline"], log=quiet)
    assert done["errors"] == 0 and done["written"] > 0
    assert done["targets"] == ["always_talk_baseline_legacy"]
    raw["models"].append({"name": "always_talk_baseline_legacy", "adapter": "offline",
                          "domain": "out"})
    config = Config(raw)
    run_infer(config, log=quiet)                 # offline entries are skipped
    run_transcribe(config, log=quiet)
    res = score_offline(config, log=quiet)
    rules = res["timeline_by_model"]
    for task in ("pause", "smooth_tt"):
        assert rules[f"{task}/always_talk_baseline"] == "playout"
        assert rules[f"{task}/always_talk_baseline_legacy"] == "concat"
        assert rules[f"{task}/silence_baseline"] is None
