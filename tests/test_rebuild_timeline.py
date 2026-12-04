"""``fdbja rebuild-timeline``: recorded responses laid out again under another
timeline, from ``events.json`` and ``received.wav``, as a new system."""

import json

import numpy as np
import pytest
import soundfile as sf
import yaml

from fdbja import rebuild
from fdbja import response_check as rc
from fdbja.adapters._timeline import ResponseTimeline, build_timeline
from fdbja.adapters.base import DialogueResponse
from fdbja.cli import main
from fdbja.config import Config
from fdbja.runner import _write_outputs

SR = 24000
FILES = ("combined.wav", "input.wav", "output.wav", "events.json", "received.wav")


def _tone(seconds, value):
    return np.full(int(seconds * SR), value, dtype=np.int16)


def _timeline(adapter):
    """Two chunks of one reply, an interruption notice while the second one
    is still queued, then a short second reply."""
    tl = ResponseTimeline(SR, adapter=adapter)
    tl.add_audio(0.5, _tone(0.4, 1000), item="a")
    tl.add_audio(0.6, _tone(0.4, 2000), item="a")
    tl.interrupt(1.0, "server")
    tl.add_audio(1.5, _tone(0.2, 3000), item="b")
    return tl


def _acquire(combined, tl, timeline="playout", rule="playout", seconds=2.0, cut=False):
    """Write the files ``infer`` writes for one clip; returns the record."""
    n = int(seconds * SR)
    cap = n if cut else None
    record = tl.record(timeline, rule, min_samples=n, max_samples=cap)
    out = tl.render(rule, min_samples=n, max_samples=cap)
    resp = DialogueResponse(
        input_audio=_tone(seconds, 500).astype(np.float32) / 32768.0,
        response_audio=out.astype(np.float32) / 32768.0, sample_rate=SR, events=record,
        received_audio=tl.received_audio().astype(np.float32) / 32768.0)
    _write_outputs(str(combined), resp, sf)
    return record


def _channels(combined):
    audio, sr = sf.read(str(combined), dtype="int16", always_2d=True)
    assert sr == SR
    return audio[:, 0], audio[:, 1]


def _bytes(d):
    return {name: (d / name).read_bytes() for name in FILES if (d / name).exists()}


# --- one clip -------------------------------------------------------------------

def test_playout_clip_is_rebuilt_as_the_0_2_0_layout_of_its_adapter(tmp_path):
    src, dst = tmp_path / "src" / "combined.wav", tmp_path / "dst" / "combined.wav"
    record = _acquire(src, _timeline("moshi_ws"))
    before = _bytes(src.parent)
    assert rebuild.rebuild_clip(str(src), str(dst), "legacy") == ("written", "concat")

    sent, out = _channels(dst)
    received, _ = sf.read(str(src.parent / "received.wav"), dtype="int16")
    expected = build_timeline(record["events"], received, SR, rule="concat",
                              min_samples=int(2.0 * SR))
    assert np.array_equal(out, expected) and len(out) == int(2.0 * SR)
    assert out[0] == 1000                        # joined from time 0
    assert _channels(src)[1][0] == 0             # the source starts at the arrival time
    assert np.array_equal(sent, _channels(src)[0])

    new = json.loads((dst.parent / "events.json").read_text())
    assert new["timeline"] == "legacy (rebuilt)" and new["rule"] == "concat"
    assert new["max_samples"] is None
    assert new["rebuilt"]["from_timeline"] == "playout"
    assert new["rebuilt"]["from_rule"] == "playout"
    for key in ("format", "fdbja", "recorded_at", "adapter", "sample_rate", "min_samples",
                "received_samples", "events"):
        assert new[key] == record[key]           # the acquisition is the same one
    assert (dst.parent / "received.wav").read_bytes() == before["received.wav"]
    # the record of the rebuilt clip gives back the audio that is scored
    assert rc.recorded_timeline(str(dst)) == "concat"
    assert _bytes(src.parent) == before          # the source is left as it is


def test_legacy_of_openai_realtime_is_cut_at_the_written_length(tmp_path):
    tl = ResponseTimeline(SR, adapter="openai_realtime")
    tl.add_audio(1.8, _tone(0.5, 1000), item="a")
    src, dst = tmp_path / "src" / "combined.wav", tmp_path / "dst" / "combined.wav"
    _acquire(src, tl)
    assert len(_channels(src)[1]) == 55200               # playout keeps the whole reply (2.3 s)
    assert rebuild.rebuild_clip(str(src), str(dst), "legacy") == ("written", "arrival")
    # the response is cut at input + trailing silence; the clip keeps its length
    out = _channels(dst)[1]
    n = int(2.0 * SR)
    assert len(out) == 55200 and out[n - 1] == 1000 and not out[n:].any()
    new = json.loads((dst.parent / "events.json").read_text())
    assert new["max_samples"] == int(2.0 * SR) == new["min_samples"]
    assert new["rebuilt"]["from_max_samples"] is None
    assert rc.recorded_timeline(str(dst)) == "arrival"


def test_legacy_clip_is_rebuilt_under_playout(tmp_path):
    src, dst = tmp_path / "src" / "combined.wav", tmp_path / "dst" / "combined.wav"
    record = _acquire(src, _timeline("gemini_live"), timeline="legacy", rule="arrival")
    assert rebuild.rebuild_clip(str(src), str(dst), "playout") == ("written", "playout")
    _, out = _channels(dst)
    received, _ = sf.read(str(src.parent / "received.wav"), dtype="int16")
    assert np.array_equal(out, build_timeline(record["events"], received, SR,
                                              rule="playout", min_samples=int(2.0 * SR)))
    assert not (out[int(1.0 * SR):int(1.5 * SR)]).any()  # the notice stops the playback
    assert (_channels(src)[1][int(1.0 * SR):int(1.3 * SR)]).any()
    new = json.loads((dst.parent / "events.json").read_text())
    assert new["timeline"] == "playout (rebuilt)"
    assert new["rebuilt"]["from_timeline"] == "legacy"
    assert rc.recorded_timeline(str(dst)) == "playout"


def test_playout_is_defined_for_any_record_and_legacy_only_for_known_adapters(tmp_path):
    src = tmp_path / "src" / "combined.wav"
    _acquire(src, _timeline("my_adapter"), timeline="legacy", rule="arrival")
    assert rebuild.rebuild_clip(str(src), str(tmp_path / "p" / "combined.wav"),
                                "playout") == ("written", "playout")
    src2 = tmp_path / "src2" / "combined.wav"
    _acquire(src2, _timeline("my_adapter"))
    dst = tmp_path / "l" / "combined.wav"
    assert rebuild.rebuild_clip(str(src2), str(dst), "legacy") == ("no_legacy", None)
    assert not dst.parent.exists()


def test_clips_that_are_not_rebuilt(tmp_path):
    def dst(name):
        return tmp_path / "out" / name / "combined.wav"

    src = tmp_path / "src" / "combined.wav"
    _acquire(src, _timeline("moshi_ws"))
    assert rebuild.rebuild_clip(str(tmp_path / "none" / "combined.wav"), str(dst("a")),
                                "legacy") == ("missing_output", None)
    assert rebuild.rebuild_clip(str(src), str(dst("b")), "playout") == ("same_rule", "playout")

    # the rebuilt clip is already there: left as it is
    assert rebuild.rebuild_clip(str(src), str(dst("c")), "legacy")[0] == "written"
    kept = _bytes(dst("c").parent)
    assert rebuild.rebuild_clip(str(src), str(dst("c")), "legacy") == ("exists", None)
    assert _bytes(dst("c").parent) == kept

    # outputs placed by hand: no record
    byhand = tmp_path / "byhand" / "combined.wav"
    _write_outputs(str(byhand), DialogueResponse(
        np.zeros(SR, dtype=np.float32), np.zeros(SR, dtype=np.float32), SR), sf)
    assert rebuild.rebuild_clip(str(byhand), str(dst("d")), "legacy") == ("no_record", None)

    # received.wav shorter than the record states
    short = tmp_path / "short" / "combined.wav"
    _acquire(short, _timeline("moshi_ws"))
    sf.write(str(short.parent / "received.wav"), _tone(0.1, 1000), SR, subtype="PCM_16")
    assert rebuild.rebuild_clip(str(short), str(dst("e")), "legacy")[0] == "received_mismatch"

    # a record that cannot be used
    bad = tmp_path / "bad" / "combined.wav"
    _acquire(bad, _timeline("moshi_ws"))
    (bad.parent / "events.json").write_text('{"format": "something else"}')
    assert rebuild.rebuild_clip(str(bad), str(dst("f")), "legacy") == ("bad_record", None)
    (bad.parent / "events.json").write_text("not json")
    assert rebuild.rebuild_clip(str(bad), str(dst("f")), "legacy") == ("bad_record", None)
    for name in "abdef":
        assert not dst(name).parent.exists()


# --- a whole run ------------------------------------------------------------------

CLIPS = ("c1", "c2", "c3")


def _eval_dir(tmp_path):
    task_dir = tmp_path / "eval" / "pause"
    task_dir.mkdir(parents=True)
    for clip in CLIPS:
        (task_dir / f"{clip}.json").write_text("[]")
        sf.write(str(task_dir / f"{clip}.wav"), np.zeros((2 * 16000, 2), dtype=np.float32),
                 16000)
    return tmp_path / "eval"


def _raw(eval_dir, models):
    return {"corpus": {"eval_dir": str(eval_dir)}, "tasks": ["pause"], "models": models}


MODELS = [{"name": "m", "adapter": "moshi_ws"}, {"name": "quiet", "adapter": "silence"}]


def _outputs(eval_dir, model="m", clips=CLIPS, adapter="moshi_ws"):
    for clip in clips:
        _acquire(eval_dir / f"pause_{model}_output" / clip / "combined.wav", _timeline(adapter))


def test_run_writes_a_new_system_next_to_the_source(tmp_path):
    eval_dir = _eval_dir(tmp_path)
    _outputs(eval_dir, clips=CLIPS[:2])
    byhand = eval_dir / "pause_m_output" / "c3" / "combined.wav"
    _write_outputs(str(byhand), DialogueResponse(
        np.zeros(SR, dtype=np.float32), np.zeros(SR, dtype=np.float32), SR), sf)
    lines = []
    done = rebuild.run(Config(_raw(eval_dir, MODELS)), "legacy", log=lines.append)

    (row,) = done["systems"]                     # the trivial baseline is not looked at
    assert (row["model"], row["task"], row["target"]) == ("m", "pause", "m_legacy")
    assert (row["written"], row["no_record"], row["rule"]) == (2, 1, "concat")
    assert (done["written"], done["existing"], done["errors"]) == (2, 0, 0)
    assert done["targets"] == ["m_legacy"]
    for clip in CLIPS[:2]:
        assert rc.recorded_timeline(
            str(eval_dir / "pause_m_legacy_output" / clip / "combined.wav")) == "concat"
    assert not (eval_dir / "pause_m_legacy_output" / "c3").exists()
    text = "\n".join(lines)
    assert "m/pause -> m_legacy: 2 written (concat), 1 no_record" in text
    assert "- name: m_legacy\n    adapter: offline" in text

    # once the rebuilt system is listed in the config: nothing is written twice,
    # and the rebuilt system is not rebuilt again
    listed = Config(_raw(eval_dir, MODELS + [{"name": "m_legacy", "adapter": "offline"}]))
    lines = []
    done = rebuild.run(listed, "legacy", log=lines.append)
    assert [r["model"] for r in done["systems"]] == ["m"]
    assert (done["written"], done["existing"]) == (0, 2)
    assert "adapter: offline" not in "\n".join(lines)


def test_run_with_another_suffix_and_a_named_model(tmp_path):
    eval_dir = _eval_dir(tmp_path)
    _outputs(eval_dir)
    _outputs(eval_dir, model="other")
    models = MODELS + [{"name": "other", "adapter": "moshi_ws"}]
    done = rebuild.run(Config(_raw(eval_dir, models)), "legacy", models=["other"],
                       suffix="-v020", log=lambda m: None)
    assert done["targets"] == ["other-v020"] and done["written"] == 3
    assert not (eval_dir / "pause_m_legacy_output").exists()


def test_run_counts_clips_whose_files_cannot_be_used(tmp_path):
    eval_dir = _eval_dir(tmp_path)
    _outputs(eval_dir, adapter="my_adapter")
    done = rebuild.run(Config(_raw(eval_dir, MODELS)), "legacy", log=lambda m: None)
    assert (done["written"], done["errors"]) == (0, 3)
    assert done["systems"][0]["no_legacy"] == 3 and done["targets"] == []


def test_run_refuses_names_that_would_mix_systems(tmp_path):
    eval_dir = _eval_dir(tmp_path)
    _outputs(eval_dir)
    quiet = lambda m: None  # noqa: E731
    with pytest.raises(ValueError, match="suffix must not be empty"):
        rebuild.run(Config(_raw(eval_dir, MODELS)), "legacy", suffix="", log=quiet)
    with pytest.raises(ValueError, match="no model named"):
        rebuild.run(Config(_raw(eval_dir, MODELS)), "legacy", models=["nobody"], log=quiet)
    with pytest.raises(ValueError, match="unknown timeline"):
        rebuild.run(Config(_raw(eval_dir, MODELS)), "arrival", log=quiet)
    # the target is a system that infer writes
    taken = MODELS + [{"name": "m_legacy", "adapter": "moshi_ws"}]
    with pytest.raises(ValueError, match="choose another --suffix"):
        rebuild.run(Config(_raw(eval_dir, taken)), "legacy", models=["m"], log=quiet)
    assert not (eval_dir / "pause_m_legacy_output").exists()


def test_command_line(tmp_path, capsys):
    eval_dir = _eval_dir(tmp_path)
    _outputs(eval_dir)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(_raw(eval_dir, MODELS)))
    args = ["rebuild-timeline", "--config", str(cfg), "--timeline", "legacy"]
    assert main(args) == 0
    assert "3 written (concat)" in capsys.readouterr().out
    assert main(args) == 0                                   # already there
    assert "3 exists" in capsys.readouterr().out
    # nothing to rebuild (the clips are already under playout)
    assert main(args[:3] + ["--timeline", "playout"]) == 1
    assert main(args + ["--suffix", ""]) == 2
    assert "suffix must not be empty" in capsys.readouterr().err
    # a record that cannot be used fails the command
    (eval_dir / "pause_m_output" / "c1" / "events.json").write_text("not json")
    assert main(args + ["--suffix", "_again"]) == 1
