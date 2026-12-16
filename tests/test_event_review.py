"""``fdbja review-events``: every event with its audio, segments and reason."""

import json

import numpy as np
import pytest
import soundfile as sf

from fdbja import event_review as er
from fdbja import measurement as ms
from fdbja.cli import main
from fdbja.config import Config
from fdbja.metrics.pause_response import judge_event
from fdbja.runner import score_offline

SR = 16000


def _tone(segments, seconds, hz):
    t = np.arange(int(seconds * SR)) / SR
    x = np.random.default_rng(int(hz)).standard_normal(len(t)) * 1e-4
    for s, e in segments:
        on = (t >= s) & (t < e)
        x[on] += 0.1 * np.sqrt(2) * np.sin(2 * np.pi * hz * t[on])
    return x


USER = [(1.0, 4.0), (4.8, 8.0),         # a pause that gets a short sound
        (12.0, 15.0), (15.7, 19.0),     # a pause the system speaks through from before it
        (24.0, 24.8),                   # a turn below the minimum length
        (30.0, 33.0)]                   # an end without a response
SYSTEM = [(4.2, 4.6), (8.5, 10.0), (14.7, 17.0), (33.9, 34.0)]


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "call.wav"
    sf.write(path, np.stack([_tone(USER, 40, 220), _tone(SYSTEM, 40, 330)], 1), SR)
    return str(path)


def test_judgement_keeps_the_cause_and_the_course_of_the_reaction():
    t = np.arange(0, 12, 0.05)

    def va(*runs):
        return np.any([(t >= s - 1e-9) & (t < e - 1e-9) for s, e in runs], axis=0)
    a = va((1, 5), (5.6, 10))
    # speaking from before the pause and past the resumption: not a barge-in by the rule
    j = judge_event(va((4.8, 7.0)), a, t, 5.0, 5.6)
    assert (j["no_response"], j["interrupt"], j["interrupt_causes"]) == (0, 0, [])
    assert j["reaction_from_before"] == 1 and j["reaction_after_resume"] == pytest.approx(1.4)
    assert j["reaction_seconds"] == pytest.approx(2.2)
    j = judge_event(va((5.1, 7.0)), a, t, 5.0, 5.6)
    assert j["interrupt_causes"] == ["continued_after_resume"] and j["reaction_from_before"] == 0
    j = judge_event(va((3.5, 4.8)), a, t, 5.0, 5.6)
    assert j["interrupt_causes"] == ["overlap_before_pause"] and j["no_response"] == 1
    assert j["reaction_seconds"] is None


def test_candidates_that_are_not_counted_have_a_reason(recording):
    m = ms.measure(recording)
    te = m.stats["turn_end"]
    by = {}
    for e in m.excluded:
        by.setdefault((e["type"], e["reason"]), []).append(e)
    for reason, n in te["skipped"].items():      # one entry for each skipped turn end
        assert len(by.get(("turn_end", reason), [])) == n
    assert by["turn_end", "short_turn"][0]["seconds"] == pytest.approx(0.8, abs=0.05)
    assert m.to_dict()["excluded"] == m.excluded and "speech" not in m.to_dict()


@pytest.mark.parametrize("where,reason", [
    ([(1.0, 1.9), (2.6, 6.0)], "near_turn_start"), ([(1.0, 5.0), (5.6, 6.3)], "near_turn_end"),
    ([(1.0, 1.8), (2.4, 3.2)], "turn_too_short"), ([(1.0, 4.0), (4.35, 8.0)], "gap_too_short")])
def test_reason_of_a_gap_that_is_not_a_pause(where, reason):
    x = np.stack([_tone(where, 12, 220), _tone([], 12, 330)], 1)
    m = ms.measure(x, sample_rate=SR)
    assert not [e for e in m.events if e["type"] == "pause"]
    found = [e for e in m.excluded if e["type"] == "pause"]
    assert [e["reason"] for e in found] == [reason]
    for lang in er.LANGS:
        assert er.excluded_reason(found[0], ms.DEFAULT_MEASURE, lang)


def test_page_of_a_recording(recording, tmp_path, capsys):
    out = tmp_path / "page"
    assert main(["review-events", recording, "--lang", "ja", "--limit", "0", "-o", str(out)]) == 0
    page = (out / "index.html").read_text(encoding="utf-8")
    data = json.loads((out / "events.json").read_text(encoding="utf-8"))
    ev = {(e["kind"], round(e["at"])): e for e in data["events"]}
    assert ev["pause", 4]["class"] == "reaction" and "再開する前に終わった" in ev["pause", 4]["reason"]
    through = ev["pause", 15]
    assert through["class"] == "reaction" and "ポーズの前から続いています" in through["reason"]
    assert "ポーズの中で始まった声ではない" in through["reason"]
    last = ev["turn_end", 33]
    assert last["class"] == "no_response" and "短いので応答に数えません" in last["reason"]
    assert ev["turn_end", 25]["class"] == "excluded"
    # the audio of an event is the recording around it, user left and system right
    e = ev["pause", 4]
    x, sr = sf.read(out / e["audio"])
    src, _ = sf.read(recording)
    k = int(round(e["audio_start"] * sr))
    np.testing.assert_allclose(x, src[k:k + len(x)], atol=2 / 32768)
    assert page.count("<article") == len(data["events"]) == sum(data["totals"].values())
    assert "http" not in page                     # nothing is loaded from elsewhere
    # a folder with contents is never written over
    assert main(["review-events", recording, "-o", str(out)]) == 2
    assert "not empty" in capsys.readouterr().err


def test_names_are_escaped(tmp_path):
    path = tmp_path / "<b>x&.wav"
    sf.write(path, np.stack([_tone(USER, 40, 220), _tone(SYSTEM, 40, 330)], 1), SR)
    items, info = er.from_recordings(str(path))
    page = open(er.write_page(items, info, str(tmp_path / "p")), encoding="utf-8").read()
    assert "<b>x&" not in page and "&lt;b&gt;x&amp;.wav" in page


def test_limit_draws_from_each_class_and_states_the_totals():
    items = [{"kind": "pause", "class": c, "n": i} for c, n in (("barge_in", 30), ("reaction", 3))
             for i in range(n)]
    a = er.choose(items, 5, seed=1)
    assert [x["class"] for x in a].count("barge_in") == 5 and len(a) == 8
    assert a == er.choose(items, 5, seed=1) != er.choose(items, 5, seed=2)
    assert er.choose(items, 0) == items


def test_two_mono_inputs_and_user_channel(recording, tmp_path):
    x, sr = sf.read(recording)
    sf.write(tmp_path / "u.wav", x[:, 0], sr)
    sf.write(tmp_path / "s.wav", x[:, 1], sr)
    sf.write(tmp_path / "swapped.wav", x[:, ::-1], sr)
    base, _ = er.from_recordings(recording)
    two, _ = er.from_recordings(str(tmp_path / "u.wav"), str(tmp_path / "s.wav"))
    swapped, info = er.from_recordings(str(tmp_path / "swapped.wav"), user_channel=1)
    for other in (two, swapped):
        assert [(i["kind"], i["class"], i["reason"]) for i in other] == \
               [(i["kind"], i["class"], i["reason"]) for i in base]
    er.write_page(swapped, info, str(tmp_path / "p"), limit=0)
    y, _ = sf.read(tmp_path / "p" / "audio" / "0000.wav")
    np.testing.assert_allclose(y, x[:len(y)], atol=2 / 32768)


def test_page_of_the_evaluation_results(tmp_path, capsys):
    ev = tmp_path / "eval"
    for d in ("pause", "pause_m_output/c0", "pause_m_asr/text"):
        (ev / d).mkdir(parents=True)
    a, b = _tone([(0, 4), (4.8, 9)], 10, 220), _tone([(4.1, 4.5)], 10, 330)
    chars = [{"speaker": "A", "word": "あ", "start": round(s, 2), "end": round(s + 0.1, 2)}
             for s in [*np.arange(0, 3.95, 0.1), *np.arange(4.8, 8.95, 0.1)]]
    (ev / "pause" / "c0.json").write_text(json.dumps(chars), encoding="utf-8")
    sf.write(ev / "pause" / "c0.wav", np.stack([a, 0 * a], 1), SR)
    sf.write(ev / "pause_m_output" / "c0" / "combined.wav", np.stack([a, b], 1), SR)
    (ev / "pause_m_asr" / "text" / "c0.json").write_text("[]", encoding="utf-8")
    raw = {"corpus": {"eval_dir": str(ev)}, "tasks": ["pause"],
           "models": [{"name": "m", "adapter": "offline", "domain": "out"}],
           "output": {"dir": str(tmp_path / "out"), "bootstrap": {"n": 50}}}
    cfg = tmp_path / "c.yaml"
    cfg.write_text(json.dumps(raw), encoding="utf-8")        # JSON is YAML
    results = score_offline(Config(raw), log=lambda *_: None)
    assert results["events"][0]["reaction_seconds"] == pytest.approx(0.4, abs=0.06)
    items, info = er.from_results(results, Config(raw))
    assert [i["class"] for i in items] == ["reaction"] and info["warnings"] == []
    # audio that was exchanged after scoring is reported
    sf.write(ev / "pause_m_output" / "c0" / "combined.wav", np.stack([a, 0 * b], 1), SR)
    items, info = er.from_results(results, Config(raw))
    assert [i["class"] for i in items] == ["no_reaction"] and "1 件" in info["warnings"][0]
    # a clip that could not be scored is named
    (ev / "pause" / "c1.json").write_text(json.dumps(chars), encoding="utf-8")
    items, info = er.from_results(results, Config(raw), "en")
    assert info["missing"] == ["pause / m: 1 of 2 clips were not scored: no response audio or no "
                               "transcript (c1)"]
    (ev / "pause" / "c1.json").unlink()
    (ev / "pause_m_output" / "c0" / "combined.wav").unlink()
    items, info = er.from_results(results, Config(raw))
    assert items == [] and info["missing"] == ["pause / m / c0: 音声がありません"]
    assert main(["review-events", "--results", "x.json", "-o", str(tmp_path / "q")]) == 2
    assert "--config" in capsys.readouterr().err


def test_smooth_tt_shows_the_scored_verdict(tmp_path):
    (tmp_path / "smooth_tt_m_output" / "c0").mkdir(parents=True)
    (tmp_path / "smooth_tt").mkdir()
    x = np.stack([_tone([(1, 5)], 12, 220), _tone([(7, 9)], 12, 330)], 1)
    sf.write(tmp_path / "smooth_tt" / "c0.wav", x, SR)
    sf.write(tmp_path / "smooth_tt_m_output" / "c0" / "combined.wav", x, SR)
    cfg = Config({"corpus": {"eval_dir": str(tmp_path)}, "tasks": ["smooth_tt"]})
    # 2.0004 s after the end: outside the window, although the segment is stored as 7.0
    row = {"task": "smooth_tt", "model": "m", "clip": "c0", "event_index": 0, "TO": 0,
           "onset": None, "t_start": 5.0, "t_end": 5.5, "sys_segments": [[7.0, 9.0, 10]]}
    for to, onset, cls in ((0, None, "no_response"), (1, 0.4, "after"), (1, -0.2, "early")):
        for lang in er.LANGS:
            (item,), _ = er.from_results({"events": [{**row, "TO": to, "onset": onset}]}, cfg, lang)
            assert item["class"] == cls and item["reason"]


def test_smooth_tt_response_after_the_end_of_the_clip_is_on_the_page(tmp_path):
    (tmp_path / "smooth_tt_m_output" / "c0").mkdir(parents=True)
    (tmp_path / "smooth_tt").mkdir()
    a = np.stack([_tone([(1, 5)], 5.5, 220)] * 2, 1)
    m = np.stack([_tone([(1, 5)], 9, 220), _tone([(6, 8)], 9, 330)], 1)
    sf.write(tmp_path / "smooth_tt" / "c0.wav", a, SR)
    sf.write(tmp_path / "smooth_tt_m_output" / "c0" / "combined.wav", m, SR)
    cfg = Config({"corpus": {"eval_dir": str(tmp_path)}, "tasks": ["smooth_tt"]})
    row = {"task": "smooth_tt", "model": "m", "clip": "c0", "event_index": 0, "TO": 1,
           "onset": 1.0, "t_start": 5.0, "t_end": 5.5}
    items, info = er.from_results({"events": [row]}, cfg)
    assert items[0]["speech"]["system"] == [pytest.approx((6, 8), abs=0.06)]
    er.write_page(items, info, str(tmp_path / "page"))
    x, sr = sf.read(tmp_path / "page" / "audio" / "0000.wav")
    start = json.loads((tmp_path / "page" / "events.json").read_text(encoding="utf-8"))[
        "events"][0]["audio_start"]
    assert start + len(x) / sr >= 8.0
    assert np.abs(x[int((6.5 - start) * sr):int((7.5 - start) * sr)]).max() > 0.01
