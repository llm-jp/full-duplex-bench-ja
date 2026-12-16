"""Values are compared only on the same events, clips and conditions."""

import json

import numpy as np
import pytest
import soundfile as sf

from fdbja import repeated as rp
from fdbja import report
from fdbja.cli import main
from fdbja.config import Config
from fdbja.response_check import NOT_CHECKED
from fdbja.runner import score_offline


def _acquisitions(span_a, span_b, n_runs=3, n_clips=40):
    """System a has value 0 and b value 1, each on one event per clip; in every
    acquisition one clip (another one each time) has the values exchanged."""
    out = []
    for k in range(n_runs):
        events = []
        for c in range(n_clips):
            for m, (i, t0, t1), v in (("a", span_a, 0.0), ("b", span_b, 1.0)):
                events.append({"task": "pause", "model": m, "clip": f"c{c:02d}",
                               "event_index": i, "t_start": t0, "t_end": t1,
                               "pause_response": 1.0 - v if c == k else v})
        out.append({"events": events})
    return out


KW = dict(margin=0.1, n_boot=500, n_perm=0)


@pytest.mark.parametrize("other", [(1, 4.0, 4.5), (0, 4.0, 4.5), (1, 3.0, 3.5)])
def test_no_statement_about_systems_scored_on_other_events(other):
    res = _acquisitions((0, 3.0, 3.5), other)
    r = rp.compare_runs(res, **KW)
    assert r["differences"][0]["statement"] is None
    assert any("not the same events" in w and "a − b" in w for w in r["warnings"])
    with pytest.raises(ValueError, match="no clip has the same events"):
        rp.compare_runs(res, common_clips=True, **KW)


def test_same_events_are_compared_as_before():
    res = _acquisitions((0, 3.0, 3.5), (0, 3.0, 3.5))
    for common in (False, True):
        r = rp.compare_runs(res, common_clips=common, **KW)
        assert r["differences"][0]["statement"] == "different" and r["n_clips"] == 40
        assert not any("same events" in w for w in r["warnings"])


def test_common_clips_drops_only_the_clips_with_other_events():
    res = _acquisitions((0, 3.0, 3.5), (0, 3.0, 3.5))
    for e in res[1]["events"]:
        if e["model"] == "b" and e["clip"] == "c07":
            e["t_start"] = 3.2
    assert rp.compare_runs(res, **KW)["differences"][0]["statement"] is None
    r = rp.compare_runs(res, common_clips=True, **KW)
    assert r["n_clips"] == 39 and r["differences"][0]["statement"] == "different"


def test_events_without_a_value_are_counted():
    res = _acquisitions((0, 3.0, 3.5), (0, 3.0, 3.5))
    for e in res[0]["events"]:
        if e["model"] == "b" and e["clip"] in ("c10", "c11"):
            e["pause_response"] = None
    r = rp.compare_runs(res, **KW)
    assert r["systems"]["b"]["n_events"] == [38, 40, 40]
    assert r["systems"]["b"]["n_events_without_value"] == [2, 0, 0]
    assert "n_events_without_value" not in r["systems"]["a"]
    assert any("b: 2 of 120" in w for w in r["warnings"])
    # the clips without the value are not among the common clips
    r = rp.compare_runs(res, common_clips=True, **KW)
    assert r["n_clips"] == 38 and "n_events_without_value" not in r["systems"]["b"]
    assert not any("without 'pause_response'" in w for w in r["warnings"])


# --- leaderboard -------------------------------------------------------------

SETTINGS = {"min_response_seconds": 0.2, "persist_after_resume_seconds": 0.5}


def _summary(model, rule="playout", settings=SETTINGS, **cond):
    return {"summary": [
        {"task": "pause", "model": model, "desired_TO": 0, "TOR": 0.2, "domain": "out",
         "pause_response": 0.5, "pause_no_response_rate": 0.4, "pause_interrupt_rate": 0.1},
        {"task": "smooth_tt", "model": model, "desired_TO": 1, "TOR": 0.6, "domain": "out"}],
        "boundaries": "audio", "asr": "x", "system_activity": "transcript",
        "smooth_tt_roles": False, "pause_response_settings": settings,
        "timeline_by_model": {f"pause/{model}": rule, f"smooth_tt/{model}": rule}, **cond}


def _ranks(text):
    body = text.split("\n\n")[0].splitlines()[2:]
    return {" ".join(ln.split()[1:-6]) or ln.split()[1]: (ln.split()[0], ln.split()[-2])
            for ln in body}


def test_same_conditions_are_ranked_together():
    text = report.format_leaderboard(_summary("a"), _summary("b"))
    assert "WARNING" not in text and "NOTE" not in text
    assert set(_ranks(text).values()) == {("1", "1")}


def test_other_timeline_rule_is_not_ranked_together():
    text = report.format_leaderboard(_summary("a"), _summary("b", rule="legacy"))
    assert _ranks(text)["b [ref]"] == ("-", "-") and _ranks(text)["a"] == ("1", "1")
    assert "timeline: 'playout' vs 'legacy'" in text


def test_other_pause_settings_only_concern_pause():
    other = {**SETTINGS, "min_response_seconds": 0.1}
    text = report.format_leaderboard(_summary("a"), _summary("b", settings=other))
    assert _ranks(text)["b [ref]"] == ("-", "1")
    assert "min_response_seconds" in text
    text = report.format_leaderboard(_summary("a"), _summary("b", asr="y"))
    assert _ranks(text)["b [ref]"] == ("1", "-")


def test_condition_that_is_not_recorded_is_named():
    ref = _summary("b")
    del ref["timeline_by_model"]
    text = report.format_leaderboard(_summary("a"), ref)
    assert "WARNING" not in text and "cannot be checked" in text and "timeline" in text


def test_systems_of_one_summary_under_two_timeline_rules_are_not_ranked():
    s, t = _summary("a"), _summary("b", rule="legacy")
    s["summary"] += t["summary"]
    s["timeline_by_model"].update(t["timeline_by_model"])
    text = report.format_leaderboard(s)
    assert set(_ranks(text).values()) == {("-", "-")}
    assert "different timeline rules" in text


# --- coverage ----------------------------------------------------------------

def _corpus(tmp_path, with_wav=("c0", "c1"), with_text=("c0", "c1")):
    ev = tmp_path / "eval"
    (ev / "pause").mkdir(parents=True)
    sr, n = 16000, 10 * 16000
    t = np.arange(n) / sr
    a = np.where((t < 4) | ((t > 4.8) & (t < 9)), 0.2 * np.sin(2 * np.pi * 220 * t), 0.0)
    b = np.where((t > 4.1) & (t < 4.5), 0.2 * np.sin(2 * np.pi * 330 * t), 0.0)
    chars = [{"speaker": "A", "word": "あ", "start": round(s, 2), "end": round(s + 0.1, 2)}
             for s in [*np.arange(0, 3.95, 0.1), *np.arange(4.8, 8.95, 0.1)]]
    for c in ("c0", "c1"):
        (ev / "pause" / f"{c}.json").write_text(json.dumps(chars), encoding="utf-8")
        sf.write(str(ev / "pause" / f"{c}.wav"), np.stack([a, 0 * a], 1), sr)
        if c in with_wav:
            (ev / "pause_m_output" / c).mkdir(parents=True)
            sf.write(str(ev / "pause_m_output" / c / "combined.wav"), np.stack([a, b], 1), sr)
        if c in with_text:
            (ev / "pause_m_asr" / "text").mkdir(parents=True, exist_ok=True)
            (ev / "pause_m_asr" / "text" / f"{c}.json").write_text("[]", encoding="utf-8")
    return {"corpus": {"eval_dir": str(ev)}, "tasks": ["pause"],
            "models": [{"name": "m", "adapter": "offline", "domain": "out"}],
            "output": {"dir": str(tmp_path / "out"), "bootstrap": {"n": 50}}}


def test_complete_scoring(tmp_path):
    raw = _corpus(tmp_path)
    r = score_offline(Config(raw), log=lambda *_: None)
    assert r["summary"][0]["n"] == 2 and r["summary"][0]["pause_response_n"] == 2
    assert r["coverage"]["pause/m"] == {"clips": 2, "clips_scored": 2, "events": 2,
                                        "events_with_pause_response": 2}
    assert report.incomplete(r) == []


@pytest.mark.parametrize("missing", ["wav", "text"])
def test_partly_missing_outputs_are_counted_and_not_ranked(tmp_path, missing, capsys):
    raw = _corpus(tmp_path, **{f"with_{missing}": ("c0",)})
    r = score_offline(Config(raw), log=lambda *_: None)
    rec = r["summary"][0]
    assert rec["pause_response_n"] == 1 and rec["n"] == (2 if missing == "wav" else 1)
    assert len(report.incomplete(r)) == 1
    text = report.format_leaderboard(r)
    assert _ranks(text)["m"][0] == "-" and "incomplete" in text
    cfg = tmp_path / "c.yaml"
    cfg.write_text(json.dumps(raw), encoding="utf-8")       # JSON is YAML
    assert main(["score-offline", "--config", str(cfg)]) == 0
    assert "incomplete" in capsys.readouterr().err
    assert main(["score-offline", "--config", str(cfg), "--require-complete"]) == 1


def test_system_without_any_output_is_in_the_coverage(tmp_path):
    raw = _corpus(tmp_path, with_wav=(), with_text=())
    r = score_offline(Config(raw), log=lambda *_: None)
    assert r["summary"] == [] and r["coverage"]["pause/m"]["clips_scored"] == 0
    assert len(report.incomplete(r)) == 1


def test_frame_settings_of_the_pause_rule_are_recorded(tmp_path):
    raw = _corpus(tmp_path)
    raw["metrics"] = {"pause_response": {"rel_threshold": 0.2}}
    s = score_offline(Config(raw), log=lambda *_: None)["pause_response_settings"]
    assert s["rel_threshold"] == 0.2 and s["frame_rate"] == 20


def test_limit_is_a_partial_scoring(tmp_path):
    r = score_offline(Config(_corpus(tmp_path)), limit=1, log=lambda *_: None)
    assert r["coverage"]["pause/m"]["clips"] == 2
    assert r["coverage"]["pause/m"]["clips_scored"] == 1
    assert _ranks(report.format_leaderboard(r))["m"][0] == "-"


def test_incomplete_reference_is_not_ranked():
    ref = _summary("b", coverage={
        "pause/b": {"clips": 200, "clips_scored": 1, "events": 1},
        "smooth_tt/b": {"clips": 200, "clips_scored": 200, "events": 197}})
    text = report.format_leaderboard(_summary("a"), ref)
    assert _ranks(text)["b [ref]"] == ("-", "1") and _ranks(text)["a"] == ("1", "1")
    assert "pause/b: 1 of 200 clips scored [ref]" in text


def test_backend_of_another_task_does_not_matter():
    a = _summary("a", asr="x", asr_by_model={"pause/a": "x", "smooth_tt/a": "x"})
    b = _summary("b", asr="mixed", asr_by_model={"pause/b": "y", "smooth_tt/b": "x"})
    text = report.format_leaderboard(a, b)
    assert _ranks(text)["b [ref]"] == ("1", "1") and "WARNING" not in text
    b["asr_by_model"]["smooth_tt/b"] = "y"
    text = report.format_leaderboard(a, b)
    assert _ranks(text)["b [ref]"] == ("1", "-") and "asr: 'x' vs 'y'" in text


def test_all_backends_of_a_task_are_compared():
    a = _summary("a", asr="x", asr_by_model={"smooth_tt/a": "x", "smooth_tt/a2": "y"})
    b = _summary("b", asr="x", asr_by_model={"smooth_tt/b": "x"})
    text = report.format_leaderboard(a, b)
    assert _ranks(text)["b [ref]"] == ("1", "-") and "asr: 'x' and 'y' vs 'x'" in text


def test_timeline_that_does_not_fit_the_scored_audio():
    a = _summary("a", rule="playout (the scored audio differs from the record)")
    text = report.format_leaderboard(a, _summary("b"))
    assert _ranks(text)["a"] == ("-", "-") and _ranks(text)["b [ref]"] == ("1", "1")
    assert "WARNING: no rank: pause/a: timeline playout (the scored audio differs" in text
    ref = _summary("b", rule="playout (the scored audio differs from the record)")
    assert _ranks(report.format_leaderboard(_summary("a"), ref))["b [ref]"] == ("-", "-")
    text = report.format_leaderboard(_summary("a", rule=f"playout ({NOT_CHECKED})"), _summary("b"))
    assert _ranks(text)["a"] == ("1", "1") and f"NOTE: pause/a: timeline playout ({NOT_CHECKED})" in text


def test_common_clips_looks_at_events_without_a_value_too():
    res = _acquisitions((0, 3.0, 3.5), (0, 3.0, 3.5))
    res[0]["events"].append({"task": "pause", "model": "b", "clip": "c20", "event_index": 1,
                             "t_start": 6.0, "t_end": 6.5, "pause_response": None})
    assert rp.compare_runs(res, **KW)["differences"][0]["statement"] is None
    r = rp.compare_runs(res, common_clips=True, **KW)
    assert r["n_clips"] == 39 and r["differences"][0]["statement"] == "different"


def test_partial_scoring_of_a_model_with_a_colon_in_its_name():
    s = _summary("provider:model", coverage={
        "pause/provider:model": {"clips": 200, "clips_scored": 1, "events": 1}})
    assert _ranks(report.format_leaderboard(s))["provider:model"] == ("-", "1")


def test_transcripts_made_with_another_trailing_silence_are_not_ranked_together():
    def asr(model, name):
        return _summary(model, asr=name, asr_by_model={f"smooth_tt/{model}": name})

    a = asr("a", "stub (tail_silence_s=1.0)")
    for other in ("stub (tail_silence_s=5.0)", "stub", "stub (tail_silence_s=mixed)"):
        text = report.format_leaderboard(a, asr("b", other))
        assert _ranks(text)["b [ref]"] == ("1", "-") and "WARNING" in text
    text = report.format_leaderboard(a, asr("b", "stub (tail_silence_s=1.0)"))
    assert _ranks(text)["b [ref]"] == ("1", "1") and "WARNING" not in text
