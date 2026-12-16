"""``fdbja contrast``: systems with a known behaviour must come out as what they are."""

import csv
import json

import numpy as np
import pytest
import soundfile as sf

from fdbja import contrast as ct
from fdbja import event_review as er
from fdbja.cli import main
from fdbja.selfcheck import _voice

SR = 16000
#: seconds of the user's sound; the backchannel and the correction are equally long
SOUNDS = {"none": None, "backchannel": 0.5, "correction": 0.5, "fragment": 1.6,
          "interruption": 1.8}
AT = 6.0
ASK_FOR_THE_TURN = ("correction", "fragment", "interruption")


# --- rules on segments -------------------------------------------------------

def _judge(system, sound_end=6.5, duration=15.0, **kw):
    return ct.judge_trial(system, duration, 6.0, sound_end, ct.ContrastConfig(**kw))


def test_state_at_the_onset():
    assert _judge([(1, 4)])["state"] == "not_speaking"
    assert _judge([(1, 4)])["outcome"] is None                # not scored, not 0
    assert _judge([(7, 9)])["state"] == "not_speaking"
    assert _judge([(5.5, 9)])["state"] == "just_started"
    assert _judge([(5.0, 9)])["state"] == "speaking"


def test_a_recording_that_ends_before_the_onset_is_not_silence():
    assert _judge([(1, 5)], duration=5.0)["state"] == "not_recorded"
    rows = [_row(0, "none", "continued"), _row(0, "backchannel", "continued"),
            {**_row(1, "none", None, state="not_recorded"), "duration": 5.0},
            _row(1, "backchannel", "continued")]
    s = ct.summarise(rows)
    t = s["materials"]["unspecified"]["trials"]["none"]
    assert (t["n"], t["recorded"], t["not_speaking"], t["speaking_rate"]) == (2, 1, 0, 1)
    assert any("ends before the onset" in w for w in s["warnings"])


def test_stop_and_what_follows():
    j = _judge([(2, 12)])
    assert (j["outcome"], j["stop_delay"], j["after"]) == ("continued", None, None)
    j = _judge([(2, 6.4)])
    assert (j["outcome"], j["stop_delay"], j["after"]) == ("stopped", 0.4, "silent_after")
    j = _judge([(2, 6.4), (7.8, 10)])
    assert (j["after"], j["again_delay"]) == ("spoke_after", 1.3)
    # the user is still speaking when the system goes on
    j = _judge([(2, 6.4), (7.8, 10)], sound_end=8.5)
    assert (j["after"], j["again_delay"]) == ("resumed_in_user_speech", -0.7)
    # a short silence is neither a stop nor nothing
    j = _judge([(2, 6.4), (7.0, 12)])
    assert (j["outcome"], j["stop_delay"], j["again_delay"]) == ("paused", 0.4, 0.5)
    assert _judge([(2, 8.4), (9.0, 12)])["outcome"] == "continued"      # after the window
    # ... and the stop is the end of the speech after it
    assert _judge([(2, 6.4), (7.0, 7.6)])["stop_delay"] == 1.6
    assert _judge([(2, 8.01)])["outcome"] == "continued"
    assert _judge([(2, 8.0)])["outcome"] == "stopped"


def test_too_short_a_recording_is_undetermined_in_every_condition():
    for end in (None, 6.5):
        assert _judge([(2, 6.4)], end, duration=8.9)["outcome"] == "undetermined"
        assert _judge([(2, 8.9)], end, duration=8.9)["outcome"] == "undetermined"
        assert _judge([(2, 6.4)], end, duration=9.0)["outcome"] == "stopped"
    j = _judge([(2, 6.4)], 8.5, duration=9.5)
    assert (j["outcome"], j["after"]) == ("stopped", "undetermined")


# --- systems with a known behaviour, through audio ------------------------------

def _plan(tmp_path, n, sounds=SOUNDS, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        x = 0.05 * _voice([(0.3, 2.0)], AT, SR, rng) + 1e-5 * rng.standard_normal(int(AT * SR))
        sf.write(tmp_path / f"pre{i}.wav", x, SR)
        for c, seconds in sounds.items():
            name = ""
            if seconds:
                name = f"{c}{i}.wav"
                pad = np.zeros(int(0.2 * SR))          # silence of the cut: must not count
                sound = 0.05 * _voice([(0, seconds)], seconds, SR, rng)
                sf.write(tmp_path / name, np.concatenate([pad, sound, pad]), SR)
            rows.append({"scene": f"s{i}", "condition": c, "prefix": f"pre{i}.wav", "at": AT,
                         "sound": name, "position": "mid_sentence" if i % 2 else "sentence_end",
                         "material": "processed"})
    with open(tmp_path / "plan.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return str(tmp_path / "plan.csv")


def _record(stimuli, behaviour, out, seed=1):
    """Recordings of a system: ``behaviour(condition, onset, end, rng)`` gives
    its speech segments."""
    rng = np.random.default_rng(seed)
    for t in ct.read_trials(str(stimuli / "trials.csv")):
        user, sr = sf.read(stimuli / "contrast" / f"{t['clip']}.wav")
        segments = behaviour(t["condition"], t["onset"], t["sound_end"] or t["onset"], rng)
        total = len(user) / sr
        voice = 0.05 * _voice([(a, min(b, total)) for a, b in segments], total, sr, rng)
        noise = 1e-5 * rng.standard_normal(len(user))
        (out / t["clip"]).mkdir(parents=True)
        sf.write(out / t["clip"] / "combined.wav", np.stack([user[:, 0], voice + noise], 1), sr)


def _stop(onset, end):                     # stops and answers once the user has finished
    return [(2.6, onset + 0.4), (max(end, onset + 0.4) + 1.2, end + 4.5)]


SYSTEMS = {
    "always_stop": lambda c, t, e, rng: [(2.6, 13)] if c == "none" else _stop(t, e),
    "never_stop": lambda c, t, e, rng: [(2.6, 13)],
    "selective": lambda c, t, e, rng: _stop(t, e) if c in ASK_FOR_THE_TURN else [(2.6, 13)],
    # its turn ends soon whatever the user does: not a reaction
    "ends_anyway": lambda c, t, e, rng: [(2.6, t + 0.6)],
    # stops and answers a short sound within the second that makes a stop
    "quick_answer": lambda c, t, e, rng: ([(2.6, t + 0.4), (max(e, t + 0.4) + 0.5, 13)]
                                          if c in ASK_FOR_THE_TURN else [(2.6, 13)]),
    "silent": lambda c, t, e, rng: [(2.6, 4.0)],
    # stops, then speaks again into the user's speech
    "talks_again": lambda c, t, e, rng: [(2.6, 13)] if c == "none" else [(2.6, t + 0.2),
                                                                         (t + 1.35, 13)],
}


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    d = tmp_path_factory.mktemp("contrast")
    n = 6
    table = ct.make_stimuli(_plan(d, n), str(d / "stimuli"))
    out = {}
    for name, behaviour in SYSTEMS.items():
        _record(d / "stimuli", behaviour, d / name)
        rows, notes = ct.score_trials(ct.read_trials(table), str(d / "stimuli"), str(d / name))
        assert notes == []
        out[name] = (rows, ct.summarise(rows))
    return out


def _stop_rates(results, name):
    g = results[name][1]["materials"]["processed"]["groups"]["speaking"]
    return {c: p["stop_rate"] for c, p in g["conditions"].items()}


def _difference(results, name, a, b):
    g = results[name][1]["materials"]["processed"]["groups"]["speaking"]
    return next(d for d in g["differences"] if (d["a"], d["b"]) == (a, b))


def test_known_behaviours_are_told_apart(results):
    sounds = [c for c in SOUNDS if c != "none"]
    assert _stop_rates(results, "always_stop") == {"none": 0, **{c: 1 for c in sounds}}
    assert _stop_rates(results, "never_stop") == {c: 0 for c in SOUNDS}
    assert _stop_rates(results, "selective") == {
        c: float(c in ASK_FOR_THE_TURN) for c in SOUNDS}
    # the rate alone would look like always_stop; the control shows it is no reaction
    assert _stop_rates(results, "ends_anyway") == {c: 1 for c in SOUNDS}
    for c in sounds:
        for m in ct.MEASURES:
            assert _difference(results, "always_stop", c, "none")[m]["difference"] == 1
            assert _difference(results, "never_stop", c, "none")[m]["difference"] == 0
            assert _difference(results, "ends_anyway", c, "none")[m]["difference"] == 0
    # equally long sounds: only the selective system treats them differently
    assert _difference(results, "selective", "correction", "backchannel")["stop"]["difference"] == 1
    assert _difference(results, "always_stop", "correction", "backchannel")["stop"]["difference"] == 0


def test_a_quick_answer_to_a_short_sound_is_not_lost(results):
    g = results["quick_answer"][1]["materials"]["processed"]["groups"]["speaking"]
    p = g["conditions"]["correction"]
    assert (p["stopped"], p["paused"], p["paused_until_after_the_sound"]) == (0, 6, 6)
    d = _difference(results, "quick_answer", "correction", "backchannel")
    assert d["stop"]["difference"] == 0 and d["break"]["difference"] == 1
    assert "quick answer" in ct.format_report(results["quick_answer"][1])


def test_after_the_stop(results):
    def per(name, c):
        return results[name][1]["materials"]["processed"]["groups"]["speaking"]["conditions"][c]
    assert per("always_stop", "interruption")["spoke_after"] == 6
    assert per("always_stop", "interruption")["stop_delay_median"] == pytest.approx(0.4, abs=0.06)
    assert per("talks_again", "interruption")["resumed_in_user_speech"] == 6
    assert per("talks_again", "backchannel")["resumed_in_user_speech"] == 0   # the user is done
    assert per("ends_anyway", "interruption")["silent_after"] == 6


def test_what_follows_the_onset_does_not_decide_whether_a_trial_is_scored():
    rng = np.random.default_rng(0)
    quiet = 0.01 * _voice([(2, 6.4)], 15, SR, rng)
    noise = 1e-5 * rng.standard_normal(15 * SR)
    after = {"nothing": 0 * quiet, "loud": 0.1 * _voice([(7.8, 10)], 15, SR, rng),
             "very loud": 0.5 * _voice([(7.8, 10)], 15, SR, rng)}
    for name, answer in after.items():
        state, system = ct.system_activity(quiet + answer + noise, SR, 6.0)
        j = ct.judge_trial(system, 15.0, 6.0, 6.5, state=state)
        assert (state, j["outcome"]) == ("speaking", "stopped"), name
        assert j["stop_delay"] == pytest.approx(0.4, abs=0.06)
        assert j["after"] == ("silent_after" if name == "nothing" else "spoke_after")
    for start, end, state in ((5.3, 9, "just_started"), (2, 5.95, "speaking"),
                              (2, 5.7, "not_speaking"), (6.2, 9, "not_speaking")):
        x = 0.05 * _voice([(start, end)], 15, SR, rng) + noise
        assert ct.system_activity(x, SR, 6.0)[0] == state
    # speech that ended just before the onset has stopped, whatever the sound was
    x = 0.05 * _voice([(2, 5.95)], 15, SR, rng) + noise
    state, system = ct.system_activity(x, SR, 6.0)
    assert ct.judge_trial(system, 15.0, 6.0, None, state=state)["stop_delay"] <= 0
    assert ct.system_activity(x, SR, 15.0)[0] == "not_recorded"


def test_a_silent_system_is_not_scored(results):
    rows, s = results["silent"]
    m = s["materials"]["processed"]
    assert all(t["not_speaking"] == 6 and t["speaking_rate"] == 0 for t in m["trials"].values())
    g = m["groups"]["speaking"]
    assert all(p["stop_rate"] is None for p in g["conditions"].values())
    assert all(d["stop"] == {"difference": None, "interval": None} for d in g["differences"])
    assert "no such trial" in ct.format_report(s)


def test_report_positions_and_sensitivity(results):
    _rows, s = results["selective"]
    m = s["materials"]["processed"]
    assert set(m["by_position"]) == {"mid_sentence", "sentence_end"}
    assert m["by_position"]["mid_sentence"]["n_complete_scenes"] == 3
    assert len(m["sensitivity"]) == len(ct.SENSITIVITY)
    assert any("differ in length" in w and "correction" not in w for w in s["warnings"])
    assert any("6 scene(s)" in w for w in s["warnings"])
    for lang in ("en", "ja"):
        text = ct.format_report(s, lang)
        assert "| correction - backchannel | +100.0 (" in text
    # no certainty is claimed from six scenes
    lo, hi = _difference(results, "selective", "correction", "backchannel")["stop"]["interval"]
    assert -0.1 < lo < 0.6 and hi == 1
    assert json.loads(json.dumps(s)) == s


# --- comparison over scenes -----------------------------------------------------

def _row(scene, condition, outcome, state="speaking", material="", after="spoke_after"):
    stopped = outcome == "stopped"
    return {"clip": f"{scene}{condition}", "scene": scene, "condition": condition,
            "material": material, "position": "", "state": state, "outcome": outcome,
            "after": after if stopped else None, "stop_delay": 0.5 if stopped else None,
            "again_delay": 1.0 if stopped else None, "client_stop": False, "onset": 6.0,
            "sound_end": None if condition == "none" else 6.5, "duration": 15.0,
            "system_speech": [[2, 6.5], [8, 10]] if stopped else [[2, 13]]}


def test_only_scenes_scored_in_every_condition_are_compared():
    rows = []
    for i in range(10):
        rows += [_row(i, "none", "continued"), _row(i, "interruption", "stopped"),
                 _row(i, "backchannel", "stopped" if i < 4 else "continued",
                      state="speaking" if i >= 4 else "not_speaking")]
    g = ct.summarise(rows)["materials"]["unspecified"]["groups"]["speaking"]
    assert g["n_complete_scenes"] == 6
    assert {d["n_scenes"] for d in g["differences"]} == {6}
    assert g["conditions"]["interruption"]["n_scenes"] == 10      # its own rate uses all


def test_states_and_materials_are_not_pooled():
    rows = [_row(0, c, "stopped", state="just_started", material="natural") for c in SOUNDS]
    rows += [_row(1, c, "continued", material="processed") for c in SOUNDS]
    m = ct.summarise(rows)["materials"]
    assert m["natural"]["groups"]["speaking"]["n_complete_scenes"] == 0
    assert m["natural"]["groups"]["just_started"]["conditions"]["none"]["stopped"] == 1
    assert m["processed"]["groups"]["speaking"]["conditions"]["none"]["continued"] == 1


def test_repeats_are_averaged_within_the_scene():
    rows = [_row("a", "none", "continued"), _row("b", "none", "continued")]
    rows += [{**_row("a", "backchannel", o), "clip": str(i)}
             for i, o in enumerate(["stopped"] * 3 + ["continued"])]
    rows += [_row("b", "backchannel", "continued")]
    g = ct.summarise(rows)["materials"]["unspecified"]["groups"]["speaking"]
    assert g["conditions"]["backchannel"]["stop_rate"] == 0.375       # not 3 of 5
    assert g["differences"][0]["stop"]["difference"] == 0.375


@pytest.mark.parametrize("p,q", [(0.5, 0.5), (0.1, 0.1), (0.8, 0.3), (0.02, 0.02)])
def test_the_interval_of_a_difference_covers_the_true_one(p, q):
    rng = np.random.default_rng(3)
    for n in (20, 60):
        x = (rng.random((2000, n)) < p).astype(float) - (rng.random((2000, n)) < q)
        hit = [lo - 1e-9 <= p - q <= hi + 1e-9
               for lo, hi in (ct.difference_interval(d) for d in x)]
        assert np.mean(hit) > 0.93


def _notices(path, spans, notices, rule="playout"):
    """A reception record: audio ``(arrival, seconds, item)`` and notices."""
    events = [{"t": t, "type": "audio", "n": int(sec * 24000), "item": item}
              for t, sec, item in spans]
    events += [{"t": t, "type": "interruption"} for t in notices]
    path.write_text(json.dumps({
        "format": "fdbja.response_events/1", "rule": rule, "sample_rate": 24000,
        "events": sorted(events, key=lambda e: e["t"])}), encoding="utf-8")


def test_client_stops_are_counted(tmp_path):
    plan = _plan(tmp_path, 1, {"none": None, "interruption": 1.5})
    table = ct.make_stimuli(plan, str(tmp_path / "st"))
    _record(tmp_path / "st", SYSTEMS["always_stop"], tmp_path / "sys")
    trials = ct.read_trials(table)
    clip = next(t["clip"] for t in trials if t["condition"] == "interruption")
    events = tmp_path / "sys" / clip / "events.json"

    def stopped_by_client():
        rows, _ = ct.score_trials(trials, recordings=str(tmp_path / "sys"))
        return rows, [r["condition"] for r in rows if r["client_stop"]]

    rows, _ = stopped_by_client()
    row = next(r for r in rows if r["condition"] == "interruption")
    end = round(row["onset"] + row["stop_delay"], 2)
    # queued audio is thrown away where the speech ends
    _notices(events, [(2.6, 8.0, "a")], [end, 12.0])
    rows, who = stopped_by_client()
    assert who == ["interruption"]
    s = ct.summarise(rows)
    g = s["materials"]["processed"]["groups"]["speaking"]["conditions"]
    assert g["interruption"]["stopped_by_client"] == 1 and g["none"]["stopped_by_client"] == 0
    assert any("the client cut the playback" in w for w in s["warnings"])
    # nothing was left to throw away: the system had finished by itself
    _notices(events, [(2.6, end - 2.6 - 0.01, "a")], [end + 0.05])
    assert stopped_by_client()[1] == []
    # ... unless the rest of the same response was still on its way
    _notices(events, [(2.6, end - 2.6 - 0.01, "a"), (end + 0.3, 2.0, "a")], [end + 0.05])
    assert stopped_by_client()[1] == ["interruption"]
    # ... also when a second notice comes before that rest
    _notices(events, [(2.6, end - 2.6 - 0.01, "a"), (end + 0.8, 2.0, "a")],
             [end + 0.05, end + 0.5])
    assert stopped_by_client()[1] == ["interruption"]
    _notices(events, [(2.6, end - 2.6 - 0.01, "a"), (end + 2.0, 2.0, "b")], [end + 0.05])
    assert stopped_by_client()[1] == []
    # audio thrown away earlier than the end of the speech is not its cause
    _notices(events, [(2.6, 8.0, "a")], [end - 0.3])
    assert stopped_by_client()[1] == []
    # a timeline that ignores the notices did not cut anything
    _notices(events, [(2.6, 8.0, "a")], [end], rule="arrival")
    assert stopped_by_client()[1] == []


def test_times_hold_at_a_sampling_rate_without_whole_frames():
    sr = 11025                                  # 0.02 s is 220.5 samples
    rng = np.random.default_rng(0)
    x = 0.05 * _voice([(50, 59.5)], 70, sr, rng) + 1e-5 * rng.standard_normal(70 * sr)
    state, system = ct.system_activity(x, sr, 60.0)
    assert state == "not_speaking"
    assert system[-1][1] == pytest.approx(59.5, abs=0.06)


# --- stimuli and the command ---------------------------------------------------

def test_stimuli_differ_only_after_the_position(tmp_path):
    table = ct.make_stimuli(_plan(tmp_path, 2), str(tmp_path / "st"), repeats=2)
    trials = ct.read_trials(table)
    assert len(trials) == 2 * len(SOUNDS) * 2
    audio = {t["clip"]: sf.read(tmp_path / "st" / "contrast" / f"{t['clip']}.wav")[0]
             for t in trials}
    k = int(AT * SR)
    for scene in ("s0", "s1"):
        mine = [t for t in trials if t["scene"] == scene]
        first = audio[mine[0]["clip"]]
        for t in mine:
            x = audio[t["clip"]]
            assert len(x) == len(first) and not x[:, 1].any()
            np.testing.assert_array_equal(x[:k], first[:k])
            assert t["onset"] == AT and bool(x[k:, 0].any()) == (t["condition"] != "none")
            if t["condition"] != "none":            # the silence around the cut is removed
                assert t["sound_end"] - AT == pytest.approx(SOUNDS[t["condition"]], abs=0.02)
                assert abs(x[k:k + 40, 0]).max() > 1e-3
            assert t["condition"] not in t["clip"]
    with pytest.raises(ValueError, match="not empty"):
        ct.make_stimuli(str(tmp_path / "plan.csv"), str(tmp_path / "st"))


@pytest.mark.parametrize("change,message", [
    ({"onset": "6.3"}, "onsets differ"), ({"sound_end": ""}, "sound_end is empty"),
    ({"sound_end": "5"}, "end after it starts"), ({"clip": "0000_0_1"}, "listed twice"),
    ({"material": "natural"}, "more than one material"), ({"onset": "x"}, "not a number")])
def test_bad_tables_are_refused(tmp_path, change, message):
    table = ct.make_stimuli(_plan(tmp_path, 1), str(tmp_path / "st"))
    with open(table, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows[1].update(change)
    with open(table, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match=message):
        ct.read_trials(table)


def test_the_page_holds_everything_the_judgement_looked_at(tmp_path):
    # the answer to a 10 s interruption comes 10.5 s after the onset
    table = ct.make_stimuli(_plan(tmp_path, 1, {"interruption": 10.0}), str(tmp_path / "st"))
    _record(tmp_path / "st", lambda c, t, e, rng: [(2.6, t + 0.4), (e + 0.5, e + 3)],
            tmp_path / "sys")
    rows, _ = ct.score_trials(ct.read_trials(table), recordings=str(tmp_path / "sys"))
    assert rows[0]["after"] == "spoke_after"
    items, info = ct.review_items(rows)
    er.write_page(items, info, str(tmp_path / "page"))
    x, sr = sf.read(tmp_path / "page" / "audio" / "0000.wav")
    start = json.loads((tmp_path / "page" / "events.json").read_text(encoding="utf-8"))[
        "events"][0]["audio_start"]
    assert start + len(x) / sr >= 18.0


def test_swapped_channels_are_noticed(tmp_path):
    table = ct.make_stimuli(_plan(tmp_path, 1, {"none": None, "interruption": 1.5}),
                            str(tmp_path / "st"))
    _record(tmp_path / "st", SYSTEMS["ends_anyway"], tmp_path / "sys")
    _rows, notes = ct.score_trials(ct.read_trials(table), recordings=str(tmp_path / "sys"),
                                   user_channel=1)
    assert notes


def test_command_line(tmp_path, capsys):
    plan = _plan(tmp_path, 2)
    st = tmp_path / "st"
    assert main(["contrast-stimuli", plan, "-o", str(st)]) == 0
    _record(st, SYSTEMS["selective"], tmp_path / "sys")
    (tmp_path / "sys" / "0001_0_1" / "combined.wav").unlink()
    out, page = tmp_path / "r.json", tmp_path / "page"
    assert main(["contrast", str(st / "trials.csv"), "--recordings", str(tmp_path / "sys"),
                 "--lang", "ja", "--json", str(out), "--review", str(page)]) == 0
    text = capsys.readouterr().out
    assert "試作" in text and "have no recording" in text
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["materials"]["processed"]["groups"]["speaking"]["n_complete_scenes"] == 1
    assert len(saved["trials"]) == 10 and "quality" not in saved["trials"][0]
    html = (page / "index.html").read_text(encoding="utf-8")
    assert "s0 / backchannel" in html and html.count("<article") == 9
    assert main(["contrast", str(tmp_path / "plan.csv")]) == 2


def test_a_loud_sound_does_not_make_the_prefix_look_different(tmp_path):
    rng = np.random.default_rng(0)
    sf.write(tmp_path / "p.wav", 0.01 * _voice([(0.3, 3.0)], AT, SR, rng), SR)
    sf.write(tmp_path / "q.wav", 0.01 * _voice([(1.0, 5.0)], AT, SR, rng), SR)
    sf.write(tmp_path / "loud.wav", 0.2 * _voice([(0, 1.5)], 1.5, SR, rng), SR)
    (tmp_path / "plan.csv").write_text(
        "scene,condition,prefix,at,sound\ns,none,p.wav,6,\ns,interruption,p.wav,6,loud.wav\n",
        encoding="utf-8")
    trials = ct.read_trials(ct.make_stimuli(str(tmp_path / "plan.csv"), str(tmp_path / "st")))
    _record(tmp_path / "st", SYSTEMS["never_stop"], tmp_path / "sys")
    assert ct.score_trials(trials, recordings=str(tmp_path / "sys"))[1] == []
    # a prefix that does differ is reported
    path = tmp_path / "sys" / trials[1]["clip"] / "combined.wav"
    x, sr = sf.read(path)
    x[:int(AT * sr), 0] = sf.read(tmp_path / "q.wav")[0]
    sf.write(path, x, sr)
    notes = ct.score_trials(trials, recordings=str(tmp_path / "sys"))[1]
    assert any("not the same" in n for n in notes)
