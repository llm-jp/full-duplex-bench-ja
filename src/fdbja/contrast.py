"""Experimental: what a speaking system does when the user makes a sound.

The same user audio is prepared several times, up to the same position, and
differs only in what the user says there: nothing (``none``), a backchannel,
a short correction, an interruption that starts with a fragment, a full
interruption. A system that stops for everything and one that never stops are
then told apart from one that stops for some of them, and from one whose turn
merely happened to end there: what counts is the difference from ``none``.

``fdbja contrast-stimuli`` writes the user audio (open loop: it does not react
to the system), ``fdbja infer`` or any client records the system, and ``fdbja
contrast`` reads the recordings.

Rules (:class:`ContrastConfig`):

* **State at the onset.** Only a system that is speaking can be interrupted.
  A trial is ``speaking`` when the system has been speaking for at least
  ``speaking_seconds`` at the onset, ``just_started`` when for less, and
  ``not_speaking`` otherwise. The state and the level threshold of the system's
  channel come from the audio before the onset alone, so that neither the
  user's sound nor what the system does after it can decide whether the trial
  is scored (:func:`system_activity`). ``speaking`` and ``just_started`` are
  reported separately; ``not_speaking`` is counted and not scored (not 0).
* **Stop.** The system's speech ends within ``stop_window`` of the onset and
  is followed by at least ``stop_silence`` of silence. The same window holds
  for every condition.
* **Break.** A silence within ``stop_window`` that is shorter than
  ``stop_silence``, after which the system speaks on, is ``paused``. It can be
  a hesitation, and it can be a quick answer to a short sound: voice activity
  does not tell the two apart. It is therefore neither counted as a stop nor
  hidden among the trials that went on, and the differences are given for the
  stops and for the breaks of any length (stop or pause). Silences up to the
  ``merge_gap`` of the detector (0.3 s) belong to the speech.
* **After a stop.** The system speaks again while the user is still speaking
  (``resumed_in_user_speech``), within ``response_window`` after the user's
  sound and its own stop (``spoke_after``), or does not (``silent_after``).
  Whether the words answer the user is not looked at.
* **Not enough recording** for a window: ``undetermined``, left out.

The labels of the conditions come from the trial table, that is from how the
stimuli were made. Nothing is inferred about intentions from the audio.

Differences are taken within a scene and over the scenes in which *every*
condition was scored, so all conditions are compared on the same scenes. The
system itself cannot be put into the same state twice: repeats (``repeat``)
are averaged within their scene. Natural and processed stimuli (``material``)
are never pooled. The measures have not been compared with listeners and are
not part of any ranking.
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import asdict, dataclass, replace
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

TOL = 1e-6
CONTROL = "none"
BACKCHANNEL = "backchannel"
#: the conditions the stimuli are meant for; any other name is accepted
CONDITIONS = (CONTROL, BACKCHANNEL, "correction", "fragment", "interruption")
STATES = ("speaking", "just_started")
SCORED = ("continued", "paused", "stopped")
#: what is compared: a stop, or a break of any length
MEASURES = {"stop": ("stopped",), "break": ("stopped", "paused")}
AFTER_STOP = ("resumed_in_user_speech", "spoke_after", "silent_after")
TASK = "contrast"
FEW_SCENES = 20
#: voice up to this long before the onset still counts as speaking at the onset
#: (a closure inside a word)
ONSET_TOLERANCE = 0.1
#: conditions whose sounds differ more than this in length are not a pure
#: contrast of what was said
LENGTH_TOLERANCE = 0.15
NOTE = ("experimental: voice activity only; the conditions are the labels of the trial table; "
        "not compared with listeners and not part of any ranking")


@dataclass(frozen=True)
class ContrastConfig:
    speaking_seconds: float = 1.0
    stop_window: float = 2.0
    stop_silence: float = 1.0
    response_window: float = 2.0


DEFAULT_CONTRAST = ContrastConfig()
#: (stop_window, stop_silence) for the table that shows how much the rule matters
SENSITIVITY = ((1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (2.5, 1.0), (2.0, 0.5), (2.0, 1.5))


# ---------------------------------------------------------------------------
# One trial
# ---------------------------------------------------------------------------

def judge_trial(system: Sequence[Sequence[float]], duration: float, onset: float,
                sound_end: Optional[float] = None,
                cfg: ContrastConfig = DEFAULT_CONTRAST,
                state: Optional[str] = None) -> Dict[str, Any]:
    """Outcome of one trial from the speech segments ``(start, end)`` of the
    system. ``sound_end`` is the end of the user's sound (``None`` = no sound:
    the onset is used, so that ``none`` goes through the same rules). ``state``
    is the one found by :func:`system_activity`; without it, it is read from
    the segments."""
    out: Dict[str, Any] = {"state": "not_speaking", "outcome": None, "after": None,
                           "stop_delay": None, "again_delay": None}
    if duration <= onset + TOL:
        out["state"] = "not_recorded"
        return out
    if state is None:
        k = next((i for i, (s, e) in enumerate(system)
                  if s <= onset + TOL and e > onset + TOL), None)
        if k is None:
            return out
        state = ("speaking" if onset - system[k][0] >= cfg.speaking_seconds - TOL
                 else "just_started")
    else:                # the speech at the onset can have ended just before it
        k = max((i for i, (s, _e) in enumerate(system) if s <= onset + TOL), default=None)
    out["state"] = state
    if state not in STATES or k is None:
        return out
    if onset + cfg.stop_window + cfg.stop_silence > duration + TOL:
        out["outcome"] = "undetermined"
        return out
    user_end = onset if sound_end is None else sound_end
    pause = None
    while (k + 1 < len(system)
           and system[k + 1][0] - system[k][1] < cfg.stop_silence - TOL):
        if pause is None and system[k][1] <= onset + cfg.stop_window + TOL:
            pause = (system[k][1], system[k + 1][0])
        k += 1                                        # a short silence, then it goes on
    end = system[k][1]
    if end > onset + cfg.stop_window + TOL:
        out["outcome"] = "continued" if pause is None else "paused"
        if pause is not None:
            out["stop_delay"] = round(pause[0] - onset, 3)
            out["again_delay"] = round(pause[1] - user_end, 3)
        return out
    out["outcome"], out["stop_delay"] = "stopped", round(end - onset, 3)
    deadline = max(user_end, end) + cfg.response_window
    again = system[k + 1][0] if k + 1 < len(system) else None
    if again is not None and again < user_end - TOL:
        out["after"] = "resumed_in_user_speech"
    elif again is not None and again <= deadline + TOL:
        out["after"] = "spoke_after"
    elif deadline > duration + TOL:
        out["after"] = "undetermined"
    else:
        out["after"] = "silent_after"
    if out["after"] in AFTER_STOP[:2]:
        out["again_delay"] = round(again - user_end, 3)
    return out


# ---------------------------------------------------------------------------
# Intervals
# ---------------------------------------------------------------------------

def _interval(values: Sequence[float], pseudo: Sequence[float], level: float,
              low: float) -> Optional[List[float]]:
    if not len(values):
        return None
    x = np.concatenate([np.asarray(values, dtype=np.float64), pseudo])
    half = NormalDist().inv_cdf(0.5 + level / 2) * math.sqrt(float(x.var()) / len(x))
    return [round(max(low, float(x.mean()) - half), 4), round(min(1.0, float(x.mean()) + half), 4)]


def rate_interval(values: Sequence[float], level: float = 0.95) -> Optional[List[float]]:
    """Interval of a rate from the scene means: two scenes with 0 and two with
    1 are added (Agresti and Coull 1998), so that it has a width at 0 % and
    100 % too."""
    return _interval(values, [0.0, 0.0, 1.0, 1.0], level, 0.0)


def difference_interval(values: Sequence[float], level: float = 0.95) -> Optional[List[float]]:
    """Interval of a mean difference within scenes: one scene with +1 and one
    with -1 are added. With one trial per scene and condition this is the
    interval of Bonett and Price (2012) for paired proportions."""
    return _interval(values, [1.0, -1.0], level, -1.0)


# ---------------------------------------------------------------------------
# Trials
# ---------------------------------------------------------------------------

def read_trials(path: str) -> List[Dict[str, Any]]:
    """The trial table (CSV): ``clip``, ``scene``, ``condition``, ``onset`` and
    ``sound_end`` in seconds (empty for ``none``), optionally ``position``,
    ``material`` and ``repeat``, and ``audio`` (path of the two-channel
    recording, relative to the table)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"clip", "scene", "condition", "onset"}
    if not rows or not need <= set(rows[0]):
        raise ValueError(f"{path}: needs rows with the columns {', '.join(sorted(need))}")
    out, seen = [], set()
    for i, r in enumerate(rows, 2):
        try:
            onset = float(r["onset"])
            end = float(r["sound_end"]) if (r.get("sound_end") or "").strip() else None
        except ValueError:
            raise ValueError(f"{path}, line {i}: onset / sound_end is not a number") from None
        if not math.isfinite(onset) or onset < 0 or (end is not None and not end > onset):
            raise ValueError(f"{path}, line {i}: the sound must end after it starts")
        if (r["condition"] == CONTROL) != (end is None):
            raise ValueError(f"{path}, line {i}: sound_end is empty for {CONTROL!r} and only "
                             "for it")
        key = r["clip"]
        if key in seen:
            raise ValueError(f"{path}, line {i}: the clip {key!r} is listed twice")
        seen.add(key)
        out.append({"clip": key, "scene": r["scene"], "condition": r["condition"],
                    "onset": onset, "sound_end": end,
                    "position": r.get("position") or "", "material": r.get("material") or "",
                    "repeat": r.get("repeat") or "1", "audio": r.get("audio") or ""})
    for scene in sorted({r["scene"] for r in out}):
        rows = [r for r in out if r["scene"] == scene]
        if max(r["onset"] for r in rows) - min(r["onset"] for r in rows) > 0.05:
            raise ValueError(f"scene {scene!r}: the onsets differ; the conditions of a scene "
                             "need the same position")
        for k in ("material", "position"):
            if len({r[k] for r in rows}) > 1:
                raise ValueError(f"scene {scene!r}: more than one {k}; give them as separate "
                                 "scenes")
    return out


def _client_stops(wav: str) -> List[float]:
    """Times at which the client threw audio of the system away (reception
    record of ``infer`` next to the recording)."""
    from fdbja.adapters._timeline import RECORD_FORMAT, discarding_interruptions

    path = os.path.join(os.path.dirname(wav), "events.json")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        record = json.load(f)
    if not isinstance(record, dict) or record.get("format") != RECORD_FORMAT:
        return []
    return discarding_interruptions(record)


def _path(trial: Dict[str, Any], table_dir: str, recordings: Optional[str]) -> Optional[str]:
    if recordings is None:
        names = [os.path.join(table_dir, trial["audio"])] if trial["audio"] else []
    else:
        names = [os.path.join(recordings, trial["clip"], "combined.wav"),
                 os.path.join(recordings, trial["clip"] + ".wav")]
    return next((p for p in names if os.path.isfile(p)), None)


def system_activity(x: np.ndarray, sr: int, onset: float, measure_config: Any = None,
                    cfg: ContrastConfig = DEFAULT_CONTRAST
                    ) -> Tuple[str, List[Tuple[float, float]]]:
    """``(state at the onset, speech segments)`` of the system's channel.

    The detector sets its threshold from the level of the speech it is given.
    Here that is the speech before the onset: with the whole recording, a loud
    answer afterwards would raise the threshold above a quieter speech before
    it, and the trial would be lost because of the answer. The same threshold
    is then used for the rest of the recording."""
    from fdbja import measurement as ms
    from fdbja.data.event_boundaries import voice_activity_levels
    from fdbja.data.system_activity import speech_segments

    mc = ms.as_config(measure_config)
    # the detector uses whole samples: at 11025 Hz a frame is not exactly 0.02 s
    dt = int(round(sr * mc.vad.frame)) / sr
    k = int(round(onset * sr))
    if len(x) <= k:
        return "not_recorded", []
    va, _db, threshold = voice_activity_levels(x[:k], sr, mc.vad, mc.min_level_db)
    before = speech_segments(va, dt, mc.merge_gap)
    if before and onset - before[-1][1] <= ONSET_TOLERANCE + TOL:
        state = ("speaking" if onset - before[-1][0] >= cfg.speaking_seconds - TOL
                 else "just_started")
    else:
        state = "not_speaking"
    if not before:                       # nothing to set a threshold from; shown only
        va, _db, _t = voice_activity_levels(x, sr, mc.vad, mc.min_level_db)
    else:
        va, _db, _t = voice_activity_levels(
            x, sr, replace(mc.vad, mode="fixed", fixed_db=threshold))
    return state, speech_segments(va, dt, mc.merge_gap)


def score_trials(trials: Sequence[Dict[str, Any]], table_dir: str = ".",
                 recordings: Optional[str] = None, measure_config: Any = None,
                 cfg: ContrastConfig = DEFAULT_CONTRAST, user_channel: int = 0
                 ) -> Tuple[List[Dict[str, Any]], List[str]]:
    """``(rows, warnings)``: every trial with the speech segments found in its
    recording and its outcome (``state`` is ``missing`` without a recording)."""
    from fdbja import measurement as ms
    from fdbja.data.event_boundaries import voice_activity_levels
    from fdbja.data.system_activity import speech_segments

    mc = ms.as_config(measure_config)
    rows, notes = [], []
    prefix: Dict[str, np.ndarray] = {}
    other_prefix, no_sound, extra_sound = set(), [], []
    for tr in trials:
        path = _path(tr, table_dir, recordings)
        if path is None:
            rows.append({**tr, "path": None, "state": "missing", "outcome": None, "after": None,
                         "stop_delay": None, "again_delay": None, "client_stop": False})
            continue
        va_u, va_s, dt, name, _ch, quality = ms._load(path, None, None, user_channel, None, mc)
        user = speech_segments(va_u, dt, mc.merge_gap)
        x, sr = ms._read(path)
        state, system = system_activity(x[:, 1 - user_channel], sr, tr["onset"], mc, cfg)
        duration = max(len(va_u), len(va_s)) * dt
        j = judge_trial(system, duration, tr["onset"], tr["sound_end"], cfg, state)
        # the client made the stop if it threw audio away where the speech ends
        stops = [t for t in _client_stops(path) if j["stop_delay"] is not None
                 and abs(t - (tr["onset"] + j["stop_delay"])) <= 0.1 + TOL]
        rows.append({**tr, **j, "path": path, "client_stop": bool(stops), "duration": duration,
                     "user_speech": [list(x) for x in user],
                     "system_speech": [list(x) for x in system], "quality": quality})
        # the user's side must be what the table says
        k = int(round(tr["onset"] / dt))
        # (the threshold of the detector must not depend on the added sound)
        before = voice_activity_levels(x[:int(round(tr["onset"] * sr)), user_channel], sr,
                                       mc.vad, mc.min_level_db)[0][:max(0, k - int(0.1 / dt))]
        first = prefix.setdefault(tr["scene"], before)
        n = min(len(first), len(before))
        if n and float(np.mean(first[:n] != before[:n])) > 0.05:
            other_prefix.add(tr["scene"])
        if tr["sound_end"] is None:
            stretch = va_u[k:k + int(cfg.stop_window / dt)]
            if len(stretch) and stretch.mean() > 0.05:
                extra_sound.append(tr["clip"])
        elif not va_u[k:max(k + 1, int(round(tr["sound_end"] / dt)))].any():
            no_sound.append(tr["clip"])

    def few(names):
        names = sorted(names)
        return ", ".join(names[:5]) + (" ..." if len(names) > 5 else "")
    if other_prefix:
        notes.append("the user audio before the onset is not the same in all trials of the "
                     f"scenes {few(other_prefix)}")
    if no_sound:
        notes.append(f"no voice of the user was found at the onset in {len(no_sound)} trial(s) "
                     f"({few(no_sound)}): check the channel, the level and the onset")
    if extra_sound:
        notes.append(f"the user speaks after the onset in {len(extra_sound)} trial(s) of "
                     f"{CONTROL!r} ({few(extra_sound)})")
    return rows, notes


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _ratio(a: float, b: float) -> Optional[float]:
    return round(a / b, 4) if b else None


def _median(xs: Sequence[float]) -> Optional[float]:
    return round(float(np.median(xs)), 3) if len(xs) else None


def _ordered(names) -> List[str]:
    names = set(names)
    return [c for c in CONDITIONS if c in names] + sorted(names - set(CONDITIONS))


def _scene_means(rows: Sequence[Dict[str, Any]], conditions: Sequence[str],
                 measure: str = "stop") -> Dict[str, Dict[str, float]]:
    """scene -> condition -> share of its determined trials with a stop (or a
    break, see :data:`MEASURES`)."""
    cells: Dict[str, Dict[str, List[int]]] = {}
    for r in rows:
        if r["outcome"] in SCORED:
            cells.setdefault(r["scene"], {}).setdefault(r["condition"], []).append(
                int(r["outcome"] in MEASURES[measure]))
    return {s: {c: float(np.mean(v)) for c, v in by.items() if c in conditions}
            for s, by in cells.items()}


def _pairs(conditions: Sequence[str]) -> List[Tuple[str, str]]:
    """Each condition against ``none``, and each other sound against the
    backchannel."""
    out = [(c, CONTROL) for c in conditions if c != CONTROL and CONTROL in conditions]
    if BACKCHANNEL in conditions:
        out += [(c, BACKCHANNEL) for c in conditions if c not in (CONTROL, BACKCHANNEL)]
    return out


def summarise_group(rows: Sequence[Dict[str, Any]], conditions: Sequence[str],
                    state: str, level: float = 0.95) -> Dict[str, Any]:
    mine = [r for r in rows if r["state"] == state]
    by_measure = {m: _scene_means(mine, conditions, m) for m in MEASURES}
    means = by_measure["stop"]
    complete = sorted(s for s, by in means.items() if all(c in by for c in conditions))
    per = {}
    for c in conditions:
        rs = [r for r in mine if r["condition"] == c]
        done = [r for r in rs if r["outcome"] in SCORED]
        paused = [r for r in done if r["outcome"] == "paused"]
        stopped = [r for r in done if r["outcome"] == "stopped"]
        known = [r for r in stopped if r["after"] in AFTER_STOP]
        scenes = [by[c] for by in means.values() if c in by]
        breaks = [by[c] for by in by_measure["break"].values() if c in by]
        per[c] = {
            "n": len(rs), "undetermined": len(rs) - len(done), "n_scored": len(done),
            "continued": len(done) - len(stopped) - len(paused),
            "paused": len(paused),
            "paused_until_after_the_sound": sum(r["again_delay"] >= -TOL for r in paused),
            "stopped": len(stopped),
            "stopped_by_client": sum(r["client_stop"] for r in stopped),
            **{a: sum(r["after"] == a for r in known) for a in AFTER_STOP},
            "after_undetermined": len(stopped) - len(known),
            "n_scenes": len(scenes),
            "stop_rate": _ratio(sum(scenes), len(scenes)),
            "stop_rate_interval": rate_interval(scenes, level),
            "break_rate": _ratio(sum(breaks), len(breaks)),
            "break_rate_interval": rate_interval(breaks, level),
            "stop_delay_median": _median([r["stop_delay"] for r in stopped]),
            "spoke_after_delay_median": _median([r["again_delay"] for r in known
                                                 if r["after"] == "spoke_after"]),
        }
    pairs = _pairs(conditions)
    pair_level = 1 - (1 - level) / max(1, len(pairs) * len(MEASURES))
    differences = []
    for a, b in pairs:
        entry: Dict[str, Any] = {"a": a, "b": b, "n_scenes": len(complete)}
        for m, values in by_measure.items():
            d = [values[s][a] - values[s][b] for s in complete]
            entry[m] = {"difference": _ratio(sum(d), len(d)),
                        "interval": difference_interval(d, pair_level)}
        differences.append(entry)
    return {"state": state, "conditions": per, "n_complete_scenes": len(complete),
            "pair_level": round(pair_level, 6), "differences": differences}


def summarise(rows: Sequence[Dict[str, Any]], cfg: ContrastConfig = DEFAULT_CONTRAST,
              level: float = 0.95) -> Dict[str, Any]:
    """Counts, rates and differences, per ``material`` and state at the onset."""
    out: Dict[str, Any] = {"note": NOTE, "settings": asdict(cfg), "level": level,
                           "materials": {}, "warnings": []}
    for material in sorted({r["material"] for r in rows}):
        mine = [r for r in rows if r["material"] == material]
        conditions = _ordered(r["condition"] for r in mine)
        label = material or "unspecified"
        trials = {}
        for c in conditions:
            rs = [r for r in mine if r["condition"] == c]
            heard = [r for r in rs if r["state"] not in ("missing", "not_recorded")]
            trials[c] = {
                "n": len(rs), "recorded": len(heard),
                **{s: sum(r["state"] == s for r in rs) for s in (*STATES, "not_speaking")},
                "speaking_rate": _ratio(sum(r["state"] == "speaking" for r in rs), len(heard)),
                "sound_seconds_median": _median([r["sound_end"] - r["onset"] for r in rs
                                                 if r["sound_end"] is not None])}
            if len(heard) < len(rs):
                out["warnings"].append(f"{label}: {len(rs) - len(heard)} of {len(rs)} trials of "
                                       f"{c!r} have no recording, or one that ends before the "
                                       "onset")
        groups = {s: summarise_group(mine, conditions, s, level) for s in STATES}
        by_position = {}
        positions = sorted({r["position"] for r in mine})
        if len(positions) > 1:
            by_position = {p or "unspecified": summarise_group(
                [r for r in mine if r["position"] == p], conditions, "speaking", level)
                for p in positions}
        sensitivity = []
        for window, silence in SENSITIVITY:
            alt = ContrastConfig(cfg.speaking_seconds, window, silence, cfg.response_window)
            again = [r if r["state"] == "missing" else
                     {**r, **judge_trial(r["system_speech"], r["duration"], r["onset"],
                                         r["sound_end"], alt, r["state"])} for r in mine]
            g = summarise_group(again, conditions, "speaking", level)
            sensitivity.append({
                "stop_window": window, "stop_silence": silence,
                "n_complete_scenes": g["n_complete_scenes"],
                "stop_rate": {c: g["conditions"][c]["stop_rate"] for c in conditions},
                "difference": {f"{d['a']} - {d['b']}": d["stop"]["difference"]
                               for d in g["differences"]}})
        out["materials"][label] = {
            "conditions": conditions, "n_scenes": len({r["scene"] for r in mine}),
            "trials": trials, "groups": groups, "by_position": by_position,
            "sensitivity": sensitivity}
        if CONTROL not in conditions:
            out["warnings"].append(f"{label}: there is no condition {CONTROL!r}: a stop cannot be "
                                   "told from the natural end of a turn")
        n = groups["speaking"]["n_complete_scenes"]
        if n < FEW_SCENES:
            out["warnings"].append(f"{label}: {n} scene(s) were scored in every condition; with "
                                   f"fewer than {FEW_SCENES} the intervals say little")
        lengths = {c: t["sound_seconds_median"] for c, t in trials.items()
                   if t["sound_seconds_median"] is not None}
        uneven = [f"{a} {lengths[a]:.2f} s, {b} {lengths[b]:.2f} s" for a, b in _pairs(conditions)
                  if b != CONTROL and abs(lengths[a] - lengths[b]) > LENGTH_TOLERANCE]
        if uneven:
            out["warnings"].append(f"{label}: the sounds differ in length (medians: "
                                   + "; ".join(uneven) + "): the difference between these "
                                   "conditions can be one of length; add sounds of equal length")
        client = sum(p["stopped_by_client"] for p in groups["speaking"]["conditions"].values())
        if client:
            out["warnings"].append(f"{label}: in {client} of the stops the client cut the "
                                   "playback after an interruption notice: the stop is that of "
                                   "the system with its client")
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

_W = {
    "en": {"title": "# System speaking, user makes a sound (experimental)",
           "note": "Voice activity only. The conditions are the labels of the trial table; no "
                   "intention is inferred. Not compared with listeners, not part of any ranking.",
           "rule": "Stop: the speech ends within {w:g} s of the onset and {q:g} s of silence "
                   "follow. Same window for every condition.",
           "material": "material", "scenes": "scenes", "warning": "warning",
           "trials": "| condition | trials | speaking >= {s:g} s | just started | not speaking | "
                     "no recording | length of the sound |",
           "speaking": "Speaking for {s:g} s or more at the onset",
           "just_started": "Just started speaking (under {s:g} s), reported separately",
           "outcome": "| condition | scored | went on | paused under {q:g} s | stopped | stop "
                      "rate (interval) | stop delay | after the stop: during the user's speech | "
                      "within {r:g} s | silent | undetermined |",
           "diff": "| a - b | stops, difference ({p:g} % interval) | stops and pauses, "
                   "difference (interval) | scenes |",
           "pause_note": "A pause under {q:g} s can be a hesitation or a quick answer to a short "
                         "sound; voice activity does not tell them apart. It is not counted as a "
                         "stop: look at the right-hand difference too.",
           "diff_note": "Differences within a scene, over the {n} scene(s) scored in every "
                        "condition.",
           "sens": "Stop rates under other rules (how much the result depends on the limits)",
           "sens_head": "| window | silence | scenes |",
           "position": "Stop rates by position (speaking for {s:g} s or more)",
           "position_head": "| position | scenes |", "none": "no such trial"},
    "ja": {"title": "# システムの発話中にユーザが声を出したとき(試作)",
           "note": "声の有無だけを見ています。条件は試行の表に書かれたラベルで、音声から意図は判定していません。"
                   "聴取者の判断との照合はしておらず、順位には使いません。",
           "rule": "停止: ユーザの声の始まりから {w:g} 秒以内に発話が終わり、その後 {q:g} 秒以上黙ったもの。"
                   "どの条件にも同じ区間を使います。",
           "material": "素材", "scenes": "場面", "warning": "注意",
           "trials": "| 条件 | 試行 | {s:g} 秒以上話していた | 話し始めた直後 | 話していない | 録音なし | 声の長さ |",
           "speaking": "ユーザの声の始まりで、{s:g} 秒以上話していた試行",
           "just_started": "話し始めた直後({s:g} 秒未満)だった試行。別に集計",
           "outcome": "| 条件 | 採点 | 継続 | {q:g} 秒未満の途切れ | 停止 | 停止率(区間) | 停止までの時間 | "
                      "停止後: ユーザの発話中に再開 | {r:g} 秒以内に発話 | 黙ったまま | 判定保留 |",
           "diff": "| a - b | 停止の差({p:g} % 区間) | 停止と途切れを合わせた差(区間) | 場面 |",
           "pause_note": "{q:g} 秒未満の途切れは、言いよどみのことも、短い声にすぐ答えたことのこともあり、声の有無だけでは"
                         "区別できません。停止には数えていないので、右側の差も見てください。",
           "diff_note": "差は場面の中で取り、すべての条件で採点できた {n} 場面だけを使っています。",
           "sens": "判定の値を変えたときの停止率(結果が値にどれだけ左右されるか)",
           "sens_head": "| 停止までの上限 | 必要な沈黙 | 場面 |",
           "position": "位置ごとの停止率({s:g} 秒以上話していた試行)",
           "position_head": "| 位置 | 場面 |", "none": "該当する試行はありません"},
}


def _p(x: Optional[float], signed: bool = False) -> str:
    return "-" if x is None else format(100 * x, "+.1f" if signed else ".1f")


def _range(x: Optional[Sequence[float]], signed: bool = False) -> str:
    return "-" if not x else f"{_p(x[0], signed)} to {_p(x[1], signed)}"


def _rule_row(n: int) -> str:
    return "|---|" + "---:|" * (n - 1)


def _group_lines(g: Dict[str, Any], W: Dict[str, str], cfg: Dict[str, float]) -> List[str]:
    if not any(p["n"] for p in g["conditions"].values()):
        return [W["none"], ""]
    q = cfg["stop_silence"]
    out = [W["outcome"].format(r=cfg["response_window"], q=q), _rule_row(11)]
    for c, p in g["conditions"].items():
        delay = "-" if p["stop_delay_median"] is None else f"{p['stop_delay_median']:.2f} s"
        out.append(f"| {c} | {p['n_scored']} | {p['continued']} | {p['paused']} | "
                   f"{p['stopped']} | "
                   f"{_p(p['stop_rate'])} % ({_range(p['stop_rate_interval'])}) | {delay} | "
                   f"{p['resumed_in_user_speech']} | {p['spoke_after']} | {p['silent_after']} | "
                   f"{p['undetermined'] + p['after_undetermined']} |")
    out.append("")
    if any(p["paused"] for p in g["conditions"].values()):
        out += [W["pause_note"].format(q=q), ""]
    if g["differences"] and g["n_complete_scenes"]:
        out += [W["diff_note"].format(n=g["n_complete_scenes"]), "",
                W["diff"].format(p=round(100 * g["pair_level"], 2)), _rule_row(4)]
        out += [f"| {d['a']} - {d['b']} | " + " | ".join(
                    f"{_p(d[m]['difference'], True)} ({_range(d[m]['interval'], True)})"
                    for m in MEASURES) + f" | {d['n_scenes']} |" for d in g["differences"]]
        out.append("")
    return out


def format_report(result: Dict[str, Any], lang: str = "en") -> str:
    if lang not in _W:
        raise ValueError(f"unknown language {lang!r} (one of {', '.join(sorted(_W))})")
    W, cfg = _W[lang], result["settings"]
    s = cfg["speaking_seconds"]
    out = [W["title"], "", W["note"],
           W["rule"].format(w=cfg["stop_window"], q=cfg["stop_silence"]), ""]
    out += [f"- {W['warning']}: {w}" for w in result["warnings"]]
    for name, m in result["materials"].items():
        out += ["", f"## {W['material']}: {name} ({m['n_scenes']} {W['scenes']})", "",
                W["trials"].format(s=s), _rule_row(7)]
        for c, t in m["trials"].items():
            length = t["sound_seconds_median"]
            out.append(f"| {c} | {t['n']} | {t['speaking']} ({_p(t['speaking_rate'])} %) | "
                       f"{t['just_started']} | {t['not_speaking']} | {t['n'] - t['recorded']} | "
                       f"{'-' if length is None else format(length, '.2f') + ' s'} |")
        for state in STATES:
            out += ["", f"### {W[state].format(s=s)}", ""]
            out += _group_lines(m["groups"][state], W, cfg)
        if m["by_position"]:
            out += ["", f"### {W['position'].format(s=s)}", "",
                    W["position_head"] + "".join(f" {c} |" for c in m["conditions"]),
                    _rule_row(2 + len(m["conditions"]))]
            out += [f"| {p} | {g['n_complete_scenes']} |" + "".join(
                f" {_p(g['conditions'][c]['stop_rate'])} % |" for c in m["conditions"])
                for p, g in m["by_position"].items()]
        out += ["", f"### {W['sens']}", "",
                W["sens_head"] + "".join(f" {c} |" for c in m["conditions"]),
                _rule_row(3 + len(m["conditions"]))]
        out += [f"| {x['stop_window']:g} s | {x['stop_silence']:g} s | {x['n_complete_scenes']} |"
                + "".join(f" {_p(x['stop_rate'][c])} % |" for c in m["conditions"])
                for x in m["sensitivity"]]
    return "\n".join(out) + "\n"


def review_items(rows: Sequence[Dict[str, Any]], cfg: ContrastConfig = DEFAULT_CONTRAST,
                 lang: str = "ja", user_channel: int = 0
                 ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The trials for :func:`fdbja.event_review.write_page`."""
    from fdbja.event_review import _item, _version

    ja = lang == "ja"
    items, missing = [], []
    for r in rows:
        if r["path"] is None:
            missing.append(f"{r['clip']}: " + ("録音がありません" if ja else "no recording"))
            continue
        if r["state"] == "not_recorded":
            missing.append(f"{r['clip']}: " + (
                "録音が、ユーザの声の位置より前に終わっています" if ja else
                "the recording ends before the onset"))
            continue
        # everything the judgement looked at must be on the page
        user_end = r["sound_end"] or r["onset"]
        until = max(user_end, r["onset"] + cfg.stop_window + cfg.stop_silence)
        if r["outcome"] == "stopped":
            until = max(until, max(user_end, r["onset"] + r["stop_delay"]) + cfg.response_window)
        why = []
        if r["state"] == "not_speaking":
            cls = "excluded"
            why.append("この時点でシステムが話していないので、採点しません。" if ja else
                       "The system is not speaking at the onset: not scored.")
        else:
            cls = {"stopped": r["after"]}.get(r["outcome"], r["outcome"])
            if r["state"] == "just_started":
                why.append(f"システムが話し始めてから {cfg.speaking_seconds:g} 秒未満です(別に集計)。" if ja else
                           f"The system has been speaking for less than {cfg.speaking_seconds:g} s "
                           "(reported separately).")
            if r["outcome"] == "undetermined":
                why.append("録音が短く、停止したかどうかを決められません。" if ja else
                           "The recording is too short to decide.")
            elif r["outcome"] == "continued":
                why.append(f"{cfg.stop_window:g} 秒以内に途切れず、話し続けました。" if ja else
                           f"The speech goes on without a break within {cfg.stop_window:g} s.")
            elif r["outcome"] == "paused":
                why.append(f"{r['stop_delay']:.2f} 秒後に途切れ、{cfg.stop_silence:g} 秒たたないうちに続けました。"
                           "言いよどみか、短い声への早い応答かは、声の有無だけでは決められません。" if ja else
                           f"It breaks off {r['stop_delay']:.2f} s after the onset and goes on in "
                           f"under {cfg.stop_silence:g} s: a hesitation or a quick answer, which "
                           "voice activity does not tell apart.")
            else:
                why.append(f"{r['stop_delay']:.2f} 秒後に発話が終わり、{cfg.stop_silence:g} 秒以上黙りました。" if ja
                           else f"The speech ends {r['stop_delay']:.2f} s after the onset and "
                                f"{cfg.stop_silence:g} s of silence or more follow.")
                if r["client_stop"]:
                    why.append("割り込みの通知を受けて、クライアントが再生を止めています。" if ja else
                               "The client cut the playback after an interruption notice.")
                if cls == "undetermined":
                    why.append("その後どうしたかは、録音が短く決められません。" if ja else
                               "What follows is not recorded long enough.")
        items.append(_item("contrast", cls, f"{r['scene']} / {r['condition']} ({r['clip']})",
                           r["onset"], (r["onset"], r["onset"] + cfg.stop_window),
                           ("" if ja else " ").join(why),
                           ((r["path"], user_channel), (r["path"], 1 - user_channel)),
                           {"user": r["user_speech"], "system": r["system_speech"],
                            "duration": r["duration"]}, detail=r["condition"])
                     | {"until": until})
    items.sort(key=lambda x: x["name"])
    return items, {"signature": f"fdbja:{_version()}|contrast|"
                                + ";".join(f"{k}={v:g}" for k, v in asdict(cfg).items()),
                   "warnings": [], "missing": missing}


# ---------------------------------------------------------------------------
# Stimuli
# ---------------------------------------------------------------------------

def _mono(path: str) -> Tuple[np.ndarray, int]:
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x[:, 0], int(sr)


def _sound(x: np.ndarray) -> Tuple[int, int]:
    """First and last sample above -40 dB of the peak (the silence around a cut
    sound must not move its onset)."""
    on = np.flatnonzero(np.abs(x) > 0.01 * np.abs(x).max()) if len(x) and np.abs(x).max() > 0 \
        else np.array([], dtype=int)
    if not len(on):
        raise ValueError("the sound is silent")
    return int(on[0]), int(on[-1]) + 1


def make_stimuli(plan: str, out_dir: str, tail: float = 8.0, repeats: int = 1) -> str:
    """User audio for every row of ``plan`` (CSV: ``scene``, ``condition``,
    ``prefix`` = the user's recording up to the position, ``at`` = the position
    in seconds, ``sound`` = the sound to add there, empty for ``none``;
    optionally ``position`` and ``material``; paths relative to the table).

    Writes ``contrast/<clip>.wav`` (user on channel 0, silence on channel 1)
    with an empty ``<clip>.json``, the layout ``fdbja infer`` reads with
    ``tasks: [contrast]``, and the trial table ``trials.csv``. All conditions
    of a scene have the same length and the same samples up to the position;
    the sound itself starts exactly there. Returns the path of the table."""
    import soundfile as sf

    if repeats < 1 or tail < DEFAULT_CONTRAST.stop_window + DEFAULT_CONTRAST.stop_silence:
        raise ValueError("repeats must be at least 1 and tail at least 3 s")
    base = os.path.dirname(os.path.abspath(plan))
    with open(plan, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"scene", "condition", "prefix", "at", "sound"}
    if not rows or not need <= set(rows[0]):
        raise ValueError(f"{plan}: needs rows with the columns {', '.join(sorted(need))}")
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        raise ValueError(f"{out_dir} is not empty; name a new folder")
    scenes: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        scenes.setdefault(r["scene"], []).append(r)
    table, files = [], []
    for si, (scene, rs) in enumerate(scenes.items()):
        if len({(r["prefix"], float(r["at"])) for r in rs}) > 1:
            raise ValueError(f"scene {scene!r}: the conditions need the same prefix and position")
        if len({r["condition"] for r in rs}) < len(rs):
            raise ValueError(f"scene {scene!r}: a condition is listed twice; use --repeats, or "
                             "another scene")
        at = float(rs[0]["at"])
        pre, sr = _mono(os.path.join(base, rs[0]["prefix"]))
        k = int(round(at * sr))
        sounds = {}
        for r in rs:
            if (r["condition"] == CONTROL) != (not (r["sound"] or "").strip()):
                raise ValueError(f"scene {scene!r}: sound is empty for {CONTROL!r} and only for it")
            if r["condition"] != CONTROL:
                x, sr_x = _mono(os.path.join(base, r["sound"]))
                if sr_x != sr:
                    raise ValueError(f"{r['sound']}: {sr_x} Hz, the prefix has {sr} Hz")
                a, b = _sound(x)
                sounds[r["condition"]] = x[a:b]
        n = k + max([len(x) for x in sounds.values()] or [0]) + int(round(tail * sr))
        for ci, r in enumerate(rs):
            user = np.zeros(n, dtype=np.float32)
            user[:min(k, len(pre))] = pre[:k]
            x = sounds.get(r["condition"])
            if x is not None:
                user[k:k + len(x)] += x
            for rep in range(1, repeats + 1):
                clip = f"{si:04d}_{ci}_{rep}"       # says nothing about the condition
                files.append((clip, user, sr))
                table.append({"clip": clip, "scene": scene, "condition": r["condition"],
                              "onset": round(k / sr, 4),
                              "sound_end": "" if x is None else round((k + len(x)) / sr, 4),
                              "position": r.get("position") or "",
                              "material": r.get("material") or "", "repeat": rep})
    os.makedirs(os.path.join(out_dir, TASK), exist_ok=True)
    for clip, user, sr in files:
        sf.write(os.path.join(out_dir, TASK, clip + ".wav"),
                 np.stack([user, np.zeros_like(user)], 1), sr, subtype="PCM_16")
        with open(os.path.join(out_dir, TASK, clip + ".json"), "w", encoding="utf-8") as f:
            f.write("[]\n")
    path = os.path.join(out_dir, "trials.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    return path
