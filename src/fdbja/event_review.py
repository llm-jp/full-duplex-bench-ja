"""A page to look at and listen to the events behind the numbers.

``fdbja review-events`` writes a folder with ``index.html`` and the audio of
each event: the speech segments of both speakers on one time axis, the window
the event was judged in, what it was judged as and why, and the candidates
that were *not* counted with the reason. Two sources:

* recordings, with the detector of ``fdbja measure`` (:func:`from_recordings`);
* the results of ``score-offline`` on the evaluation set
  (:func:`from_results`): the Pause events with the ranking rule and the
  Smooth TT events with TOR.

The page says what was measured on the signal. It does not say what a speaker
intended: a short sound of the system is a short sound, not "a backchannel".
Nothing is sent anywhere; the folder contains audio of the recordings, so it
must be handled like the recordings themselves.
"""

from __future__ import annotations

import html
import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

LANGS = ("ja", "en")
#: seconds shown before and after the event
BEFORE, AFTER = 4.0, 5.0

_T = {
    "ja": {
        "title": "発話タイミングの事象の確認",
        "user": "ユーザ", "system": "システム", "A": "A(入力)",
        "pause": "ポーズ", "turn_end": "ターンの終わり", "smooth_tt": "話し終わり",
        "start": "ユーザの発話中の開始",
        "no_reaction": "無反応", "reaction": "反応あり(割り込みではない)", "barge_in": "割り込み",
        "after": "話し終わった後に応答", "early": "話し終わる前に応答", "no_response": "応答なし",
        "taken": "応答あり", "excluded": "対象外", "no_value": "値なし",
        "short": "短い声", "long": "長い発話",
        "shown": "{shown} / {total} 件を表示",
        "sampled": "分類ごとに無作為に選んで表示(seed {seed})",
        "legend": "灰色の帯は判定に使った区間です。縦線は再生位置です。音声は左がユーザ、右がシステムです。",
        "intro": "各事象の音声、両話者の発話区間、判定とその理由を並べています。数えなかった候補も、理由と一緒に載せています。",
        "limits": "ここに出すのは、音声から測った声の有無と時刻だけです。短い声が相槌なのか、話し始めなのかといった意図は判定していません。"
                  "区間の検出にも誤差があります。音声を聞いて、区間と判定が合っているかを確かめてください。",
        "private": "このフォルダには録音の音声が入っています。元の録音と同じ扱いにしてください。",
        "contrast": "システムの発話中のユーザの声", "continued": "話し続けた", "paused": "短く途切れて続けた",
        "resumed_in_user_speech": "止まり、ユーザの発話中に再開", "spoke_after": "止まり、その後に発話",
        "silent_after": "止まり、黙ったまま", "undetermined": "判定保留",
        "missing": "事象が無かったもの、採点できなかったもの",
        "none": "該当する事象はありません。",
    },
    "en": {
        "title": "Timing events to check",
        "user": "user", "system": "system", "A": "A (input)",
        "pause": "pause", "turn_end": "turn end", "smooth_tt": "turn end",
        "start": "start in user speech",
        "no_reaction": "no reaction", "reaction": "reaction (no barge-in)",
        "barge_in": "barge-in",
        "after": "response after the end", "early": "response before the end",
        "no_response": "no response", "taken": "response", "excluded": "not counted",
        "no_value": "no value", "short": "short sound", "long": "long speech",
        "shown": "{shown} of {total} shown",
        "sampled": "chosen at random within each class (seed {seed})",
        "legend": "Grey band: the interval the event was judged in. Vertical line: playback "
                  "position. Audio: user left, system right.",
        "intro": "Each event with its audio, the speech segments of both speakers, the "
                 "judgement and its reason. Candidates that were not counted are listed with "
                 "the reason.",
        "limits": "Only voice activity and times are measured here. Whether a short sound is a "
                  "backchannel or the start of a turn is not judged. The segments have "
                  "detection errors too: listen, and check that segments and judgement fit.",
        "private": "This folder contains audio of the recordings. Handle it like the recordings.",
        "contrast": "sound of the user while the system speaks", "continued": "went on",
        "paused": "paused briefly",
        "resumed_in_user_speech": "stopped, spoke again during the user's speech",
        "spoke_after": "stopped, then spoke", "silent_after": "stopped, stayed silent",
        "undetermined": "undetermined",
        "missing": "Without an event, or not scored",
        "none": "No such event.",
    },
}


def _s(x: float, signed: bool = False) -> str:
    return format(x, "+.2f" if signed else ".2f")


# ---------------------------------------------------------------------------
# Reasons
# ---------------------------------------------------------------------------

def pause_reason(j: Dict[str, Any], rule: Any, lang: str) -> str:
    """Why a pause was judged the way it was. ``j``: ``no_reaction``,
    ``barge_in``, ``barge_in_causes``, ``overlap_before``, ``reaction_runs``,
    ``reaction_from_before`` and ``reaction_after_resume``."""
    ja = lang == "ja"
    need, keep = rule.min_response_seconds, rule.persist_after_resume_seconds
    out = []
    if j["no_reaction"]:
        out.append(f"ポーズの中に、{need:g} 秒以上続くシステムの声がありません。" if ja else
                   f"No sound of the system lasts {need:g} s or more inside the pause.")
    else:
        runs = ", ".join(f"{_s(s)}–{_s(e)}" for s, e in j["reaction_runs"])
        out.append(f"ポーズの中に、{need:g} 秒以上続くシステムの声があります({runs} 秒)。" if ja else
                   f"The system is voiced for {need:g} s or more inside the pause ({runs} s).")
        if j["reaction_from_before"]:
            out.append("この声は、ポーズの前から続いています。" if ja else
                       "That speech had started before the pause.")
    if "continued_after_resume" in j["barge_in_causes"]:
        out.append(f"ポーズの中で始まった声が、ユーザの再開後も {keep:g} 秒以上続いたので、割り込みと判定しました。"
                   if ja else
                   f"Speech that started in the pause goes on for {keep:g} s or more after the "
                   "user resumes: barge-in.")
    if "overlap_before_pause" in j["barge_in_causes"]:
        out.append(f"ポーズの前の {rule.pre_window_seconds:g} 秒間に、ユーザの声と {j['overlap_before']:.2f} 秒重なった"
                   f"({rule.pre_overlap_max_seconds:g} 秒を超えた)ので、割り込みと判定しました。" if ja else
                   f"In the {rule.pre_window_seconds:g} s before the pause it overlaps the user "
                   f"for {j['overlap_before']:.2f} s (more than "
                   f"{rule.pre_overlap_max_seconds:g} s): barge-in.")
    if not j["barge_in"] and not j["no_reaction"]:
        a = j["reaction_after_resume"]
        if a >= keep - 1e-9 and j["reaction_from_before"]:
            out.append(f"ユーザの再開後も {a:.2f} 秒続いていますが、ポーズの中で始まった声ではないので、"
                       "このルールでは割り込みに数えません。" if ja else
                       f"It goes on for {a:.2f} s after the user resumes, but it did not start "
                       "in the pause, so the rule does not call it a barge-in.")
        elif a <= 0:
            out.append("ユーザが再開する前に終わったので、割り込みではありません。" if ja else
                       "It ends before the user resumes: no barge-in.")
        else:
            out.append(f"ユーザの再開後に続いたのは {a:.2f} 秒で、割り込みの条件({keep:g} 秒以上)に届きません。"
                       if ja else
                       f"It goes on for {a:.2f} s after the user resumes, below the "
                       f"{keep:g} s of a barge-in.")
    return "".join(out) if ja else " ".join(out)


def turn_end_reason(ev: Dict[str, Any], cfg: Any, system: Sequence[Sequence[float]],
                    lang: str) -> str:
    ja = lang == "ja"
    lo, hi = cfg.response_window
    if ev["latency"] is not None:
        return (f"話し終わりから {_s(ev['latency'], True)} 秒に、システムが話し始めました"
                f"(応答と数える範囲は {lo:+g}〜{hi:+g} 秒)。" if ja else
                f"The system starts {_s(ev['latency'], True)} s from the end (a response starts "
                f"within {lo:+g} to {hi:+g} s).")
    t = ev["time"]
    inside = [s for s in system if lo <= s[0] - t <= hi]
    later = next((s for s in system if s[0] - t > hi), None)
    out = [f"話し終わりの {lo:+g}〜{hi:+g} 秒に、{cfg.response_min_seconds:g} 秒以上の発話が始まっていません。" if ja
           else f"No speech of {cfg.response_min_seconds:g} s or more starts within {lo:+g} to "
                f"{hi:+g} s of the end."]
    if inside:
        s = inside[0]
        out.append(f"{_s(s[0] - t, True)} 秒に {s[1] - s[0]:.2f} 秒の声がありますが、短いので応答に数えません。"
                   if ja else f"A sound of {s[1] - s[0]:.2f} s at {_s(s[0] - t, True)} s is too "
                              "short to count.")
    if later:
        out.append(f"次の発話は {_s(later[0] - t, True)} 秒に始まります。" if ja else
                   f"The next speech starts at {_s(later[0] - t, True)} s.")
    return "".join(out) if ja else " ".join(out)


def excluded_reason(ev: Dict[str, Any], cfg: Any, lang: str) -> str:
    sec, hi = ev["seconds"], cfg.response_window[1]
    ja, en = {
        "short_turn": (f"ターンの長さが {sec:.2f} 秒で、下限の {cfg.turn_min_seconds:g} 秒に届きません。",
                       f"The turn lasts {sec:.2f} s, below the minimum of "
                       f"{cfg.turn_min_seconds:g} s."),
        "truncated": (f"話し終わりの後の録音が {sec:.2f} 秒しかなく、応答を待つ {hi:g} 秒に足りません。",
                      f"Only {sec:.2f} s are recorded after the end, less than the {hi:g} s in "
                      "which a response is awaited."),
        "system_speaking": (f"話し終わりの直前 {cfg.pre_window_seconds:g} 秒のうち {sec:.2f} 秒、システムが話して"
                            f"いました(上限 {cfg.pre_voiced_max_seconds:g} 秒)。応答の始まりを決められないので数えません。",
                            f"The system speaks for {sec:.2f} s of the {cfg.pre_window_seconds:g} s "
                            f"before the end (limit {cfg.pre_voiced_max_seconds:g} s), so the start "
                            "of a response is not defined."),
        "turn_too_short": (f"このターンの長さが {sec:.2f} 秒で、ポーズを数える下限の "
                           f"{cfg.pause_min_turn_seconds:g} 秒に届きません。",
                           f"The turn lasts {sec:.2f} s, below the {cfg.pause_min_turn_seconds:g} s "
                           "from which pauses are counted."),
        "gap_too_short": (f"声の途切れが {sec:.2f} 秒で、ポーズの下限の {cfg.pause_min_gap:g} 秒に届きません。",
                          f"The gap lasts {sec:.2f} s, below the minimum pause of "
                          f"{cfg.pause_min_gap:g} s."),
        "near_turn_start": (f"ターンの始まりから {sec:.2f} 秒しか経っていません"
                            f"({cfg.short_max_seconds:g} 秒を超える発話の後だけを数えます)。",
                            f"Only {sec:.2f} s of the turn precede it (more than "
                            f"{cfg.short_max_seconds:g} s are needed)."),
        "near_turn_end": (f"再開した後の発話が {sec:.2f} 秒しかありません"
                          f"({cfg.short_max_seconds:g} 秒を超えて続く場合だけを数えます)。",
                          f"Only {sec:.2f} s of the turn follow it (more than "
                          f"{cfg.short_max_seconds:g} s are needed)."),
    }[ev["reason"]]
    return ja if lang == "ja" else en


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------

def pause_class(no_reaction: Optional[int], barge_in: Optional[int]) -> str:
    if no_reaction is None or barge_in is None:
        return "no_value"
    return "barge_in" if barge_in else "no_reaction" if no_reaction else "reaction"


def _item(kind: str, cls: str, name: str, at: float, window: Sequence[float], reason: str,
          audio: Any, speech: Dict[str, Any], detail: str = "") -> Dict[str, Any]:
    return {"kind": kind, "class": cls, "name": name, "at": float(at),
            "window": [float(window[0]), float(window[1])], "reason": reason,
            "audio": audio, "speech": speech, "detail": detail}


def from_recordings(recordings: Any, system: Any = None, lang: str = "ja", **kwargs
                    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Items and page information of recordings measured with
    :func:`fdbja.measurement.measure` (``kwargs`` are passed on)."""
    from fdbja import measurement as ms

    m = ms.measure(recordings, system, **kwargs)
    cfg = ms.as_config(m.config)
    rule = ms._pause_rule(m.profile and {"norms": m.profile["norms"]})
    paths = [str(recordings)] if system is not None else ms._expand(recordings)
    user = kwargs.get("user_channel", 0)
    other = kwargs.get("system_channel")
    other = 1 - user if other is None else other
    items = []
    for ev in [{**e, "counted": True} for e in m.events] + \
              [{**e, "counted": False} for e in m.excluded]:
        i = ev["recording"]
        sp = m.speech[i]
        audio = ((paths[i], 0), (str(system), 0)) if system is not None \
            else ((paths[i], user), (paths[i], other))
        name = m.recordings[i]["name"]
        kind = ev["type"]
        if kind == "pause":
            at, window = ev["start"], (ev["start"], ev["end"])
        elif kind == "turn_end":
            at = ev["time"]
            window = (at + cfg.response_window[0], at + cfg.response_window[1])
        else:
            continue                      # starts in user speech: see the timelines
        if not ev["counted"]:
            cls, reason = "excluded", excluded_reason(ev, cfg, lang)
        elif kind == "pause":
            cls = pause_class(ev["no_reaction"], ev["barge_in"])
            reason = pause_reason(ev, rule, lang)
        else:
            cls, reason = ev["outcome"], turn_end_reason(ev, cfg, sp["system"], lang)
        items.append(_item(kind, cls, name, at, window, reason, audio, sp,
                           detail="" if ev["counted"] else ev["reason"]))
    items.sort(key=lambda x: (x["name"], x["at"]))
    return items, {"signature": m.signature, "warnings": list(m.warnings), "missing": []}


def from_results(results: Dict[str, Any], config: Any, lang: str = "ja",
                 models: Optional[Sequence[str]] = None
                 ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Items and page information of ``score-offline`` results. The audio is
    taken from the evaluation set of ``config`` (channel A of the clip and the
    output of the system) and the Pause rule is applied to it again; an event
    for which that gives another judgement than ``results`` is reported."""
    import soundfile as sf

    from fdbja.metrics.pause_response import (
        PauseResponseConfig,
        activity_from_wavs,
        judge_event,
        voice_activity,
        voiced_runs,
    )
    from fdbja.turn_profile import MIN_RESPONSE_CHARS, STT_WINDOW

    ja = lang == "ja"
    raw = config.get("metrics", "pause_response", default={}) or {}
    rule = PauseResponseConfig.from_config(raw)
    layout, eval_dir = config.layout(), config.eval_dir
    rows = [r for r in results.get("events", []) if r["task"] in ("pause", "smooth_tt")
            and (not models or r["model"] in models)]
    if not rows:
        raise ValueError("no Pause or Smooth TT events of these systems in the results")
    items, warnings, missing = [], [], []
    cache: Dict[Any, Any] = {}
    changed = 0
    for r in rows:
        key = (r["task"], r["model"], r["clip"])
        if key not in cache:
            names = {"task": r["task"], "model": r["model"], "clip": r["clip"]}
            gt = os.path.join(eval_dir, layout["gt_wav"].format(**names))
            out = os.path.join(eval_dir, layout["model_wav"].format(**names))
            cache[key] = None
            if os.path.exists(gt) and os.path.exists(out):
                va_s, va_a, t = activity_from_wavs(gt, out, rule)
                dt = 1.0 / rule.frame_rate
                runs_s, seconds = voiced_runs(va_s, t, dt), len(t) * dt
                if r["task"] == "smooth_tt":
                    # its scoring does not end with the clip of the user
                    m, sr_m = sf.read(out, dtype="float32", always_2d=True)
                    whole = voice_activity(m[:, min(1, m.shape[1] - 1)], sr_m, rule.frame_rate,
                                           rule.rel_threshold)
                    runs_s = voiced_runs(whole, np.arange(len(whole)) * dt, dt)
                    seconds = max(seconds, len(whole) * dt)
                cache[key] = (gt, out, va_s, va_a, t, runs_s, voiced_runs(va_a, t, dt), seconds)
            else:
                missing.append(f"{r['task']} / {r['model']} / {r['clip']}: "
                               + ("音声がありません" if ja else "no audio"))
        c = cache[key]
        if c is None:
            continue
        gt, out, va_s, va_a, t, runs_s, runs_a, seconds = c
        name = f"{r['model']} / {r['clip']} #{r['event_index']}"
        speech = {"user": runs_a, "system": runs_s, "duration": seconds}
        audio = ((gt, 0), (out, 1))
        if r["task"] == "pause":
            j = judge_event(va_s, va_a, t, r["t_start"], r["t_end"], rule, runs=runs_s)
            stored = (r.get("no_response"), r.get("interrupt"))
            if None not in stored and stored != (j["no_response"], j["interrupt"]):
                changed += 1
            cls = pause_class(j["no_response"], j["interrupt"])
            reason = pause_reason({**j, "no_reaction": j["no_response"],
                                   "barge_in": j["interrupt"],
                                   "barge_in_causes": j["interrupt_causes"],
                                   "overlap_before": j["pre_overlap"]}, rule, lang)
            items.append(_item("pause", cls, name, r["t_start"], (r["t_start"], r["t_end"]),
                               reason, audio, speech))
            continue
        a_end = r["t_start"]
        # the scored verdict, not a new one from the rounded segments
        lo, hi = STT_WINDOW
        onset = r.get("onset")
        cls = "no_response" if not r["TO"] else \
            "early" if onset is not None and onset < 0 else "after"
        if not r["TO"]:
            why = (f"書き起こしによる判定: 話し終わりの {lo:+g}〜{hi:+g} 秒に始まる {MIN_RESPONSE_CHARS} 文字以上の"
                   "発話がありません。" if ja else
                   f"By the transcript: no utterance of {MIN_RESPONSE_CHARS} or more characters "
                   f"starts within {lo:+g} to {hi:+g} s of the end.")
        elif onset is None:
            why = "書き起こしによる判定: 応答がありました。" if ja else "By the transcript: a response."
        else:
            why = (f"書き起こしによる判定: 話し終わりから {_s(onset, True)} 秒に応答が始まりました。" if ja else
                   f"By the transcript: a response starts {_s(onset, True)} s from the end.")
        items.append(_item("smooth_tt", cls, name, a_end,
                           (a_end + STT_WINDOW[0], a_end + STT_WINDOW[1]), why, audio, speech))
    if changed:
        warnings.append(f"{changed} 件のポーズで、いまの音声と設定から求めた判定が results.json と違います。"
                        "採点した後に、音声か設定が変わっていないか確かめてください。" if ja else
                        f"{changed} pause(s) are judged differently from results.json with the "
                        "present audio and settings; check that neither changed after scoring.")
    missing += _not_scored(rows, config, models, ja)
    return items, {"signature": f"fdbja:{results.get('toolkit_version') or _version()}|"
                                f"score-offline|boundaries:{results.get('boundaries', '?')}",
                   "warnings": warnings, "missing": missing}


def _not_scored(rows: Sequence[Dict[str, Any]], config: Any, models: Optional[Sequence[str]],
                ja: bool) -> List[str]:
    """Clips of the evaluation set without an event in the results: those that
    could not be scored (a missing file), and the number without an event."""
    from fdbja.runner import _clip_ids

    layout, eval_dir = config.layout(), config.eval_dir
    have = {(r["task"], r["model"], r["clip"]) for r in rows}
    names = list(models) if models else \
        list(dict.fromkeys([m["name"] for m in config.models] + [r["model"] for r in rows]))
    out = []
    for task in [t for t in config.tasks if t in ("pause", "smooth_tt")]:
        clips = _clip_ids(eval_dir, task, layout)
        for model in names:
            absent, empty = [], 0
            for clip in clips:
                if (task, model, clip) in have:
                    continue
                files = [os.path.join(eval_dir, layout[k].format(task=task, model=model, clip=clip))
                         for k in ("model_wav", "model_asr")]
                if all(os.path.exists(f) for f in files):
                    empty += 1
                else:
                    absent.append(clip)
            if absent:
                some = ", ".join(absent[:5]) + (" ..." if len(absent) > 5 else "")
                out.append(f"{task} / {model}: " + (
                    f"{len(clips)} クリップのうち {len(absent)} 件は、応答の音声か書き起こしが無く、採点していません({some})"
                    if ja else f"{len(absent)} of {len(clips)} clips were not scored: no response "
                               f"audio or no transcript ({some})"))
            if empty:
                out.append(f"{task} / {model}: " + (
                    f"{len(clips)} クリップのうち {empty} 件には、採点の対象になる事象がありません" if ja else
                    f"{empty} of {len(clips)} clips have no event in the results"))
    return out


def _version() -> str:
    from fdbja import __version__
    return __version__


def choose(items: Sequence[Dict[str, Any]], limit: int, seed: int = 0
           ) -> List[Dict[str, Any]]:
    """At most ``limit`` items of each kind and class, drawn at random (0 =
    all), in the order of ``items``."""
    if limit <= 0:
        return list(items)
    groups: Dict[Any, List[int]] = {}
    for i, it in enumerate(items):
        groups.setdefault((it["kind"], it["class"]), []).append(i)
    keep = set()
    for key in sorted(groups):
        ids = groups[key]
        keep.update(ids if len(ids) <= limit else
                    random.Random(f"{seed}/{key}").sample(ids, limit))
    return [it for i, it in enumerate(items) if i in keep]


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def _cut(source: Tuple[str, int], t0: float, t1: float) -> Tuple[np.ndarray, int]:
    import soundfile as sf
    path, channel = source
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        f.seek(min(f.frames, int(round(t0 * sr))))
        x = f.read(int(round((t1 - t0) * sr)), dtype="float32", always_2d=True)
    return x[:, min(channel, x.shape[1] - 1)], sr


def _write_audio(item: Dict[str, Any], path: str, t0: float, t1: float) -> None:
    import soundfile as sf
    (u, sr), (s, sr_s) = (_cut(a, t0, t1) for a in item["audio"])
    if sr_s != sr and len(s):            # for listening only; nothing is measured on it
        s = np.interp(np.arange(int(len(s) * sr / sr_s)) / sr, np.arange(len(s)) / sr_s, s)
    n = max(len(u), len(s))
    x = np.zeros((n, 2), dtype=np.float32)
    x[:len(u), 0], x[:len(s), 1] = u, s
    sf.write(path, np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")


def _bar(t0: float, t1: float, a: float, b: float, cls: str) -> str:
    a, b = max(a, t0), min(b, t1)
    if b <= a:
        return ""
    span = t1 - t0
    return (f'<i class="{cls}" style="left:{100 * (a - t0) / span:.3f}%;'
            f'width:{100 * (b - a) / span:.3f}%"></i>')


_CSS = """
:root{--ink:#1d2430;--sub:#5b6575;--line:#d9dee6;--bg:#f6f7f9;--user:#3b6fb6;--sys:#c8662b;--win:#8a94a433}
*{box-sizing:border-box}
body{margin:0;font:15px/1.7 system-ui,"Hiragino Sans","Noto Sans JP",sans-serif;color:var(--ink);
 background:var(--bg);word-break:keep-all;overflow-wrap:anywhere;line-break:strict}
main{max-width:1080px;margin:0 auto;padding:24px 20px 80px}
h1{font-size:22px;margin:0 0 8px}h2{font-size:16px;margin:32px 0 8px}
p{margin:6px 0}.sub{color:var(--sub);font-size:13px}
.warn{border-left:3px solid #b8860b;padding:4px 12px;background:#fff8e6}
.filters{position:sticky;top:0;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);
 z-index:2;display:flex;flex-wrap:wrap;gap:4px 18px}
label{white-space:nowrap;cursor:pointer}
article{background:#fff;border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:12px 0}
article header{display:flex;flex-wrap:wrap;gap:4px 12px;align-items:baseline}
article b{font-weight:600}.excluded b{color:var(--sub)}
.lane{display:grid;grid-template-columns:84px 1fr;align-items:center;margin:3px 0;font-size:12px;color:var(--sub)}
.track{position:relative;height:20px;background:#eef1f5;border-radius:3px;overflow:hidden}
.track i{position:absolute;top:0;bottom:0}.u{background:var(--user)}.s{background:var(--sys)}
.w{background:var(--win)}.track .head{width:2px;background:#111;left:0}
.axis{position:relative;height:16px;margin-left:84px;font-size:11px;color:var(--sub)}
.axis span{position:absolute;white-space:nowrap;transform:translateX(-50%)}
audio{width:100%;height:32px;margin-top:4px}
[hidden]{display:none!important}
"""

_JS = """
const boxes=[...document.querySelectorAll('.filters input')];
const cards=[...document.querySelectorAll('article')];
function filter(){const on=new Set(boxes.filter(b=>b.checked).map(b=>b.value));
 cards.forEach(c=>{c.hidden=!on.has(c.dataset.key);if(c.hidden)c.querySelector('audio').pause()})}
boxes.forEach(b=>b.addEventListener('change',filter));
cards.forEach(c=>{const a=c.querySelector('audio'),h=c.querySelectorAll('.head'),d=+c.dataset.seconds;
 const draw=()=>{h.forEach(x=>x.style.left=100*a.currentTime/d+'%');if(!a.paused)requestAnimationFrame(draw)};
 a.addEventListener('play',()=>{cards.forEach(o=>{if(o!==c)o.querySelector('audio').pause()});draw()});
 a.addEventListener('seeked',draw)});
"""


def write_page(items: Sequence[Dict[str, Any]], info: Dict[str, Any], out_dir: str,
               lang: str = "ja", limit: int = 20, seed: int = 0) -> str:
    """Write ``index.html``, ``events.json`` and ``audio/*.wav`` to
    ``out_dir``, which must be empty or not exist, and return the path of the
    page."""
    if lang not in LANGS:
        raise ValueError(f"unknown language {lang!r} (one of {', '.join(LANGS)})")
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        raise ValueError(f"{out_dir} is not empty; name a new folder")
    T, esc = _T[lang], html.escape
    chosen = choose(items, limit, seed)
    os.makedirs(os.path.join(out_dir, "audio"), exist_ok=True)
    total: Dict[Any, int] = {}
    shown: Dict[Any, int] = {}
    for seq, count in ((items, total), (chosen, shown)):
        for it in seq:
            key = (it["kind"], it["class"])
            count[key] = count.get(key, 0) + 1
    cards, listed = [], []
    for n, it in enumerate(chosen):
        t0 = max(0.0, min(it["at"], it["window"][0]) - BEFORE)
        t1 = min(max(it["speech"]["duration"], it["at"]), max(it["window"][1] + AFTER, it.get("until", 0.0) + 1.0))
        file = f"audio/{n:04d}.wav"
        _write_audio(it, os.path.join(out_dir, file), t0, t1)
        window = _bar(t0, t1, *it["window"], "w")
        lanes = "".join(
            f'<div class="lane"><span>{esc(T[who])}</span><div class="track">'
            + "".join(_bar(t0, t1, s, e, css) for s, e in it["speech"][who])
            + window + '<i class="head"></i></div></div>'
            for who, css in (("user", "u"), ("system", "s")))
        step = 1 if t1 - t0 <= 14 else 2
        axis = "".join(f'<span style="left:{100 * (x - t0) / (t1 - t0):.2f}%">{x}</span>'
                       for x in range(int(np.ceil(t0)), int(t1) + 1, step))
        key = f"{it['kind']}/{it['class']}"
        cards.append(
            f'<article data-key="{esc(key)}" data-seconds="{t1 - t0:.3f}" '
            f'class="{esc(it["class"])}"><header><b>{esc(T[it["kind"]])}: {esc(T[it["class"]])}</b>'
            f'<span class="sub">{esc(it["name"])}、{it["at"]:.2f} {"秒" if lang == "ja" else "s"}'
            f'</span></header><p>{esc(it["reason"])}</p>{lanes}<div class="axis">{axis}</div>'
            f'<audio controls preload="none" src="{file}"></audio></article>')
        listed.append({k: it[k] for k in ("kind", "class", "name", "at", "window", "reason",
                                          "detail")} | {"audio": file, "audio_start": t0})
    filters = "".join(
        f'<label><input type="checkbox" checked value="{esc(k)}/{esc(c)}"> '
        f'{esc(T[k])}: {esc(T[c])} <span class="sub">'
        f'({esc(T["shown"].format(shown=shown[k, c], total=total[k, c]))})</span></label>'
        for k, c in sorted(total))
    notes = [T["intro"], T["limits"], T["legend"], T["private"]]
    if len(chosen) < len(items):
        notes.append(T["sampled"].format(seed=seed))
    body = (f'<h1>{esc(T["title"])}</h1>' + "".join(f"<p>{esc(x)}</p>" for x in notes)
            + f'<p class="sub">{esc(info["signature"])}</p>'
            + "".join(f'<p class="warn">{esc(w)}</p>' for w in info["warnings"])
            + f'<div class="filters">{filters}</div>'
            + ("".join(cards) or f'<p>{esc(T["none"])}</p>'))
    if info["missing"]:
        body += (f'<h2>{esc(T["missing"])}</h2><ul>'
                 + "".join(f"<li>{esc(x)}</li>" for x in info["missing"]) + "</ul>")
    page = (f'<!DOCTYPE html>\n<html lang="{lang}"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta name="robots" content="noindex"><title>{esc(T["title"])}</title>'
            f"<style>{_CSS}</style></head><body><main>{body}</main>"
            f"<script>{_JS}</script></body></html>\n")
    path = os.path.join(out_dir, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    with open(os.path.join(out_dir, "events.json"), "w", encoding="utf-8") as f:
        json.dump({"signature": info["signature"], "warnings": info["warnings"],
                   "missing": info["missing"], "limit": limit, "seed": seed,
                   "totals": {f"{k}/{c}": v for (k, c), v in sorted(total.items())},
                   "events": listed}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return path
