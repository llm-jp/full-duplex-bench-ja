"""``fdbja self-check``: does ``measure`` return the timing that was put in?

Two-channel recordings are synthesised from a schedule, so the time of every
turn end, response and pause is known. ``measure`` gets the audio only, and its
events are compared with the schedule, in a clean recording and in recordings
degraded up to the limits the README states. Beyond those limits only one thing
is checked: that ``measure`` warns.

What this shows: the installation, the arithmetic of the event rules, and the
error of the detector on a signal whose edges are known. What it does not show:
the error on real speech. The signal is noise with a syllable-like envelope and
abrupt edges; real utterances begin and end softly, and rooms reverberate.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from fdbja.measurement import MeasureConfig, measure, signature

Segment = Tuple[float, float]

#: an event is found when it is measured within this many seconds of its time
MATCH_SECONDS = 0.25
#: a condition inside the supported range passes when all of these hold, and no
#: warning about the recording appears. A frame that holds any voice counts as
#: voice, so speech is measured up to one frame (0.02 s) longer at each edge and a
#: latency comes out about one frame short on abrupt edges. That is expected; the
#: limit on the mean leaves half a frame beyond it.
LIMITS = {
    "wrong_share": 0.02,        # missed, extra or differently classified events
    "mean_error": 0.03,         # |mean| of measured - scheduled latency, seconds
    "p95_error": 0.06,          # 95th percentile of the absolute latency error, seconds
}

#: ``inside``: the limits above apply. Otherwise the warning ``expect`` must appear.
CONDITIONS: Tuple[Dict[str, Any], ...] = (
    {"name": "clean, 16 kHz", "inside": True},
    {"name": "clean, 24 kHz", "inside": True, "sr": 24000},
    {"name": "clean, 48 kHz", "inside": True, "sr": 48000},
    {"name": "noise, SNR 25 dB", "inside": True, "snr_db": 25.0},
    {"name": "leak into the user, -30 dB", "inside": True, "leak_user_db": -30.0},
    {"name": "leak both ways, -40 dB", "inside": True, "leak_user_db": -40.0,
     "leak_system_db": -40.0},
    {"name": "speech at -40 dBFS", "inside": True, "level_db": -40.0},
    {"name": "noise, SNR 15 dB", "inside": False, "snr_db": 15.0, "expect": "noise"},
    {"name": "leak into the user, -15 dB", "inside": False, "leak_user_db": -15.0,
     "expect": "leak"},
)

#: fewest user turns of a recording: every kind of event is then in every schedule
MIN_TURNS = 10

#: settings that move the detector. The others (``turn_min_seconds``, ...) redefine
#: the events themselves, and the schedule is written for their defaults.
DETECTOR_KEYS = ("vad", "min_level_db")


# ---------------------------------------------------------------------------
# The schedule
# ---------------------------------------------------------------------------

def _kinds(rng: np.random.Generator, n: int, shares: Dict[str, float], rest: str
           ) -> List[str]:
    """``n`` labels in random order: at least one of each in ``shares``, then ``rest``."""
    out = [k for k, share in shares.items() for _ in range(max(1, int(round(share * n))))]
    out += [rest] * (n - len(out))
    return [str(k) for k in rng.permutation(out)]


def make_schedule(rng: np.random.Generator, n_turns: int) -> Dict[str, Any]:
    """Speech of the two speakers and the events it holds. Durations stay at
    least 0.1 s away from the constants of the event rules, so that an error of
    the detector is not turned into a different event by a threshold. Every kind
    of event occurs, so ``n_turns`` is at least :data:`MIN_TURNS`."""
    if n_turns < MIN_TURNS:
        raise ValueError(f"a recording needs at least {MIN_TURNS} turns, got {n_turns}")
    ends = _kinds(rng, n_turns, {"no_response": 0.15, "early": 0.15}, "after")
    inside = _kinds(rng, n_turns, {"silent": 0.2, "short": 0.2}, "no_pause")
    user: List[Segment] = []
    system: List[Segment] = []
    turn_ends: List[Dict[str, Any]] = []
    pauses: List[Dict[str, Any]] = []
    t = 1.0
    for outcome, pause in zip(ends, inside):
        if pause != "no_pause":
            a = t + rng.uniform(2.6, 3.4)
            b = a + rng.uniform(0.55, 0.9)
            end = b + rng.uniform(2.6, 3.4)
            user += [(t, a), (b, end)]
            if pause == "short":                    # a short vocalisation in the pause
                s = a + rng.uniform(0.08, 0.12)
                system.append((s, s + rng.uniform(0.25, 0.3)))
            pauses.append({"start": a, "end": b, "outcome": pause})
        else:
            end = t + rng.uniform(2.0, 4.0)
            user.append((t, end))
        if outcome == "no_response":
            latency: Optional[float] = None
            last = end + 2.2                        # past the response window
        else:
            latency = float(rng.uniform(-0.35, -0.1) if outcome == "early"
                            else rng.uniform(0.1, 1.8))
            s = end + latency
            e = s + rng.uniform(1.7, 3.0)
            system.append((s, e))
            last = e
        turn_ends.append({"time": end, "latency": latency, "outcome": outcome})
        t = last + rng.uniform(1.3, 2.0)
    return {"user": user, "system": system, "turn_ends": turn_ends, "pauses": pauses,
            "seconds": t + 2.5}


def _voice(segments: Sequence[Segment], seconds: float, sr: int,
           rng: np.random.Generator) -> np.ndarray:
    """Low-passed noise with a syllable-like envelope (about 4 to 6 per second)
    on ``segments``, zero elsewhere; RMS 1 over the segments."""
    x = np.zeros(int(round(seconds * sr)))
    taps = np.ones(max(1, sr // 2000))
    for a, b in segments:
        i, j = int(round(a * sr)), int(round(b * sr))
        n = j - i
        carrier = np.convolve(rng.standard_normal(n + len(taps)), taps, mode="valid")[:n]
        rate, phase = rng.uniform(4.0, 6.0), rng.uniform(0, 2 * np.pi)
        x[i:j] = carrier * (0.65 + 0.35 * np.sin(2 * np.pi * rate * np.arange(n) / sr + phase))
    on = x != 0
    return x / np.sqrt(np.mean(x[on] ** 2)) if on.any() else x


def synthesise(schedule: Dict[str, Any], rng: np.random.Generator, *, sr: int = 16000,
               level_db: float = -26.0, snr_db: float = 50.0,
               leak_user_db: Optional[float] = None,
               leak_system_db: Optional[float] = None) -> np.ndarray:
    """(samples, 2) audio of a schedule: user, system. A leak is the other
    channel's voice 0.05 s later."""
    seconds = schedule["seconds"]
    gain = 10.0 ** (level_db / 20.0)
    voice = [gain * _voice(schedule[who], seconds, sr, rng) for who in ("user", "system")]
    out = [v.copy() for v in voice]
    lag = int(round(0.05 * sr))
    for ch, leak in ((0, leak_user_db), (1, leak_system_db)):
        if leak is not None:
            out[ch][lag:] += 10.0 ** (leak / 20.0) * voice[1 - ch][:-lag]
    noise = gain * 10.0 ** (-snr_db / 20.0)
    return np.stack([v + noise * rng.standard_normal(len(v)) for v in out],
                    axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def _match(truth: Sequence[Dict[str, Any]], found: Sequence[Dict[str, Any]], key: str
           ) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any]]], int, int]:
    """Pairs nearest in time within :data:`MATCH_SECONDS`, missed, extra."""
    left = list(found)
    pairs = []
    for t in truth:
        near = min(left, key=lambda f: abs(f[key] - t[key]), default=None)
        if near is not None and abs(near[key] - t[key]) <= MATCH_SECONDS:
            pairs.append((t, near))
            left.remove(near)
    return pairs, len(truth) - len(pairs), len(left)


def _r(x: float) -> float:
    return round(float(x), 4)


def compare(schedules: Sequence[Dict[str, Any]], events: Sequence[Sequence[Dict[str, Any]]]
            ) -> Dict[str, Any]:
    """Scheduled events against the events ``measure`` returned, pooled."""
    out: Dict[str, Any] = {}
    errors: List[float] = []
    true, measured = [], []
    wrong = total = 0
    for name, key, kind in (("turn_ends", "time", "turn_end"), ("pauses", "start", "pause")):
        c = {"scheduled": 0, "missed": 0, "extra": 0, "other_outcome": 0}
        for sch, evs in zip(schedules, events):
            pairs, missed, extra = _match(sch[name], [e for e in evs if e["type"] == kind], key)
            c["scheduled"] += len(sch[name])
            c["missed"] += missed
            c["extra"] += extra
            for t, f in pairs:
                if t["outcome"] != f["outcome"]:
                    c["other_outcome"] += 1
                if t.get("latency") is not None and f.get("latency") is not None:
                    errors.append(f["latency"] - t["latency"])
                    true.append(t["latency"])
                    measured.append(f["latency"])
        wrong += c["missed"] + c["extra"] + c["other_outcome"]
        total += c["scheduled"]
        out[name] = c
    out["wrong_share"] = _r(wrong / total) if total else None
    if errors:
        err = np.array(errors)
        out["latency"] = {
            "n": len(err), "mean_error": _r(err.mean()),
            "p95_error": _r(np.percentile(np.abs(err), 95)),
            "max_error": _r(np.abs(err).max()),
            "median_scheduled": _r(np.median(true)), "median_measured": _r(np.median(measured)),
        }
    else:
        out["latency"] = None
    return out


def _failures(c: Dict[str, Any]) -> List[str]:
    out = []
    if c["wrong_share"] is None or c["wrong_share"] > LIMITS["wrong_share"]:
        out.append("wrong_share")
    lat = c["latency"]
    if lat is None or abs(lat["mean_error"]) > LIMITS["mean_error"]:
        out.append("mean_error")
    if lat is None or lat["p95_error"] > LIMITS["p95_error"]:
        out.append("p95_error")
    return out


def self_check(config: Any = None, *, recordings: int = 4, turns: int = 40,
               seed: int = 0) -> Dict[str, Any]:
    """Run every condition. ``config`` takes detector settings only
    (:data:`DETECTOR_KEYS`). The same schedules are used in every condition."""
    given = dict(config or {})
    other = sorted(set(given) - set(DETECTOR_KEYS))
    if other:
        raise ValueError(f"self-check takes detector settings only (vad.*, min_level_db), got "
                         f"{other}: these redefine the events, and the schedule is written for "
                         f"their defaults")
    if recordings < 1:
        raise ValueError("at least one recording is needed")
    cfg = MeasureConfig.from_dict(given)
    schedules = [make_schedule(np.random.default_rng([seed, i]), turns)
                 for i in range(recordings)]
    rows = []
    for k, cond in enumerate(CONDITIONS):
        sr = cond.get("sr", 16000)
        kw = {a: cond[a] for a in ("snr_db", "leak_user_db", "leak_system_db", "level_db")
              if a in cond}
        events, kinds = [], []
        for i, sch in enumerate(schedules):
            x = synthesise(sch, np.random.default_rng([seed, i, k + 1]), sr=sr, **kw)
            m = measure(x, sample_rate=sr, config=cfg)
            events.append(m.events)
            kinds.append({f.split(":")[0] for f in m.recordings[0]["quality"]["flags"]})
        row: Dict[str, Any] = {"condition": cond["name"], "inside": cond["inside"],
                               **compare(schedules, events)}
        row["recordings_with_flag"] = {f: sum(f in s for s in kinds)
                                       for f in sorted(set().union(*kinds))}
        if cond["inside"]:
            row["failed"] = _failures(row)
            if row["recordings_with_flag"]:
                row["failed"].append("unexpected_warning")
        else:
            missing = recordings - row["recordings_with_flag"].get(cond["expect"], 0)
            row["expected_flag"] = cond["expect"]
            row["failed"] = ["no_warning"] if missing else []
        rows.append(row)
    return {"passed": not any(r["failed"] for r in rows), "limits": dict(LIMITS),
            "recordings": recordings, "turns": turns, "seed": seed,
            "signature": signature(cfg), "conditions": rows}


def format_report(result: Dict[str, Any]) -> str:
    lim = result["limits"]
    lines = [
        "self-check of `measure` on synthesised recordings with a known schedule",
        f"({result['recordings']} recordings of {result['turns']} user turns, "
        f"seed {result['seed']})", "",
        f"{'condition':<28}{'turn ends':>12}{'pauses':>12}{'wrong':>8}"
        f"{'mean err':>10}{'p95 err':>9}  result",
    ]
    for r in result["conditions"]:
        lat = r["latency"]

        def found(c: Dict[str, int]) -> str:
            return f"{c['scheduled'] - c['missed']}/{c['scheduled']}+{c['extra']}"

        if r["inside"]:
            verdict = "ok" if not r["failed"] else "FAILED: " + ", ".join(r["failed"])
        else:
            verdict = ("outside the range, warned" if not r["failed"] else
                       f"FAILED: outside the range, no '{r['expected_flag']}' warning")
        err = (f"{lat['mean_error']:>+10.3f}{lat['p95_error']:>9.3f}" if lat
               else f"{'-':>10}{'-':>9}")
        lines.append(f"{r['condition']:<28}{found(r['turn_ends']):>12}{found(r['pauses']):>12}"
                     f"{100 * (r['wrong_share'] or 0):>7.1f}%{err}  {verdict}")
    lines += [
        "",
        "turn ends, pauses: found/scheduled+extra. wrong: missed, extra or differently "
        "classified events.",
        "err: measured minus scheduled response latency, in seconds. About -0.02 is expected: "
        "a frame (0.02 s) that",
        "holds any voice counts as voice, so a silence between abrupt edges comes out one "
        "frame short.",
        f"limits inside the supported range: wrong <= {100 * lim['wrong_share']:g} %, "
        f"|mean err| <= {lim['mean_error']:g} s, p95 err <= {lim['p95_error']:g} s.",
        "This checks the installation, the event rules and the detector on a synthetic signal "
        "with known edges.",
        "It does not show the error on real speech, whose edges are soft, or in a "
        "reverberant room.",
        "",
        "PASSED" if result["passed"] else "FAILED",
        f"signature: {result['signature']}",
    ]
    return "\n".join(lines)
