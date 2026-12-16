"""Pause response: penalise both not reacting and interrupting in a pause.

``metrics.pause_response``. For each Pause event (A's intra-turn gap
``[g_s, g_e]``), from the voice activity of the system response:

  * no response = 1 when no voiced run has at least ``min_response_seconds``
    of its length inside the gap;
  * interrupt = 1 when a voiced run starts inside the gap and lasts at least
    ``persist_after_resume_seconds`` past A's resumption ``g_e``, or when the
    system and A are voiced together for more than ``pre_overlap_max_seconds``
    in the ``pre_window_seconds`` before the gap;
  * pause response = no response + interrupt (0-2, lower is better). The
    system value is the mean over events.

Voice activity is the frame-energy detector of ``metrics/turnnat.py`` (50 ms
frames at 20 Hz, threshold 5 % of the channel's 99.5th-percentile frame
energy): speaker A from channel 0 of the GT clip, the system from channel 1 of
``combined.wav``. The definition and thresholds are the ones fixed before the
human-judgement study (2026-11): in that study the recorded human B rarely
spoke in these pauses, yet listeners preferred the systems that reacted
briefly, so the metric counts the reaction itself instead of the distance to
the human reference. Energy-based: backchannels, breaths and noise are not
told apart.

For reports only (the metric does not use it), :func:`reaction_characters`
counts the transcript characters of the reaction and how many are left after
removing backchannel words, so that ``analyze-profile`` can say how many of
the brief reactions were backchannel words. This part depends on the ASR and
on its character times, and was not part of the human-judgement study.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from fdbja.metrics.turnnat import voice_activity

TOL = 1e-9


@dataclass(frozen=True)
class PauseResponseConfig:
    min_response_seconds: float = 0.2          # no response: no in-gap voiced part this long
    persist_after_resume_seconds: float = 0.5  # interrupt: run started in the gap lasts this past g_e
    pre_window_seconds: float = 2.0            # interrupt: window before the gap ...
    pre_overlap_max_seconds: float = 0.5       # ... in which overlap with A must not exceed this
    frame_rate: int = 20
    rel_threshold: float = 0.05
    # reports only: characters starting within this margin of the reaction count as its text
    reaction_text_margin_seconds: float = 0.2

    @classmethod
    def from_config(cls, cfg: Optional[Dict[str, Any]]) -> "PauseResponseConfig":
        """From ``metrics.pause_response`` (``enabled`` is ignored here)."""
        cfg = {k: v for k, v in dict(cfg or {}).items() if k != "enabled"}
        names = {f.name for f in fields(cls)}
        unknown = set(cfg) - names
        if unknown:
            raise ValueError(f"unknown metrics.pause_response keys: {sorted(unknown)} "
                             f"(allowed: {sorted(names)})")
        return cls(**cfg)


DEFAULT_PAUSE_RESPONSE = PauseResponseConfig()


def voiced_runs(va: np.ndarray, times: np.ndarray, dt: float
                ) -> List[Tuple[float, float]]:
    """``(start, end)`` of each voiced run; ``times`` are frame starts and a
    run ends one frame after its last voiced frame."""
    va = np.asarray(va, dtype=bool)
    out: List[Tuple[float, float]] = []
    i, n = 0, len(va)
    while i < n:
        if va[i]:
            j = i
            while j < n and va[j]:
                j += 1
            out.append((float(times[i]), float(times[j - 1]) + dt))
            i = j
        else:
            i += 1
    return out


def judge_event(va_sys: Sequence[bool], va_a: Sequence[bool], times: Sequence[float],
                gap_start: float, gap_end: float,
                cfg: PauseResponseConfig = DEFAULT_PAUSE_RESPONSE,
                runs: Optional[Sequence[Tuple[float, float]]] = None) -> Dict[str, Any]:
    """No response / interrupt of one Pause event from frame-level voice
    activity of the system (``va_sys``) and speaker A (``va_a``) on the frame
    grid ``times`` (frame starts, spacing ``1 / cfg.frame_rate``).

    ``runs``: ``voiced_runs(va_sys, times, 1 / cfg.frame_rate)`` computed by the
    caller, to judge many events of one recording without finding the runs
    again for each of them."""
    dt = 1.0 / cfg.frame_rate
    vs = np.asarray(va_sys, dtype=bool)
    va = np.asarray(va_a, dtype=bool)
    t = np.asarray(times, dtype=np.float64)
    if runs is None:
        runs = voiced_runs(vs, t, dt)
    in_gap = [max(0.0, min(e, gap_end) - max(s, gap_start)) for s, e in runs]
    responded = any(x >= cfg.min_response_seconds - TOL for x in in_gap)
    persists = any(gap_start <= s <= gap_end
                   and e >= gap_end + cfg.persist_after_resume_seconds - TOL
                   for s, e in runs)
    pre = (t >= gap_start - cfg.pre_window_seconds) & (t < gap_start)
    pre_overlap = round(float((va & vs)[pre].sum()) * dt, 9)
    no_response = 0 if responded else 1
    causes = []
    if persists:
        causes.append("continued_after_resume")
    if pre_overlap > cfg.pre_overlap_max_seconds:
        causes.append("overlap_before_pause")
    interrupt = 1 if causes else 0
    reaction = [(s, e) for (s, e), x in zip(runs, in_gap)
                if x >= cfg.min_response_seconds - TOL]
    return {"no_response": no_response, "interrupt": interrupt,
            "pause_response": no_response + interrupt,
            "pre_overlap": round(pre_overlap, 3),
            # the voiced runs that count as the reaction (>= min_response_seconds in the gap)
            "reaction_runs": [[round(s, 3), round(e, 3)] for s, e in reaction],
            # why the event counts as a barge-in (both can hold; empty without one)
            "interrupt_causes": causes,
            **reaction_detail(reaction, gap_start, gap_end)}


def reaction_detail(runs: Sequence[Sequence[float]], gap_start: float, gap_end: float
                    ) -> Dict[str, Any]:
    """What the reaction to a pause looked like, for reports (not scored).

    ``reaction_from_before``: the system was already speaking when the pause
    began (1) or started in it (0). ``reaction_seconds``: length of the longest
    run. ``reaction_after_resume``: how long the speech went on after A resumed.
    All ``None`` without a reaction. A reaction that is not a barge-in by the
    rule can have started before the pause and can be long: the rule looks at
    runs that start in the pause."""
    if not runs:
        return {"reaction_from_before": None, "reaction_seconds": None,
                "reaction_after_resume": None}
    return {"reaction_from_before": int(any(s < gap_start - TOL for s, _ in runs)),
            "reaction_seconds": round(max(e - s for s, e in runs), 3),
            "reaction_after_resume": round(max(0.0, max(e for _, e in runs) - gap_end), 3)}


def reaction_characters(chars: Sequence[Dict[str, Any]],
                        runs: Sequence[Sequence[float]],
                        margin: float = DEFAULT_PAUSE_RESPONSE.reaction_text_margin_seconds
                        ) -> Tuple[int, int]:
    """``(characters, characters left after removing laughter and backchannel
    words)`` of the transcript characters that start within ``margin`` seconds
    of one of the reaction ``runs`` (``judge_event(...)["reaction_runs"]``).

    ``chars``: the character-level transcript of the response (``word`` /
    ``start``). The start time is used because forced alignment
    tends to stretch the end of the last character into the following silence.
    ``(0, 0)`` = the reaction has no transcribed characters (a breath, noise,
    or speech the ASR missed). Words with the long-vowel mark are matched with
    the mark in place."""
    from fdbja.data.event_detection import backchannel_residual

    text = "".join(
        str(c.get("word", "")) for c in chars
        if any(s - margin - TOL <= float(c["start"]) <= e + margin + TOL for s, e in runs))
    return backchannel_residual(text, match_long_vowel=True)


def activity_from_wavs(gt_wav: str, model_wav: str,
                       cfg: PauseResponseConfig = DEFAULT_PAUSE_RESPONSE
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(va_sys, va_a, times)``: A from channel 0 of the GT clip, the system
    from channel 1 of ``combined.wav`` (padded with silence / cut to A's
    length)."""
    import soundfile as sf

    g, sr_g = sf.read(gt_wav, dtype="float32", always_2d=True)
    m, sr_m = sf.read(model_wav, dtype="float32", always_2d=True)
    va_a = voice_activity(g[:, 0], sr_g, cfg.frame_rate, cfg.rel_threshold)
    va_s0 = voice_activity(m[:, min(1, m.shape[1] - 1)], sr_m, cfg.frame_rate,
                           cfg.rel_threshold)
    va_s = np.zeros(len(va_a), dtype=bool)
    k = min(len(va_a), len(va_s0))
    va_s[:k] = va_s0[:k]
    times = np.arange(len(va_a)) / cfg.frame_rate
    return va_s, va_a, times


def judge_events(gt_wav: str, model_wav: str, events: Sequence[Dict[str, Any]],
                 cfg: PauseResponseConfig = DEFAULT_PAUSE_RESPONSE
                 ) -> List[Dict[str, Any]]:
    """:func:`judge_event` for every Pause event of one clip."""
    va_s, va_a, times = activity_from_wavs(gt_wav, model_wav, cfg)
    return [judge_event(va_s, va_a, times, ev["start"], ev["end"], cfg) for ev in events]
