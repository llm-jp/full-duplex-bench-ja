"""Comparison of systems over repeated acquisitions (``fdbja compare-runs``).

A system does not answer the same clip the same way twice: sampling,
streaming and the load of the server all move the response. One acquisition
therefore gives one draw of each value, and a ranking read from it can change
on the next acquisition. This module takes the ``results.json`` of several
acquisitions of the same clips (one file per acquisition, each written by
``score-offline``) and reports, for one event-level value:

* the value of each system: the mean over acquisitions of the event mean, the
  value of each acquisition, and an interval;
* the difference of every pair of systems, with an interval that holds for
  all pairs at once (Bonferroni), and one of three statements:

  - ``different``: the interval excludes 0 (it can still lie inside the
    margin: a difference that is there and is smaller than the margin);
  - ``equivalent``: the interval includes 0 and lies inside
    ``-margin .. +margin``;
  - ``undetermined``: neither. More acquisitions or clips are needed; this
    is not evidence of no difference.

Two sources of variation enter the interval: which clips are in the set, and
which acquisition was drawn.

1. ``clip``: percentile bootstrap over clips. The events of a clip are drawn
   together, and the same clips are drawn for every system and acquisition,
   so the comparison of two systems is paired by clip. This interval treats
   the acquisitions at hand as given.
2. ``acquisition_and_clip``: acquisitions and clips as crossed random effects.
   The variance of the mean is estimated from the mean squares of the
   acquisition x clip table, in two parts: the one that the acquisitions
   estimate (K - 1 degrees of freedom) and the one that the clips estimate
   (C - 1). Each part is multiplied by the Student's t quantile of its own
   degrees of freedom. A mean square below the residual one (a component
   estimated below 0) is replaced by the residual one. With two or three
   acquisitions the interval is therefore wide whatever these acquisitions
   show: so few say little about how much acquisitions vary. One t quantile
   with Satterthwaite's degrees of freedom is not used: with few acquisitions
   these follow the data, and the interval is too narrow whenever the
   acquisitions at hand happen to agree. It needs two or more acquisitions
   with the same events in each.

The reported interval is the wider of the two. With one acquisition only (1)
is available and the output says so. With two or more acquisitions whose
events differ, (2) cannot be built: the clip interval is reported and no
statement is made. Resampling acquisitions and clips
independently in one bootstrap is not used: it overstates the residual
component by a factor of 3 (Owen 2007, "The pigeonhole bootstrap").

``margin`` is a choice of the user, not a property of the data: decide it
before looking at the results.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import warnings as _warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from fdbja.summary import stream_seed

DIFFERENT, EQUIVALENT, UNDETERMINED = "different", "equivalent", "undetermined"
DEFAULT_TASK, DEFAULT_VALUE = "pause", "pause_response"
FEW_CLIPS = 30
FEW_TAIL_DRAWS = 10             # bootstrap replicates wanted beyond each limit of an interval
PROJECT = (3, 5, 8, 12, 20)     # numbers of acquisitions for the projected half-widths
NOTE = ("mean over acquisitions of the event mean; the interval is the wider of the clip "
        "bootstrap and the acquisition x clip variance components; pair intervals hold "
        "for all pairs at once")


Interval = Tuple[float, float]


#: scoring conditions of ``results.json`` that the acquisitions have to share
SCORING_KEYS = ("toolkit_version", "boundaries", "system_activity", "smooth_tt_roles",
                "timeline_by_model", "asr", "asr_by_model", "vap_checkpoint",
                "vapd_boundary_settings", "alpha_calibration", "pause_response_settings")
#: conditions kept per ``<task>/<system>``
PER_SYSTEM_KEYS = ("timeline_by_model", "asr_by_model")
#: per-event values decided on the audio alone (``metrics/pause_response.py``) ...
AUDIO_ONLY_VALUES = ("pause_response", "no_response", "interrupt")
#: ... and the conditions that these values do not use
NOT_USED_BY_AUDIO_ONLY = ("asr", "asr_by_model", "vap_checkpoint", "vapd_boundary_settings",
                          "alpha_calibration")


def scoring_conditions(results: Sequence[Dict[str, Any]], task: Optional[str] = None,
                       value: Optional[str] = None, models: Optional[Sequence[str]] = None,
                       ) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """The scoring conditions that every acquisition was scored under, the names
    of those that differ between acquisitions, and the names of those that
    differ but that the compared value does not use.

    With ``task`` (and ``models``), the per-system conditions (the timeline
    rule ``timeline_by_model`` and the transcription backends
    ``asr_by_model``, keys ``<task>/<system>``) are compared for the compared
    task and systems only, and the one-line summary ``asr`` is left to
    ``asr_by_model`` when every acquisition has it. With a ``value`` decided
    on the audio alone, the transcription and VAP conditions go to the third
    list. The timeline rule decides where the response lies, so it is never
    in the third list."""
    per_system = all(isinstance(r.get("asr_by_model"), dict) for r in results)

    def view(r: Dict[str, Any], key: str) -> Any:
        v = r.get(key)
        if key in PER_SYSTEM_KEYS and isinstance(v, dict) and task is not None:
            v = {k: b for k, b in v.items()
                 if str(k).startswith(task + "/")
                 and (models is None or str(k)[len(task) + 1:] in models)}
            return v or None
        return v

    shared: Dict[str, Any] = {}
    differing: List[str] = []
    not_used: List[str] = []
    for key in SCORING_KEYS:
        values = [view(r, key) for r in results]
        if all(v == values[0] for v in values[1:]):
            if values[0] is not None:
                shared[key] = values[0]
        elif value in AUDIO_ONLY_VALUES and key in NOT_USED_BY_AUDIO_ONLY:
            not_used.append(key)
        elif key == "asr" and per_system and task is not None:
            continue                     # asr_by_model says which systems are concerned
        else:
            differing.append(key)
    return shared, differing, not_used


def _r(x: Optional[float]) -> Optional[float]:
    """Six significant digits for the output; ``None`` for a missing or
    non-finite number. Nothing is decided on a rounded number."""
    if x is None or not math.isfinite(float(x)):
        return None
    return float(f"{float(x):.6g}")


def _out(interval: Optional[Interval]) -> Optional[List[Optional[float]]]:
    return None if interval is None else [_r(interval[0]), _r(interval[1])]


# ---------------------------------------------------------------------------
# Student's t (the base dependencies have no t table). Few acquisitions and many
# pairs put the quantile far in the tail (1 degree of freedom at 99.6 % is 76),
# so the distribution function is computed exactly, not by quadrature.
# ---------------------------------------------------------------------------

def _beta_cf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        for aa in (m * (b - m) * x / ((qam + 2 * m) * (a + 2 * m)),
                   -(a + m) * (qab + m) * x / ((a + 2 * m) * (qap + 2 * m))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            step = d * c
            h *= step
        if abs(step - 1.0) < 1e-14:
            break
    return h


def _beta_inc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
          + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln) * _beta_cf(a, b, x) / a
    return 1.0 - math.exp(ln) * _beta_cf(b, a, 1.0 - x) / b


def t_quantile(df: float, p: float) -> float:
    """The ``p`` quantile (0.5 < p < 1) of Student's t; ``df`` need not be an
    integer (Satterthwaite)."""
    if not 0.5 < p < 1.0 or df <= 0:
        raise ValueError("t_quantile needs 0.5 < p < 1 and df > 0")

    def upper(t: float) -> float:          # P(T > t)
        return 0.5 * _beta_inc(df / 2.0, 0.5, df / (df + t * t))

    lo, hi = 0.0, 1.0
    while upper(hi) > 1.0 - p and hi < 1e12:
        hi *= 2.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if upper(mid) > 1.0 - p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


# ---------------------------------------------------------------------------
# The acquisition x clip table of one system
# ---------------------------------------------------------------------------

def _event_identity(e: Dict[str, Any]) -> Optional[Tuple]:
    """What makes two rows the same event of a clip: its number and its place in
    the clip (``None`` when the row does not say)."""
    if e.get("event_index") is None:
        return None
    return (str(e["event_index"]),
            *(None if e.get(k) is None else round(float(e[k]), 3) for k in ("t_start", "t_end")))


def _same(sets: Sequence[Optional[set]]) -> bool:
    """Whether the event sets that are known are the same."""
    known = [s for s in sets if s is not None]
    return all(s == known[0] for s in known[1:])


def _event_tables(results: Sequence[Dict[str, Any]], task: str, value: str,
                  models: Optional[Sequence[str]], common_clips: bool,
                  ) -> Tuple[List[str], List[str], Dict[str, Tuple[np.ndarray, np.ndarray]],
                             Dict[str, Any]]:
    if models and len(set(models)) != len(models):
        twice = sorted({m for m in models if list(models).count(m) > 1})
        raise ValueError("a system is named more than once: " + ", ".join(twice))
    per_run: List[Dict[str, Dict[str, List[float]]]] = []
    # which events each clip has, per acquisition and system: with a value, and all
    valued: List[Dict[Tuple[str, str], set]] = []
    scored: List[Dict[Tuple[str, str], set]] = []
    without_value: List[Tuple[int, str, str]] = []      # acquisition, system, clip
    not_finite = repeated = 0
    for k, res in enumerate(results):
        events = res.get("events") if isinstance(res, dict) else None
        if not isinstance(events, list):
            raise ValueError(f"acquisition {k + 1} is not a results.json of score-offline "
                             "(no list of events)")
        cells: Dict[str, Dict[str, List[float]]] = {}
        seen_events = set()
        valued.append({})
        scored.append({})
        for e in events:
            if not isinstance(e, dict) or e.get("task") != task:
                continue
            where, which = (str(e.get("model")), str(e.get("clip"))), _event_identity(e)
            if which is not None:
                scored[k].setdefault(where, set()).add(which)
            if e.get(value) is None:
                without_value.append((k, *where))
                continue
            if e.get("model") is None or e.get("clip") is None:
                raise ValueError(f"acquisition {k + 1}: an event of {task!r} has no model "
                                 "or no clip")
            if isinstance(e[value], (bool, np.bool_)) or not isinstance(
                    e[value], (int, float, np.integer, np.floating)):
                raise ValueError(f"acquisition {k + 1}: {value!r} is not a number "
                                 f"({e[value]!r})")
            x = float(e[value])
            if not math.isfinite(x):
                not_finite += 1
                continue
            if e.get("event_index") is not None:
                key = (str(e["model"]), str(e["clip"]), str(e["event_index"]))
                repeated += key in seen_events
                seen_events.add(key)
            cell = cells.setdefault(str(e["model"]), {}).setdefault(str(e["clip"]), [0.0, 0])
            cell[0] += x
            cell[1] += 1
            if which is not None:
                valued[k].setdefault(where, set()).add(which)
        per_run.append(cells)
    seen = sorted(set().union(*[set(c) for c in per_run])) if per_run else []
    names = list(models) if models else seen
    for k, cells in enumerate(per_run):
        missing = [m for m in names if m not in cells]
        if missing:
            raise ValueError(f"acquisition {k + 1} has no {task!r} events with {value!r} "
                             f"for: {', '.join(missing)}")
    if not names:
        raise ValueError(f"no {task!r} events with the value {value!r}")
    clips = sorted(set().union(*[set(cells[m]) for cells in per_run for m in names]))
    dropped = 0
    if common_clips:
        every = [c for c in clips
                 if all(c in cells[m] for cells in per_run for m in names)
                 and all(len({cells[m][c][1] for cells in per_run}) == 1 for m in names)
                 and all(_same([v.get((m, c)) for v in found for m in names])
                         for found in (valued, scored))]
        dropped, clips = len(clips) - len(every), every
        if not clips:
            raise ValueError("no clip has the same events for every system in every "
                             "acquisition")
    index = {c: i for i, c in enumerate(clips)}
    no_value: Dict[str, List[int]] = {}
    for k, m, c in without_value:
        if not common_clips or c in index:      # of the clips the values are from
            no_value.setdefault(m, [0] * len(results))[k] += 1
    # clips that both systems of a pair have, with other events in one of them
    other_events = {}
    for a, b in itertools.combinations(names, 2):
        bad = [c for c in clips
               if not _same([v.get((m, c)) for v in scored for m in (a, b)])]
        if bad:
            other_events[a, b] = len(bad)
    tables = {}
    for m in names:
        s = np.zeros((len(per_run), len(clips)))
        n = np.zeros((len(per_run), len(clips)))
        for k, cells in enumerate(per_run):
            for c, (tot, cnt) in cells[m].items():
                if c in index:
                    s[k, index[c]], n[k, index[c]] = tot, cnt
        tables[m] = (s, n)
    return names, clips, tables, {"not_finite": not_finite, "clips_dropped": dropped,
                                  "repeated": repeated, "other_events": other_events,
                                  "without_value": no_value}


def event_tables(results: Sequence[Dict[str, Any]], task: str = DEFAULT_TASK,
                 value: str = DEFAULT_VALUE, models: Optional[Sequence[str]] = None,
                 common_clips: bool = False,
                 ) -> Tuple[List[str], List[str], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """``(models, clips, {model: (S, N)})`` from the ``results.json`` contents of
    each acquisition. ``S[k, c]`` is the sum of ``value`` over the events of clip
    ``c`` in acquisition ``k`` and ``N[k, c]`` their number (events whose value is
    missing or not finite are left out). With ``common_clips`` only the clips
    for which every system has the same events (number and place in the clip) in
    every acquisition are kept."""
    return _event_tables(results, task, value, models, common_clips)[:3]


def _run_values(w: np.ndarray, s: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Event mean of each acquisition under the clip weights ``w`` (b x clips)."""
    den = w @ n.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (w @ s.T) / den, np.nan)


def _linearized(s: np.ndarray, n: np.ndarray) -> Optional[np.ndarray]:
    """Per-clip values whose grand mean has (to first order) the variance of the
    system value; ``None`` unless every acquisition has the same events."""
    if s.shape[0] < 2 or s.shape[1] < 2 or not np.all(n == n[0:1]) or n[0].sum() == 0:
        return None
    r = s.sum() / (s.shape[0] * n[0].sum())
    return (s - r * n[0][None, :]) / n[0].mean()


def _without_rounding(z: np.ndarray, scale: float) -> np.ndarray:
    """``z`` with the entries that are rounding error next to ``scale`` set to 0
    (the difference of two systems that differ by a constant is not exactly
    constant in floating point)."""
    return np.where(np.abs(z) <= 1e-12 * scale, 0.0, z)


# ---------------------------------------------------------------------------
# Intervals
# ---------------------------------------------------------------------------

def _parts(ms_run: float, ms_clip: float, ms_res: float) -> Tuple[float, float]:
    """``(a, b)``: ``(a + b) / (k c)`` is the variance of the grand mean. ``a`` is
    estimated by the acquisitions (their mean square) and ``b`` by the clips (their
    mean square minus the residual one). A mean square below the residual one (a
    component estimated below 0) is replaced by the residual one."""
    return max(ms_run, ms_res), max(ms_clip, ms_res) - ms_res


def _half(a: float, b: float, k: int, c: int, alpha: float) -> float:
    """Half-width of the interval of the grand mean: each part of the variance
    with the t quantile of its own degrees of freedom. One quantile with
    Satterthwaite's degrees of freedom covers too rarely with few acquisitions
    (docs/design/compare_runs_coverage.txt)."""
    p = 1 - alpha / 2
    return math.sqrt((t_quantile(k - 1, p) ** 2 * a + t_quantile(c - 1, p) ** 2 * b) / (k * c))


def variance_components(z: np.ndarray) -> Dict[str, Any]:
    """Variance of the grand mean of ``z`` (acquisitions x clips), both taken as
    random, from the mean squares of the table. A component estimated below 0 is
    reported as 0. ``var_mean`` is the sum of ``acquisition_part`` and
    ``clip_part`` (see ``_parts``); it is ``None`` when every cell has the same
    value."""
    k, c = z.shape
    g = z.mean()
    rm, cm = z.mean(axis=1), z.mean(axis=0)
    ms_run = c * float(((rm - g) ** 2).sum()) / (k - 1)
    ms_clip = k * float(((cm - g) ** 2).sum()) / (c - 1)
    ms_res = float(((z - rm[:, None] - cm[None, :] + g) ** 2).sum()) / ((k - 1) * (c - 1))
    tiny = 1e-12 * max(ms_run, ms_clip, ms_res)     # below this a component is rounding
    if ms_run - ms_res <= tiny:
        ms_run = min(ms_run, ms_res)
    if ms_clip - ms_res <= tiny:
        ms_clip = min(ms_clip, ms_res)
    pa, pb = _parts(ms_run, ms_clip, ms_res)
    out = {"acquisition_sd": math.sqrt(max(ms_run - ms_res, 0.0) / c),
           "clip_sd": math.sqrt(max(ms_clip - ms_res, 0.0) / k),
           "residual_sd": math.sqrt(ms_res), "var_mean": None,
           "acquisition_part": pa / (k * c), "clip_part": pb / (k * c)}
    if pa + pb > 0:
        out["var_mean"] = (pa + pb) / (k * c)
    return out


def projected_half_widths(z: np.ndarray, alpha: float, acquisitions: Sequence[int],
                          ) -> Dict[str, Any]:
    """Half-width of the variance-components interval if the same clips were
    acquired ``k`` times, from the components estimated on ``z``, and its limit
    for many acquisitions (what the choice of clips alone leaves). ``now`` is
    the same quantity at the present number of acquisitions. With few
    acquisitions most of the gain comes from the t quantile of K - 1 degrees of
    freedom getting smaller, not from the variance. A plan for the next
    experiment, not a result: with few acquisitions the components themselves are
    uncertain, and an acquisition component estimated at 0 (``acquisition_sd``)
    is projected as none."""
    k_now, c = z.shape
    vc = variance_components(z)
    v_run, v_clip, v_res = (vc["acquisition_sd"] ** 2, vc["clip_sd"] ** 2,
                            vc["residual_sd"] ** 2)

    def half(k: int) -> float:
        return _half(c * v_run + v_res, k * v_clip, k, c, alpha)

    limit = t_quantile(c - 1, 1 - alpha / 2) * math.sqrt(v_clip / c) if v_clip > 0 else 0.0
    return {"half_width": {str(k): _r(half(k)) for k in acquisitions if k >= 2},
            "now": _r(half(k_now)), "limit": _r(limit),
            "acquisition_sd": _r(vc["acquisition_sd"])}


def _components_interval(point: float, z: Optional[np.ndarray], alpha: float,
                         ) -> Optional[Interval]:
    if z is None:
        return None
    vc = variance_components(z)
    if vc["var_mean"] is None:
        return point, point               # every cell has the same value
    k, c = z.shape
    half = _half(vc["acquisition_part"] * k * c, vc["clip_part"] * k * c, k, c, alpha)
    return point - half, point + half


def _percentile(theta: np.ndarray, alpha: float) -> Optional[Interval]:
    theta = theta[~np.isnan(theta)]
    if len(theta) == 0:
        return None
    lo, hi = np.percentile(theta, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _over_acquisitions(draws: np.ndarray) -> np.ndarray:
    """Mean over the acquisitions of each bootstrap draw (NaN where no
    acquisition has an event among the drawn clips)."""
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(draws, axis=1)


def _wider(a: Optional[Interval], b: Optional[Interval],
           ) -> Tuple[Optional[Interval], Optional[str]]:
    if a is None and b is None:
        return None, None
    if b is None or (a is not None and a[1] - a[0] >= b[1] - b[0]):
        return a, "clip"
    return b, "acquisition_and_clip"


def judge(interval: Optional[Sequence[float]], margin: float) -> Optional[str]:
    """``different`` | ``equivalent`` | ``undetermined`` for the interval of a
    difference and the equivalence margin. An interval that excludes 0 is
    ``different`` even when it lies inside the margin."""
    if interval is None:
        return None
    lo, hi = interval
    if lo > 0 or hi < 0:
        return DIFFERENT
    if lo >= -margin and hi <= margin:
        return EQUIVALENT
    return UNDETERMINED


def acquisition_effect(z: np.ndarray, n_perm: int = 10000, seed: int = 0) -> Dict[str, Any]:
    """Whether the acquisitions differ by more than the clip-level noise explains:
    the SD of the acquisition means, against the same SD after the acquisition
    labels are shuffled within every clip."""
    k, c = z.shape
    rng = np.random.default_rng(seed)
    obs = float(z.mean(axis=1).std(ddof=1))
    count, total, done = 0, 0.0, 0
    while done < n_perm:
        m = min(max(1, 2_000_000 // (k * c)), n_perm - done)
        order = rng.random((m, k, c)).argsort(axis=1)
        sd = np.take_along_axis(np.broadcast_to(z, (m, k, c)), order, axis=1
                                ).mean(axis=2).std(axis=1, ddof=1)
        count += int((sd >= obs - 1e-15).sum())
        total += float(sd.sum())
        done += m
    return {"sd_of_acquisitions": _r(obs), "sd_when_shuffled": _r(total / n_perm),
            "p": _r((1 + count) / (1 + n_perm))}


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------

def compare_runs(results: Sequence[Dict[str, Any]], margin: float, task: str = DEFAULT_TASK,
                 value: str = DEFAULT_VALUE, models: Optional[Sequence[str]] = None,
                 level: float = 0.95, n_boot: int = 10000,
                 n_perm: int = 10000, seed: int = 0, correction: str = "bonferroni",
                 labels: Optional[Sequence[str]] = None,
                 project: Sequence[int] = PROJECT,
                 common_clips: bool = False) -> Dict[str, Any]:
    """Values, pairwise differences and the three-way statement over the
    acquisitions ``results`` (the parsed ``results.json`` of each). ``margin`` is
    the largest difference treated as none, in the unit of ``value``. The
    statement is decided on the unrounded interval; with two or more
    acquisitions it is made only when the acquisition x clip interval can be
    built (the same events in every acquisition), and only for two systems that
    were scored on the same events of the clips they share. ``common_clips``
    keeps only the clips for which every system has the same events in every
    acquisition."""
    if not results:
        raise ValueError("no acquisitions")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) \
            or not math.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be a positive number")
    if correction not in ("bonferroni", "none"):
        raise ValueError("correction must be bonferroni|none")
    if n_boot < 0 or n_perm < 0:
        raise ValueError("the numbers of bootstrap replicates and of shuffles cannot be negative")
    names, clips, tables, info = _event_tables(results, task, value, models, common_clips)
    k, c = len(results), len(clips)
    if c < 2:
        raise ValueError(f"{c} clip(s) with {task!r} events: an interval needs at least 2")
    pairs = list(itertools.combinations(names, 2))
    alpha = 1 - level
    alpha_pair = alpha / len(pairs) if pairs and correction == "bonferroni" else alpha

    rng = np.random.default_rng(stream_seed(seed, task, value))
    draws = {m: np.empty((n_boot, k)) for m in names}
    chunk = max(1, 2_000_000 // max(1, c))
    for i in range(0, n_boot, chunk):
        b = min(chunk, n_boot - i)
        w = rng.multinomial(c, np.full(c, 1.0 / c), size=b).astype(np.float64)
        for m in names:
            draws[m][i:i + b] = _run_values(w, *tables[m])
    ones = np.ones((1, c))
    per_run = {m: _run_values(ones, *tables[m])[0] for m in names}
    z = {m: _linearized(*tables[m]) for m in names}

    warnings: List[str] = []
    scored, scored_differently, scored_unused = scoring_conditions(results, task, value, names)
    if scored_differently:
        warnings.append("the acquisitions were not scored under the same conditions ("
                        + ", ".join(scored_differently) + "): what differs between them is "
                        "then not only the acquisition; score every acquisition with the "
                        "same version and the same config")
    # the timeline rule decides where a response lies (a system without a
    # reception record says nothing about its rule)
    rules = {str(key)[len(task) + 1:]: str(rule)
             for key, rule in (scored.get("timeline_by_model") or {}).items() if rule}
    if len({r.split(" (")[0] for r in rules.values()}) > 1:
        warnings.append("the compared systems were recorded under different timeline rules ("
                        + ", ".join(f"{m}: {r.split(' (')[0]}" for m, r in sorted(rules.items()))
                        + "): the rule decides where a response lies; check that the "
                        "difference is intended and report it with the values")
    unconfirmed = sorted(m for m, r in rules.items() if " (" in r)
    if unconfirmed:
        warnings.append("the timeline rule in the reception record was not confirmed on "
                        "the scored audio for: " + ", ".join(unconfirmed)
                        + "; run fdbja check-responses on the acquisitions")
    if k == 1:
        warnings.append("one acquisition: the intervals cover the choice of clips only; "
                        "the variation between acquisitions is not in them")
    if c < FEW_CLIPS:
        warnings.append(f"{c} clips: the clip bootstrap is unreliable with fewer than "
                        f"{FEW_CLIPS}")
    uneven = [m for m in names if k > 1 and z[m] is None]
    if uneven:
        warnings.append("the acquisitions do not have the same events for: "
                        + ", ".join(uneven) + "; the acquisition x clip interval cannot be "
                        "built for them: the clip bootstrap is reported for their values "
                        "and no statement is made for their pairs; --common-clips keeps "
                        "only the clips with the same events in every acquisition")
    lacking = {m: int((tables[m][1] == 0).all(axis=0).sum()) for m in names}
    lacking = {m: v for m, v in lacking.items() if v}
    if lacking:
        warnings.append("the systems do not have events on the same clips ("
                        + ", ".join(f"{m}: {c - v} of {c} clips" for m, v in lacking.items())
                        + "): their values and differences are not on the same set of clips; "
                        "--common-clips keeps only the clips with the same events for every "
                        "system in every acquisition")
    if info["other_events"]:
        warnings.append("not the same events were scored on clips that both systems have ("
                        + ", ".join(f"{a} − {b}: {v} of {c} clips"
                                    for (a, b), v in info["other_events"].items())
                        + "): the event numbers or their times differ, so nothing is stated "
                        "for these pairs; score the systems with the same evaluation set and "
                        "detection settings, or use --common-clips")
    no_value = {m: v for m, v in info["without_value"].items() if m in names}
    if no_value:
        warnings.append(f"events without {value!r} are left out of the values ("
                        + ", ".join(f"{m}: {sum(v)} of {sum(v) + int(tables[m][1].sum())}"
                                    for m, v in sorted(no_value.items()))
                        + "): missing output, or a value that exists for some events only")
    if info["clips_dropped"]:
        warnings.append(f"{info['clips_dropped']} clip(s) without the same events for every "
                        "system in every acquisition were left out (--common-clips)")
    if info["repeated"]:
        warnings.append(f"{info['repeated']} event(s) have the system, clip and event_index "
                        "of another event of the same acquisition; each is counted; check "
                        "that no result was written twice")
    if info["not_finite"]:
        warnings.append(f"{info['not_finite']} event(s) whose {value!r} is not a finite number "
                        "were left out")
    same = [(i + 1, j + 1) for i, j in itertools.combinations(range(k), 2)
            if all(np.array_equal(tables[m][0][i], tables[m][0][j])
                   and np.array_equal(tables[m][1][i], tables[m][1][j]) for m in names)]
    if same:
        warnings.append("acquisitions with the same value on every clip for every system: "
                        + ", ".join(f"{i} and {j}" for i, j in same) + "; unless the systems "
                        "are deterministic, check that the same file was not given twice")
    twins = [f"{a} and {b}" for a, b in pairs
             if np.array_equal(tables[a][0], tables[b][0])
             and np.array_equal(tables[a][1], tables[b][1])]
    if twins:
        warnings.append("systems with the same value on every clip in every acquisition: "
                        + ", ".join(twins) + "; check that the same responses were not "
                        "scored under two names")
    tail = n_boot * min(alpha, alpha_pair) / 2
    if 0 < n_boot and tail < FEW_TAIL_DRAWS:
        need = int(math.ceil(FEW_TAIL_DRAWS / (min(alpha, alpha_pair) / 2) / 1000.0) * 1000)
        warnings.append(f"{n_boot} bootstrap replicates leave {tail:.1f} beyond each limit of "
                        f"the {100 * (1 - min(alpha, alpha_pair)):.4g} % interval; use "
                        f"--bootstrap {need} or more")

    systems = {}
    for m in names:
        point = float(np.nanmean(per_run[m]))
        clip_iv = _percentile(_over_acquisitions(draws[m]), alpha) if n_boot > 0 else None
        comp_iv = _components_interval(point, z[m], alpha)
        final, which = _wider(clip_iv, comp_iv)
        entry = {"value": _r(point), "interval": _out(final), "interval_from": which,
                 "per_acquisition": [_r(v) for v in per_run[m]],
                 "n_events": [int(x) for x in tables[m][1].sum(axis=1)],
                 "intervals": {"clip": _out(clip_iv), "acquisition_and_clip": _out(comp_iv)}}
        if m in no_value:
            entry["n_events_without_value"] = no_value[m]
        if z[m] is not None:
            vc = variance_components(z[m])
            entry["components"] = {key: _r(vc[key]) for key in
                                   ("acquisition_sd", "clip_sd", "residual_sd")}
            if n_perm > 0:
                entry["acquisition_effect"] = acquisition_effect(
                    z[m], n_perm, stream_seed(seed, task, value, m))
        systems[m] = entry

    differences = []
    for a, b in pairs:
        point = float(np.nanmean(per_run[a]) - np.nanmean(per_run[b]))
        clip_iv = (_percentile(_over_acquisitions(draws[a]) - _over_acquisitions(draws[b]),
                               alpha_pair) if n_boot > 0 else None)
        zd = None
        if z[a] is not None and z[b] is not None:
            zd = _without_rounding(z[a] - z[b], max(np.abs(z[a]).max(), np.abs(z[b]).max()))
        comp_iv = _components_interval(point, zd, alpha_pair)
        final, which = _wider(clip_iv, comp_iv)
        # two or more acquisitions whose events differ: the clip interval leaves
        # the variation between acquisitions out, and nothing is stated on it
        stated = judge(final, margin) if k == 1 or zd is not None else None
        if (a, b) in info["other_events"]:      # a difference between other events
            stated = None
        entry = {"a": a, "b": b, "difference": _r(point), "interval": _out(final),
                 "interval_from": which, "statement": stated,
                 "intervals": {"clip": _out(clip_iv), "acquisition_and_clip": _out(comp_iv)}}
        if zd is not None and project:
            entry["projection"] = projected_half_widths(zd, alpha_pair, project)
        differences.append(entry)

    from fdbja import __version__

    return {
        "task": task, "value": value, "note": NOTE, "toolkit_version": __version__,
        "scoring": {"shared": scored, "differing": scored_differently,
                    "differing_not_used": scored_unused},
        "n_acquisitions": k, "n_clips": c, "common_clips": bool(common_clips),
        "acquisitions": list(labels) if labels else [str(i + 1) for i in range(k)],
        "settings": {"margin": margin, "level": level, "pair_level": round(1 - alpha_pair, 6),
                     "correction": correction if len(pairs) > 1 else "none",
                     "n_pairs": len(pairs), "bootstrap": {"n": n_boot, "seed": seed},
                     "permutations": n_perm},
        "systems": systems, "differences": differences, "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _n(x: Optional[float], signed: bool = False) -> str:
    """Three decimals; three significant digits for a value below 0.01."""
    if x is None:
        return "-"
    small = 0 < abs(x) < 0.01
    return format(x, ("+" if signed else "") + (".3g" if small else ".3f"))


def _iv(interval: Optional[List[float]], signed: bool = False) -> str:
    if interval is None or None in interval:
        return "-"
    return f"{_n(interval[0], signed)} to {_n(interval[1], signed)}"


def format_report(r: Dict[str, Any]) -> str:
    s = r["settings"]
    lines = [f"# {r['task']} / {r['value']}: {r['n_acquisitions']} acquisition(s), "
             f"{r['n_clips']} clips", "",
             f"Intervals: {100 * s['level']:g} % per system; for the differences "
             f"{100 * s['pair_level']:.4g} % each ({s['n_pairs']} pair(s), "
             f"correction: {s['correction']}). Equivalence margin: ±{s['margin']:g}.", ""]
    for w in r["warnings"]:
        lines.append(f"- warning: {w}")
    if r["warnings"]:
        lines.append("")
    lines += ["| system | value | interval | from | per acquisition | SD between acquisitions "
              "(shuffled) | p |", "|---|---|---|---|---|---|---|"]
    for m, e in r["systems"].items():
        eff = e.get("acquisition_effect")
        lines.append(
            f"| {m} | {_n(e['value'])} | {_iv(e['interval'])} | {e['interval_from'] or '-'} | "
            + " ".join(_n(v) for v in e["per_acquisition"]) + " | "
            + (f"{_n(eff['sd_of_acquisitions'])} ({_n(eff['sd_when_shuffled'])}) | "
               f"{eff['p']:.3f}" if eff else "- | -") + " |")
    if r["differences"]:
        lines += ["", "| a − b | difference | interval | from | statement |", "|---|---|---|---|---|"]
        for d in r["differences"]:
            lines.append(f"| {d['a']} − {d['b']} | {_n(d['difference'], signed=True)} | "
                         f"{_iv(d['interval'], signed=True)} | {d['interval_from'] or '-'} | "
                         f"{d['statement'] or '-'} |")
    lines += ["", "`different`: the interval excludes 0 (it can lie inside the margin). "
              "`equivalent`: the interval includes 0 and lies inside the margin. "
              "`undetermined`: neither; not evidence of no difference. `-`: no statement "
              "(see the warnings).", ""]
    proj = [d for d in r["differences"] if d.get("projection", {}).get("half_width")]
    if proj:
        ks = list(proj[0]["projection"]["half_width"])
        lines += ["Half-width of the acquisition x clip interval of each difference if the same "
                  "clips were acquired that many times (from the variance components of these "
                  "acquisitions; a plan, not a result). `now`: the same quantity at the present "
                  f"{r['n_acquisitions']} acquisitions (the reported interval is the wider of "
                  "two and can exceed it). `limit`: what the choice of clips alone leaves; "
                  "below it, more clips are needed, not more acquisitions.", "",
                  "| a − b | now | " + " | ".join(ks) + " | limit |",
                  "|---|---|" + "---|" * (len(ks) + 1)]
        zero = []
        for d in proj:
            pr = d["projection"]
            if not pr["acquisition_sd"]:
                zero.append(f"{d['a']} − {d['b']}")
            lines.append(f"| {d['a']} − {d['b']} | ±{_n(pr['now'])} | "
                         + " | ".join(f"±{_n(v)}" for v in pr["half_width"].values())
                         + f" | ±{_n(pr['limit'])} |")
        lines.append("")
        if zero:
            lines += ["The variation between acquisitions is estimated at 0 for: "
                      + ", ".join(zero) + ". The projection then assumes none, which "
                      f"{r['n_acquisitions']} acquisitions cannot establish; read these rows as "
                      "the narrowest case.", ""]
    return "\n".join(lines)


def run(result_paths: Sequence[str], margin: float, out_dir: Optional[str] = None,
        **kwargs) -> Dict[str, Any]:
    """Read the ``results.json`` of each acquisition, compare, and (with
    ``out_dir``) write ``compare_runs.json`` and ``compare_runs.md``."""
    real = [os.path.realpath(p) for p in result_paths]
    twice = sorted({str(p) for p, q in zip(result_paths, real) if real.count(q) > 1})
    if twice:
        raise ValueError("the same file is given more than once: " + ", ".join(twice))
    loaded = []
    for p in result_paths:
        with open(p, encoding="utf-8") as f:
            loaded.append(json.load(f))
    kwargs.setdefault("labels", [str(p) for p in result_paths])
    report = compare_runs(loaded, margin, **kwargs)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "compare_runs.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1, allow_nan=False)
        with open(os.path.join(out_dir, "compare_runs.md"), "w", encoding="utf-8") as f:
            f.write(format_report(report))
    return report
