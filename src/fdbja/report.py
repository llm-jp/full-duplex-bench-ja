"""Result exporters: JSON file, a printed summary table and the leaderboard
ranking (``summary.json`` / ``summary.csv`` are written by :mod:`fdbja.summary`)."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

from fdbja.response_check import NOT_CHECKED


def write_json(results: Dict[str, Any], out_dir: str,
               name: str = "results.json") -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    return path


def format_table(results: Dict[str, Any]) -> str:
    cols = ["task", "model", "n", "n_clips", "domain", "TOR", "TOR_ci",
            "lat_median", "overlap_rate",
            "bc_freq", "human_freq", "jsd", "bc_any_rate", "jsd_cond",
            "event_mean_dkl", "AUC", "score"]
    rows = results.get("summary", [])
    # drop columns that are empty for every row (e.g. bc / VAP when disabled)
    cols = [c for c in cols if c in ("task", "model")
            or any(r.get(c) is not None for r in rows)]
    header = " | ".join(f"{c:>14}" if c not in ("task", "model") else f"{c:<16}"
                        for c in cols)
    lines = [header, "-" * len(header)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            v = "" if v is None else v
            if isinstance(v, list):
                v = "[" + ", ".join(f"{x:.3f}" for x in v) + "]"
            cells.append(f"{str(v):<16}" if c in ("task", "model")
                         else f"{str(v):>14}")
        lines.append(" | ".join(cells))
    cond = [f"{k}={results[k]}" for k in ("boundaries", "system_activity", "asr",
                                          "vap_checkpoint") if results.get(k)]
    if cond:
        lines += ["", "conditions: " + "; ".join(cond)]
    return "\n".join(lines)


#: tasks ranked on the leaderboard page, each by its own metric
LEADERBOARD_TASKS = ("pause", "smooth_tt")
#: scoring conditions that must match for two results to be comparable, per task:
#: the Pause ranking metric is decided on the audio and does not use the transcripts
TASK_CONDITIONS = {
    "pause": ("boundaries", "pause_response_settings", "timeline"),
    "smooth_tt": ("boundaries", "asr", "system_activity", "smooth_tt_roles", "timeline"),
}
COMPARABLE_KEYS = ("boundaries", "asr", "system_activity", "smooth_tt_roles",
                   "pause_response_settings", "timeline")


def desired_rate(row: Dict[str, Any]) -> Optional[float]:
    """Share of events with the desired behaviour of Full-Duplex-Bench: TOR
    when the desired TO is 1 (Smooth TT, its ranking), 1 - TOR when it is 0
    (Pause, where it is a reference value and not the ranking)."""
    tor = row.get("TOR")
    if tor is None:
        return None
    return float(tor) if row.get("desired_TO") == 1 else 1.0 - float(tor)


def _is_baseline(name: str, domain: Optional[str]) -> bool:
    return domain == "baseline" or "baseline" in name


def leaderboard_rows(results: Dict[str, Any], source: str = "") -> List[Dict[str, Any]]:
    """One row per model with the ranking metric of each task: ``pause`` is
    the pause reaction penalty (no-reaction rate + barge-in rate, 0-2, smaller
    is better; ``None`` when ``metrics.pause_response`` was not scored) with
    its two parts and the Pause TOR as a reference, ``smooth_tt`` is TOR."""
    models: Dict[str, Dict[str, Any]] = {}
    for r in results.get("summary", []):
        m = models.setdefault(r["model"], {"model": r["model"], "domain": r.get("domain"),
                                           "source": source})
        if r["task"] == "pause":
            m["pause"] = r.get("pause_response")
            m["pause_no_response"] = r.get("pause_no_response_rate")
            m["pause_interrupt"] = r.get("pause_interrupt_rate")
            m["pause_tor"] = r.get("TOR")
        elif r["task"] == "smooth_tt":
            m["smooth_tt"] = desired_rate(r)
    for m in models.values():
        m["baseline"] = _is_baseline(m["model"], m["domain"])
    return list(models.values())


def _ranks(rows: List[Dict[str, Any]], key: str, smaller_is_better: bool) -> Dict[int, int]:
    """Rank among the systems (baselines get none), best first; equal values
    share a rank. Keyed by ``id(row)`` since a model can appear twice (own
    result and reference)."""
    sys_rows = sorted((m for m in rows if not m["baseline"] and m.get(key) is not None),
                      key=lambda m: m[key] if smaller_is_better else -m[key])
    out: Dict[int, int] = {}
    for i, m in enumerate(sys_rows):
        prev = sys_rows[i - 1] if i else None
        out[id(m)] = out[id(prev)] if prev is not None and prev[key] == m[key] else i + 1
    return out


def _condition_value(v: Any) -> Any:
    """The value of a scoring condition without a trailing description:
    ``docs/results.json`` records ``"audio (human-side VAD; ...)"`` where a
    summary written by ``score-offline`` has ``"audio"``. A trailing silence
    given to the recognizer is no description: it changes the transcripts."""
    if isinstance(v, str) and v.strip():
        tail = re.search(r"tail_silence_s=([^\s,;)]+)", v)
        return v.split(None, 1)[0].rstrip(".,;:") + (f" {tail.group(0)}" if tail else "")
    return v


def timeline_rules(results: Dict[str, Any], tasks=LEADERBOARD_TASKS) -> List[str]:
    """The timeline rules of the systems that have a reception record."""
    by = results.get("timeline_by_model") or {}
    return sorted({str(v).split(" (")[0] for k, v in by.items()
                   if v and str(k).split("/", 1)[0] in tasks})


def timeline_doubts(results: Dict[str, Any]) -> Dict[str, str]:
    """``{"<task>/<system>": rule with its note}`` of the systems whose
    recorded rule was not confirmed on the scored audio."""
    return {str(k): str(v) for k, v in (results.get("timeline_by_model") or {}).items()
            if v and " (" in str(v)}


def _values(v: Any) -> Any:
    """What is compared: one value, or the set of those of several systems."""
    return {_condition_value(x) for x in (v if isinstance(v, tuple) else (v,))}


def _shown(v: Any) -> str:
    return " and ".join(map(repr, v)) if isinstance(v, tuple) else repr(v)


def _conditions(r: Dict[str, Any], keys, tasks) -> Dict[str, Any]:
    """The conditions ``keys`` that ``r`` records, the pause settings one by one."""
    out: Dict[str, Any] = {}
    for k in keys:
        if k == "timeline":
            rules = timeline_rules(r, tasks)
            if rules:
                out[k] = tuple(rules)
        elif k == "asr" and any((r.get("asr_by_model") or {}).values()):
            # the backends of the systems of these tasks; ``asr`` covers all tasks
            used = sorted({str(v) for key, v in r["asr_by_model"].items()
                           if v and str(key).split("/", 1)[0] in tasks})
            if used:
                out[k] = tuple(used)
        elif k == "pause_response_settings":
            out.update({f"pause_response.{n}": v for n, v in (r.get(k) or {}).items()})
        elif k in r:
            out[k] = r[k]
    return out


def condition_mismatches(a: Dict[str, Any], b: Dict[str, Any], keys=COMPARABLE_KEYS,
                         tasks=LEADERBOARD_TASKS) -> List[str]:
    """Scoring conditions recorded in both results that differ."""
    ca, cb = _conditions(a, keys, tasks), _conditions(b, keys, tasks)
    return [f"{k}: {_shown(ca[k])} vs {_shown(cb[k])}" for k in ca
            if k in cb and _values(ca[k]) != _values(cb[k])]


def conditions_not_recorded(a: Dict[str, Any], b: Dict[str, Any], keys=COMPARABLE_KEYS,
                            tasks=LEADERBOARD_TASKS) -> List[str]:
    """Scoring conditions that only one of the two results records."""
    ca, cb = _conditions(a, keys, tasks), _conditions(b, keys, tasks)
    return sorted(set(ca) ^ set(cb))


def _gaps(results: Dict[str, Any]) -> Dict[str, str]:
    """``{"<task>/<system>": what is missing}`` from ``coverage``."""
    out = {}
    for key, c in (results.get("coverage") or {}).items():
        parts = []
        if c["clips_scored"] < c["clips"]:
            parts.append(f"{c['clips_scored']} of {c['clips']} clips scored")
        n = c.get("events_with_pause_response")
        if n is not None and n < c["events"]:
            parts.append(f"the pause reaction penalty on {n} of {c['events']} events")
        if parts:
            out[key] = ", ".join(parts)
    return out


def incomplete(results: Dict[str, Any]) -> List[str]:
    """What is missing from the scoring, one line per task and system
    (``coverage`` of ``results.json``; empty when nothing is missing or the
    results were written before it was recorded)."""
    return [f"{key}: {what}" for key, what in _gaps(results).items()]


def format_leaderboard(results: Dict[str, Any],
                       reference: Optional[Dict[str, Any]] = None) -> str:
    """The ranks of the leaderboard page: Pause by the pause reaction penalty
    (smaller is better), Smooth TT by TOR (larger is better). The two tasks
    differ in scale and direction, so no combined rank is given; rows are
    listed in the Pause order and trivial baselines last without a rank. With
    ``reference`` (e.g. ``docs/results.json``) its rows are merged in, marked
    ``[ref]``.

    A rank is given only among values that can be compared: a task whose
    scoring conditions differ from the reference ranks the rows of
    ``results`` alone, a task whose systems were recorded under different
    timeline rules ranks none, and a system that was scored on a part of the
    evaluation set gets no rank. Conditions that only one side records are
    named."""
    rows = leaderboard_rows(results, "")
    notes: List[str] = []
    if any(m.get("pause") is None and m.get("pause_tor") is not None for m in rows):
        notes += ["NOTE: the summary has no pause reaction penalty, so no Pause rank is given. "
                  "Score with metrics.pause_response enabled (it needs the output audio)."]
    ranked: Dict[str, List[Dict[str, Any]]] = {}
    ref_rows = leaderboard_rows(reference, "ref") if reference is not None else []
    partial = {"": _gaps(results), "ref": _gaps(reference or {})}
    # the scored audio was not made by the recorded rule: the rule is unknown
    doubts = {"": timeline_doubts(results), "ref": timeline_doubts(reference or {})}
    wrong = {source: {k for k, v in d.items() if NOT_CHECKED not in v}
             for source, d in doubts.items()}
    for task in LEADERBOARD_TASKS:
        keys = TASK_CONDITIONS[task]
        ranked[task] = rows + ref_rows
        if reference is not None:
            diff = condition_mismatches(results, reference, keys, (task,))
            lacking = conditions_not_recorded(results, reference, keys, (task,))
            if diff:
                ranked[task] = list(rows)
                notes += [f"WARNING: {task}: scoring conditions differ from the reference; the "
                          "values are not comparable, and [ref] rows get no rank:"]
                notes += [f"  {d}" for d in diff]
            if lacking:
                notes += [f"NOTE: {task}: recorded on one side only, so it cannot be checked "
                          "whether they agree: " + ", ".join(lacking)]
        for r, left in ((results, []), (reference, list(rows))):
            rules = timeline_rules(r, (task,)) if r is not None else []
            if len(rules) > 1:
                ranked[task] = left if ranked[task] else []
                notes += [f"WARNING: {task}: the systems were recorded under different timeline "
                          "rules (" + ", ".join(rules) + "), which decide where a response "
                          "lies; " + ("no rank is given" if r is results
                                      else "[ref] rows get no rank")]
        ranked[task] = [m for m in ranked[task]
                        if f"{task}/{m['model']}" not in partial[m["source"]]
                        and f"{task}/{m['model']}" not in wrong[m["source"]]]
    for source, found in doubts.items():
        for key, rule in sorted(found.items()):
            if key.split("/", 1)[0] in LEADERBOARD_TASKS:
                tag = " [ref]" if source else ""
                notes += [f"WARNING: no rank: {key}{tag}: timeline {rule}" if key in wrong[source]
                          else f"NOTE: {key}{tag}: timeline {rule}"]
    for source, found in partial.items():
        notes += [f"NOTE: incomplete, no rank: {key}: {what}" + (" [ref]" if source else "")
                  for key, what in found.items() if key.split("/", 1)[0] in LEADERBOARD_TASKS]
    rows += ref_rows
    rank_p = _ranks(ranked["pause"], "pause", True)
    rank_s = _ranks(ranked["smooth_tt"], "smooth_tt", False)

    def key(m):
        p, s = m.get("pause"), m.get("smooth_tt")
        return (m["baseline"], p is None, p if p is not None else 0.0,
                -(s if s is not None else -1.0))

    def num(v):
        return "" if v is None else f"{v:.3f}"

    def pct(v):
        return "" if v is None else f"{100 * v:.1f}"

    header = (f"{'P':>3}  {'model':<28} {'penalty':>7} {'no-react':>8} {'barge-in':>8} "
              f"{'TOR(ref)':>8}  {'S':>3} {'smooth_tt':>9}")
    lines = [header, "-" * len(header)]
    for m in sorted(rows, key=key):
        name = m["model"] + (" [ref]" if m["source"] == "ref" else "")
        lines.append(f"{str(rank_p.get(id(m), '-')):>3}  {name:<28} {num(m.get('pause')):>7} "
                     f"{pct(m.get('pause_no_response')):>8} {pct(m.get('pause_interrupt')):>8} "
                     f"{num(m.get('pause_tor')):>8}  {str(rank_s.get(id(m), '-')):>3} "
                     f"{pct(m.get('smooth_tt')):>9}")
    lines += ["",
              "P = Pause rank by the reaction penalty (no-reaction rate + barge-in rate, 0-2, "
              "smaller is better);",
              "    no-react / barge-in in %, TOR(ref) = Pause TOR, a reference value that is not ranked",
              "S = Smooth TT rank by TOR (%), larger is better",
              "baselines are not ranked; no combined rank is given"]
    return "\n".join(lines + ([""] + notes if notes else []))
