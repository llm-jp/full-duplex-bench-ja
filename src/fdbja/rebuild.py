"""``fdbja rebuild-timeline``: recorded responses laid out again under another timeline.

``infer`` keeps, next to every ``combined.wav``, the reception record
(``events.json``) and the received audio (``received.wav``). With these the
response channel can be laid out again under another timeline without calling
the model. The rebuilt clips are written as a new system (the name of the
source system plus a suffix) with a reception record of their own: the source
files stay as they are, and ``score-offline`` keeps the rule of both systems
in ``timeline_by_model``.

A rebuild changes where the received audio lies, nothing else:

* the clip keeps its length (``min_samples`` of the record), so next to an
  acquisition under the target timeline the silence at the end can differ;
* what the server and the adapter did during the acquisition stays as it was
  (up to 0.2.0 ``gemini_live`` stopped listening at the first completed turn
  and started its clock before the session was open, and ``openai_realtime``
  did not report the played length to the server).
"""

from __future__ import annotations

import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from fdbja import __version__
from fdbja.adapters._timeline import (
    LEGACY_LAYOUT,
    RECORD_FORMAT,
    RULES,
    TIMELINE_OPTIONS,
    build_timeline,
    load_record,
)

#: outcome of one clip -> what it means. The first two are the normal ones.
STATUSES = {
    "written": "rebuilt and written",
    "exists": "the rebuilt clip was already there (left as it is)",
    "same_rule": "the clip is already laid out under this timeline",
    "missing_output": "the source clip has no combined.wav",
    "no_record": "no events.json or received.wav next to the source clip",
    "no_legacy": "timeline 'legacy' is not defined for the adapter of this record",
    "bad_record": "events.json cannot be read, or its format or rule is unknown",
    "received_mismatch": "received.wav or input.wav does not have the length or rate of the record",
    "bad_audio": "an audio file of the source clip cannot be read",
}
#: outcomes that make the command fail (the files are there but cannot be used)
ERRORS = ("no_legacy", "bad_record", "received_mismatch", "bad_audio")


def target_layout(record: Dict[str, Any], timeline: str) -> Optional[Tuple[str, Optional[int]]]:
    """``(rule, max_samples)`` of ``timeline`` for the adapter that wrote
    ``record``, or ``None`` when ``legacy`` is not defined for it."""
    if timeline == "playout":
        return "playout", None
    layout = LEGACY_LAYOUT.get(record.get("adapter"))
    if layout is None:
        return None
    rule, cut = layout
    return rule, (int(record.get("min_samples") or 0) or None) if cut else None


def rebuild_clip(src_combined: str, dst_combined: str, timeline: str) -> Tuple[str, Optional[str]]:
    """Rebuild one clip. Returns ``(status, rule)``: a key of ``STATUSES`` and
    the rule of the rebuilt clip (``None`` when it was not decided)."""
    if os.path.exists(dst_combined):
        return "exists", None
    if not os.path.exists(src_combined):
        return "missing_output", None
    d = os.path.dirname(src_combined)
    record_path = os.path.join(d, "events.json")
    received_path = os.path.join(d, "received.wav")
    if not (os.path.exists(record_path) and os.path.exists(received_path)):
        return "no_record", None
    try:
        record = load_record(record_path)
        if record.get("format") != RECORD_FORMAT or record["rule"] not in RULES:
            raise ValueError("unknown format or rule")
        sr = int(record["sample_rate"])
        min_samples = int(record.get("min_samples") or 0)
        events = record["events"]
        layout = target_layout(record, timeline)
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        return "bad_record", None
    if layout is None:
        return "no_legacy", None
    rule, max_samples = layout
    if rule == record["rule"] and max_samples == record.get("max_samples"):
        return "same_rule", rule

    import soundfile as sf

    from fdbja.adapters.base import DialogueResponse
    from fdbja.runner import _write_outputs

    try:
        received, rsr = sf.read(received_path, dtype="int16")
        if received.ndim != 1:
            raise ValueError("received.wav has more than one channel")
        input_path = os.path.join(d, "input.wav")
        if os.path.exists(input_path):
            sent, isr = sf.read(input_path, dtype="int16")
            if sent.ndim != 1:
                raise ValueError("input.wav has more than one channel")
        else:
            both, isr = sf.read(src_combined, dtype="int16", always_2d=True)
            sent = both[:, 0]
    except (RuntimeError, ValueError, OSError):
        return "bad_audio", rule
    if rsr != sr or isr != sr or len(received) != record.get("received_samples"):
        return "received_mismatch", rule
    try:
        out = build_timeline(events, received, sr, rule=rule, min_samples=min_samples,
                             max_samples=max_samples)
    except (ValueError, KeyError, TypeError, IndexError):
        return "bad_record", rule

    # the record of the rebuilt clip: the acquisition (version, day, events)
    # stays, the layout is the new one, and ``rebuilt`` says where it came from
    new = {k: v for k, v in record.items() if k != "events"}
    new.update(
        timeline=f"{timeline} (rebuilt)", rule=rule, max_samples=max_samples,
        rebuilt={"fdbja": __version__, "from_timeline": record.get("timeline"),
                 "from_rule": record["rule"], "from_max_samples": record.get("max_samples")})
    new["events"] = events
    _write_outputs(dst_combined, DialogueResponse(
        input_audio=sent.astype(np.float32) / 32768.0,
        response_audio=out.astype(np.float32) / 32768.0, sample_rate=sr, events=new,
        received_audio=received.astype(np.float32) / 32768.0), sf)
    return "written", rule


def run(config, timeline: str, models=None, tasks=None, suffix: Optional[str] = None,
        log=print) -> Dict[str, Any]:
    """Rebuild every clip of the config's systems under ``timeline`` and write
    them as the systems ``<name><suffix>``.

    Returns ``{"systems": rows, "written", "existing", "errors", "targets"}``;
    ``errors`` is the number of clips whose files could not be used.
    """
    from fdbja.adapters import BASELINE_ADAPTERS, is_offline
    from fdbja.runner import _clip_ids

    if timeline not in TIMELINE_OPTIONS:
        raise ValueError(f"unknown timeline {timeline!r} (one of {', '.join(TIMELINE_OPTIONS)})")
    suffix = f"_{timeline}" if suffix is None else suffix
    if not suffix:
        raise ValueError("the suffix must not be empty: the rebuilt clips are written as a "
                         "new system, next to the source")
    eval_dir, layout = config.eval_dir, config.layout()
    by_name = {m["name"]: m for m in config.models}
    wanted = list(models) if models else None
    for name in wanted or []:
        if name not in by_name:
            raise ValueError(f"no model named {name!r} in the config")

    rows: List[Dict[str, Any]] = []
    for model in config.models:
        mname = model["name"]
        if wanted is not None and mname not in wanted:
            continue
        if wanted is None:
            if model.get("adapter") in BASELINE_ADAPTERS:
                continue        # trivial baselines write no record
            if mname.endswith(suffix) and mname[:-len(suffix)] in by_name:
                continue        # a system rebuilt earlier, now listed in the config
        target = mname + suffix
        if target in by_name and not is_offline(by_name[target]):
            raise ValueError(f"{target!r} is a system of the config that infer writes; "
                             f"choose another --suffix")
        for task in (tasks or config.tasks):
            counts: Counter = Counter()
            rules: Counter = Counter()
            for clip in _clip_ids(eval_dir, task, layout):
                src = os.path.join(eval_dir, layout["model_wav"].format(
                    task=task, clip=clip, model=mname))
                dst = os.path.join(eval_dir, layout["model_wav"].format(
                    task=task, clip=clip, model=target))
                status, rule = rebuild_clip(src, dst, timeline)
                counts[status] += 1
                if status == "written":
                    rules[rule] += 1
            row = {"model": mname, "task": task, "target": target,
                   "rule": "/".join(sorted(rules)), **{s: counts[s] for s in STATUSES}}
            rows.append(row)
            parts = [f"{counts['written']} written" + (f" ({row['rule']})" if rules else "")]
            parts += [f"{counts[s]} {s}" for s in STATUSES if s != "written" and counts[s]]
            log(f"[fdbja] {mname}/{task} -> {target}: " + ", ".join(parts))

    for status in STATUSES:
        if status not in ("written", "exists") and any(r[status] for r in rows):
            log(f"[fdbja]   {status}: {STATUSES[status]}")
    targets = sorted({r["target"] for r in rows if r["written"] or r["exists"]})
    missing = [t for t in targets if t not in by_name]
    if missing:
        log("[fdbja] to transcribe and score the rebuilt responses, add to `models` in the config:")
        for t in missing:
            log(f"  - name: {t}\n    adapter: offline")
    return {"systems": rows, "targets": targets,
            "written": sum(r["written"] for r in rows),
            "existing": sum(r["exists"] for r in rows),
            "errors": sum(r[s] for r in rows for s in ERRORS)}
