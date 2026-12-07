# What to state when reporting results

A list of the items to state when values measured with fdbja appear in a paper, a report or a model card.
The value of one system changes with the day of acquisition, the timeline rule, how speech activity is
detected, and the transcription settings. The aim is that a reader can repeat the measurement under the same
conditions and can tell which variation an interval covers.

Japanese: [reporting.md](reporting.md)

## 1. Items to state

| Item | What to state | Where to find it |
|-----|---------|--------------|
| Tool | fdbja version used for scoring (the commit, for unreleased code) | `uv run fdbja --version`; `toolkit_version` in `results.json`. In `compare_runs.json` it is `scoring.shared.toolkit_version` (the top-level `toolkit_version` is the version that ran `compare-runs`) |
| Evaluation set | corpus, task (Pause / Smooth TT), number of clips and of events, how event boundaries are set (`detection.boundaries`) | config; `boundaries` in `results.json` |
| System | model ID (the model name for an API, the revision for weights), whether instructions or a system prompt were given, whether the server-side turn detection settings were changed from the default | config; `client.session` in `events.json` |
| Acquisition | date of acquisition, number of acquisitions, how the seed was handled (changed per acquisition where it can be set), number of failed clips, length of the silence sent after the input (when changed from the default) | output of `check-responses`; the length of the silence is in the config (`trailing_silence_s` / `silence_after_s`) |
| Timeline | the `timeline` rule (`playout`, `legacy`, ...). Do not put values under different rules side by side | `timeline_by_model` in `results.json` (`playout` / `arrival` / `concat` per task and system); `check-responses` |
| Transcription | when TOR is reported, the ASR backend and model, and how system activity is decided (`detection.system_activity`). The no-reaction and barge-in metric does not use transcripts | config; `asr` and `system_activity` in `results.json` |
| Metric | which metric ranks the systems and which are shown for reference | "[What is evaluated](../README.en.md#what-is-evaluated)" |
| Interval | how it is built (`interval_from`), level, number of pairs looked at together and the correction, number of bootstrap replicates and seed | `systems.<name>.interval_from` and `differences[].interval_from` in `compare_runs.json` (how it is built), `settings` (level, correction, bootstrap). Scoring conditions are under `scoring` |
| Statement | the `--margin`, and that it was set before looking at the results; that the number of acquisitions was fixed in advance | the value is `settings.margin` in `compare_runs.json`; when it was set is your own record |

A commercial API can change its behaviour under the same model name. Always state the date of acquisition.

An empty `scoring.differing` in `compare_runs.json` does not replace comparing the configs. The speech
activity detection thresholds are not kept in `results.json`, and unreleased code carries the same version
string across commits. Keep your own record of the config and the commit of each acquisition. The `timeline`
rule is kept under `timeline_by_model`, but only from the reception record of the first scored clip of each
task and system: use `check-responses` for every clip. It is `null` for outputs without a reception record
(audio placed by hand, for example). For outputs laid out again with `rebuild-timeline` it is the rule after the
rebuild: when reporting such values, also state the timeline of the acquisition (`rebuilt` in `events.json`) and
that the values come from a rebuild.

### Showing values under two timelines

Show the main values under `playout`. When readers should be able to compare with values up to 0.2.0
(`legacy`), put the `legacy` values next to them as a reference column.

| System | `playout` | 95 % interval | Reference: `legacy` | 95 % interval |
|--------|----------:|---------------|--------------------:|---------------|
| A | 0.62 | [0.58, 0.66] | 0.55 | [0.51, 0.59] |
| B | 0.70 | [0.66, 0.74] | 0.68 | [0.64, 0.72] |

The numbers are an example.

- Tell the main column from the reference column in the table header. Write the rank order and the statements
  from the main column.
- State how the reference values were made: the same acquisitions laid out again with `rebuild-timeline`, or
  acquired again with `timeline: legacy`. The two mean different things (values from a rebuild show what the
  timeline rule alone changes for the same responses). A rebuilt output keeps the length of the clip, so the
  silence at the end can differ from an output acquired again. Values that use the transcript (TOR, for example)
  can change slightly with this difference, so do not mix rebuilt values and values acquired again in one column.
- If a pair gets different statements under the two timelines, name the pair and give both statements.
- Compare with values of other reports column by column under the same timeline. Only the reference column
  can be compared with values published up to 0.2.0.

## 2. Number of acquisitions and what can be said

| Acquisitions | Can be said | Cannot be said |
|----------|----------|------------|
| 1 | the value of that one acquisition, with an interval for the choice of clips. A statement is given, about that one acquisition | a ranking of systems (it can change when the responses are acquired again) |
| 2 to 3 | a rough size of the variation between acquisitions, and the number of acquisitions needed. A statement is given, but the interval is very wide and only large differences come out as `different` | reading `undetermined` as "no difference". `equivalent` hardly ever comes out |
| 5 or more (fixed in advance) | the statement of `compare-runs` (`different` / `equivalent` / `undetermined`) | anything outside the evaluation set (another corpus, an API on another day) |

Trial acquisitions made to choose the number are not included in the acquisitions used for the statement.

## 3. Wording of the statement

- With one acquisition: a statement is given, but the interval covers the choice of clips only
  (`interval_from` is `clip`, and a warning is shown). Write it as holding "in this one acquisition", not as
  a difference or a ranking between the systems.
- `different`: you can write that the systems differ. Give the difference and its interval. When the interval
  lies inside `--margin`, write that there is a difference and that it is within the size treated as none.
- `equivalent`: you can write that the systems are equivalent within `--margin`. Always give the margin.
- `undetermined`: write that the difference cannot be determined with this number of acquisitions and clips.
  Do not write "no difference" or "comparable".
- `-` (no statement; `null` in `compare_runs.json`): the acquisitions do not have the same events. Leave out the pairs that include that
  system and give the reason.
- Rank one system above another only for the pairs stated as `different`. Put the other pairs at the same
  rank, or give no rank.

## 4. Example

> Response timing was measured with fdbja 0.3.0. The evaluation set is 200 Pause clips, with event boundaries
> set from the audio. The responses of each system were acquired 12 times in December 2026 (the number was
> fixed before the acquisitions), with the `playout` timeline rule. The metric is the sum of the no-reaction
> rate and the barge-in rate at pauses (0 to 2, lower is better). Differences between systems were obtained
> with `fdbja compare-runs`. The interval is the wider of a clip bootstrap interval (100,000 replicates) and an
> interval that treats acquisitions and clips as crossed random effects, at the level at which the six pair
> differences hold together at 95 % (Bonferroni). The difference treated as none was ±0.10, set before looking
> at the results.

The version, date, counts and numbers are an example. Replace them with your own.

## 5. Values of `measure` (any two-channel recording)

Values of `fdbja measure` cannot be compared with values on the evaluation set (the leaderboard). When
reporting them, add the settings signature printed with the output
(`fdbja:<version>|measure|vad:...|events:...|profile:...|target:...|ch:...`) and the conditions of the
recording (speakers, situation, channel, length). When reporting `human-likeness`, also state the reference
profile (language, relationship, situation, medium, amount of recordings).

## 6. What the interval does not cover

The interval includes the choice of clips of the evaluation set and the variation between acquisitions under
the same conditions. It does not include:

- values on another corpus, with other speakers or in another situation
- changes in the behaviour of an API across days (when the acquisitions were made together)
- how the values change with another speech activity detection, transcription or timeline rule
- how far the metric reflects the judgement of listeners (see the comparison in
  [docs/human_eval.md](human_eval.md))
