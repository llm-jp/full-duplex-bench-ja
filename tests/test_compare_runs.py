"""``fdbja compare-runs``: systems compared over repeated acquisitions."""

import json

import numpy as np
import pytest

from fdbja import repeated as rp
from fdbja.cli import main


def _results(rates, n_runs=4, n_clips=120, seed=0, run_shift=None, events_per_clip=1,
             task="pause", value="pause_response"):
    """One ``results.json`` per acquisition. ``rates[model]`` is the probability
    that an event has the value 1; ``run_shift[model][k]`` is added to it in
    acquisition ``k``. Clips share a difficulty between systems and acquisitions."""
    rng = np.random.default_rng(seed)
    hard = rng.normal(0.0, 0.15, n_clips)
    out = []
    for k in range(n_runs):
        events = []
        for m, p in rates.items():
            shift = run_shift[m][k] if run_shift and m in run_shift else 0.0
            for c in range(n_clips):
                for i in range(events_per_clip):
                    pr = min(1.0, max(0.0, p + hard[c] + shift))
                    events.append({"task": task, "model": m, "clip": f"clip{c:03d}",
                                   "event_index": i, value: float(rng.random() < pr)})
        out.append({"events": events})
    return out


def _valued(values, task="pause", value="pause_response"):
    """``results.json`` contents from ``values[model]``: an acquisitions x clips
    array, or a list (one per acquisition) of lists (one per clip) of the values
    of the events of the clip."""
    n_runs = len(next(iter(values.values())))
    out = []
    for k in range(n_runs):
        events = []
        for m, table in values.items():
            for c, cell in enumerate(table[k]):
                for i, x in enumerate(np.atleast_1d(cell)):
                    events.append({"task": task, "model": m, "clip": f"clip{c:03d}",
                                   "event_index": i, value: float(x)})
        out.append({"events": events})
    return out


def _mean_squares(z):
    k, c = z.shape
    g = z.mean()
    rm, cm = z.mean(axis=1, keepdims=True), z.mean(axis=0, keepdims=True)
    return (c * float(((rm - g) ** 2).sum()) / (k - 1),
            k * float(((cm - g) ** 2).sum()) / (c - 1),
            float(((z - rm - cm + g) ** 2).sum()) / ((k - 1) * (c - 1)))


def test_event_tables_sum_and_count_per_clip():
    res = [{"events": [
        {"task": "pause", "model": "a", "clip": "x", "pause_response": 1},
        {"task": "pause", "model": "a", "clip": "x", "pause_response": 2},
        {"task": "pause", "model": "a", "clip": "y", "pause_response": None},
        {"task": "pause", "model": "a", "clip": "z", "pause_response": 0},
        {"task": "smooth_tt", "model": "a", "clip": "w", "TO": 1},
    ]}]
    names, clips, tables = rp.event_tables(res)
    assert names == ["a"] and clips == ["x", "z"]
    s, n = tables["a"]
    assert s.tolist() == [[3.0, 0.0]] and n.tolist() == [[2.0, 1.0]]


def test_event_tables_reject_a_system_missing_from_an_acquisition():
    res = _results({"a": 0.5, "b": 0.5}, n_runs=2, n_clips=5)
    res[1]["events"] = [e for e in res[1]["events"] if e["model"] != "b"]
    with pytest.raises(ValueError, match="acquisition 2 has no 'pause' events.*: b"):
        rp.event_tables(res)
    with pytest.raises(ValueError, match="no 'pause' events with the value 'nope'"):
        rp.event_tables(res, value="nope")


def test_variance_components_by_hand():
    z = np.array([[1.0, 2.0, 6.0], [3.0, 2.0, 10.0]])
    # grand mean 4; acquisition means 3, 5; clip means 2, 2, 8
    vc = rp.variance_components(z)
    ms_run, ms_clip = 3 * 2.0 / 1, 2 * 24.0 / 2
    ms_res = 4.0 / 2      # residuals: [[0, 1, -1], [0, -1, 1]]
    assert vc["residual_sd"] == pytest.approx(ms_res ** 0.5)
    assert vc["acquisition_sd"] == pytest.approx(((ms_run - ms_res) / 3) ** 0.5)
    assert vc["clip_sd"] == pytest.approx(((ms_clip - ms_res) / 2) ** 0.5)
    assert vc["acquisition_part"] == pytest.approx(ms_run / 6)
    assert vc["clip_part"] == pytest.approx((ms_clip - ms_res) / 6)
    assert vc["var_mean"] == pytest.approx((ms_run + ms_clip - ms_res) / 6)
    # each part with the t quantile of its own degrees of freedom: 1 and 2
    half = ((rp.t_quantile(1, 0.975) ** 2 * ms_run
             + rp.t_quantile(2, 0.975) ** 2 * (ms_clip - ms_res)) / 6) ** 0.5
    lo, hi = rp._components_interval(4.0, z, 0.05)
    assert (lo, hi) == pytest.approx((4.0 - half, 4.0 + half))


def test_both_mean_squares_below_the_residual_one():
    # neither an acquisition nor a clip effect: both mean squares are 0, residual 2/3
    z = np.array([[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]])
    vc = rp.variance_components(z)
    assert vc["acquisition_sd"] == 0.0 and vc["clip_sd"] == 0.0
    assert vc["var_mean"] == pytest.approx((2.0 / 3) / 8)
    # the acquisition mean square is replaced by the residual one; nothing is left
    # for the clips
    assert vc["acquisition_part"] == pytest.approx((2.0 / 3) / 8) and vc["clip_part"] == 0.0
    lo, hi = rp._components_interval(0.5, z, 0.05)
    assert hi - 0.5 == pytest.approx(rp.t_quantile(1, 0.975) * ((2.0 / 3) / 8) ** 0.5)
    same = rp.variance_components(np.ones((3, 4)))
    assert same["var_mean"] is None


def test_clip_mean_square_below_the_residual_one():
    # an acquisition effect and no clip effect: ms_run 18, ms_clip 0, ms_res 2/3
    z = np.array([[1.0, 0.0, 1.0, 0.0], [3.0, 4.0, 3.0, 4.0]])
    vc = rp.variance_components(z)
    assert vc["clip_sd"] == 0.0
    assert vc["acquisition_sd"] == pytest.approx(((18 - 2.0 / 3) / 4) ** 0.5)
    assert vc["var_mean"] == pytest.approx(18.0 / 8)
    assert vc["acquisition_part"] == pytest.approx(18.0 / 8) and vc["clip_part"] == 0.0


def test_acquisition_mean_square_below_the_residual_one_keeps_its_few_degrees_of_freedom():
    # A clip effect and no acquisition effect. The acquisition mean square is
    # replaced by the residual one and keeps the t quantile of K - 1 degrees of
    # freedom: with 3 acquisitions the interval is wider than the one of the
    # clips alone, which dropping the component gives.
    rng = np.random.default_rng(3)
    k, c, seen = 3, 40, 0
    for _ in range(200):
        z = rng.normal(0, 1.0, (1, c)) + rng.normal(0, 1.0, (k, c))
        ms_run, ms_clip, ms_res = _mean_squares(z)
        if not ms_run < ms_res < ms_clip:
            continue
        seen += 1
        vc = rp.variance_components(z)
        assert vc["acquisition_sd"] == 0.0 and vc["clip_sd"] > 0
        assert vc["var_mean"] == pytest.approx(ms_clip / (k * c))
        assert vc["acquisition_part"] == pytest.approx(ms_res / (k * c))
        lo, hi = rp._components_interval(0.0, z, 0.05)
        tk, tc = rp.t_quantile(k - 1, 0.975), rp.t_quantile(c - 1, 0.975)
        assert hi == pytest.approx(((tk ** 2 * ms_res + tc ** 2 * (ms_clip - ms_res))
                                    / (k * c)) ** 0.5)
        assert hi > tc * (ms_clip / (k * c)) ** 0.5
    assert seen > 20


def test_linearized_values_by_hand_with_several_events_per_clip():
    # clip x: 1 event, clip y: 3 events, the same in both acquisitions
    res = _valued({"a": [[[1.0], [1.0, 1.0, 0.0]], [[0.0], [1.0, 1.0, 1.0]]]})
    _, clips, tables = rp.event_tables(res)
    s, n = tables["a"]
    assert s.tolist() == [[1.0, 2.0], [0.0, 3.0]] and n.tolist() == [[1.0, 3.0], [1.0, 3.0]]
    # value of the system: 6 / 8; mean number of events per clip: 2
    z = rp._linearized(s, n)
    assert z.tolist() == [[0.125, -0.125], [-0.375, 0.375]]
    # with one event per clip it is the value of the clip minus the value of the system
    one = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    assert np.allclose(rp._linearized(one, np.ones((2, 3))), one - 5.0 / 6)
    # not defined when the acquisitions differ in their events, or for one acquisition
    assert rp._linearized(s, np.array([[1.0, 3.0], [1.0, 2.0]])) is None
    assert rp._linearized(s[:1], n[:1]) is None


def test_percentile_takes_half_of_alpha_on_each_side():
    lo, hi = rp._percentile(np.arange(1001.0), 0.1)
    assert (lo, hi) == (50.0, 950.0)
    lo, hi = rp._percentile(np.array([np.nan, 1.0, 2.0, 3.0]), 0.5)
    assert (lo, hi) == (1.5, 2.5)
    assert rp._percentile(np.array([np.nan]), 0.05) is None


def test_acquisition_effect_p_by_hand():
    rng = np.random.default_rng(0)
    # acquisitions far apart: no shuffle reaches the observed SD, p = 1 / (n + 1)
    z = np.array([[0.0], [10.0]]) + rng.normal(0, 0.01, (2, 40))
    assert rp.acquisition_effect(z, n_perm=99)["p"] == pytest.approx(1 / 100)
    # the same values in every acquisition: every shuffle equals the observed SD
    same = np.tile(rng.normal(0, 1, (1, 40)), (3, 1))
    assert rp.acquisition_effect(same, n_perm=99)["p"] == 1.0


def test_judge_three_ways():
    assert rp.judge([0.02, 0.3], 0.1) == rp.DIFFERENT
    assert rp.judge([-0.3, -0.02], 0.1) == rp.DIFFERENT
    assert rp.judge([-0.05, 0.08], 0.1) == rp.EQUIVALENT
    assert rp.judge([-0.05, 0.2], 0.1) == rp.UNDETERMINED
    assert rp.judge(None, 0.1) is None
    # a difference that is there and is smaller than the margin is a difference
    assert rp.judge([0.02, 0.08], 0.1) == rp.DIFFERENT


def test_clear_difference_and_equivalence():
    res = _results({"low": 0.2, "high": 0.7, "high2": 0.7}, n_runs=6, n_clips=400, seed=1)
    r = rp.compare_runs(res, margin=0.1, n_boot=2000, n_perm=200,
                        models=["low", "high", "high2"])
    by = {(d["a"], d["b"]): d for d in r["differences"]}
    assert by[("low", "high")]["statement"] == rp.DIFFERENT
    assert by[("low", "high")]["difference"] == pytest.approx(-0.5, abs=0.06)
    assert by[("high", "high2")]["statement"] == rp.EQUIVALENT
    assert r["settings"]["n_pairs"] == 3
    assert r["settings"]["pair_level"] == pytest.approx(1 - 0.05 / 3)
    low = r["systems"]["low"]
    assert low["interval"][0] < low["value"] < low["interval"][1]
    assert len(low["per_acquisition"]) == 6 and low["n_events"] == [400] * 6
    assert low["value"] == pytest.approx(np.mean(low["per_acquisition"]), abs=1e-4)
    assert not r["warnings"]


def test_few_clips_are_undetermined_not_equivalent():
    res = _results({"a": 0.5, "b": 0.5}, n_runs=2, n_clips=40, seed=2)
    d = rp.compare_runs(res, margin=0.1, n_boot=2000, n_perm=0)["differences"][0]
    assert d["statement"] == rp.UNDETERMINED


def test_pair_interval_is_wider_with_the_correction():
    res = _results({"a": 0.4, "b": 0.5, "c": 0.6}, n_runs=3, n_clips=150, seed=3)
    with_c = rp.compare_runs(res, margin=0.1, n_boot=2000, n_perm=0)
    without = rp.compare_runs(res, margin=0.1, n_boot=2000, n_perm=0, correction="none")
    for x, y in zip(with_c["differences"], without["differences"]):
        assert x["interval"][1] - x["interval"][0] > y["interval"][1] - y["interval"][0]
    assert without["settings"]["correction"] == "none"
    assert without["settings"]["pair_level"] == pytest.approx(0.95)


def test_variation_between_acquisitions_widens_the_interval():
    shift = {"a": [-0.15, 0.15, -0.1, 0.1, -0.12, 0.12]}
    steady = rp.compare_runs(_results({"a": 0.5}, n_runs=6, n_clips=300, seed=4),
                             margin=0.1, n_boot=2000, n_perm=500)["systems"]["a"]
    moving = rp.compare_runs(_results({"a": 0.5}, n_runs=6, n_clips=300, seed=4,
                                      run_shift=shift),
                             margin=0.1, n_boot=2000, n_perm=500)["systems"]["a"]
    assert moving["interval_from"] == "acquisition_and_clip"
    assert moving["interval"][1] - moving["interval"][0] > \
        2 * (steady["interval"][1] - steady["interval"][0])
    assert moving["acquisition_effect"]["p"] < 0.01
    assert moving["components"]["acquisition_sd"] > 0.08
    assert steady["components"]["acquisition_sd"] < 0.03
    # the clip bootstrap alone does not see it
    clip = moving["intervals"]["clip"]
    assert clip[1] - clip[0] < moving["interval"][1] - moving["interval"][0]


def test_one_acquisition_reports_the_clip_interval_and_says_so():
    r = rp.compare_runs(_results({"a": 0.3, "b": 0.8}, n_runs=1, n_clips=200, seed=5),
                        margin=0.1, n_boot=2000)
    assert any("one acquisition" in w for w in r["warnings"])
    a = r["systems"]["a"]
    assert a["interval_from"] == "clip" and a["intervals"]["acquisition_and_clip"] is None
    assert "acquisition_effect" not in a and "components" not in a
    assert r["differences"][0]["statement"] == rp.DIFFERENT


def test_acquisitions_with_different_events_fall_back_to_the_clip_interval():
    res = _results({"a": 0.5, "b": 0.5}, n_runs=3, n_clips=60, seed=6)
    res[2]["events"] = [e for e in res[2]["events"]
                        if not (e["model"] == "a" and e["clip"] == "clip007")]
    r = rp.compare_runs(res, margin=0.1, n_boot=1000, n_perm=0)
    assert any("do not have the same events for: a" in w for w in r["warnings"])
    assert r["systems"]["a"]["interval_from"] == "clip"
    assert r["systems"]["b"]["intervals"]["acquisition_and_clip"] is not None
    assert r["differences"][0]["intervals"]["acquisition_and_clip"] is None
    assert r["systems"]["a"]["n_events"] == [60, 60, 59]
    # the clip interval leaves the acquisitions out: reported, and nothing is stated
    d = r["differences"][0]
    assert d["interval_from"] == "clip" and d["interval"] is not None
    assert d["statement"] is None
    assert any("no statement is made" in w and "--common-clips" in w for w in r["warnings"])
    assert "| a − b |" in rp.format_report(r) and "| clip | - |" in rp.format_report(r)
    c = rp.compare_runs(res, margin=0.1, n_boot=1000, n_perm=0, common_clips=True)
    assert c["n_clips"] == 59 and c["differences"][0]["statement"] is not None
    assert c["differences"][0]["intervals"]["acquisition_and_clip"] is not None


def test_common_clips_keeps_the_clips_with_the_same_number_of_events():
    # two events per clip; one event of one clip is missing in one acquisition
    res = _results({"a": 0.5, "b": 0.5}, n_runs=3, n_clips=60, seed=6, events_per_clip=2)
    res[1]["events"] = [e for e in res[1]["events"]
                        if not (e["model"] == "a" and e["clip"] == "clip007"
                                and e["event_index"] == 1)]
    r = rp.compare_runs(res, margin=0.1, n_boot=500, n_perm=0)
    assert r["n_clips"] == 60 and r["differences"][0]["statement"] is None
    c = rp.compare_runs(res, margin=0.1, n_boot=500, n_perm=0, common_clips=True)
    assert c["n_clips"] == 59 and c["systems"]["a"]["n_events"] == [118, 118, 118]
    assert c["differences"][0]["intervals"]["acquisition_and_clip"] is not None
    assert c["differences"][0]["statement"] is not None
    assert any("1 clip(s) without the same events" in w for w in c["warnings"])


def test_same_seed_same_numbers_and_added_system_keeps_the_draws():
    res = _results({"a": 0.4, "b": 0.6}, n_runs=3, n_clips=80, seed=7)
    r1 = rp.compare_runs(res, margin=0.1, n_boot=1000, n_perm=200)
    r2 = rp.compare_runs(res, margin=0.1, n_boot=1000, n_perm=200)
    assert r1 == r2
    only_a = rp.compare_runs(res, margin=0.1, n_boot=1000, n_perm=200, models=["a"])
    assert only_a["systems"]["a"] == r1["systems"]["a"]
    assert only_a["differences"] == []
    # the interval of a system does not depend on how many pairs are compared
    res3 = _results({"a": 0.4, "b": 0.6, "c": 0.5}, n_runs=3, n_clips=80, seed=7)
    r3 = rp.compare_runs(res3, margin=0.1, n_boot=1000, n_perm=200)
    alone = rp.compare_runs(res3, margin=0.1, n_boot=1000, n_perm=200, models=["a"])
    assert r3["settings"]["n_pairs"] == 3 and r3["systems"]["a"] == alone["systems"]["a"]


def test_arguments_are_checked():
    res = _results({"a": 0.5}, n_runs=2, n_clips=10)
    for bad in (0, -0.1, float("nan"), float("inf"), True, "0.1"):
        with pytest.raises(ValueError, match="margin"):
            rp.compare_runs(res, margin=bad)
    with pytest.raises(ValueError, match="level"):
        rp.compare_runs(res, margin=0.1, level=1.0)
    with pytest.raises(ValueError, match="correction"):
        rp.compare_runs(res, margin=0.1, correction="holm")
    with pytest.raises(ValueError, match="no acquisitions"):
        rp.compare_runs([], margin=0.1)


def test_t_quantile_against_tables():
    # two-sided 95 % (standard tables)
    for df, want in ((1, 12.7062), (2, 4.3027), (5, 2.5706), (10, 2.2281), (30, 2.0423),
                     (120, 1.9799)):
        assert rp.t_quantile(df, 0.975) == pytest.approx(want, abs=2e-4)
    assert rp.t_quantile(1e7, 0.975) == pytest.approx(1.95996, abs=1e-4)
    # 1 degree of freedom is the Cauchy distribution: tan(pi (p - 1/2)), far in the tail too
    for p in (0.9, 1 - 0.05 / 12, 1 - 0.05 / 380, 1 - 1e-6):
        assert rp.t_quantile(1, p) == pytest.approx(np.tan(np.pi * (p - 0.5)), rel=1e-6)
    # 2 degrees of freedom has a closed form as well
    for p in (0.975, 1 - 0.05 / 12):
        a = 2 * p - 1
        assert rp.t_quantile(2, p) == pytest.approx(a * (2 / (1 - a * a)) ** 0.5, rel=1e-8)
    assert rp.t_quantile(7.5, 0.975) < rp.t_quantile(7.0, 0.975)      # non-integer df
    with pytest.raises(ValueError):
        rp.t_quantile(5, 0.4)


def test_components_interval_covers_the_true_mean_on_simulated_tables():
    # acquisitions x clips with both effects; nominal 95 %
    rng = np.random.default_rng(0)
    hit, sims, k, c = 0, 400, 8, 60
    for _ in range(sims):
        z = (rng.normal(0, 0.03, (k, 1)) + rng.normal(0, 0.3, (1, c))
             + rng.normal(0, 0.5, (k, c)))
        lo, hi = rp._components_interval(float(z.mean()), z, 0.05)
        hit += lo <= 0.0 <= hi
    assert 0.92 <= hit / sims <= 0.985


def test_components_interval_covers_with_two_acquisitions_that_differ():
    # Two acquisitions with a real difference between them: the acquisition
    # component is estimated at 0 in about 3 tables of 10. Dropping it there
    # covers the true mean in about 87 % of the tables; the interval must not.
    rng = np.random.default_rng(0)
    hit, sims, k, c = 0, 300, 2, 200
    for _ in range(sims):
        z = (rng.normal(0, 0.1, (k, 1)) + rng.normal(0, 0.2, (1, c))
             + rng.normal(0, 0.6, (k, c)))
        lo, hi = rp._components_interval(float(z.mean()), z, 0.05)
        hit += lo <= 0.0 <= hi
    assert hit / sims >= 0.96


def test_components_interval_covers_with_two_acquisitions_and_a_small_residual():
    # The residual is small next to the difference between the acquisitions, and
    # the two acquisitions sometimes agree by chance. One t quantile with
    # Satterthwaite's degrees of freedom covers the true mean in about 88 % of
    # these tables (docs/design/compare_runs_coverage.txt); the interval must not
    # depend on how far apart the two acquisitions happen to be.
    rng = np.random.default_rng(0)
    hit, sims, k, c = 0, 600, 2, 200
    for _ in range(sims):
        z = (rng.normal(0, 0.1, (k, 1)) + rng.normal(0, 0.2, (1, c))
             + rng.normal(0, 0.1, (k, c)))
        lo, hi = rp._components_interval(float(z.mean()), z, 0.05)
        hit += lo <= 0.0 <= hi
    assert hit / sims >= 0.93


def test_values_that_are_not_numbers_and_repeated_events():
    res = _results({"a": 0.4, "b": 0.6}, n_runs=2, n_clips=30, seed=17)
    for bad in (True, "1"):
        broken = json.loads(json.dumps(res))
        broken[1]["events"][3]["pause_response"] = bad
        with pytest.raises(ValueError, match="acquisition 2: 'pause_response' is not a number"):
            rp.compare_runs(broken, margin=0.1, n_boot=200, n_perm=0)
    twice = json.loads(json.dumps(res))
    twice[0]["events"] += twice[0]["events"][:5]
    r = rp.compare_runs(twice, margin=0.1, n_boot=200, n_perm=0)
    assert any("5 event(s) have the system, clip and event_index of another event" in w
               for w in r["warnings"])
    assert not any("event_index" in w
                   for w in rp.compare_runs(res, margin=0.1, n_boot=200, n_perm=0)["warnings"])


def test_two_systems_with_the_same_table_are_reported():
    rng = np.random.default_rng(18)
    a = (rng.random((3, 50)) < 0.5).astype(float)
    r = rp.compare_runs(_valued({"a": a, "b": a.copy(), "c": 1 - a}), margin=0.1,
                        n_boot=500, n_perm=0)
    same = [w for w in r["warnings"] if "systems with the same value on every clip" in w]
    assert len(same) == 1 and ": a and b;" in same[0]
    d = r["differences"][0]
    assert (d["a"], d["b"]) == ("a", "b") and d["interval"] == [0.0, 0.0]
    assert d["projection"]["acquisition_sd"] == 0
    assert "estimated at 0 for: a − b" in rp.format_report(r)


def test_a_constant_difference_has_no_variation_left_by_rounding():
    rng = np.random.default_rng(19)
    a = rng.normal(0.5, 0.3, (3, 40))
    d = rp.compare_runs(_valued({"a": a, "b": a + 0.05}), margin=0.01, n_boot=500,
                        n_perm=0)["differences"][0]
    assert d["interval"] == pytest.approx([-0.05, -0.05], abs=1e-12)
    assert d["projection"]["acquisition_sd"] == 0 and d["projection"]["limit"] == 0


def test_report_keeps_the_digits_of_small_values():
    rng = np.random.default_rng(20)
    a = rng.normal(0.002, 0.0005, (1, 40)) + rng.normal(0, 0.0003, (3, 40))
    b = rng.normal(0.003, 0.0005, (1, 40)) + rng.normal(0, 0.0003, (3, 40))
    r = rp.compare_runs(_valued({"a": a, "b": b}), margin=0.0005, n_boot=500, n_perm=0)
    text = rp.format_report(r)
    assert r["differences"][0]["projection"]["limit"] > 0
    assert "| 0.000 " not in text and " 0.000 |" not in text and "±0.000 |" not in text
    assert rp._n(0.00123456) == "0.00123" and rp._n(-0.00123456, signed=True) == "-0.00123"
    assert rp._n(0.5) == "0.500" and rp._n(0.0) == "0.000" and rp._n(None) == "-"
    assert rp._n(0.25, signed=True) == "+0.250"


def test_cli_writes_the_report(tmp_path, capsys):
    paths = []
    for i, res in enumerate(_results({"a": 0.2, "b": 0.7}, n_runs=3, n_clips=100, seed=8)):
        p = tmp_path / f"run{i + 1}.json"
        p.write_text(json.dumps(res), encoding="utf-8")
        paths.append(str(p))
    out = tmp_path / "out"
    rc = main(["compare-runs", *paths, "--margin", "0.1", "--out", str(out),
               "--bootstrap", "500", "--permutations", "100"])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "| a − b |" in printed and "different" in printed
    saved = json.loads((out / "compare_runs.json").read_text(encoding="utf-8"))
    assert saved["n_acquisitions"] == 3 and saved["acquisitions"] == paths
    assert saved["settings"]["margin"] == 0.1
    assert (out / "compare_runs.md").read_text(encoding="utf-8").strip() == printed.strip()


def test_cli_reports_bad_input(tmp_path, capsys):
    assert main(["compare-runs", str(tmp_path / "missing.json"), "--margin", "0.1"]) == 2
    assert "fdbja compare-runs:" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["compare-runs", str(tmp_path / "missing.json")])     # --margin is required


def test_on_the_results_of_the_dummy_pipeline(tmp_path):
    """Two acquisitions of the synthetic corpus, scored by ``score-offline``: the
    files that the command is meant to read. The baselines are deterministic, so
    the two acquisitions agree and the intervals have no width."""
    import importlib.util
    import os

    import yaml

    from fdbja.config import Config
    from fdbja.data.reconstruct import reconstruct
    from fdbja.report import write_json
    from fdbja.runner import run_infer, run_transcribe, score_offline

    dummy = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "examples", "dummy")

    def load(name):
        spec = importlib.util.spec_from_file_location(
            f"_dummy_{name}", os.path.join(dummy, f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    load("make_dummy_corpus").make_dummy_corpus(str(tmp_path / "zoom1"), n_sessions=4, seed=0)
    load("energy_asr")
    with open(os.path.join(dummy, "config.yaml"), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["corpus"] = {"zoom1_root": str(tmp_path / "zoom1"), "eval_dir": str(tmp_path / "eval")}
    raw["detection"]["clips_per_task"] = 3
    quiet = lambda *a, **k: None  # noqa: E731
    paths = []
    for k in (1, 2):
        raw["output"]["dir"] = str(tmp_path / f"run{k}")
        config = Config(raw)
        if k == 1:
            reconstruct(config, log=quiet)
            run_infer(config, log=quiet)
            run_transcribe(config, log=quiet)
        write_json(score_offline(config, log=quiet), str(tmp_path / f"run{k}"))
        paths.append(str(tmp_path / f"run{k}" / "results.json"))

    r = rp.run(paths, 0.1, task="smooth_tt", value="TO", n_boot=200, n_perm=50)
    assert r["n_acquisitions"] == 2 and r["n_clips"] == 3
    assert any("3 clips" in w for w in r["warnings"])
    d = r["differences"][0]
    assert {d["a"], d["b"]} == {"always_talk_baseline", "silence_baseline"}
    assert r["systems"]["silence_baseline"]["value"] == 0.0
    assert r["systems"]["silence_baseline"]["interval"] == [0.0, 0.0]
    # the baselines give the same events twice: reported, since it also is what
    # the same file given under two names looks like
    assert any("the same value on every clip" in w for w in r["warnings"])
    values = {e["task"]: sorted(k for k in e if k not in ("task", "model", "clip"))
              for e in json.load(open(paths[0], encoding="utf-8"))["events"]}
    assert "pause_response" in values["pause"], values
    # the conditions that compare-runs looks at are the ones score-offline writes
    written = set(json.load(open(paths[0], encoding="utf-8")))
    optional = {"vapd_boundary_settings", "alpha_calibration"}   # only when switched on
    assert set(rp.SCORING_KEYS) - optional <= written, set(rp.SCORING_KEYS) - written
    assert r["scoring"]["differing"] == [] and "boundaries" in r["scoring"]["shared"]
    # the per-system backends are looked up under the names of the compared systems
    assert set(r["scoring"]["shared"]["asr_by_model"]) == {
        "smooth_tt/always_talk_baseline", "smooth_tt/silence_baseline"}
    assert rp.run(paths, 0.1, n_boot=200, n_perm=0)["n_acquisitions"] == 2


def test_projection_matches_the_interval_at_the_current_number_and_shrinks():
    rng = np.random.default_rng(1)
    k, c = 4, 80
    z = rng.normal(0, 0.05, (k, 1)) + rng.normal(0, 0.3, (1, c)) + rng.normal(0, 0.5, (k, c))
    lo, hi = rp._components_interval(0.0, z, 0.05)
    pr = rp.projected_half_widths(z, 0.05, [2, 4, 8, 16, 1000])
    hw = pr["half_width"]
    assert hw["4"] == pytest.approx((hi - lo) / 2, rel=1e-5)     # same formula at K = 4
    assert pr["now"] == hw["4"]
    assert hw["2"] > hw["4"] > hw["8"] > hw["16"] > hw["1000"] >= pr["limit"] > 0
    many = rp.projected_half_widths(z, 0.05, [10 ** 7])["half_width"][str(10 ** 7)]
    assert many == pytest.approx(pr["limit"], rel=1e-3)
    clip_sd = rp.variance_components(z)["clip_sd"]
    assert pr["limit"] == pytest.approx(rp.t_quantile(c - 1, 0.975) * clip_sd / c ** 0.5,
                                        rel=1e-5)
    # no clip component: nothing is left for many acquisitions
    flat = rng.normal(0, 0.5, (k, c))
    flat -= flat.mean(axis=0, keepdims=True)
    assert rp.projected_half_widths(flat, 0.05, [8])["limit"] == 0.0
    assert rp.projected_half_widths(z, 0.05, [1, 3])["half_width"].keys() == {"3"}


def test_projection_is_reported_for_pairs_and_can_be_skipped():
    res = _results({"a": 0.4, "b": 0.5}, n_runs=3, n_clips=90, seed=9)
    d = rp.compare_runs(res, margin=0.1, n_boot=500, n_perm=0)["differences"][0]
    assert list(d["projection"]["half_width"]) == ["3", "5", "8", "12", "20"]
    comp = d["intervals"]["acquisition_and_clip"]
    assert d["projection"]["half_width"]["3"] == pytest.approx((comp[1] - comp[0]) / 2, rel=1e-4)
    assert d["projection"]["now"] == d["projection"]["half_width"]["3"]
    text = rp.format_report(rp.compare_runs(res, margin=0.1, n_boot=500, n_perm=0))
    assert "limit" in text and f"| a − b | ±{d['projection']['now']:.3f} |" in text
    off = rp.compare_runs(res, margin=0.1, n_boot=500, n_perm=0, project=())
    assert "projection" not in off["differences"][0]
    one = rp.compare_runs(res[:1], margin=0.1, n_boot=500)
    assert "projection" not in one["differences"][0]


def test_projection_says_when_the_acquisition_component_is_estimated_at_zero():
    shift = {"a": [-0.2, 0.0, 0.2]}
    moving = rp.compare_runs(_results({"a": 0.4, "b": 0.5}, n_runs=3, n_clips=90, seed=9,
                                      run_shift=shift), margin=0.1, n_boot=500, n_perm=0)
    assert moving["differences"][0]["projection"]["acquisition_sd"] > 0.1
    assert "estimated at 0 for" not in rp.format_report(moving)
    notes = 0
    for seed in range(6):
        r = rp.compare_runs(_results({"a": 0.4, "b": 0.5}, n_runs=3, n_clips=90, seed=seed),
                            margin=0.1, n_boot=500, n_perm=0)
        zero = r["differences"][0]["projection"]["acquisition_sd"] == 0
        assert ("estimated at 0 for: a − b" in rp.format_report(r)) == zero
        notes += zero
    assert notes >= 1


def test_differences_are_paired_over_clips():
    # b is a + 0.05 on every clip; the clips differ a lot. Paired, the difference
    # has no spread at all; the values of the systems do.
    rng = np.random.default_rng(11)
    a = np.tile(rng.normal(0.5, 0.3, (1, 60)), (2, 1))
    r = rp.compare_runs(_valued({"a": a, "b": a + 0.05}), margin=0.01, n_boot=500, n_perm=0)
    d = r["differences"][0]
    assert d["interval"] == pytest.approx([-0.05, -0.05], abs=1e-9)
    assert d["statement"] == rp.DIFFERENT
    wide = r["systems"]["a"]["interval"]
    assert wide[1] - wide[0] > 0.1


def test_statement_is_decided_before_rounding():
    # values of the order of 1e-5: nothing may be decided on numbers rounded to 4 decimals
    rng = np.random.default_rng(12)
    a = 2e-5 + rng.normal(0, 1e-6, (4, 50))
    b = 1e-5 + rng.normal(0, 1e-6, (4, 50))
    r = rp.compare_runs(_valued({"a": a, "b": b}), margin=1e-6, n_boot=1000, n_perm=0)
    d = r["differences"][0]
    assert d["statement"] == rp.DIFFERENT
    assert 0.8e-5 < d["interval"][0] < 1e-5 < d["interval"][1] < 1.2e-5
    same = rp.compare_runs(_valued({"a": a, "b": a + rng.normal(0, 1e-8, (4, 50))}),
                           margin=1e-6, n_boot=1000, n_perm=0)
    assert same["differences"][0]["statement"] == rp.EQUIVALENT
    assert rp._r(0.123456789) == 0.123457 and rp._r(1.23456789e-5) == 1.23457e-5
    assert rp._r(float("nan")) is None and rp._r(None) is None


def test_scoring_conditions_are_recorded_and_differences_reported():
    from fdbja import __version__

    res = _results({"a": 0.3, "b": 0.5}, n_runs=3, n_clips=40)
    for r in res:
        r.update({"toolkit_version": "0.0.1", "boundaries": "audio", "asr": "x"})
    rep = rp.compare_runs(res, 0.1, n_boot=200, n_perm=0)
    # the version that ran compare-runs, not the one that scored the acquisitions
    assert rep["toolkit_version"] == __version__ != "0.0.1"
    assert rep["scoring"] == {"shared": {"toolkit_version": "0.0.1", "boundaries": "audio",
                                         "asr": "x"}, "differing": [], "differing_not_used": []}
    assert not any("scored" in w for w in rep["warnings"])
    res[2]["boundaries"] = "transcript"
    rep = rp.compare_runs(res, 0.1, n_boot=200, n_perm=0)
    assert rep["scoring"]["differing"] == ["boundaries"]
    assert "boundaries" not in rep["scoring"]["shared"]
    assert any("not scored under the same conditions (boundaries)" in w for w in rep["warnings"])


def test_scoring_conditions_of_results_without_them():
    res = _results({"a": 0.3, "b": 0.5}, n_runs=3, n_clips=40)
    rep = rp.compare_runs(res, 0.1, n_boot=200, n_perm=0)
    assert rep["scoring"] == {"shared": {}, "differing": [], "differing_not_used": []}
    assert not any("scored" in w for w in rep["warnings"])
    res[1]["toolkit_version"] = "0.2.0"          # only one acquisition says how it was scored
    rep = rp.compare_runs(res, 0.1, n_boot=200, n_perm=0)
    assert rep["scoring"]["differing"] == ["toolkit_version"]
    assert any("(toolkit_version)" in w for w in rep["warnings"])


def test_scoring_conditions_look_at_the_compared_task_and_systems():
    def acquisitions(value):
        res = _results({"a": 0.3, "b": 0.5}, n_runs=3, n_clips=40, value=value)
        for r in res:
            r.update({"asr": "backendA", "asr_by_model": {
                "pause/a": "backendA", "pause/b": "backendA", "smooth_tt/a": "backendA"}})
        return res

    # a system that is not compared, and another task: no warning
    res = acquisitions("TO")
    res[2]["asr_by_model"] = dict(res[2]["asr_by_model"], **{"pause/c": "backendB",
                                                             "smooth_tt/a": "backendB"})
    res[2]["asr"] = "backendA, backendB"
    rep = rp.compare_runs(res, 0.1, value="TO", models=["a", "b"], n_boot=200, n_perm=0)
    assert rep["scoring"]["differing"] == [] and rep["scoring"]["differing_not_used"] == []
    assert rep["scoring"]["shared"]["asr_by_model"] == {"pause/a": "backendA",
                                                        "pause/b": "backendA"}
    assert not any("scored" in w for w in rep["warnings"])

    # a compared system of the compared task: reported for a value that uses transcripts
    res = acquisitions("TO")
    res[2]["asr_by_model"] = dict(res[2]["asr_by_model"], **{"pause/b": "backendB"})
    res[2]["asr"] = "backendA, backendB"
    rep = rp.compare_runs(res, 0.1, value="TO", n_boot=200, n_perm=0)
    assert rep["scoring"]["differing"] == ["asr_by_model"]
    assert any("(asr_by_model)" in w for w in rep["warnings"])

    # the same difference for the value decided on the audio alone: recorded, no warning
    res = acquisitions("pause_response")
    res[2]["asr_by_model"] = dict(res[2]["asr_by_model"], **{"pause/b": "backendB"})
    res[2]["asr"] = "backendA, backendB"
    res[0]["vap_checkpoint"] = "model.pt (sha256 000000000000)"
    rep = rp.compare_runs(res, 0.1, n_boot=200, n_perm=0)
    assert rep["scoring"]["differing"] == []
    assert rep["scoring"]["differing_not_used"] == ["asr", "asr_by_model", "vap_checkpoint"]
    assert not any("scored" in w for w in rep["warnings"])

    # without asr_by_model in every acquisition, the summary line is what is compared
    res = acquisitions("TO")
    for r in res:
        del r["asr_by_model"]
    res[2]["asr"] = "backendB"
    rep = rp.compare_runs(res, 0.1, value="TO", n_boot=200, n_perm=0)
    assert rep["scoring"]["differing"] == ["asr"]


def test_scoring_conditions_include_the_boundary_weighting():
    res = _results({"a": 0.3, "b": 0.5}, n_runs=2, n_clips=40, value="vapd_boundary")
    res[0]["vapd_boundary_settings"] = {"tau_seconds": 2.0, "tasks": ["pause"]}
    res[1]["vapd_boundary_settings"] = {"tau_seconds": 5.0, "tasks": ["pause"]}
    rep = rp.compare_runs(res, 0.1, value="vapd_boundary", n_boot=200, n_perm=0)
    assert rep["scoring"]["differing"] == ["vapd_boundary_settings"]


def test_cli_version(capsys):
    from fdbja import __version__

    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"fdbja {__version__}"


def test_one_clip_is_refused():
    with pytest.raises(ValueError, match="1 clip.*at least 2"):
        rp.compare_runs(_results({"a": 0.3, "b": 0.8}, n_runs=3, n_clips=1), margin=0.1)


def test_values_that_are_not_finite_are_left_out_and_reported():
    res = _results({"a": 0.5, "b": 0.5}, n_runs=3, n_clips=40, seed=13)
    res[0]["events"][3]["pause_response"] = float("nan")
    res[1]["events"][5]["pause_response"] = float("inf")
    r = rp.compare_runs(res, margin=0.1, n_boot=500, n_perm=0)
    assert any("2 event(s)" in w and "not a finite number" in w for w in r["warnings"])
    assert r["systems"]["a"]["n_events"] == [39, 39, 40]
    json.dumps(r, allow_nan=False)            # nothing that is not JSON
    rp.format_report(r)


def test_input_that_is_not_a_results_file_is_refused():
    good = _results({"a": 0.5}, n_runs=1, n_clips=5)[0]
    with pytest.raises(ValueError, match="acquisition 2 is not a results.json"):
        rp.compare_runs([good, [1, 2]], margin=0.1)
    with pytest.raises(ValueError, match="acquisition 1 is not a results.json"):
        rp.compare_runs([{"events": {"a": 1}}], margin=0.1)
    with pytest.raises(ValueError, match="acquisition 1: an event of 'pause' has no model"):
        rp.compare_runs([{"events": [{"task": "pause", "model": "a", "pause_response": 1}]}],
                        margin=0.1)
    with pytest.raises(ValueError, match="'pause_response' is not a number"):
        rp.compare_runs([{"events": [{"task": "pause", "model": "a", "clip": "x",
                                      "pause_response": "yes"}]}], margin=0.1)
    with pytest.raises(ValueError, match="cannot be negative"):
        rp.compare_runs([good], margin=0.1, n_boot=-1)


def test_a_system_or_a_file_given_twice(tmp_path):
    res = _results({"a": 0.4, "b": 0.6}, n_runs=2, n_clips=40, seed=14)
    with pytest.raises(ValueError, match="named more than once: a"):
        rp.compare_runs(res, margin=0.1, models=["a", "b", "a"])
    p = tmp_path / "r.json"
    p.write_text(json.dumps(res[0]), encoding="utf-8")
    with pytest.raises(ValueError, match="the same file is given more than once"):
        rp.run([str(p), str(tmp_path / "." / "r.json")], 0.1)
    r = rp.compare_runs([res[0], res[1], res[0]], margin=0.1, n_boot=500, n_perm=0)
    assert any("the same value on every clip" in w and "1 and 3" in w for w in r["warnings"])
    assert not any("the same value on every clip" in w
                   for w in rp.compare_runs(res, margin=0.1, n_boot=500, n_perm=0)["warnings"])


def test_systems_on_different_clips_are_reported_and_can_be_restricted():
    res = _results({"a": 0.5, "b": 0.5}, n_runs=3, n_clips=60, seed=6)
    for run in res:           # b has no event on clip007 in any acquisition
        run["events"] = [e for e in run["events"]
                         if not (e["model"] == "b" and e["clip"] == "clip007")]
    r = rp.compare_runs(res, margin=0.1, n_boot=500, n_perm=0)
    assert r["n_clips"] == 60 and not r["common_clips"]
    assert any("not have events on the same clips (b: 59 of 60 clips)" in w
               for w in r["warnings"])
    c = rp.compare_runs(res, margin=0.1, n_boot=500, n_perm=0, common_clips=True)
    assert c["n_clips"] == 59 and c["common_clips"]
    assert c["systems"]["a"]["n_events"] == [59, 59, 59]
    assert any("1 clip(s) without the same events" in w for w in c["warnings"])
    assert not any("on the same clips" in w for w in c["warnings"])
    # a clip missing in one acquisition only is dropped as well
    res[2]["events"] = [e for e in res[2]["events"]
                        if not (e["model"] == "a" and e["clip"] == "clip010")]
    c = rp.compare_runs(res, margin=0.1, n_boot=500, n_perm=0, common_clips=True)
    assert c["n_clips"] == 58
    assert c["differences"][0]["intervals"]["acquisition_and_clip"] is not None
    _, clips, _ = rp.event_tables(res, common_clips=True)
    assert "clip007" not in clips and "clip010" not in clips and len(clips) == 58
    nothing = [{"events": [e for e in run["events"] if (e["model"] == "a") == (i == 0)
                           or e["clip"] == "clip%03d" % i]} for i, run in enumerate(res[:2])]
    with pytest.raises(ValueError, match="no clip has the same events for every system"):
        rp.compare_runs(nothing, margin=0.1, common_clips=True)


def test_too_few_bootstrap_replicates_for_the_pair_level_are_reported():
    res = _results({"a": 0.3, "b": 0.5, "c": 0.6, "d": 0.7}, n_runs=2, n_clips=40, seed=15)
    few = rp.compare_runs(res, margin=0.1, n_boot=1000, n_perm=0)       # 6 pairs: 4.2 draws
    assert any("1000 bootstrap replicates leave 4.2" in w and "--bootstrap 3000" in w
               for w in few["warnings"])
    enough = rp.compare_runs(res, margin=0.1, n_boot=3000, n_perm=0)
    assert not any("bootstrap replicates leave" in w for w in enough["warnings"])


def test_cli_bad_contents_and_common_clips(tmp_path, capsys):
    res = _results({"a": 0.2, "b": 0.7}, n_runs=2, n_clips=40, seed=16)
    for run in res:
        run["events"] = [e for e in run["events"]
                         if not (e["model"] == "b" and e["clip"] == "clip003")]
    paths = []
    for i, run in enumerate(res):
        p = tmp_path / f"run{i + 1}.json"
        p.write_text(json.dumps(run), encoding="utf-8")
        paths.append(str(p))
    out = tmp_path / "out"
    assert main(["compare-runs", *paths, "--margin", "0.1", "--common-clips", "--out", str(out),
                 "--bootstrap", "500", "--permutations", "0"]) == 0
    saved = json.loads((out / "compare_runs.json").read_text(encoding="utf-8"))
    assert saved["n_clips"] == 39 and saved["common_clips"] is True
    capsys.readouterr()
    bad = tmp_path / "list.json"
    bad.write_text("[1, 2, 3]", encoding="utf-8")
    assert main(["compare-runs", str(bad), "--margin", "0.1"]) == 2
    assert "is not a results.json" in capsys.readouterr().err
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    assert main(["compare-runs", str(broken), "--margin", "0.1"]) == 2
    assert main(["compare-runs", paths[0], paths[0], "--margin", "0.1"]) == 2
    assert "more than once" in capsys.readouterr().err
    assert main(["compare-runs", *paths, "--margin", "0.1", "--model", "a", "a"]) == 2


def test_timeline_rule_is_a_scoring_condition():
    def acquisitions():
        res = _results({"a": 0.3, "b": 0.5}, n_runs=3, n_clips=40)
        for r in res:
            r["timeline_by_model"] = {"pause/a": "playout", "pause/b": "playout",
                                      "smooth_tt/a": "playout"}
        return res

    rep = rp.compare_runs(acquisitions(), 0.1, n_boot=200, n_perm=0)
    assert rep["scoring"]["differing"] == []
    assert rep["scoring"]["shared"]["timeline_by_model"] == {"pause/a": "playout",
                                                             "pause/b": "playout"}
    assert not any("timeline" in w for w in rep["warnings"])

    # one acquisition under another rule: reported, also for the value decided on the audio
    res = acquisitions()
    res[1]["timeline_by_model"]["pause/b"] = "concat"
    rep = rp.compare_runs(res, 0.1, n_boot=200, n_perm=0)
    assert rep["scoring"]["differing"] == ["timeline_by_model"]
    assert rep["scoring"]["differing_not_used"] == []
    assert any("(timeline_by_model)" in w for w in rep["warnings"])

    # another task, or a system that is not compared: no warning
    res = acquisitions()
    res[1]["timeline_by_model"].update({"smooth_tt/a": "concat", "pause/c": "arrival"})
    rep = rp.compare_runs(res, 0.1, models=["a", "b"], n_boot=200, n_perm=0)
    assert rep["scoring"]["differing"] == []

    # results written before the rule was kept, next to results that have it
    res = acquisitions()
    del res[0]["timeline_by_model"]
    rep = rp.compare_runs(res, 0.1, n_boot=200, n_perm=0)
    assert rep["scoring"]["differing"] == ["timeline_by_model"]


def test_systems_recorded_under_different_timeline_rules_give_a_warning():
    res = _results({"a": 0.3, "b": 0.5, "c": 0.4}, n_runs=3, n_clips=40)
    for r in res:
        r["timeline_by_model"] = {"pause/a": "playout", "pause/b": "concat", "pause/c": None}
    rep = rp.compare_runs(res, 0.1, n_boot=200, n_perm=0)
    assert rep["scoring"]["differing"] == []
    warned = [w for w in rep["warnings"] if "different timeline rules" in w]
    assert len(warned) == 1 and "a: playout, b: concat" in warned[0]
    assert not any("not confirmed" in w for w in rep["warnings"])
    # a system without a record says nothing about its rule
    rep = rp.compare_runs(res, 0.1, models=["a", "c"], n_boot=200, n_perm=0)
    assert not any("different timeline rules" in w for w in rep["warnings"])


def test_a_rule_that_the_scored_audio_does_not_confirm_gives_a_warning():
    res = _results({"a": 0.3, "b": 0.5}, n_runs=3, n_clips=40)
    for r in res:
        r["timeline_by_model"] = {
            "pause/a": "playout",
            "pause/b": "playout (the scored audio differs from the record)"}
    rep = rp.compare_runs(res, 0.1, n_boot=200, n_perm=0)
    # the same rule by name: no warning on different rules, one on the audio
    assert not any("different timeline rules" in w for w in rep["warnings"])
    warned = [w for w in rep["warnings"] if "not confirmed" in w]
    assert len(warned) == 1 and warned[0].split("for: ")[1].startswith("b;")
