"""Coverage of the acquisition x clip interval of ``fdbja compare-runs``.

Synthetic acquisitions x clips tables with normal acquisition, clip and residual
effects and a true mean of 0. Three ways to turn the mean squares of the table
into an interval:

- drop: one t quantile with Satterthwaite's degrees of freedom; a component
  estimated below 0 is set to 0 and leaves the degrees of freedom
- keep: one t quantile with Satterthwaite's degrees of freedom; a mean square
  below the residual one is replaced by the residual one and stays in the
  degrees of freedom, which are held at min(K - 1, C - 1) or more
- parts: the part of the variance that the acquisitions estimate with the t
  quantile of K - 1 degrees of freedom, the part that the clips estimate with
  the one of C - 1 (what ``fdbja.repeated`` does)

    uv run python docs/design/compare_runs_coverage.py > docs/design/compare_runs_coverage.txt

Columns: acquisitions K, clips C, SD between acquisitions, residual SD; share of
tables with the acquisition component at or below 0; coverage with drop, keep
and parts; median half-width over the true SD of the mean with the three.
Every row has its own random tables; the two levels of a row use the same ones.
With 4000 tables the coverage of a row has a standard error of about 0.003 at
95 % and 0.0015 at 99.17 %, so the lowest of 120 rows sits below the level by
chance. The row with the lowest coverage of parts is therefore run again with
ten times the tables at each level.

A second block checks parts on values that are not normal: per clip the sum of
two 0/1 outcomes (as with the no-reaction rate + barge-in rate at pauses). Clip
i has the probabilities q1_i ~ Beta(mean 0.75, variance 0.03) and q2_i ~
Beta(mean 0.22, variance 0.03); the value of acquisition k on clip i is
Bernoulli(q1_i + a_k) + Bernoulli(q2_i) with a_k ~ N(0, acq SD) shared by the
clips of the acquisition (the probability is held within 0 to 1). The true mean
is taken from 4,000,000 draws. Columns: coverage and median half-width of parts
at the two levels.

About two minutes on a laptop (numpy only).
"""
import numpy as np

from fdbja import repeated as rp

CLIP_SD, TABLES, SEED = 0.2, 4000, 1
LEVELS = ((0.05, "95 % (one system or one pair)"),
          (0.05 / 6, "99.17 % (each of 6 pairs, Bonferroni)"))


def _t(df, p, cache={}):
    out = np.empty(len(df))
    for i, d in enumerate(df):
        key = (float(f"{float(d):.4g}"), p)
        if key not in cache:
            cache[key] = rp.t_quantile(max(key[0], 0.5), p)
        out[i] = cache[key]
    return out


BETA = ((0.75, 0.03), (0.22, 0.03))   # mean and variance over clips of the two probabilities


def _beta(rng, mean, var, size):
    s = mean * (1 - mean) / var - 1
    return rng.beta(mean * s, (1 - mean) * s, size)


def run_binary(k, c, sa):
    rng = np.random.default_rng([SEED, 7, k, c, round(sa * 100)])
    q1, q2 = (_beta(rng, m, v, (TABLES, 1, c)) for m, v in BETA)
    a = rng.normal(0, sa, (TABLES, k, 1))
    z = ((rng.random((TABLES, k, c)) < np.clip(q1 + a, 0, 1)).astype(float)
         + (rng.random((TABLES, k, c)) < q2))
    big = np.random.default_rng([SEED, 8, round(sa * 100)])
    n = 4_000_000
    truth = float(np.clip(_beta(big, *BETA[0], n) + big.normal(0, sa, n), 0, 1).mean()) + BETA[1][0]
    g, rm, cm = z.mean((1, 2)), z.mean(2), z.mean(1)
    r = c * ((rm - g[:, None]) ** 2).sum(1) / (k - 1)
    cl = k * ((cm - g[:, None]) ** 2).sum(1) / (c - 1)
    e = (((z - rm[:, :, None] - cm[:, None, :] + g[:, None, None]) ** 2).sum((1, 2))
         / ((k - 1) * (c - 1)))
    mr, mc = np.maximum(r, e), np.maximum(cl, e)
    out = []
    for alpha, _ in LEVELS:
        p = 1 - alpha / 2
        parts = np.sqrt((rp.t_quantile(k - 1, p) ** 2 * mr
                         + rp.t_quantile(c - 1, p) ** 2 * (mc - e)) / (k * c))
        for i in range(20):
            lo, hi = rp._components_interval(float(g[i]), z[i], alpha)
            assert abs((hi - lo) / 2 - parts[i]) < 1e-9 * parts[i] + 1e-15, (k, c, sa, i)
        out += [float(np.mean(np.abs(g - truth) <= parts)), float(np.median(parts))]
    return out


def run(k, c, sa, sr, again=0):
    rng = np.random.default_rng([SEED, k, c, round(sa * 100), round(sr * 100), again])
    z = (rng.normal(0, sa, (TABLES, k, 1)) + rng.normal(0, CLIP_SD, (TABLES, 1, c))
         + rng.normal(0, sr, (TABLES, k, c)))
    g, rm, cm = z.mean((1, 2)), z.mean(2), z.mean(1)
    r = c * ((rm - g[:, None]) ** 2).sum(1) / (k - 1)
    cl = k * ((cm - g[:, None]) ** 2).sum(1) / (c - 1)
    e = (((z - rm[:, :, None] - cm[:, None, :] + g[:, None, None]) ** 2).sum((1, 2))
         / ((k - 1) * (c - 1)))
    a, b = r - e, cl - e
    both = (a > 0) & (b > 0)
    v = np.where(both, r + cl - e, np.where(a > 0, r, np.where(b > 0, cl, e)))
    den = np.where(both, r ** 2 / (k - 1) + cl ** 2 / (c - 1) + e ** 2 / ((k - 1) * (c - 1)),
                   np.where(a > 0, r ** 2 / (k - 1),
                            np.where(b > 0, cl ** 2 / (c - 1), e ** 2 / ((k - 1) * (c - 1)))))
    mr, mc = np.maximum(r, e), np.maximum(cl, e)
    v2 = mr + mc - e
    den2 = mr ** 2 / (k - 1) + mc ** 2 / (c - 1) + e ** 2 / ((k - 1) * (c - 1))
    sd = np.sqrt(sa ** 2 / k + CLIP_SD ** 2 / c + sr ** 2 / (k * c))
    out = [np.mean(a <= 0)]
    for alpha, _ in LEVELS:
        p = 1 - alpha / 2
        drop = _t(v ** 2 / den, p) * np.sqrt(v / (k * c))
        keep = _t(np.maximum(v2 ** 2 / den2, min(k - 1, c - 1)), p) * np.sqrt(v2 / (k * c))
        parts = np.sqrt((rp.t_quantile(k - 1, p) ** 2 * mr
                         + rp.t_quantile(c - 1, p) ** 2 * (mc - e)) / (k * c))
        # the rule of the package itself, on the first tables
        for i in range(20):
            lo, hi = rp._components_interval(float(g[i]), z[i], alpha)
            assert abs((hi - lo) / 2 - parts[i]) < 1e-9 * parts[i] + 1e-15, (k, c, sa, sr, i)
        out.append([np.mean(np.abs(g) <= h) for h in (drop, keep, parts)]
                   + [np.median(h) / sd for h in (drop, keep, parts)])
    return out


def main():
    rows = [(k, c, sa, sr) + tuple(run(k, c, sa, sr))
            for k in (2, 3, 5, 8, 12) for c in (60, 200)
            for sr in (0.6, 0.2, 0.1) for sa in (0.0, 0.03, 0.1, 0.2)]
    print(f"clip SD {CLIP_SD}, {TABLES} tables per row, seed {SEED}")
    for j, (_, label) in enumerate(LEVELS):
        print(f"\nlevel {label}")
        print(" K    C  acq SD  res SD | comp<=0 | cover drop  keep parts |"
              " half/SD drop   keep  parts")
        for k, c, sa, sr, tr, *levels in rows:
            c1, c2, c3, w1, w2, w3 = levels[j]
            print(f"{k:2d} {c:4d}   {sa:4.2f}    {sr:4.2f} |  {tr:.3f}  |      {c1:.3f} {c2:.3f} "
                  f"{c3:.3f} |       {w1:5.2f}  {w2:5.2f}  {w3:5.2f}")
        cover = np.array([(r[5], r[6])[j][:3] for r in rows])
        print("lowest coverage: drop %.3f, keep %.3f, parts %.3f" % tuple(cover.min(0)))
        k, c, sa, sr = rows[int(cover[:, 2].argmin())][:4]
        more = np.mean([run(k, c, sa, sr, again)[1 + j][2] for again in range(1, 11)])
        print(f"the row with the lowest coverage of parts (K {k}, C {c}, acq SD {sa}, res SD {sr})"
              f" with {10 * TABLES} new tables: {more:.4f}")
        for kk in (2, 3, 5, 8, 12):
            sub = np.array([(r[5], r[6])[j] for r in rows if r[0] == kk])
            print(f"  K {kk:2d}: lowest coverage drop {sub[:, 0].min():.3f}, keep "
                  f"{sub[:, 1].min():.3f}, parts {sub[:, 2].min():.3f}; half-width of parts "
                  f"over keep {np.min(sub[:, 5] / sub[:, 4]):.2f} to "
                  f"{np.max(sub[:, 5] / sub[:, 4]):.2f}")

    print(f"\nvalues that are the sum of two 0/1 outcomes per clip, {TABLES} tables per row")
    print(" K    C  acq SD | 95 %: cover parts  half | 99.17 %: cover parts  half")
    rows = [(k, c, sa) + tuple(run_binary(k, c, sa))
            for k in (2, 3, 5, 8, 12) for c in (60, 200) for sa in (0.0, 0.03, 0.1)]
    for k, c, sa, c1, h1, c2, h2 in rows:
        print(f"{k:2d} {c:4d}   {sa:4.2f} |             {c1:.3f} {h1:5.3f} |"
              f"                {c2:.3f} {h2:5.3f}")
    print("lowest coverage of parts: %.3f at 95 %%, %.3f at 99.17 %%"
          % (min(r[3] for r in rows), min(r[5] for r in rows)))


if __name__ == "__main__":
    main()
