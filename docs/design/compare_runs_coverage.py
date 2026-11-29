"""Coverage of the acquisition x clip interval of ``fdbja compare-runs``.

Synthetic acquisitions x clips tables with normal acquisition, clip and residual
effects and a true mean of 0. Two rules for a mean square of the acquisitions
(or of the clips) that falls below the residual one:

- drop: the component is set to 0 and leaves the degrees of freedom
- keep: the mean square is replaced by the residual one and stays in the
  degrees of freedom, which are held at min(K - 1, C - 1) or more
  (what ``fdbja.repeated`` does)

    uv run python docs/design/compare_runs_coverage.py > docs/design/compare_runs_coverage.txt

Columns: acquisitions K, clips C, SD between acquisitions; share of tables with
the acquisition component at or below 0; coverage with drop and with keep;
median half-width over the true SD of the mean with drop and with keep.
Well under a minute on a laptop (numpy only).
"""
import numpy as np

from fdbja import repeated as rp

CLIP_SD, RESIDUAL_SD, TABLES, SEED = 0.2, 0.6, 4000, 1


def _t(df, p, cache={}):
    out = np.empty(len(df))
    for i, d in enumerate(df):
        key = (float(f"{float(d):.4g}"), p)
        if key not in cache:
            cache[key] = rp.t_quantile(max(key[0], 0.5), p)
        out[i] = cache[key]
    return out


def run(k, c, sa, alpha):
    rng = np.random.default_rng(SEED)
    z = (rng.normal(0, sa, (TABLES, k, 1)) + rng.normal(0, CLIP_SD, (TABLES, 1, c))
         + rng.normal(0, RESIDUAL_SD, (TABLES, k, c)))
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
    drop = _t(v ** 2 / den, 1 - alpha / 2) * np.sqrt(v / (k * c))
    mr, mc = np.maximum(r, e), np.maximum(cl, e)
    v2 = mr + mc - e
    den2 = mr ** 2 / (k - 1) + mc ** 2 / (c - 1) + e ** 2 / ((k - 1) * (c - 1))
    keep = _t(np.maximum(v2 ** 2 / den2, min(k - 1, c - 1)), 1 - alpha / 2) * np.sqrt(v2 / (k * c))
    # the rule of the package itself, on the first tables
    for i in range(20):
        lo, hi = rp._components_interval(float(g[i]), z[i], alpha)
        assert abs((hi - lo) / 2 - keep[i]) < 2e-3 * keep[i] + 1e-12, (k, c, sa, i)
    sd = np.sqrt(sa ** 2 / k + CLIP_SD ** 2 / c + RESIDUAL_SD ** 2 / (k * c))
    return (np.mean(a <= 0), np.mean(np.abs(g) <= drop), np.mean(np.abs(g) <= keep),
            np.median(drop) / sd, np.median(keep) / sd)


def main():
    print(f"clip SD {CLIP_SD}, residual SD {RESIDUAL_SD}, {TABLES} tables per row, seed {SEED}")
    for alpha, label in ((0.05, "95 % (one system or one pair)"),
                         (0.05 / 6, "99.17 % (each of 6 pairs, Bonferroni)")):
        print(f"\nlevel {label}")
        print(" K    C  acq SD | comp<=0 | cover drop  keep | half/SD drop   keep")
        for k in (2, 3, 5, 8, 12):
            for c in (60, 200):
                for sa in (0.0, 0.03, 0.1, 0.2):
                    tr, c1, c2, w1, w2 = run(k, c, sa, alpha)
                    print(f"{k:2d} {c:4d}   {sa:4.2f} |  {tr:.3f}  |      {c1:.3f} {c2:.3f} |"
                          f"       {w1:5.2f}  {w2:5.2f}")


if __name__ == "__main__":
    main()
