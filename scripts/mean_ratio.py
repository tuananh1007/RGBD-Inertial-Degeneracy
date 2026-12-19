#!/usr/bin/env python3
"""
Mean-based ratios of the covariance comparison (Section 5.5 of the paper, Figure 5): per sequence the mean SE(3) ATE over
the runs of a variant divided by that of the reference, the geometric mean over sequences with the t interval on the
per-sequence log ratios, the exact Wilcoxon signed-rank p-value, and the runs above --thr metres.  ratio_ci.py is the
median-based counterpart (the pre-fixed reading rules use it).

  mean_ratio.py --ref s_ours_lin SWEEP/utmm/metrics.csv
"""
import argparse
import collections
import csv

import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument('metrics'); ap.add_argument('--ref', required=True); ap.add_argument('--thr', type=float, default=1.0)
a = ap.parse_args()
acc = collections.defaultdict(list)
for r in csv.DictReader(open(a.metrics)):
    acc[(r['seq'], r['variant'])].append(float(r['ate_se3']) if r['finite'] == '1' else np.inf)
seqs = sorted({s for s, _ in acc}); variants = sorted({v for _, v in acc})
print(f'reference {a.ref}: runs above {a.thr} m: {sum(x > a.thr for s in seqs for x in acc[(s, a.ref)])} of {sum(len(acc[(s, a.ref)]) for s in seqs)}')
for v in variants:
    if v == a.ref:
        continue
    d = np.array([np.log(np.mean(acc[(s, v)]) / np.mean(acc[(s, a.ref)])) for s in seqs])
    lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    over = sum(x > a.thr for s in seqs for x in acc[(s, v)]); n = sum(len(acc[(s, v)]) for s in seqs)
    print(f'{v:28s} lower {int((d < 0).sum())}/{len(d)}  ratio {np.exp(d.mean()):6.2f} [{np.exp(lo):5.2f}, {np.exp(hi):6.2f}]  Wilcoxon {stats.wilcoxon(d).pvalue:.3f}  runs > thr {over}/{n}')
