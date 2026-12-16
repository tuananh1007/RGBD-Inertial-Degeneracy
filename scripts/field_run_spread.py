#!/usr/bin/env python3
"""
Run-to-run spread of Ours on field sequences that every run tracks (Section 5.6 of the paper): the largest distance
between any two of the five runs at the same time, with every run relative to its position at their common start.

usage: field_run_spread.py RESULTS_ROOT
"""
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
for site, seq in (('site_a', 'canbarry_28_1'), ('site_a', 'empty_1'), ('site_a', 'empty_2'), ('site_a', 'empty_3'),
                  ('site_b', 'Bolter_1'), ('site_b', 'Bolter_2'), ('site_b', 'Bolter_4')):
    T = [np.loadtxt(root / site / f's_ours_lin_r{r}' / f'{seq}_traj.txt') for r in range(1, 6)]
    a, b = max(t[0, 0] for t in T), min(t[-1, 0] for t in T); g = np.arange(a, b, 0.1)
    X = np.array([np.stack([np.interp(g, t[:, 0], t[:, i]) - np.interp(a, t[:, 0], t[:, i]) for i in (1, 2, 3)], 1) for t in T])
    d = np.linalg.norm(X[:, None] - X[None], axis=3)
    print(f'{seq}: {d.max():.1f} m, at the end {d[..., -1].max():.1f} m')
