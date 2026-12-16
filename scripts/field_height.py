#!/usr/bin/env python3
"""
Height of the camera above the ground on the field flights, from the depth images alone: per frame, the dominant plane
among points of the lower half of the image within 4 m whose normal is within 25 degrees of the gravity direction the
accelerometer measures (0.3 s mean).  Frames without such a plane (at least 1500 inliers within 3 cm) are skipped.

usage: field_height.py DATA_ROOT
"""
import sys
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bagframes import TS, at  # noqa: E402

FX, FY, CX, CY = 431.4, 431.4, 428.8, 237.9         # D455 depth, 848x480 (nominal)
rng = np.random.default_rng(0)
root = Path(sys.argv[1])
for bag in sorted((root / 'site_a').glob('*_d455.bag')) + sorted((root / 'site_b').glob('*_d455.bag')):
    with Reader(bag) as r:
        T = r.duration / 1e9; t0 = r.start_time; I = []
        for c, ts, raw in r.messages(connections=[c for c in r.connections if c.topic.endswith('/imu')]):
            a = TS.deserialize_ros1(raw, c.msgtype).linear_acceleration; I.append(((ts - t0) / 1e9, a.x, a.y, a.z))
    I = np.array(I); times = np.r_[0.5, 1.5, np.linspace(2.5, T - 2.5, 28), T - 1.5, T - 0.5]; H = []
    for t, (_, _, d) in zip(times, at(bag, times)):
        up = I[abs(I[:, 0] - t) < 0.15, 1:].mean(0); up /= np.linalg.norm(up)     # specific force points up; IMU axes = camera axes
        v, u = np.mgrid[240:480:3, 0:848:3]; z = d[240:480:3, 0:848:3]; ok = (z > 0.1) & (z < 4)
        p = np.c_[(u[ok] - CX) / FX * z[ok], (v[ok] - CY) / FY * z[ok], z[ok]]
        best = (0, np.nan)
        if len(p) > 1500:
            for _ in range(200):
                a, b, c = p[rng.choice(len(p), 3, replace=False)]; n = np.cross(b - a, c - a); L = np.linalg.norm(n)
                if L < 1e-6:
                    continue
                n /= L; n *= np.sign(n @ up) or 1
                if n @ up < np.cos(np.radians(25)):
                    continue
                k = int((abs((p - a) @ n) < 0.03).sum())
                if k > best[0]:
                    best = (k, -a @ n)
        H.append(best[1] if best[0] >= 1500 else np.nan)
    H = np.array(H); m = H[2:-2]
    print(f'{bag.name[:-9]:16s} {T:5.0f} s  start {np.round(H[:2], 2)}  end {np.round(H[-2:], 2)}  in between: median {np.nanmedian(m):.2f}, max {np.nanmax(m):.2f} m ({np.isfinite(m).sum()}/{len(m)} frames)')
