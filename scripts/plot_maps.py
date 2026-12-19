#!/usr/bin/env python3
"""
The covariance result as maps (run 1 of each configuration): the same depth and color
frames placed with the logged poses of Ours, of the projection stored with the Joseph-form covariance, and of the
projection stored with the splice, seen from above.  The maps are drawn for the figure only (every STEP s of the
recording, back-projected with the poses; no filtering beyond the depth range); the estimator's own map is the voxel map.

Every run starts at the same pose, so one rigid transform, the SE(3) alignment of the Ours run to the reference, places
all three; solid line: the run's trajectory, dashed: the reference.

usage: plot_maps.py RESULTS_ROOT DATA_ROOT out.pdf
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from rosbags.rosbag1 import Reader
from scipy.spatial.transform import Rotation as R, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bagframes import TS, conns, decode  # noqa: E402
from evaluate_runs import associate, load_tum, umeyama  # noqa: E402
import paper_style as PS  # noqa: E402

STEP, STRIDE, CELL = 0.2, 2, 0.02                     # s between frames, pixels, m per map pixel
# calibrations of config/utmm.yaml + camera_utmm.yaml and config/openloris_tf.yaml + camera_openloris.yaml
UT = dict(K=(431.4357, 431.4357, 428.77463, 237.91772), Kc=(642.651, 641.807, 654.476, 359.594), unit=1.0, zr=(0.4, 6.0),
          R=[[0, 0, 1], [-1, 0, 0], [0, -1, 0]], T=[0.1762, 0.0475, 0.2245], Pcl=(-0.0591, 0.0001, 0.0003))
OL = dict(K=(461.47, 611.49, 326.95, 249.47), Kc=(461.47, 611.49, 326.95, 249.47), unit=0.2, zr=(0.3, 4.0),
          R=[[0.999975, -0.003829, -0.005868], [0.003849, 0.999987, 0.003479], [0.005855, -0.003502, 0.999977]],
          T=[-0.020398, 0.005064, 0.011064], Pcl=(0, 0, 0))
NAMES = ['Ours', 'projection, Joseph form', 'projection, splice']
SEQS = [('utmm', 'ego-drive', 'utmm/ego-drive_d455', '.gt.txt', UT, ['s_ours_lin', 'e11_t22_joseph', 'e11_t22_splice']),
        ('openloris', 'office1-4', 'openloris/office1-4_d455', None, OL, ['s_ours_lin', 'e11_t52_joseph', 'e11_t52_splice'])]


def frames(bag, c, step=STEP):
    """[(stamp, points in the IMU frame, colors)] every step seconds."""
    fx, fy, cx, cy = c['K']; ux, uy, vx, vy = c['Kc']; out = []
    with Reader(bag) as r:
        col = {}
        for con, _, raw in r.messages(connections=conns(r, 'color')):
            m = TS.deserialize_ros1(raw, con.msgtype); t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if not col or t - max(col) >= step - 0.005:
                col[t] = decode(m)
        tc = np.array(sorted(col))
        used = set()
        for con, _, raw in r.messages(connections=conns(r, 'depth')):
            m = TS.deserialize_ros1(raw, con.msgtype); t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            k = int(np.argmin(abs(tc - t)))
            if abs(tc[k] - t) > 0.017 or k in used:
                continue
            used.add(k)
            z = decode(m)[::STRIDE, ::STRIDE] * c['unit']
            v, u = np.mgrid[:z.shape[0], :z.shape[1]] * STRIDE
            zn = cv2.erode(z, np.ones((3, 3))); zx = cv2.dilate(z, np.ones((3, 3)))     # drop flying pixels
            ok = (z > c['zr'][0]) & (z < c['zr'][1]) & (zx - zn < 0.05 * z)
            p = np.c_[(u[ok] - cx) / fx * z[ok], (v[ok] - cy) / fy * z[ok], z[ok]]
            q = p + np.array(c['Pcl']); im = col[tc[k]]
            a, b = np.round(ux * q[:, 0] / q[:, 2] + vx).astype(int), np.round(uy * q[:, 1] / q[:, 2] + vy).astype(int)
            ins = (a >= 0) & (a < im.shape[1]) & (b >= 0) & (b < im.shape[0])
            out.append((t, (p[ins] @ np.array(c['R'], float).T + c['T']).astype(np.float32), im[b[ins], a[ins]]))
    return out


def place(fr, est, Ra, ta, t_end=np.inf):
    """All points and colors in the reference frame with the poses of one run."""
    s = Slerp(est[:, 0], R.from_quat(est[:, 4:8])); P, C = [], []
    for t, p, c in fr:
        if est[0, 0] <= t <= min(est[-1, 0], t_end):
            x = np.array([np.interp(t, est[:, 0], est[:, i]) for i in (1, 2, 3)])
            P.append((p @ s(t).as_matrix().T + x) @ Ra.T + ta); C.append(c)
    return np.concatenate(P), np.concatenate(C)


def raster(P, C, box, zcut):
    """Mean color per cell of the points below zcut, white where there is none."""
    x0, x1, y0, y1 = box; w, h = int((x1 - x0) / CELL), int((y1 - y0) / CELL)
    i, j = ((P[:, 0] - x0) / CELL).astype(int), ((y1 - P[:, 1]) / CELL).astype(int)
    ok = (i >= 0) & (i < w) & (j >= 0) & (j < h) & (P[:, 2] < zcut)
    k = j[ok] * w + i[ok]; n = np.bincount(k, minlength=w * h)
    im = np.stack([np.bincount(k, C[ok, c], w * h) for c in range(3)], 1) / np.maximum(n, 1)[:, None]
    im[n == 0] = 255
    return im.reshape(h, w, 3).astype(np.uint8)


def load(sweeps, data, spec):
    rel, seq, stem, gtx, c, variants = spec
    gt = load_tum(data / (stem + gtx) if gtx else data / (stem.replace('_d455', '') + '_gt_imu.txt')); gt = gt[np.argsort(gt[:, 0])]
    runs = [load_tum(sweeps / rel / f'{v}_r1' / f'{seq}_traj.txt') for v in variants]
    ok, idx = associate(runs[0][:, 0], gt[:, 0])
    _, Ra, ta = umeyama(runs[0][ok, 1:4], gt[idx[ok], 1:4], with_scale=False)
    return gt, runs, Ra, ta


def main():
    sweeps, data, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    rows = []
    for spec in SEQS:
        gt, runs, Ra, ta = load(sweeps, data, spec)
        fr = frames(data / (spec[2] + '.bag'), spec[4])
        clouds = [place(fr, e, Ra, ta) for e in runs]
        P = clouds[0][0]
        lo, hi = np.percentile(P[:, :2], 1, axis=0) - 0.5, np.percentile(P[:, :2], 99, axis=0) + 0.5
        cut = max(0, (hi - lo)[1] - 0.8 * (hi - lo)[0]) / 2          # panels no taller than 0.8 of their width
        lo[1] += cut; hi[1] -= cut
        zc = np.median(gt[:, 3]) + 0.6
        rows.append((spec[1], gt, [(raster(p, c, (lo[0], hi[0], lo[1], hi[1]), zc), e[:, 1:4] @ Ra.T + ta) for (p, c), e in zip(clouds, runs)], (lo[0], hi[0], lo[1], hi[1])))
        print(spec[1], 'frames', len(fr), 'box', np.round([*lo, *hi], 1), 'z cut', round(zc, 2))
    gap, edge, lab = 0.06, 0.01, 0.18
    w = (PS.TEXT - 2 * edge - 2 * gap) / 3
    hs = [w * (b[3] - b[2]) / (b[1] - b[0]) for *_, b in rows]
    H = edge * 2 + lab + sum(hs) + gap * (len(rows) - 1)
    fig = plt.figure(figsize=(PS.TEXT, H)); y = H - edge - lab
    for r, (seq, gt, maps, b) in enumerate(rows):
        for i, (im, tr) in enumerate(maps):
            ax = fig.add_axes([(edge + i * (w + gap)) / PS.TEXT, (y - hs[r]) / H, w / PS.TEXT, hs[r] / H])
            ax.imshow(im, extent=b, interpolation='antialiased', aspect='auto')
            halo = lambda c, k: [pe.Stroke(linewidth=k, foreground=c), pe.Normal()]
            ax.plot(gt[:, 1], gt[:, 2], color='k', lw=1.1, ls=(0, (2, 1)), path_effects=halo('w', 2.2), zorder=4)
            ax.plot(tr[:, 0], tr[:, 1], color=PS.PALETTE['baseline' if i == 2 else 'ours_variant' if i else 'ours'], lw=1.4, path_effects=halo('w', 2.6), zorder=3)
            ax.set_xlim(b[0], b[1]); ax.set_ylim(b[2], b[3]); ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(True)
            if r == 0:
                ax.annotate(NAMES[i], (0.5, 1), xytext=(0, 3), xycoords='axes fraction', textcoords='offset points', ha='center', va='bottom')
            if i == 0:                                # 2 m scale bar
                ax.plot([b[0] + 0.4, b[0] + 2.4], [b[2] + 0.4] * 2, color='k', lw=2.2, solid_capstyle='butt', path_effects=halo('w', 4), zorder=5)
                ax.annotate('2 m', (b[0] + 1.4, b[2] + 0.4), xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', path_effects=halo('w', 2.5), zorder=6)
        y -= hs[r] + gap
    fig.savefig(out, dpi=300); fig.savefig(str(Path(out).with_suffix('.png')), dpi=200)
    print('wrote', out)


if __name__ == '__main__':
    main()
