#!/usr/bin/env python3
"""
Scenes of the evaluation: one color image and the depth image of the same instant per scene, depth in the range each
configuration uses (black: no depth or beyond it).  Frames come from the converted recordings at the times below, chosen
without people in view.

usage: plot_scenes.py DATA_ROOT out.pdf        (DATA_ROOT/<dataset>/<seq>_d455.bag, see the README)
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bagframes import at  # noqa: E402
import paper_style as PS  # noqa: E402

O, V, X = '', '', ''
# label, recording, time (s), depth unit relative to millimetres (OpenLORIS stores 1/5 mm), configured maximum depth (m)
ROWS = [[('UT-MM', O + 'utmm/square-2', 24.0, 1, 8), ('OpenLORIS office', V + 'openloris/office1-4', 22.5, 0.2, 5),
         ('FAST-LIVO2', O + 'fastlivo2/hku/CBD_Building_02', 95.4, 1, 40), ('OpenLORIS corridor', V + 'openloris_corridor/corridor1-1', 115.9, 0.2, 5)],
        [('OpenLORIS home', X + 'openloris_scenes/home1-1', 118.7, 0.2, 5), ('OpenLORIS market', X + 'openloris_scenes/market1-1', 83.6, 0.2, 5),
         ('Rosario', V + 'rosario/rosario-5', 324.9, 1, 5), ('ROVER', X + 'rover/garden_small_summer_2023-08-18', 15.0, 1, 8)]]
ASPECT = 0.62                                         # height/width of every panel; images are cropped, not stretched
DEPTH = matplotlib.colormaps['viridis']


def crop(im):
    h, w = im.shape[:2]
    if h / w > ASPECT:
        k = int(round(w * ASPECT)); y = (h - k) // 2
        return im[y:y + k]
    k = int(round(h / ASPECT)); x = (w - k) // 2
    return im[:, x:x + k]


def depth_image(d, zmax, sparse):
    """viridis over the configured range, black without depth in it; sparse (LiDAR-rendered) points are thickened to be visible."""
    ok = (d > 0.05) & (d <= zmax)
    if sparse:
        z = np.where(ok, d, 0).astype(np.float32)
        z = cv2.dilate(z, np.ones((3, 3), np.uint8)); ok = z > 0; d = z
    im = DEPTH(np.clip(d / zmax, 0, 1))[:, :, :3]
    im[~ok] = 0
    return im


def main():
    root, out = Path(sys.argv[1]), sys.argv[2]
    n, gap, lab, edge = 4, 0.06, 0.17, 0.01
    w = (PS.TEXT - 2 * edge - (n - 1) * gap) / n; h = w * ASPECT
    H = len(ROWS) * (2 * h + 0.03 + lab) + 0.06 + edge
    fig = plt.figure(figsize=(PS.TEXT, H))
    y = H - edge
    for row in ROWS:
        y -= lab
        for i, (label, rec, t, unit, zmax) in enumerate(row):
            (_, color, depth), = at(root / f'{rec}_d455.bag', [t])
            depth = depth * unit
            valid = ((depth > 0.05) & (depth <= zmax)).mean()
            print(f'{label:20s} {rec.split("/")[-1]} t={t}: {100 * valid:.0f}% of the depth pixels within {zmax} m')
            x = edge + i * (w + gap)
            fig.text((x + w / 2) / PS.TEXT, (y + 0.045) / H, label, ha='center', va='bottom', fontsize=8)
            for j, im in enumerate((crop(color), crop(depth_image(depth, zmax, valid < 0.1)))):
                ax = fig.add_axes([x / PS.TEXT, (y - (j + 1) * h - j * 0.03) / H, w / PS.TEXT, h / H])
                ax.imshow(im, interpolation='antialiased' if j == 0 else 'nearest', aspect='auto')
                ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(True)
        y -= 2 * h + 0.03 + 0.06
    fig.savefig(out, dpi=300); fig.savefig(str(Path(out).with_suffix('.png')), dpi=200)
    print('wrote', out)


if __name__ == '__main__':
    main()
