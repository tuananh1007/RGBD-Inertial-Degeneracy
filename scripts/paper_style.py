"""
Matplotlib settings shared by the figure scripts, in the house style of figures4papers
(github.com/ChenLiu-1996/figures4papers): sans-serif text with Helvetica's metrics (Liberation Sans, a TrueType
font; the OpenType Nimbus Sans embeds as a malformed CID font in matplotlib's Type 42 output), kept as editable text
objects in the PDF (Type 42, not outlines), the two paper widths in inches, one text size for every figure (9 pt, the
paper's caption size, whose x-height equals that of the 10 pt Times text; tick labels 8.5 pt), and one color per role.
"""
import matplotlib

COLUMN = 3.5      # single-column figure width
TEXT = 7.0        # double-column figure width

# Color roles (figures4papers semantics: blue for the proposed method and its variants, red for the earlier system and
# its covariance splice, one hue per external system).  Each set drawn together (benchmark comparison, covariance
# comparison, field runs) passes the dataviz palette checks: lightness band, chroma floor, CVD and normal-vision
# separation of adjacent colors; the light red has 2.5:1 contrast and always comes with its own marker.
PALETTE = {
    'ours': '#1F5FA8',          # Ours
    'ours_variant': '#4F93D6',  # a variant of Ours: the Joseph-form projection, no photometric update, the ITPS gain
    'baseline': '#B64342',      # the earlier system and the covariance splice it stored
    'baseline_variant': '#E3878A',  # the inflated splice
    'orbslam3': '#00959A', 'vins_rgbd': '#B07419', 'droid': '#8E4A9E', 'fastlivo2': '#D35F8D',
    'kiss': '#4D4D4D',          # depth-only KISS-ICP: a neutral, as figures4papers draws baselines, with its own line style
    'reference': '#7f7f7f',     # reference trajectories
}

matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
    'mathtext.bf': 'Liberation Sans:bold', 'mathtext.bfit': 'Liberation Sans:bold:italic',
    'mathtext.sf': 'Liberation Sans',
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 9,
    'axes.linewidth': 0.6, 'lines.linewidth': 1.0,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
})
