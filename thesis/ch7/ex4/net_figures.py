"""Chapter 7 Experiment 4 (ExConNEAT, mnist10_ws50k): the network figures and the feature figures.

    uv run python experiments/conv_neat/decomposition/structure_stats.py     # numbers (kernel counts in (c))
    uv run python experiments/conv_neat/decomposition/net_figure_data.py     # thumbnails for (c)
    uv run python thesis/ch7/ex4/net_figures.py

Figures (thesis/ch7/figlib.py: figures/ch7/<id>.{pdf,png} and the float sections/figures/used/<id>.tex):
  e4-net-raw        the network as evolved: every feature map by depth, every kernel (landscape page)
  e4-net-explained  the same positions, nested by part (structures, and the sub-parts of S1 and S8) (landscape)
  e4-net-concept    the eight structures collapsed, in chain order, with what fires each exit and where
  e4-<S>-what-where, e4-<S>-feature   for S5, S2, S6 and S8.2: the stroke pictures, placed unchanged
                    (experiments/conv_neat/semantic/strokes/figures/{predicted,featviz}/)

Inputs: the record experiments/conv_neat/explanations/mnist10_ws50k.json (genome, kernels, operations: the graph
drawn), experiments/conv_neat/decomposition/structure_stats_mnist10_ws50k.json and
net_figure_data_mnist10_ws50k.json. Nothing is computed here beyond layout.

Drawing choices:
- Nodes are the evolved maps (ports and split copies are bookkeeping and are not drawn: once the copies are
  merged every hidden map lies in exactly one leaf). Square size = resolution (28, 14, 7 pixels).
- x = depth (longest path from the image, in kernels; the output maps in one final column). Each leaf is a block
  as wide as its depth range and as tall as its tallest column; leaves are packed inside their structure and the
  structures on the page, first fit, so blocks that overlap in depth never overlap in height. (a) and (b) share
  the positions.
- A kernel is drawn as a curve whose width is its L1 norm, with the kernel itself at its middle: a k x k glyph
  (red = positive weight, blue = negative, each kernel scaled to its own largest weight; a 1x1 kernel is one cell).
  A triangle beside the glyph marks a resolution change (down: to a coarser map, up: to a finer one). Red/blue as
  in the composed-kernel pictures of the feature figures.
- Colours: one per structure, the explained-network figures' palette (render_structure: dvipsnames in order), boxes
  as theirs (structure: 10 % fill, 45 % border; sub-part: 26 % fill, 70 % border).
"""
from __future__ import annotations

import json
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

CH7 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CH7))
REPO = CH7.parents[1]
sys.path.insert(0, str(REPO))
import figlib  # noqa: E402
from explaneat.conv.model_state import load_record  # noqa: E402
from explaneat.core.operations import _get_base_node_id  # noqa: E402

GEN = "thesis/ch7/ex4/net_figures.py"
RECORD = REPO / "experiments/conv_neat/explanations/mnist10_ws50k.json"
STATS = REPO / "experiments/conv_neat/decomposition/structure_stats_mnist10_ws50k.json"
THUMBS = REPO / "experiments/conv_neat/decomposition/net_figure_data_mnist10_ws50k.json"
STROKES = REPO / "experiments/conv_neat/semantic/strokes/figures"

# Mike's working readings (3 Dec 2026); every other part is shown by its S-number only.
READINGS = {"S5": "bar with nothing above it", "S2": "horizontal stroke", "S6": "free-ended bars",
            "S8.2": "bottom stroke, preferring a curve"}
FEATURES = ("S5", "S2", "S6", "S8.2")      # feature figures: S5 for the main text, the others for the appendix


def cmyk(c, m, y, k):
    return ((1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))


# dvipsnames as defined in xcolor's dvipsnam.def, in render_tikz.PALETTE order (the overview's cluster order)
PALETTE = [cmyk(1, .50, 0, 0), cmyk(0, .51, 1, 0), cmyk(.91, 0, .88, .12), cmyk(.32, .64, 0, 0),
           cmyk(0, .10, .84, 0), cmyk(.94, .11, 0, 0), cmyk(0, .85, .87, .35), cmyk(.64, 0, .95, .40)]


def tint(c, p):      # xcolor c!p (p % of c, the rest white)
    return tuple(p * np.array(c) + (1 - p))


def shade(c, p):     # xcolor c!p!black
    return tuple(p * np.array(c))


RES = {0: 28, 1: 14, 2: 7}
SQ = {0: 0.50, 1: 0.38, 2: 0.28}          # node square side (units)
CELL = 0.055                              # kernel glyph cell side (units): a 5x5 kernel is 0.275 wide
UNIT_CM = 0.85                            # print scale of (a) and (b)
XS = 1.3                                  # units between depth columns (room for boxes of adjacent depths)
GREY = (0.45, 0.45, 0.45)
FS = 6.5                                  # base font size (pt)
plt.rcParams.update({"font.family": "sans-serif", "font.size": FS, "pdf.fonttype": 42})


# --------------------------------------------------------------------------- the model
class Model:
    def __init__(self):
        eng, g, _, _ = load_record(str(RECORD))
        self.eng, self.g = eng, g
        orig = eng.original
        self.orig = orig
        self.inp = list(orig.structure.input_node_ids)
        self.outs = sorted(orig.structure.output_node_ids, key=int)
        self.hidden = [n for n in orig.node_ids() if n not in self.inp and n not in self.outs]
        self.level = dict(orig.levels)
        self.tops = eng.children_of("root")
        self.colour = {t: PALETTE[i % len(PALETTE)] for i, t in enumerate(self.tops)}
        self.leaves = [a.name for a in eng.annotations if a.name != "root" and not eng.children_of(a.name)]
        self.leaf_of = {}
        for lf in self.leaves:
            for n in eng.expanded_nodes(lf):
                if not eng.state.meta.get(n, {}).get("identity"):
                    self.leaf_of[_get_base_node_id(n)] = lf
        assert sorted(self.leaf_of) == sorted(self.hidden)
        self.top_of = {n: lf.split(".")[0] for n, lf in self.leaf_of.items()}
        self.conns = sorted(((str(c.src), str(c.dst), np.asarray(c.kernel, dtype=float)) for c in g.enabled_conns()),
                            key=lambda e: (int(e[0]), int(e[1])))
        pred = orig.pred()
        d = {}
        for n in orig.topo_order():
            d[n] = 0 if not pred.get(n) else 1 + max(d[p] for p in pred[n])
        self.D = max(d[n] for n in self.hidden) + 1
        for o in self.outs:
            d[o] = self.D
        self.depth = d
        self.layout()

    def kids(self, t):
        return self.eng.children_of(t) or [t]

    def layout(self, xm_leaf=0.6, xm_top=0.6, yg_leaf=1.15, yg_top=1.9, title=0.5):
        """Pack leaves inside structures, structures on the page (first fit downwards)."""
        def pack(blocks, yg, xm):
            placed, out = [], {}
            for nm, x0, x1, h in blocks:
                for y in sorted({0.0} | {yy + hh + yg for _, _, _, yy, hh in placed}):
                    if all(b + xm <= x0 or x1 + xm <= a or y + h + yg <= yy or yy + hh + yg <= y
                           for _, a, b, yy, hh in placed):
                        break
                placed.append((nm, x0, x1, y, h))
                out[nm] = y
            return out

        d, band, ext = self.depth, {}, {}
        for t in self.tops:
            blocks = []
            for lf in self.kids(t):
                mem = [n for n in self.hidden if self.leaf_of[n] == lf]
                cnt = Counter(d[n] for n in mem)
                blocks.append((lf, min(d[n] for n in mem), max(d[n] for n in mem), max(cnt.values()) - 1.0))
            comp = len(self.kids(t)) > 1
            ys = pack(blocks, yg_leaf, xm_leaf) if comp else {t: 0.0}
            ext[t] = (min(b[1] for b in blocks), max(b[2] for b in blocks),
                      max(ys[b[0]] + b[3] for b in blocks) + (title if comp else 0))
            for lf, _, _, h in blocks:
                band[lf] = (ys[lf], ys[lf] + h)
        tys = pack([(t, *ext[t]) for t in self.tops], yg_top, xm_top)
        rows = {}
        for t in self.tops:
            off = tys[t] + (title if len(self.kids(t)) > 1 else 0)
            for lf in self.kids(t):
                band[lf] = (band[lf][0] + off, band[lf][1] + off)
                cnt = Counter()
                for n in sorted((n for n in self.hidden if self.leaf_of[n] == lf), key=lambda n: (d[n], int(n))):
                    rows[n] = band[lf][0] + cnt[d[n]]
                    cnt[d[n]] += 1
            band[t] = (tys[t], tys[t] + ext[t][2])
        self.band = band
        self.H = max(b[1] for b in band.values())
        mid = -self.H / 2
        pos = {n: (XS * d[n], -rows[n]) for n in self.hidden}
        pos[self.inp[0]] = (0.0, mid)
        step = min(1.0, (self.H + 1) / 9)
        for i, o in enumerate(self.outs):
            pos[o] = (XS * self.D, mid + (4.5 - i) * step)
        self.pos = pos


# --------------------------------------------------------------------------- drawing helpers
def bezier(p, q):
    dx = (q[0] - p[0]) * 0.5
    return np.array([p, (p[0] + dx, p[1]), (q[0] - dx, q[1]), q])


def bez_at(v, t):
    return ((1 - t) ** 3 * v[0] + 3 * (1 - t) ** 2 * t * v[1] + 3 * (1 - t) * t ** 2 * v[2] + t ** 3 * v[3])


def kernel_glyph(ax, c, K, z=6):
    k = K.shape[0]
    s = CELL * k
    m = np.abs(K).max() or 1.0
    ax.imshow(K / m, extent=(c[0] - s / 2, c[0] + s / 2, c[1] - s / 2, c[1] + s / 2), cmap="RdBu_r", vmin=-1,
              vmax=1, interpolation="nearest", zorder=z)
    ax.add_patch(Rectangle((c[0] - s / 2, c[1] - s / 2), s, s, fc="none", ec="#333333", lw=0.3, zorder=z + 0.1))
    return s


def resample_mark(ax, c, down, z=6, r=0.065):
    x, y = c
    pts = [(x - r, y + r * 0.6), (x + r, y + r * 0.6), (x, y - r * 0.9)] if down else \
          [(x - r, y - r * 0.6), (x + r, y - r * 0.6), (x, y + r * 0.9)]
    ax.add_patch(Polygon(pts, closed=True, fc="#222222", ec="none", zorder=z))


def free_spot(v, size, taken, nodes):
    """Where along the curve to put a glyph: the parameter nearest the middle that keeps it clear of other glyphs
    and of the nodes (deterministic)."""
    best, best_cost = None, None
    for t in (0.5, 0.42, 0.58, 0.34, 0.66, 0.27, 0.73, 0.2, 0.8):
        c = bez_at(v, t)
        cost = 0.0
        for (x, y, s) in taken + nodes:
            ox = (s + size) / 2 + 0.04 - abs(c[0] - x)
            oy = (s + size) / 2 + 0.04 - abs(c[1] - y)
            if ox > 0 and oy > 0:
                cost += ox * oy
        if best_cost is None or cost < best_cost - 1e-12:
            best, best_cost = (t, c), cost
        if cost == 0:
            break
    return best


def draw_network(m: Model, explained: bool):
    pos, D, H = m.pos, m.D, m.H
    x0, x1 = -0.9, XS * D + 2.0
    y0, y1 = -H - 2.4, 1.4
    fig = plt.figure(figsize=((x1 - x0) * UNIT_CM / 2.54, (y1 - y0) * UNIT_CM / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    pdata = {"positions": {n: [round(p[0], 4), round(p[1], 4)] for n, p in sorted(pos.items())}}

    if explained:
        for t in m.tops:
            col = m.colour[t]
            kids = m.eng.children_of(t)
            xs = [pos[n][0] for n in m.hidden if m.top_of[n] == t]
            b0, b1 = m.band[t]
            ax.add_patch(FancyBboxPatch((min(xs) - 0.5, -b1 - 0.45), max(xs) - min(xs) + 1.0, b1 - b0 + 0.9,
                                        boxstyle="round,pad=0,rounding_size=0.18", fc=tint(col, .10),
                                        ec=tint(col, .45), lw=0.8, zorder=0))
            ax.text(min(xs) - 0.5, -b0 + 0.5, t + (f": {READINGS[t]}" if t in READINGS else ""),
                    color=shade(col, .55), fontsize=FS + 1, weight="bold", va="bottom", ha="left", zorder=8,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.4))
            for lf in kids:
                xs = [pos[n][0] for n in m.hidden if m.leaf_of[n] == lf]
                c0, c1 = m.band[lf]
                ax.add_patch(FancyBboxPatch((min(xs) - 0.38, -c1 - 0.34), max(xs) - min(xs) + 0.76,
                                            c1 - c0 + 0.68, boxstyle="round,pad=0,rounding_size=0.1",
                                            fc=tint(col, .26), ec=tint(col, .70), lw=0.6, zorder=0.5))
                ax.text(min(xs) - 0.38, -c0 + 0.36, lf + (f": {READINGS[lf]}" if lf in READINGS else ""),
                        color=shade(col, .6), fontsize=FS, weight="bold", va="bottom", ha="left", zorder=8,
                        bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.3))

    lmax = max(np.abs(K).sum() for _, _, K in m.conns)
    nodes = [(p[0], p[1], SQ[m.level[n]] if n in m.level else 0.5) for n, p in pos.items()]
    taken, edges = [], []
    for u, v, K in m.conns:
        bz = bezier(pos[u], pos[v])
        l1 = np.abs(K).sum()
        col = GREY
        if explained and u in m.leaf_of and v in m.leaf_of:
            if m.leaf_of[u] == m.leaf_of[v]:
                col = shade(m.colour[m.top_of[v]], .85)
            elif m.top_of[u] == m.top_of[v]:
                col = tint(m.colour[m.top_of[v]], .6)
        ax.add_patch(PathPatch(MPath(bz, [1, 4, 4, 4]), fill=False, ec=col, lw=0.25 + 1.6 * l1 / lmax,
                               alpha=0.9, zorder=1, capstyle="round"))
        s = CELL * K.shape[0]
        t, c = free_spot(bz, s + 0.1, taken, nodes)
        taken.append((c[0], c[1], s))
        kernel_glyph(ax, c, K)
        lu, lv = m.level[u], m.level[v]
        if lu != lv:
            d = bez_at(bz, min(t + 0.02, 1)) - bez_at(bz, max(t - 0.02, 0))
            d = d / (np.linalg.norm(d) or 1)
            mk = c + d * (s / 2 + 0.09)
            resample_mark(ax, mk, lv > lu)
        edges.append({"from": u, "to": v, "k": int(K.shape[0]), "l1": round(float(l1), 6), "t": t})
    pdata["edges"] = edges

    for n, (x, y) in pos.items():
        lv = m.level[n]
        is_in, is_out = n in m.inp, n in m.outs
        s = 0.6 if is_in else SQ[lv]
        ec = "#222222"
        fc = "#d9d9d9" if (is_in or is_out) else "white"
        ax.add_patch(Rectangle((x - s / 2, y - s / 2), s, s, fc=fc, ec=ec, lw=0.6, zorder=4))
        if is_in:
            ax.text(x, y - s / 2 - 0.08, "image", fontsize=FS - 0.5, ha="center", va="top", zorder=5)
        else:
            ax.text(x, y, n, fontsize=FS - 2.3, ha="center", va="center", zorder=5)
    # head
    hx, mid = XS * D + 1.25, -H / 2
    oy = [pos[o][1] for o in m.outs]
    ax.add_patch(FancyBboxPatch((hx - 0.38, min(oy) - 0.3), 0.76, max(oy) - min(oy) + 0.6,
                                boxstyle="round,pad=0,rounding_size=0.12", fc="#eeeeee", ec="#222222", lw=0.6,
                                zorder=4))
    ax.text(hx, mid, "global\naverage\npooling\n+\nlinear\nhead\n10 x 10\n\n10 digit\nscores", fontsize=FS - 1,
            ha="center", va="center", zorder=5, linespacing=1.2)
    for o in m.outs:
        ax.plot([pos[o][0] + SQ[0] / 2, hx - 0.38], [pos[o][1]] * 2, color="#9a9a9a", lw=0.4, zorder=1)
    ax.text(XS * D, max(oy) + 0.45, "output maps", fontsize=FS - 0.5, ha="center", va="bottom")
    legend(ax, x0 + 0.1, y0 + 0.05)
    return fig, pdata


def legend(ax, x, y):
    """Bottom-left key: node sizes, kernel glyphs, resampling marks, line width."""
    ax.text(x, y + 1.3, "Maps", fontsize=FS, weight="bold", va="bottom")
    cx = x + 0.25
    for lv in (0, 1, 2):
        s = SQ[lv]
        ax.add_patch(Rectangle((cx - s / 2, y + 0.95 - s / 2), s, s, fc="white", ec="#222222", lw=0.6))
        ax.text(cx, y + 0.95 - 0.36, f"{RES[lv]}x{RES[lv]}", fontsize=FS - 1.5, ha="center", va="top")
        cx += 0.75
    cx += 0.25
    ax.text(cx - 0.15, y + 1.3, "Kernels", fontsize=FS, weight="bold", va="bottom")
    demo = {1: np.array([[1.0]]), 3: np.array([[.2, .8, .3], [-.4, 1, .5], [-.9, -.6, .1]]),
            5: np.outer([.2, .6, 1, .6, .2], [-1, -.3, .4, .9, .3])}
    for k in (1, 3, 5):
        kernel_glyph(ax, (cx, y + 0.95), demo[k])
        ax.text(cx, y + 0.95 - 0.36, f"{k}x{k}", fontsize=FS - 1.5, ha="center", va="top")
        cx += 0.6
    ax.text(cx - 0.1, y + 0.95, "red +, blue -", fontsize=FS - 1.5, va="center")
    cx += 1.9
    resample_mark(ax, (cx, y + 1.02), True)
    ax.text(cx + 0.12, y + 1.02, "to a coarser map", fontsize=FS - 1.5, va="center")
    resample_mark(ax, (cx, y + 0.72), False)
    ax.text(cx + 0.12, y + 0.72, "to a finer map", fontsize=FS - 1.5, va="center")
    ax.plot([cx - 0.1, cx + 0.5], [y + 0.38] * 2, color=GREY, lw=0.4)
    ax.plot([cx - 0.1, cx + 0.5], [y + 0.18] * 2, color=GREY, lw=1.8)
    ax.text(cx + 0.6, y + 0.28, "width: kernel's L1 norm", fontsize=FS - 1.5, va="center")


# --------------------------------------------------------------------------- (c) the concept view
def draw_concept(m: Model):
    stats = json.loads(STATS.read_text())
    th = json.loads(THUMBS.read_text())["parts"]
    edges = stats["structure_graph"]["edges"]
    q = {tuple(k.split("->")): v for k, v in edges.items()}
    tops = m.tops
    T = 0.95                          # thumbnail side
    LW, LH = 2.35, 2.25               # leaf box
    SW, SH = 2.15, 1.95               # sub-part tile inside a composite
    GAP = 0.85
    boxes, x = {}, 2.2
    for t in tops:
        kids = m.eng.children_of(t)
        w, h = (2 * SW + 0.45, 2 * SH + 0.75) if kids else (LW, LH)
        boxes[t] = (x, x + w, -h / 2, h / 2)
        x += w + GAP
    boxes["image"] = (-0.2, 2.2 - GAP, -0.45, 0.45)
    sx = x
    boxes["scores"] = (sx, sx + 2.0, -0.75, 0.75)
    top_y = max(b[3] for b in boxes.values())
    bot_y = min(b[2] for b in boxes.values())

    # arcs above the row for every edge between non-adjacent ends (image included); lanes by interval colouring
    order = ["image"] + tops
    adj = {(order[i], order[i + 1]) for i in range(len(order) - 1)}
    arcs = sorted([(a, b) for (a, b) in q if b != "scores" and (a, b) not in adj],
                  key=lambda e: (order.index(e[1]) - order.index(e[0]), order.index(e[0])))
    outs_at = defaultdict(list)
    ins_at = defaultdict(list)
    for a, b in arcs:
        outs_at[a].append((a, b))
        ins_at[b].append((a, b))
    anchor = {}
    for n, es in outs_at.items():          # outgoing: right half, longest leftmost
        es = sorted(es, key=lambda e: -order.index(e[1]))
        x0, x1 = boxes[n][0], boxes[n][1]
        lo, hi = (x0 + x1) / 2 + 0.1, x1 - 0.15
        for i, e in enumerate(es):
            anchor[(e, "out")] = lo + (hi - lo) * (i + 0.5) / len(es)
    for n, es in ins_at.items():           # incoming: left half, longest rightmost
        es = sorted(es, key=lambda e: -order.index(e[0]))
        x0, x1 = boxes[n][0], boxes[n][1]
        lo, hi = x0 + 0.15, (x0 + x1) / 2 - 0.1
        for i, e in enumerate(es):
            anchor[(e, "in")] = lo + (hi - lo) * (i + 0.5) / len(es)
    lanes = []
    lane_of = {}
    for e in arcs:
        a0, a1 = anchor[(e, "out")], anchor[(e, "in")]
        for li, occ in enumerate(lanes):
            if all(a1 + 0.25 < o0 or o1 + 0.25 < a0 for o0, o1 in occ):
                occ.append((a0, a1))
                lane_of[e] = li
                break
        else:
            lanes.append([(a0, a1)])
            lane_of[e] = len(lanes) - 1
    LANE = 0.32
    w_tot = boxes["scores"][1] + 0.3
    y_top = top_y + 0.45 + LANE * len(lanes) + 0.3
    y_bot = bot_y - 1.3
    fig = plt.figure(figsize=((w_tot + 0.5) * 0.62 / 2.54 * 1.0, (y_top - y_bot) * 0.62 / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.5, w_tot)
    ax.set_ylim(y_bot, y_top)
    ax.set_aspect("equal")
    ax.axis("off")

    def lw(k):
        return 0.5 + 0.35 * k

    def box_top(n, xx):
        return boxes[n][3]

    for e in arcs:
        a, b = e
        k = q[e]
        xa, xb = anchor[(e, "out")], anchor[(e, "in")]
        yl = top_y + 0.45 + LANE * lane_of[e]
        ya, yb = box_top(a, xa), box_top(b, xb)
        r = 0.12
        verts = [(xa, ya), (xa, yl - r), (xa, yl), (xa + r, yl), (xb - r, yl), (xb, yl), (xb, yl - r), (xb, yb + 0.02)]
        codes = [1, 2, 3, 3, 2, 3, 3, 2]
        ax.add_patch(PathPatch(MPath(verts, codes), fill=False, ec="#555555", lw=lw(k), zorder=1,
                               joinstyle="round"))
        ax.add_patch(Polygon([(xb - 0.07, yb + 0.16), (xb + 0.07, yb + 0.16), (xb, yb + 0.02)], fc="#555555",
                             ec="none", zorder=2))
        ax.text((xa + xb) / 2, yl, str(k), fontsize=FS - 0.5, ha="center", va="center", zorder=3,
                bbox=dict(fc="white", ec="none", pad=0.3))
    for (a, b) in sorted(adj):
        if (a, b) not in q:
            continue
        k = q[(a, b)]
        xa, xb = boxes[a][1], boxes[b][0]
        ax.annotate("", (xb, 0), (xa, 0), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18",
                                                          color="#555555", lw=lw(k), shrinkA=0, shrinkB=0))
        ax.text((xa + xb) / 2, 0.12, str(k), fontsize=FS - 0.5, ha="center", va="bottom")
    # the score bus below the row
    bus = bot_y - 0.75
    feeders = [n for n in order if (n, "scores") in q]
    for n in feeders:
        k = q[(n, "scores")]
        xs = (boxes[n][0] + boxes[n][1]) / 2
        ax.plot([xs, xs], [boxes[n][2], bus], color="#555555", lw=lw(k), zorder=1, solid_capstyle="butt")
        ax.text(xs + 0.08, (boxes[n][2] + bus) / 2, str(k), fontsize=FS - 0.5, ha="left", va="center")
    sxm = (boxes["scores"][0] + boxes["scores"][1]) / 2
    xs0 = (boxes[feeders[0]][0] + boxes[feeders[0]][1]) / 2
    ax.plot([xs0, sxm], [bus, bus], color="#555555", lw=1.2, zorder=1, solid_capstyle="butt")
    ax.plot([sxm, sxm], [bus, boxes["scores"][2] - 0.16], color="#555555", lw=1.2, zorder=1)
    ax.add_patch(Polygon([(sxm - 0.09, boxes["scores"][2] - 0.17), (sxm + 0.09, boxes["scores"][2] - 0.17),
                          (sxm, boxes["scores"][2] - 0.01)], fc="#555555", ec="none", zorder=2))

    def pair(cx, cy, name, side):
        p = th[name]
        img = np.array(p["top_img"])
        mp = np.array(p["top_map"])
        f = 28 // mp.shape[0]
        up = np.kron(mp, np.ones((f, f)))
        vmax = up.max() or 1.0
        e1 = (cx - side - 0.04, cx - 0.04, cy - side / 2, cy + side / 2)
        e2 = (cx + 0.04, cx + side + 0.04, cy - side / 2, cy + side / 2)
        ax.imshow(1 - img, cmap="gray", vmin=0, vmax=1, extent=e1, zorder=3, interpolation="nearest")
        ax.imshow(1 - img, cmap="gray", vmin=0, vmax=1, alpha=0.35, extent=e2, zorder=3, interpolation="nearest")
        ax.imshow(up, cmap="magma_r", vmin=0, vmax=vmax, alpha=0.75, extent=e2, zorder=3.1, interpolation="nearest")
        for e in (e1, e2):
            ax.add_patch(Rectangle((e[0], e[2]), e[1] - e[0], e[3] - e[2], fc="none", ec="#777777", lw=0.3,
                                   zorder=3.2))

    def label(cx, ytop, name, col, size):
        ax.text(cx, ytop, name, fontsize=size, weight="bold", color=shade(col, .55), ha="center", va="top", zorder=4)

    def reading(cx, y, name, col):
        if name in READINGS:
            ax.text(cx, y, textwrap.fill(READINGS[name], 17), fontsize=FS - 0.5, linespacing=1.1, style="italic", color=shade(col, .45), ha="center",
                    va="top", zorder=4, wrap=False)

    for t in tops:
        col = m.colour[t]
        x0, x1, b0, b1 = boxes[t]
        ax.add_patch(FancyBboxPatch((x0, b0), x1 - x0, b1 - b0, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc=tint(col, .10), ec=tint(col, .45), lw=1.0, zorder=2))
        kids = m.eng.children_of(t)
        cx = (x0 + x1) / 2
        if not kids:
            label(cx, b1 - 0.1, t, col, FS + 1.5)
            pair(cx, 0.05, t, T)
            reading(cx, -T / 2 - 0.08, t, col)
            continue
        label(cx, b1 - 0.08, t, col, FS + 1.5)
        for i, lf in enumerate(kids):
            r, c = divmod(i, 2)
            tx0 = x0 + 0.15 + c * (SW + 0.15)
            ty1 = b1 - 0.5 - r * (SH + 0.1)
            ax.add_patch(FancyBboxPatch((tx0, ty1 - SH), SW, SH, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=tint(col, .26), ec=tint(col, .70), lw=0.7, zorder=2.5))
            tcx = tx0 + SW / 2
            label(tcx, ty1 - 0.06, lf, col, FS)
            pair(tcx, ty1 - 0.85, lf, 0.8)
            reading(tcx, ty1 - 1.3, lf, col)
    for n, lab in (("image", "image"), ("scores", "output maps,\npooling, head:\n10 digit scores")):
        x0, x1, b0, b1 = boxes[n]
        ax.add_patch(FancyBboxPatch((x0, b0), x1 - x0, b1 - b0, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc="#eeeeee", ec="#222222", lw=0.7, zorder=2))
        ax.text((x0 + x1) / 2, (b0 + b1) / 2, lab, fontsize=FS - 0.5, ha="center", va="center", zorder=3)
    pdata = {"boxes": {k: [round(v, 4) for v in b] for k, b in boxes.items()},
             "edges": {f"{a}->{b}": k for (a, b), k in q.items()}, "lanes": {f"{a}->{b}": l for (a, b), l in lane_of.items()}}
    return fig, pdata


# --------------------------------------------------------------------------- floats
NET_KEYS = ("Squares: feature maps, sized by resolution (28, 14 or 7 pixels a side), labelled by map number. "
            "Curves: kernels, width by L1 norm; at each curve's middle the kernel's weights (red positive, blue "
            "negative, each kernel scaled to its largest weight), with a triangle where the kernel changes "
            "resolution (down: to a coarser map, up: to a finer one). Columns: depth from the image, in kernels.")


def main() -> int:
    m = Model()
    for fid, explained in (("e4-net-raw", False), ("e4-net-explained", True)):
        fig, pdata = draw_network(m, explained)
        figlib.save(fig, fid, pdata)
        title = ("The MNIST network as evolved" if not explained else
                 "The MNIST network decomposed: every map nested in its structure and sub-part")
        keys = NET_KEYS + (" Boxes: structures and the sub-parts of S1 and S8, coloured by structure; curves "
                           "inside a sub-part in its colour, between sub-parts of one structure in a lighter shade, "
                           "between structures grey." if explained else "")
        figlib.write_float(fid, title, keys, GEN, width=r"\linewidth", height=r"0.85\textheight", env="landscape")
        print("figure", fid)
    fig, pdata = draw_concept(m)
    figlib.save(fig, "e4-net-concept", pdata)
    figlib.write_float("e4-net-concept", "The eight structures collapsed, in chain order",
                       "Boxes: structures (S1 and S8 with their four sub-parts). In each part: left, the mean of "
                       "the 100 validation images on which its exit map fires most; right, the exit map's mean "
                       "activity on them (darker: stronger). Numbers: kernels between structures; below the row, "
                       "kernels to the output maps.", GEN)
    print("figure e4-net-concept")
    for s in FEATURES:
        tag = s.replace(".", "")
        for kind, src, title in (
                ("what-where", STROKES / "predicted" / f"{s}_1_top_bottom.png", f"{s}: what fires it and where"),
                ("feature", STROKES / "featviz" / f"{s}_4_feature.png", f"{s}: the feature on its own")):
            fid = f"e4-{tag.lower()}-{kind}"
            figlib.place(src, fid, "png")
            figlib.write_float(fid, title, "", GEN, ext=".png")
            print("figure", fid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
