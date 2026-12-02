"""Mike's stroke hypotheses (2 Dec 2026), probed with drawn and edited images (exploration, not a preregistered test).

    S6   horizontal bars, except where a downstroke on the right joins them: bars alone vs an E (joined on the left)
         vs a mirrored E (joined on the right)
    S2   horizontal strokes; a diagonal only fires when thick enough: '/' diagonal vs horizontal bar, stroke width 1-4 px
    S8.2 a curved lower stroke, not a flat one: a bowl (U) vs a flat bar of the same length in the bottom band, alone
         and with a stem above
    S5   left-side horizontal bar with nothing near; why not on based 1s? real explore 1s with an added base, at their
         place and moved up 8 px (about 30% of the image), against the same 1s without a base; and drawn: a lone bar
         at the top, middle and bottom, a top bar with a stem hanging below (T), a bar with a stem rising above it,
         and a blank image (the built-in level)
    where  each structure's map on a blank image (a built-in spatial pattern), and how well a 4-px shift of the image
         shifts the map (correlation of the shifted map with the map of the shifted image, interior cells)

Drawn stimuli are averaged over 25 placements (shifts of -2..2 px in each direction). Responses are the pooled
(spatial mean) main-exit response, as elsewhere.

    uv run python experiments/conv_neat/semantic/strokes/probes.py compute
    uv run python experiments/conv_neat/semantic/strokes/probes.py figures
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from strokes import engine, load_set, structures  # noqa: E402

torch.set_num_threads(2)
OUT = os.path.join(HERE, "probes")
SHIFTS = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]
N_ONES = 300
UP_PX = 8


def seg(img, p0, p1, w):
    """Anti-aliased stroke of width w from p0 to p1 (row, col), max-combined into img."""
    r, c = np.mgrid[0:28, 0:28].astype(float)
    (r0, c0), (r1, c1) = p0, p1
    d = np.array([r1 - r0, c1 - c0])
    L2 = max(d @ d, 1e-9)
    t = np.clip(((r - r0) * d[0] + (c - c0) * d[1]) / L2, 0, 1)
    dist = np.hypot(r - (r0 + t * d[0]), c - (c0 + t * d[1]))
    np.maximum(img, np.clip(w / 2 + 0.5 - dist, 0, 1), out=img)
    return img


def poly(img, pts, w):
    for a, b in zip(pts[:-1], pts[1:]):
        seg(img, a, b, w)
    return img


def shifted(img, dy, dx):
    out = np.zeros_like(img)
    ys, yd = (slice(dy, 28), slice(0, 28 - dy)) if dy >= 0 else (slice(0, 28 + dy), slice(-dy, 28))
    xs, xd = (slice(dx, 28), slice(0, 28 - dx)) if dx >= 0 else (slice(0, 28 + dx), slice(-dx, 28))
    out[ys, xs] = img[yd, xd]
    return out


@torch.no_grad()
def pooled(eng, node, X):
    X = np.asarray(X, np.float64).reshape(-1, 1, 28, 28)
    out = []
    for i in range(0, len(X), 500):
        m, _ = eng.state.forward(torch.as_tensor(X[i:i + 500]), only={node})
        out.append(m[node][:, 0].numpy())
    return np.concatenate(out)


def stimuli():
    S = {}
    bars = lambda: poly(np.zeros((28, 28)), [(8, 9), (8, 19)], 2)
    def three_bars():
        im = np.zeros((28, 28))
        for r in (8, 14, 20):
            seg(im, (r, 9), (r, 19), 2)
        return im
    S["S6"] = {"bars alone": three_bars(),
               "E (joined on the left)": seg(three_bars(), (8, 9), (20, 9), 2),
               "mirrored E (joined on the right)": seg(three_bars(), (8, 19), (20, 19), 2)}
    S["S2"] = {}
    for w in (1, 1.5, 2, 3, 4):
        S["S2"][f"diagonal / width {w}"] = seg(np.zeros((28, 28)), (6, 20), (22, 8), w)
        S["S2"][f"horizontal width {w}"] = seg(np.zeros((28, 28)), (14, 6), (14, 22), w)
    bowl = [(18, 8), (21, 10), (22.5, 14), (21, 18), (18, 20)]
    S["S8.2"] = {"flat bar, bottom band": seg(np.zeros((28, 28)), (21, 8), (21, 20), 2),
                 "bowl (U), bottom band": poly(np.zeros((28, 28)), bowl, 2),
                 "flat bar + stem above": seg(seg(np.zeros((28, 28)), (21, 8), (21, 20), 2), (5, 14), (21, 14), 2),
                 "bowl + stem above": seg(poly(np.zeros((28, 28)), bowl, 2), (5, 14), (22.5, 14), 2)}
    S["S5"] = {"lone bar, top": seg(np.zeros((28, 28)), (7, 8), (7, 20), 2),
               "lone bar, middle": seg(np.zeros((28, 28)), (14, 8), (14, 20), 2),
               "lone bar, bottom": seg(np.zeros((28, 28)), (21, 8), (21, 20), 2),
               "top bar, stem hanging below (T)": seg(seg(np.zeros((28, 28)), (7, 8), (7, 20), 2), (7, 14), (22, 14), 2),
               "top bar, stem rising above (⊥)": seg(seg(np.zeros((28, 28)), (16, 8), (16, 20), 2), (2, 14), (16, 14), 2),
               "blank": np.zeros((28, 28))}
    del bars
    return S


def compute():
    eng = engine()
    nodes = structures(eng)
    os.makedirs(OUT, exist_ok=True)
    res = {"design": {"shifts": len(SHIFTS), "n_ones": N_ONES, "up_px": UP_PX}, "drawn": {}, "S5_ones": {}, "where": {}}
    stim = stimuli()
    for s, sts in stim.items():
        res["drawn"][s] = {}
        for nm, im in sts.items():
            batch = np.stack([shifted(im, dy, dx) for dy, dx in SHIFTS])
            r = pooled(eng, nodes[s], batch).reshape(len(batch), -1).mean(1)
            res["drawn"][s][nm] = {"mean": float(r.mean()), "sd": float(r.std()), "image": np.round(im, 4).tolist()}
    # S5 and based 1s: real explore 1s, the network reads them as 1
    from explaneat.conv.explain.investigate import edit_one
    X, y, rows = load_set("explore")
    lab = json.load(open(os.path.join(HERE, "explore", "labels.json")))
    pred = np.array(lab["pred"])
    ones = np.flatnonzero((y == 1) & (pred == 1))[:N_ONES]
    rng = np.random.default_rng(0)
    base = {"kind": "bar", "at": [1.0, 0.5], "length": 10, "angle": 0.0, "width": 2}
    conds = {"plain 1s": [], "plain 1s, moved up": [], "1s with a base": [], "1s with a base, moved up": []}
    for i in ones:
        x = X[i]
        b = edit_one(x, base, rng)
        b = x if b is None else b
        conds["plain 1s"].append(x)
        conds["plain 1s, moved up"].append(shifted(x, -UP_PX, 0))
        conds["1s with a base"].append(b)
        conds["1s with a base, moved up"].append(shifted(b, -UP_PX, 0))
    for s in ("S5", "S6", "S2", "S8.2"):
        res["S5_ones"][s] = {}
        for nm, ims in conds.items():
            M = pooled(eng, nodes[s], np.stack(ims))
            r = M.reshape(len(M), -1).mean(1)
            res["S5_ones"][s][nm] = {"mean": float(r.mean()), "share_firing": float((r > 0).mean()),
                                     "mean_map": np.round(M.mean(0), 5).tolist()}
    res["S5_ones"]["example_rows"] = [int(rows[i]) for i in ones[:6]]
    # where: blank-image maps and shift equivariance
    Xs = X[:500]
    for s, node in nodes.items():
        blank = pooled(eng, node, np.zeros((1, 28, 28)))[0]
        A = pooled(eng, node, Xs)
        B = pooled(eng, node, np.stack([shifted(x, 0, 4) for x in Xs]))
        f = 28 // A.shape[-1]
        k = 4 // f if f <= 4 else 0
        cor = None
        if k > 0:
            h = A.shape[-1]
            a = A[:, 2:h - 2, 2:h - 2 - k].ravel()
            b = B[:, 2:h - 2, 2 + k:h - 2].ravel()
            cor = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
        res["where"][s] = {"blank_map": np.round(blank, 5).tolist(), "blank_mean": float(blank.mean()),
                           "blank_max": float(blank.max()), "shift4_corr_interior": cor, "map_hw": list(blank.shape)}
    json.dump(res, open(os.path.join(OUT, "probes.json"), "w"), indent=1)
    for s, d in res["drawn"].items():
        print(s, {k: round(v["mean"], 3) for k, v in d.items()})
    for s, d in res["S5_ones"].items():
        if s != "example_rows":
            print("ones", s, {k: (round(v["mean"], 3), round(v["share_firing"], 2)) for k, v in d.items()})
    print({s: (round(v["blank_max"], 3), None if v["shift4_corr_interior"] is None else round(v["shift4_corr_interior"], 3)) for s, v in res["where"].items()})


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.load(open(os.path.join(OUT, "probes.json")))
    fd = os.path.join(HERE, "figures", "probes")
    os.makedirs(fd, exist_ok=True)
    for s, d in res["drawn"].items():
        names = list(d)
        n = len(names)
        fig, axs = plt.subplots(2, n, figsize=(n * 1.6, 3.6), gridspec_kw={"height_ratios": [1, 0.9]})
        vmax = max(v["mean"] for v in d.values()) or 1
        for k, nm in enumerate(names):
            axs[0, k].imshow(1 - np.array(d[nm]["image"]), cmap="gray", vmin=0, vmax=1)
            axs[0, k].set_title(nm, fontsize=7)
            axs[0, k].axis("off")
            axs[1, k].bar([0], [d[nm]["mean"]], yerr=[d[nm]["sd"]], color="#2f5d8a", width=0.6)
            axs[1, k].set_ylim(0, vmax * 1.3)
            axs[1, k].set_xticks([])
            axs[1, k].tick_params(axis="y", labelsize=7)
            axs[1, k].set_title(f"{d[nm]['mean']:.3g}", fontsize=8)
        fig.suptitle(f"{s}: drawn strokes (pooled response, mean ± SD over 25 placements)", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(os.path.join(fd, f"{s}_drawn.png"), dpi=120, metadata={"Software": None})
        plt.close(fig)
    from explaneat.conv.data import load_mnist_raw
    from explaneat.conv.explain.investigate import edit_one
    Xr, _ = load_mnist_raw()
    o = res["S5_ones"]
    conds = list(o["S5"])
    fig, axs = plt.subplots(3, 4, figsize=(4 * 2.1, 3 * 2.2))
    rng = np.random.default_rng(0)
    base = {"kind": "bar", "at": [1.0, 0.5], "length": 10, "angle": 0.0, "width": 2}
    x = Xr[o["example_rows"][0]].reshape(28, 28) / 255.0
    b = edit_one(x, base, rng)
    ex = {conds[0]: x, conds[1]: shifted(x, -UP_PX, 0), conds[2]: b, conds[3]: shifted(b, -UP_PX, 0)}
    for k, c in enumerate(conds):
        axs[0, k].imshow(1 - ex[c], cmap="gray", vmin=0, vmax=1)
        axs[0, k].set_title(c, fontsize=8)
        m = np.array(o["S5"][c]["mean_map"])
        axs[1, k].imshow(m, cmap="magma_r", vmin=0, vmax=max(np.max(o["S5"][cc]["mean_map"]) for cc in conds) or 1)
        axs[1, k].set_title(f"S5 mean map; pooled {o['S5'][c]['mean']:.3g}", fontsize=7.5)
        axs[2, k].bar(range(4), [o[s][c]["mean"] for s in ("S5", "S6", "S2", "S8.2")], color=["#d62728", "#2ca02c", "#1f77b4", "#8c564b"])
        axs[2, k].set_xticks(range(4), ["S5", "S6", "S2", "S8.2"], fontsize=7)
        axs[2, k].tick_params(axis="y", labelsize=7)
        for ax in axs[:2, k]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"{len(o['example_rows']) and res['design']['n_ones']} real 1s: plain or with a drawn base, at their place or moved up {UP_PX} px", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "S5_ones_moved_up.png"), dpi=120, metadata={"Software": None})
    plt.close(fig)
    W = res["where"]
    names = list(W)
    fig, axs = plt.subplots(2, 7, figsize=(7 * 1.6, 2 * 1.9))
    for ax, s in zip(axs.flat, names):
        m = np.array(W[s]["blank_map"])
        ax.imshow(m, cmap="magma_r", vmin=0, vmax=m.max() or 1)
        c = W[s]["shift4_corr_interior"]
        ax.set_title(f"{s}\nblank max {W[s]['blank_max']:.2g}" + (f"\nshift r {c:.2f}" if c is not None else ""), fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Each structure's map on a blank image (built-in pattern), and how well a 4-px shift of the image shifts the map", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "where_blank_maps.png"), dpi=120, metadata={"Software": None})
    plt.close(fig)
    print(fd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["compute", "figures"])
    {"compute": compute, "figures": figures}[ap.parse_args().stage]()
