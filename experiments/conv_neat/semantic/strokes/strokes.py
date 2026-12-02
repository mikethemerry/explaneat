"""Strokes in context: what each structure of the ws50k network responds to, and where (see README.md and
thesis/notes/briefs/2026-12-02-exconneat-stroke-detectors.md). Exploration, not a test. Training images only.

    split     seeded, digit-stratified explore and contrast sets from the run's 50,000 training images (row files)
    compute   on the explore set: each structure's main-exit map; the network's prediction; per structure the
              summaries the figures need (top / bottom 100 means, per-digit grids, strongest locations, the
              receptive field of the map, within-digit top / bottom 30 means) -> explore/<structure>.json
    figures   --colour-by predicted|true: draws from those files into figures/<mode>/

    uv run python experiments/conv_neat/semantic/strokes/strokes.py split
    uv run python experiments/conv_neat/semantic/strokes/strokes.py compute [--only S6,S2,S8.2]
    uv run python experiments/conv_neat/semantic/strokes/strokes.py figures --colour-by predicted
    uv run python experiments/conv_neat/semantic/strokes/strokes.py figures --colour-by true
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SEM = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SEM, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, SEM)

from atlas import RECORD  # noqa: E402

torch.set_num_threads(2)
# design choices
SEED = 0
N_EXPLORE, N_CONTRAST = 10000, 10000
N_TOP, N_PATCH, PATCH_PER_DIGIT, N_WITHIN = 100, 48, 6, 30
RF_FRAC, RF_CAP = 0.01, 20      # receptive field: |gradient| above 1 % of its peak, box capped at 20 px


def train():
    from explaneat.conv.data import mnist_splits
    d = mnist_splits(0, classes=tuple(range(10)), n_train=None, n_val=10000)
    return d["X_train"][:, 0].astype(np.float64), d["y_train"], d["rows"]["train"]


def split():
    from explaneat.conv.explain.multiclass import stratified_subset
    X, y, rows = train()
    ex = stratified_subset(y, N_EXPLORE, SEED)
    rest = np.setdiff1d(np.arange(len(y)), ex)
    co = rest[stratified_subset(y[rest], N_CONTRAST, SEED + 1)]
    for nm, ix in (("explore", ex), ("contrast", co)):
        np.savetxt(os.path.join(HERE, f"split_{nm}.txt"), rows[ix], fmt="%d", header="rows of the 70,000-image MNIST array (training images)")
    print(len(ex), len(co))


def load_set(name):
    X, y, rows = train()
    want = np.loadtxt(os.path.join(HERE, f"split_{name}.txt"), dtype=np.int64)
    pos = {r: i for i, r in enumerate(rows)}
    ix = np.array([pos[r] for r in want])
    return X[ix], y[ix], want


def engine():
    from explaneat.conv.model_state import load_record
    eng, _, _, _ = load_record(RECORD)
    return eng


def structures(eng, only=None):
    out = {}
    for a in eng.annotations:
        if a.name == "root" or eng.children_of(a.name) or (only and a.name not in only):
            continue
        out[a.name] = a.evidence["main_exit"]
    return out


@torch.no_grad()
def maps_and_pred(eng, X, nodes):
    M = {n: [] for n in nodes}
    pred = []
    for i in range(0, len(X), 500):
        m, lo = eng.state.forward(torch.as_tensor(X[i:i + 500].reshape(-1, 1, 28, 28)))
        pred.append(lo.argmax(1).numpy())
        for n in nodes:
            M[n].append(m[n][:, 0].numpy())
    return {n: np.concatenate(v) for n, v in M.items()}, np.concatenate(pred)


def receptive_field(eng, node, X, A):
    """Box (in image pixels) of the input region that moves the map's most active unit (argmax of the mean map):
    support of the mean |gradient| of that unit over the 50 images where it is most active, |grad| > RF_FRAC of the
    peak; the window size is capped at RF_CAP."""
    mean = A.mean(0)
    cy, cx = np.unravel_index(mean.argmax(), mean.shape)
    sel = np.lexsort((np.arange(len(A)), -A[:, cy, cx]))[:50]
    x = torch.as_tensor(X[sel].reshape(-1, 1, 28, 28)).clone().requires_grad_(True)
    m, _ = eng.state.forward(x, only={node})
    m[node][:, 0, cy, cx].sum().backward()
    g = x.grad[:, 0].abs().mean(0).numpy()
    if g.max() == 0:
        return None
    rr, cc = np.nonzero(g > RF_FRAC * g.max())
    return {"unit": [int(cy), int(cx)], "rows": [int(rr.min()), int(rr.max())], "cols": [int(cc.min()), int(cc.max())],
            "size": int(min(RF_CAP, max(rr.max() - rr.min() + 1, cc.max() - cc.min() + 1)))}


def r6(a):
    return np.round(np.asarray(a, np.float64), 6).tolist()


def compute(only=None):
    X, y, rows = load_set("explore")
    eng = engine()
    S = structures(eng, only)
    M, pred = maps_and_pred(eng, X, set(S.values()))
    od = os.path.join(HERE, "explore")
    os.makedirs(od, exist_ok=True)
    json.dump({"rows": rows.tolist(), "true": y.tolist(), "pred": pred.tolist(), "accuracy": float((pred == y).mean())},
              open(os.path.join(od, "labels.json"), "w"))
    for s, node in S.items():
        A = M[node]                                   # (N, h, w)
        h, w = A.shape[1:]
        pooled = A.reshape(len(A), -1).mean(1)
        order = np.lexsort((np.arange(len(A)), -pooled))
        top, bot = order[:N_TOP], order[::-1][:N_TOP]
        flat = A.reshape(len(A), -1)
        peak = flat.argmax(1)
        peakv = flat.max(1)
        porder = np.lexsort((np.arange(len(A)), -peakv))
        ink = X.reshape(len(X), -1).sum(1)
        within, within_ink = {}, {}
        for d in range(10):
            idx = np.flatnonzero(y == d)
            o = idx[np.lexsort((idx, -pooled[idx]))]
            hi, lo = o[:N_WITHIN], o[::-1][:N_WITHIN]
            within[str(d)] = {"top_img": r6(X[hi].mean(0)), "bottom_img": r6(X[lo].mean(0)),
                              "top_map": r6(A[hi].mean(0)), "bottom_map": r6(A[lo].mean(0))}
            res = pooled[idx] - np.polyval(np.polyfit(ink[idx], pooled[idx], 1), ink[idx])   # beyond what the ink predicts
            o = idx[np.lexsort((idx, -res))]
            hi, lo = o[:N_WITHIN], o[::-1][:N_WITHIN]
            within_ink[str(d)] = {"top_img": r6(X[hi].mean(0)), "bottom_img": r6(X[lo].mean(0)),
                                  "top_map": r6(A[hi].mean(0)), "bottom_map": r6(A[lo].mean(0)),
                                  "ink_r": float(np.corrcoef(ink[idx], pooled[idx])[0, 1])}
        groups = {}
        for mode, key in (("predicted", pred), ("true", y)):
            groups[mode] = {}
            for which, sel in (("top", top), ("bottom", bot)):
                groups[mode][which] = {str(d): r6(A[sel[key[sel] == d]].mean(0)) for d in range(10) if (key[sel] == d).any()}
        out = {"structure": s, "node": node, "map_hw": [int(h), int(w)], "groups": groups,
               "top_peaks": [[int(peak[i] // w), int(peak[i] % w)] for i in top],
               "bottom_peaks": [[int(peak[i] // w), int(peak[i] % w)] for i in bot],
               "receptive_field": receptive_field(eng, node, X, A),
               "pooled_by_true_digit": [float(pooled[y == d].mean()) for d in range(10)],
               "top": [int(i) for i in top], "bottom": [int(i) for i in bot],
               "top_img": r6(X[top].mean(0)), "top_map": r6(A[top].mean(0)),
               "bottom_img": r6(X[bot].mean(0)), "bottom_map": r6(A[bot].mean(0)),
               "peaks": [{"i": int(i), "cell": [int(peak[i] // w), int(peak[i] % w)], "value": float(peakv[i])} for i in porder[:2000]],
               "within": within, "within_ink": within_ink}
        json.dump(out, open(os.path.join(od, f"{s}.json"), "w"))
        print(s, node, (h, w), out["receptive_field"])


# ================================================================================ figures
PAL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def up(m):
    m = np.asarray(m)
    f = 28 // m.shape[-1]
    return np.kron(m, np.ones((f, f))) if f > 1 else m


def figures(mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    od = os.path.join(HERE, "explore")
    lab = json.load(open(os.path.join(od, "labels.json")))
    true, pred = np.array(lab["true"]), np.array(lab["pred"])
    key = pred if mode == "predicted" else true
    X, _, _ = load_set("explore")
    fd = os.path.join(HERE, "figures", mode)
    os.makedirs(fd, exist_ok=True)
    for fn in sorted(f for f in os.listdir(od) if f.startswith("S") and f.endswith(".json")):
        s = json.load(open(os.path.join(od, fn)))
        name = s["structure"]
        # ---- 1: top / bottom 100: what (mean images) and where (mean activity maps), per digit group
        fig = plt.figure(figsize=(13.5, 11.2))
        gs = fig.add_gridspec(4, 13, wspace=0.12, hspace=0.42)
        h, w = s["map_hw"]
        Gt = s["groups"][mode]["top"]
        vmax = max([np.max(Gt[k]) for k in Gt] + [np.max(s["top_map"])]) or 1      # one scale for both halves
        for r0, which in ((0, "top"), (2, "bottom")):
            idx = np.array(s[which])
            G = s["groups"][mode][which]
            # what
            ax = fig.add_subplot(gs[r0, 0:2])
            ax.imshow(1 - np.array(s[f"{which}_img"]), cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{'strongest' if which == 'top' else 'weakest'} 100:\nmean image", fontsize=8)
            ax.axis("off")
            # where
            ax = fig.add_subplot(gs[r0 + 1, 0:2])
            ax.imshow(1 - np.array(s[f"{which}_img"]), cmap="gray", vmin=0, vmax=1, alpha=0.35)
            ax.imshow(up(s[f"{which}_map"]), cmap="magma_r", vmin=0, vmax=vmax, alpha=0.75)
            ax.set_title("where it fires\n(mean activity)", fontsize=8)
            ax.axis("off")
            for d in range(10):
                sel = idx[key[idx] == d]
                wrong = int((pred[sel] != true[sel]).sum())
                a2 = fig.add_subplot(gs[r0, 2 + d])
                a3 = fig.add_subplot(gs[r0 + 1, 2 + d])
                if len(sel):
                    mi = X[sel].mean(0)
                    a2.imshow(1 - mi, cmap="gray", vmin=0, vmax=1)
                    a3.imshow(1 - mi, cmap="gray", vmin=0, vmax=1, alpha=0.35)
                    a3.imshow(up(G[str(d)]), cmap="magma_r", vmin=0, vmax=vmax, alpha=0.75)
                else:                                   # keep the empty cell the same size as the others
                    a2.imshow(np.ones((28, 28)), cmap="gray", vmin=0, vmax=1, alpha=0.15)
                    a3.imshow(np.ones((28, 28)), cmap="gray", vmin=0, vmax=1, alpha=0.15)
                a2.set_title(f"{d}s: {len(sel)} of 100\n" + (f"{wrong} misread" if wrong else " "), fontsize=7, color=PAL[d])
                a2.axis("off")
                a3.axis("off")
            a4 = fig.add_subplot(gs[r0, 12])
            comp = np.mean([1 - X[i][..., None] * (1 - np.array(to_rgb(PAL[key[i]])))[None, None] for i in idx], axis=0)
            a4.imshow(np.clip(comp, 0, 1))
            a4.set_title("all 100,\ntinted by digit", fontsize=7)
            a4.axis("off")
            a5 = fig.add_subplot(gs[r0 + 1, 12])
            a5.imshow(np.ones((28, 28)), cmap="gray", vmin=0, vmax=1)
            P = np.array(s[f"{which}_peaks"], float)
            jit = np.random.default_rng(0).uniform(-0.3, 0.3, P.shape) * (28 / h)
            a5.scatter((P[:, 1] + 0.5) * 28 / w - 0.5 + jit[:, 1], (P[:, 0] + 0.5) * 28 / h - 0.5 + jit[:, 0],
                       s=7, c=[PAL[key[i]] for i in idx], alpha=0.8, linewidths=0)
            a5.set_xlim(-0.5, 27.5)
            a5.set_ylim(27.5, -0.5)
            a5.set_title("each image's\nstrongest point", fontsize=7)
            a5.set_xticks([])
            a5.set_yticks([])
        fig.suptitle(f"{name} (map {s['node']}, {h}x{w}): what fires it (mean images) and where it fires (mean activity, "
                     f"one colour scale for the whole figure); strongest and weakest 100 explore images, grouped by {mode} digit", fontsize=9.5)
        fig.savefig(os.path.join(fd, f"{name}_1_top_bottom.png"), dpi=115, metadata={"Software": None})
        plt.close(fig)
        # ---- 2: patch galleries
        h, w = s["map_hw"]
        win = (s["receptive_field"] or {"size": 12})["size"]
        win = max(8, win)
        for cap, tag in ((None, "all"), (PATCH_PER_DIGIT, "capped")):
            chosen, per = [], {}
            for p in s["peaks"]:
                d = int(key[p["i"]])
                if cap is not None and per.get(d, 0) >= cap:
                    continue
                per[d] = per.get(d, 0) + 1
                chosen.append(p)
                if len(chosen) >= N_PATCH:
                    break
            fig, axs = plt.subplots(4, 12, figsize=(12 * 0.95, 4 * 1.1))
            for ax, p in zip(axs.flat, chosen):
                i = p["i"]
                cy = int((p["cell"][0] + 0.5) * 28 / h)
                cx = int((p["cell"][1] + 0.5) * 28 / w)
                img = np.pad(X[i], win)
                r0, c0 = cy + win - win // 2, cx + win - win // 2
                ax.imshow(1 - img[r0:r0 + win, c0:c0 + win], cmap="gray", vmin=0, vmax=1, extent=(0, win, win, 0))
                ax.plot([win / 2], [win / 2], marker="+", color="#d62728", ms=7, mew=1.5)
                wrong = pred[i] != true[i]
                ax.set_title(f"{key[i]}" + (" ✗" if wrong else ""), fontsize=8, color=PAL[key[i]])
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color(PAL[key[i]])
                    sp.set_linewidth(1.5)
            for ax in list(axs.flat)[len(chosen):]:
                ax.axis("off")
            fig.suptitle(f"{name}: image patches ({win}x{win} px) around the strongest firing points"
                         + (f", at most {cap} per digit" if cap else "") + f"; {mode} digit, ✗ = misread", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(fd, f"{name}_2_patches_{tag}.png"), dpi=120, metadata={"Software": None})
            plt.close(fig)
        # ---- 3: within-digit (true digit by construction: the digit is the image's label); raw and ink taken out
        for var, tag, ttl in (("within", "3_within_digit", "strongest vs weakest"),
                              ("within_ink", "3b_within_digit_equal_ink", "strongest vs weakest for their ink")):
            fig, axs = plt.subplots(10, 4, figsize=(4 * 1.35, 10 * 1.35 + 0.3))
            for d in range(10):
                W = s[var][str(d)]
                ti, bi = np.array(W["top_img"]), np.array(W["bottom_img"])
                axs[d, 0].imshow(1 - ti, cmap="gray", vmin=0, vmax=1)
                axs[d, 1].imshow(1 - bi, cmap="gray", vmin=0, vmax=1)
                lim = np.abs(ti - bi).max() or 1
                axs[d, 2].imshow(ti - bi, cmap="RdBu_r", vmin=-lim, vmax=lim)
                mp = up(W["top_map"]) - up(W["bottom_map"])
                lm = np.abs(mp).max() or 1
                axs[d, 3].imshow(1 - ti, cmap="gray", vmin=0, vmax=1)
                axs[d, 3].imshow(mp, cmap="RdBu_r", vmin=-lm, vmax=lm, alpha=0.6)
                axs[d, 0].set_ylabel(str(d) + (f"\nink r {W['ink_r']:+.2f}" if "ink_r" in W else ""), rotation=0, labelpad=18, fontsize=9)
                for ax in axs[d]:
                    ax.set_xticks([])
                    ax.set_yticks([])
            for ax, t in zip(axs[0], ("strongest 30", "weakest 30", "ink diff", "activity diff")):
                ax.set_title(t, fontsize=8)
            fig.suptitle(f"{name}: within each digit (true label), {ttl}", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(fd, f"{name}_{tag}.png"), dpi=110, metadata={"Software": None})
            plt.close(fig)
        print(name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["split", "compute", "figures"])
    ap.add_argument("--only", default=None)
    ap.add_argument("--colour-by", default="predicted", choices=["predicted", "true"])
    a = ap.parse_args()
    if a.stage == "split":
        split()
    elif a.stage == "compute":
        compute(a.only.split(",") if a.only else None)
    else:
        figures(a.colour_by)
