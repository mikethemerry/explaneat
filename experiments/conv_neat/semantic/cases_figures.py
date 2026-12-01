"""Figures for cases.py (reads cases/*.json, flips_summary.json and the MNIST images; computes the edited images
again with the same deterministic edit, for display only)."""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "cases")


def show(ax, img, title=None, red=False):
    ax.imshow(1 - img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#d7301f" if red else "0.75")
        sp.set_linewidth(2 if red else 0.6)
    if title is not None:
        ax.set_title(title, fontsize=7, pad=1.5, color="#d7301f" if red else "black")


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cases import EDITS
    from explaneat.conv.data import load_mnist_raw
    from explaneat.conv.explain.investigate import edit_one
    Xr, _ = load_mnist_raw()
    img = lambda r: Xr[r].reshape(28, 28) / 255.0
    gd = os.path.join(OUT, "galleries")
    os.makedirs(gd, exist_ok=True)
    rows_lab = [("with_as_predicted", "with · as predicted"), ("with_against", "with · against"),
                ("without_as_predicted", "without · as predicted"), ("without_against", "without · against")]
    for g in json.load(open(os.path.join(OUT, "galleries.json"))):
        fig, axs = plt.subplots(4, 7, figsize=(7 * 0.95, 4 * 1.0), gridspec_kw={"width_ratios": [2.2] + [1] * 6})
        for k, (key, lab) in enumerate(rows_lab):
            axs[k, 0].axis("off")
            axs[k, 0].text(1, 0.5, lab, ha="right", va="center", fontsize=8)
            for c in range(6):
                if c < len(g[key]):
                    show(axs[k, c + 1], img(g[key][c]["row"]), f"{g[key][c]['evidence']:+.1f}")
                else:
                    axs[k, c + 1].axis("off")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.01, wspace=0.08, hspace=0.35)
        fig.savefig(os.path.join(gd, f"{g['property']}_{g['structure']}.png"), dpi=120, metadata={"Software": None})
        plt.close(fig)
    s = json.load(open(os.path.join(OUT, "flips_summary.json")))
    import csv
    fl = list(csv.DictReader(open(os.path.join(OUT, "flips.csv"))))
    M = np.zeros((10, 10))
    lab = [["" for _ in range(10)] for _ in range(10)]
    for d in range(10):
        cnt = {}
        for o in fl:
            if int(o["digit"]) == d and o["t"]:
                b = int(o["becomes"])
                M[d, b] += 1
                cnt.setdefault(b, {}).setdefault(o["structure"], 0)
                cnt[b][o["structure"]] += 1
        for b, sc in cnt.items():
            lab[d][b] = max(sorted(sc), key=lambda k: sc[k])
    M = M / M.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.2, 6))
    ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    for d in range(10):
        for b in range(10):
            if M[d, b] >= 0.04:
                ax.text(b, d, f"{M[d, b]:.0%}\n{lab[d][b]}", ha="center", va="center", fontsize=7, color="white" if M[d, b] > 0.5 else "black")
    ax.set_xticks(range(10), [str(i) for i in range(10)])
    ax.set_yticks(range(10), [str(i) for i in range(10)])
    ax.set_xlabel("becomes")
    ax.set_ylabel("digit (correctly read)")
    ax.set_title("Nearest flip: which digit it turns into, and through which structure", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "flips_matrix.png"), dpi=130, metadata={"Software": None})
    plt.close(fig)
    ed = json.load(open(os.path.join(OUT, "edits.json")))
    rng = np.random.default_rng(0)
    for e, r in zip(EDITS, ed):
        fig, axs = plt.subplots(3, 8, figsize=(8 * 0.95, 3 * 1.05))
        for c, ex in enumerate(r["test"]["examples"]):
            x = img(ex["row"])
            show(axs[0, c], x, "original")
            xt = edit_one(x, e["test"], rng)
            show(axs[1, c], x if xt is None else xt, f"→ {ex['becomes']}", red=ex["becomes"] != e["digit"])
            cx = r["control"]["examples"][c]
            xc = edit_one(x, e["control"], rng)
            show(axs[2, c], x if xc is None else xc, f"→ {cx['becomes']}", red=cx["becomes"] != e["digit"])
        for k, t in enumerate(("original", "edit", "control")):
            axs[k, 0].set_ylabel(t, fontsize=8)
        fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.01, wspace=0.08, hspace=0.35)
        fig.savefig(os.path.join(OUT, f"edit_{e['id']}.png"), dpi=120, metadata={"Software": None})
        plt.close(fig)
    print(OUT)
