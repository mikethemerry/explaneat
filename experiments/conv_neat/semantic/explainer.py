"""Pictures for the plain-language explainer of the ws50k network (see README.md). Reads committed files only.

    with/without strips  for each tested property: 8 held-out images labelled 'with' and 8 'without' (Claude's labels,
                         seeded draw), from phase3/
    top images           for each structure: the 10 discovery images with the strongest main-exit response, from
                         atlas/responses_discovery.csv.gz

    uv run python experiments/conv_neat/semantic/explainer.py
"""

import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from phase3 import PRE, claude_labels  # noqa: E402

OUT = os.path.join(HERE, "explainer")
SEED = 0
N = 8
PROPS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P10"]
STRUCTS = ["S2", "S4", "S5", "S6", "S7", "S8.2", "S8.3", "S8.4", "S1.4"]


def strip(plt, X, rows_with, rows_without, fn):
    fig, axs = plt.subplots(2, N, figsize=(N * 0.9, 2 * 0.95))
    for r, rows in enumerate((rows_with, rows_without)):
        for k in range(N):
            ax = axs[r, k]
            ax.axis("off")
            if k < len(rows):
                ax.imshow(1 - X[rows[k]].reshape(28, 28) / 255.0, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.06, hspace=0.12)
    fig.savefig(fn, dpi=110, metadata={"Software": None})
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from explaneat.conv.data import load_mnist_raw
    X, _ = load_mnist_raw()
    os.makedirs(OUT, exist_ok=True)
    L = claude_labels()
    rng = np.random.default_rng(SEED)
    for pid in PROPS:
        lab = L[pid]
        w = sorted(r for r, v in lab.items() if v == "with")
        wo = sorted(r for r, v in lab.items() if v == "without")
        strip(plt, X, rng.choice(w, N, replace=False).tolist(), rng.choice(wo, N, replace=False).tolist(),
              os.path.join(OUT, f"{pid}.png"))
    with gzip.open(os.path.join(HERE, "atlas", "responses_discovery.csv.gz"), "rt") as fh:
        head = fh.readline().strip().split(",")
        A = np.loadtxt(fh, delimiter=",")
    rows = A[:, 0].astype(np.int64)
    for s in STRUCTS:
        r = A[:, head.index(f"ann:{s}")]
        top = np.lexsort((np.arange(len(r)), -r))[:10]
        fig, axs = plt.subplots(1, 10, figsize=(10 * 0.9, 0.95))
        for ax, i in zip(axs, top):
            ax.axis("off")
            ax.imshow(1 - X[rows[i]].reshape(28, 28) / 255.0, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.06)
        fig.savefig(os.path.join(OUT, f"top_{s}.png"), dpi=110, metadata={"Software": None})
        plt.close(fig)
    json.dump({"props": PROPS, "structures": STRUCTS, "seed": SEED, "n": N}, open(os.path.join(OUT, "index.json"), "w"), indent=1)
    print(OUT)


if __name__ == "__main__":
    main()
