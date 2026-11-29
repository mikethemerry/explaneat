"""Phase 1 of the bottom-up semantic reading (see README.md): the response atlas. No names, no concepts.

Network: the MNIST 10-class 50k warm-start run, generation 97 (record ``mnist10_ws50k``; its operation
stream is replayed only to find each annotation's main exit). Validation images only; the test split
is never read. CPU, float64.

    compute   split the 10,000 validation images into a seeded, digit-stratified discovery half (5,000)
              and a held-out half; pool (spatial mean) every annotation's main exit and every hidden
              map on the discovery half; write the responses and the per-digit profile
    figures   read those files and draw the heatmaps, the per-digit distributions and one exemplar
              grid per part

    uv run python experiments/conv_neat/semantic/atlas.py compute
    uv run python experiments/conv_neat/semantic/atlas.py figures
"""

import argparse
import csv
import gzip
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

from explaneat.conv.data import mnist_splits  # noqa: E402
from explaneat.conv.explain.multiclass import stratified_subset  # noqa: E402
from explaneat.conv.model_state import ConvModelStateEngine, load_record  # noqa: E402

torch.set_num_threads(2)
RECORD = os.path.join(ROOT, "experiments", "conv_neat", "explanations", "mnist10_ws50k.json")
OUT = os.path.join(HERE, "atlas")
# design choices
SPLIT_SEED = 0          # seed of the discovery / held-out halves
N_DISCOVERY = 5000
N_TOP_ALL, N_WITHIN = 16, 8
RESPONDS_AUC = 0.6      # a digit "responds" (flagged on the grids) when its digit-vs-rest AUC is at least this


def data():
    """The run's validation images (seed 0, n_val 10,000: the rows it selected on) and the two halves."""
    d = mnist_splits(0, classes=tuple(range(10)), n_train=None, n_val=10000)
    yv = d["y_val"]
    disc = stratified_subset(yv, N_DISCOVERY, SPLIT_SEED)
    held = np.setdiff1d(np.arange(len(yv)), disc)
    return d["X_val"], yv, d["rows"]["val"], disc, held


def parts():
    """Annotation main exits (leaves; S1 and S8 share a child's main exit) and the 38 hidden maps."""
    eng, g, cfg, rec = load_record(RECORD)
    raw = ConvModelStateEngine.from_genome(g, cfg).state
    ann = []
    for a in eng.annotations:
        if a.name == "root":
            continue
        ann.append({"name": a.name, "node": a.evidence["main_exit"], "children": eng.children_of(a.name),
                    "exits": a.exit_nodes})
    hid = [n for n in raw.node_ids() if raw.node(n).type.value == "hidden"]
    return eng.state, raw, ann, hid


@torch.no_grad()
def pooled(state, nodes, X, batch=500):
    nodes = list(dict.fromkeys(nodes))
    out = {n: [] for n in nodes}
    for i in range(0, len(X), batch):
        m, _ = state.forward(torch.as_tensor(np.asarray(X[i:i + batch], np.float64)), only=set(nodes))
        for n in nodes:
            out[n].append(m[n].reshape(m[n].shape[0], -1).mean(1).numpy())
    return {n: np.concatenate(v) for n, v in out.items()}


def auc(pos, neg):
    """Mann-Whitney AUC with ties counted half."""
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def profile(r, y):
    sd = float(r.std())
    rows = []
    for d in range(10):
        v = r[y == d]
        rows.append({"digit": d, "n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std()),
                     "z_mean": float((v.mean() - r.mean()) / sd) if sd > 0 else 0.0,
                     "q10": float(np.quantile(v, 0.1)), "median": float(np.median(v)), "q90": float(np.quantile(v, 0.9)),
                     "zero_share": float((v <= 0).mean()), "auc_vs_rest": auc(v, r[y != d])})
    return {"mean": float(r.mean()), "sd": sd, "zero_share": float((r <= 0).mean()), "by_digit": rows}


def compute():
    X, y, val_rows, disc, held = data()
    state, raw, ann, hid = parts()
    os.makedirs(OUT, exist_ok=True)
    np.savetxt(os.path.join(OUT, "split_discovery.txt"), val_rows[disc], fmt="%d", header="rows of the 70,000-image MNIST array")
    np.savetxt(os.path.join(OUT, "split_heldout.txt"), val_rows[held], fmt="%d", header="rows of the 70,000-image MNIST array")
    Xd, yd = X[disc], y[disc]
    ra = pooled(state, [a["node"] for a in ann], Xd)
    rh = pooled(raw, hid, Xd)
    cols = [f"ann:{a['name']}" for a in ann] + [f"map:{h}" for h in hid]
    vals = [ra[a["node"]] for a in ann] + [rh[h] for h in hid]
    with gzip.GzipFile(os.path.join(OUT, "responses_discovery.csv.gz"), "wb", mtime=0) as gz:
        f = gz.write
        f(("row,digit," + ",".join(cols) + "\n").encode())
        for i in range(len(yd)):
            f((f"{val_rows[disc][i]},{yd[i]}," + ",".join(f"{v[i]:.10g}" for v in vals) + "\n").encode())
    prof = {"record": os.path.relpath(RECORD, ROOT), "pool": "spatial mean of the map", "split_seed": SPLIT_SEED,
            "n_discovery": int(len(disc)), "n_heldout": int(len(held)),
            "annotations": [{**a, **profile(ra[a["node"]], yd)} for a in ann],
            "hidden_maps": [{"node": h, **profile(rh[h], yd)} for h in hid]}
    json.dump(prof, open(os.path.join(OUT, "profile.json"), "w"), indent=1)
    write_tables(prof)
    print(os.path.join(OUT, "profile.json"))


def write_tables(prof):
    for key, name in (("annotations", "name"), ("hidden_maps", "node")):
        with open(os.path.join(OUT, f"profile_{key}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["part", "digit", "n", "mean", "sd", "z_mean", "median", "zero_share", "auc_vs_rest"])
            for p in prof[key]:
                for r in p["by_digit"]:
                    w.writerow([p[name], r["digit"], r["n"], f"{r['mean']:.6g}", f"{r['sd']:.6g}", f"{r['z_mean']:.4f}",
                                f"{r['median']:.6g}", f"{r['zero_share']:.4f}", f"{r['auc_vs_rest']:.4f}"])


# ================================================================================ figures
def read_responses():
    with gzip.open(os.path.join(OUT, "responses_discovery.csv.gz"), "rt") as fh:
        head = fh.readline().strip().split(",")
        a = np.loadtxt(fh, delimiter=",")
    return head, a


def heatmap(plt, prof, key, label, fn, title):
    names = [p[label] for p in prof[key]]
    A = np.array([[r["auc_vs_rest"] for r in p["by_digit"]] for p in prof[key]])
    Z = np.array([[r["z_mean"] for r in p["by_digit"]] for p in prof[key]])
    fig, axs = plt.subplots(1, 2, figsize=(11, 0.32 * len(names) + 1.6))
    for ax, M, cmap, lim, ttl, fmt in ((axs[0], A, "RdBu_r", (0, 1), "digit-vs-rest AUC", "{:.2f}"),
                                       (axs[1], Z, "RdBu_r", (-2, 2), "digit mean, in SDs of the part", "{:+.1f}")):
        im = ax.imshow(M, cmap=cmap, vmin=lim[0], vmax=lim[1], aspect="auto")
        ax.set_xticks(range(10), [str(d) for d in range(10)])
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_xlabel("digit")
        ax.set_title(ttl, fontsize=10)
        for i in range(M.shape[0]):
            for j in range(10):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if abs(M[i, j] - np.mean(lim)) > 0.35 * (lim[1] - lim[0]) else "black")
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(fn, dpi=130, metadata={"Software": None})
    plt.close(fig)


def distributions(plt, prof, cols, A, y, fn):
    ann = prof["annotations"]
    nc = 4
    nr = int(np.ceil(len(ann) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(14, 2.3 * nr))
    for ax, p in zip(axs.flat, ann):
        r = A[:, cols.index(f"ann:{p['name']}")]
        ax.boxplot([r[y == d] for d in range(10)], positions=range(10), widths=0.6, showfliers=False)
        ax.set_title(f"{p['name']} (exit {p['node']})", fontsize=9)
        ax.set_xticks(range(10), [str(d) for d in range(10)], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
    for ax in list(axs.flat)[len(ann):]:
        ax.axis("off")
    fig.suptitle("Pooled response per digit (discovery half; boxes 25-75 %, whiskers 1.5 IQR, outliers hidden)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fn, dpi=120, metadata={"Software": None})
    plt.close(fig)


def grid(plt, p, r, y, imgs, fn):
    """Top 16 overall; then per digit (ordered by AUC) the top 8 and bottom 8 within the digit."""
    order_all = np.lexsort((np.arange(len(r)), -r))[:N_TOP_ALL]
    digits = sorted(range(10), key=lambda d: -p["by_digit"][d]["auc_vs_rest"])
    nrow = 2 + len(digits)
    fig = plt.figure(figsize=(17 * 0.62, nrow * 0.74 + 0.4))
    gs = fig.add_gridspec(nrow, 17, wspace=0.04, hspace=0.28, top=0.95, bottom=0.01, left=0.01, right=0.99)

    def show(ax, i, txt):
        ax.imshow(1 - imgs[i], cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(txt, fontsize=5, pad=1)

    for k, i in enumerate(order_all):
        show(fig.add_subplot(gs[k // 8, k % 8]), i, f"{y[i]} · {r[i]:.3g}")
    ax = fig.add_subplot(gs[0:2, 8:])
    ax.axis("off")
    ax.text(0, 0.5, "left: the 16 strongest images, all digits\n(digit · response)\n\nrows below: per digit, ordered by\n"
                    "digit-vs-rest AUC; strongest 8 | weakest 8\n★ = AUC at least " + f"{RESPONDS_AUC}",
            fontsize=7, va="center")
    for row, d in enumerate(digits, start=2):
        idx = np.flatnonzero(y == d)
        o = idx[np.lexsort((idx, -r[idx]))]
        b = p["by_digit"][d]
        for k, i in enumerate(o[:N_WITHIN]):
            show(fig.add_subplot(gs[row, k]), i, f"{r[i]:.3g}")
        for k, i in enumerate(o[::-1][:N_WITHIN][::-1]):
            show(fig.add_subplot(gs[row, 9 + k]), i, f"{r[i]:.3g}")
        lab = fig.add_subplot(gs[row, 8])
        lab.axis("off")
        lab.text(0.5, 0.5, f"{'★' if b['auc_vs_rest'] >= RESPONDS_AUC else ''}{d}\nAUC {b['auc_vs_rest']:.2f}\n0s {b['zero_share']:.0%}",
                 ha="center", va="center", fontsize=5.5)
    title = p.get("name") or f"map {p['node']}"
    fig.suptitle(f"{title}" + (f" (main exit {p['node']})" if p.get("name") else "") +
                 f": mean {p['mean']:.3g}, SD {p['sd']:.3g}, zero on {p['zero_share']:.0%} of images", fontsize=9, y=0.985)
    fig.savefig(fn, dpi=150, metadata={"Software": None}, bbox_inches="tight")
    plt.close(fig)


def figures():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "0"
    import matplotlib.pyplot as plt
    prof = json.load(open(os.path.join(OUT, "profile.json")))
    head, a = read_responses()
    cols = head[2:]
    rows, y, A = a[:, 0].astype(np.int64), a[:, 1].astype(np.int64), a[:, 2:]
    from explaneat.conv.data import load_mnist_raw
    Xr, _ = load_mnist_raw()
    imgs = Xr[rows].reshape(-1, 28, 28) / 255.0
    heatmap(plt, prof, "annotations", "name", os.path.join(OUT, "heatmap_annotations.png"),
            "Annotation main exits x digits (discovery half, 5,000 validation images)")
    heatmap(plt, prof, "hidden_maps", "node", os.path.join(OUT, "heatmap_hidden_maps.png"),
            "All 38 hidden maps x digits (discovery half)")
    distributions(plt, prof, cols, A, y, os.path.join(OUT, "distributions_annotations.png"))
    gd = os.path.join(OUT, "grids")
    os.makedirs(gd, exist_ok=True)
    for p in prof["annotations"]:
        if p["children"]:   # a composition's main exit is one of its children's: same grid
            continue
        grid(plt, p, A[:, cols.index(f"ann:{p['name']}")], y, imgs, os.path.join(gd, f"{p['name']}.png"))
    print(gd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["compute", "figures"])
    s = ap.parse_args().stage
    compute() if s == "compute" else figures()
