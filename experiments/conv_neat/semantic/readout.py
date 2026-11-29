"""The readout of the ws50k network: digit scores as a linear vote over how much each map fires (see README.md).

The ten score maps are identity-activated sums of convolutions, averaged over the image and passed through
a 10x10 linear head. Resampling between levels preserves the mean (average pooling down, nearest up), and the
mean of a zero-padded convolution is (kernel sum) x (source mean) up to border effects, so each logit is

    logit_d = c_d + sum_f a[f, d] * mean(map_f),   a[f, d] = sum_o head_w[d, o] * kernel_sum(f -> o)

read straight from the genome (no fitting). This script checks that approximation against the network's
logits on the discovery half. The signatures use the exact split instead: each feeding map's own convolution
term, averaged over its score map and passed through the head (these terms sum to the logits exactly; the
border effects are kept). A digit's signature is the evidence each feeding map (and each structure) gives for
digit d on d's own images, relative to the average image, with the terms centred across digits (softmax
ignores a shift shared by all digits).

    uv run python experiments/conv_neat/semantic/readout.py compute
    uv run python experiments/conv_neat/semantic/readout.py figures
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from atlas import RECORD, data  # noqa: E402
from explaneat.conv.model_state import ConvModelStateEngine, load_record  # noqa: E402

torch.set_num_threads(2)
OUT = os.path.join(HERE, "readout")
STRUCT_ORDER = ["image", "S1.1", "S1.4", "S2", "S4", "S5", "S6", "S7", "S8.2", "S8.3", "S8.4"]


def base(n):
    return n.split("_")[0]


def owners(eng):
    """Base map id -> the leaf annotation that holds it."""
    own = {}
    for a in eng.annotations:
        if a.name == "root" or eng.children_of(a.name):
            continue
        for n in a.subgraph_nodes:
            if not n.startswith("p"):
                own[base(n)] = a.name
    return own


def compute():
    eng, g, cfg, rec = load_record(RECORD)
    st = ConvModelStateEngine.from_genome(g, cfg).state
    outs = list(st.structure.output_node_ids)
    conns = [c for c in st.structure.connections if c.enabled and c.to_node in outs]
    feeders = sorted({c.from_node for c in conns}, key=lambda n: (n != "-1", int(n) if n.lstrip("-").isdigit() else 0))
    own = owners(eng)
    struct = {f: ("image" if f == "-1" else own[f]) for f in feeders}
    K = np.zeros((len(feeders), len(outs)))           # kernel sums, feeder x score map
    for c in conns:
        K[feeders.index(c.from_node), outs.index(c.to_node)] += float(np.sum(st.kernels[c.innovation]))
    W = np.asarray(st.head_w, np.float64)              # digit x score map
    a = K @ W.T                                        # feeder x digit
    c0 = np.array([float(st.node(o).bias or 0.0) for o in outs]) @ W.T + np.asarray(st.head_b, np.float64)

    X, y, _, disc, _ = data()
    Xd, yd = X[disc].astype(np.float64), y[disc]
    maps, logits = st.run(Xd, keep=set(feeders) | set(outs))
    logits = logits.numpy()
    P = np.column_stack([maps[f].reshape(len(Xd), -1).mean(1).numpy() for f in feeders])
    approx = c0 + P @ a
    err = approx - logits
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
    cv = cross_val_score(lr, P, yd, cv=StratifiedKFold(5, shuffle=True, random_state=0))

    ac = a - a.mean(1, keepdims=True)                  # centred across digits
    sd = P.std(0)
    # exact split: each feeder's own convolution term, averaged over the score map, through the head
    T = np.zeros((len(Xd), len(feeders), 10))
    import torch.nn.functional as F
    from explaneat.conv.network import resample
    with torch.no_grad():
        for c in conns:
            o = c.to_node
            lvl = st.level(o)
            src = resample(maps[c.from_node], st.level(c.from_node), lvl, cfg.level_size(lvl))
            k = torch.as_tensor(st.kernels[c.innovation], dtype=torch.float64)
            m = F.conv2d(src, k.view(1, 1, *k.shape), padding=k.shape[0] // 2).mean(dim=(1, 2, 3)).numpy()
            T[:, feeders.index(c.from_node), :] += m[:, None] * W[:, outs.index(o)][None, :]
    exact = c0 + T.sum(1)
    T = T - T.mean(2, keepdims=True)                    # centred across digits
    E = np.stack([T[yd == d, :, d].mean(0) - T[:, :, d].mean(0) for d in range(10)])   # digit x feeder
    # presence / absence: the feeder fires more (less) on d's images than on the average image
    above = np.stack([P[yd == d].mean(0) > P.mean(0) for d in range(10)])             # digit x feeder
    per_sd = (ac * sd[:, None]).T                                              # digit x feeder
    names = [s for s in STRUCT_ORDER if s in struct.values()]
    Es = np.stack([[E[d, [i for i, f in enumerate(feeders) if struct[f] == s]].sum() for s in names] for d in range(10)])
    Ep = np.stack([[E[d, [i for i, f in enumerate(feeders) if struct[f] == s and above[d, i]]].sum() for s in names] for d in range(10)])
    Ea = Es - Ep
    cl = logits - logits.mean(1, keepdims=True)

    res = {"record": os.path.relpath(RECORD, ROOT), "images": "discovery half of the validation split",
           "n": int(len(yd)), "feeders": feeders, "structure_of": struct, "structures": names,
           "check": {"exact_split_max_abs_logit_error": float(np.abs(exact - logits).max()),
                     "logit_r2": float(1 - (err ** 2).sum() / ((logits - logits.mean(0)) ** 2).sum()),
                     "max_abs_logit_error": float(np.abs(err).max()), "mean_abs_logit_error": float(np.abs(err).mean()),
                     "argmax_agreement": float((approx.argmax(1) == logits.argmax(1)).mean()),
                     "network_accuracy": float((logits.argmax(1) == yd).mean()),
                     "linear_readout_accuracy": float((approx.argmax(1) == yd).mean()),
                     "lr_on_pooled_feeders_cv5_accuracy": float(cv.mean())},
           "weights_centred": ac.tolist(), "per_sd": per_sd.tolist(), "evidence_maps": E.tolist(),
           "evidence_structures": Es.tolist(), "evidence_structures_presence": Ep.tolist(),
           "evidence_structures_absence": Ea.tolist(), "feeder_above_average": above.astype(int).tolist(),
           "evidence_sum_vs_mean_centred_logit": [[float(E[d].sum()), float(cl[yd == d, d].mean() - cl[:, d].mean())] for d in range(10)]}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "readout.json"), "w"), indent=1)
    for fn, M, cols in (("signatures_structures.csv", Es, names), ("signatures_maps.csv", E, feeders),
                        ("signatures_structures_presence.csv", Ep, names), ("signatures_structures_absence.csv", Ea, names),
                        ("weights_per_sd_maps.csv", per_sd, feeders)):
        with open(os.path.join(OUT, fn), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["digit"] + cols)
            for d in range(10):
                w.writerow([d] + [f"{v:.4f}" for v in M[d]])
    print(json.dumps(res["check"], indent=1))


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = json.load(open(os.path.join(OUT, "readout.json")))
    names, feeders, struct = r["structures"], r["feeders"], r["structure_of"]
    Es = np.array(r["evidence_structures"])
    E = np.array(r["evidence_maps"])

    def panel(ax, M, cols, title, lim):
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(10), [str(d) for d in range(10)])
        ax.set_ylabel("digit")
        ax.set_title(title, fontsize=10)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if abs(M[i, j]) >= 0.5:
                    ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=6.5,
                            color="white" if abs(M[i, j]) > 0.6 * lim else "black")
        return im

    lim = float(np.ceil(np.abs(Es).max()))
    fig, ax = plt.subplots(figsize=(8, 5.2))
    im = panel(ax, Es, names, "Evidence for each digit on its own images, by structure (logit units)", lim)
    fig.colorbar(im, ax=ax, fraction=0.04, label="red: votes for the digit · blue: votes against")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "signatures_structures.png"), dpi=140, metadata={"Software": None})
    plt.close(fig)

    cols = [f"{f} ({struct[f]})" if f != "-1" else "image" for f in feeders]
    lim = float(np.ceil(np.abs(E).max()))
    fig, ax = plt.subplots(figsize=(11, 5.4))
    im = panel(ax, E, cols, "The same, by feeding map", lim)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "signatures_maps.png"), dpi=140, metadata={"Software": None})
    plt.close(fig)

    Ep, Ea = np.array(r["evidence_structures_presence"]), np.array(r["evidence_structures_absence"])
    fig, axs = plt.subplots(2, 5, figsize=(15, 6.6), sharex=True)
    lim = float(np.ceil(max(np.abs(Ep).max(), np.abs(Ea).max(), np.abs(Es).max())))
    yy = np.arange(len(names))
    for d, ax in enumerate(axs.flat):
        for v, off, kw in ((Ep[d], -0.2, {"color": "#b2182b", "label": "fires more than usual (present)"}),
                           (Ea[d], 0.2, {"color": "#fddbc7", "edgecolor": "#b2182b", "hatch": "////", "lw": 0.6,
                                         "label": "fires less than usual (absent)"})):
            ax.barh(yy + off, v, height=0.4, **kw)
        ax.axvline(0, color="0.3", lw=0.8)
        ax.set_yticks(yy, names, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlim(-lim, lim)
        ax.set_title(f"digit {d}", fontsize=10)
        ax.tick_params(axis="x", labelsize=7)
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle("Digit signatures: what each structure contributes to a digit's score on that digit's images "
                 "(relative to the average image, logit units; right of 0 = votes for the digit)", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(OUT, "signature_cards.png"), dpi=140, metadata={"Software": None})
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["compute", "figures"])
    s = ap.parse_args().stage
    compute() if s == "compute" else figures()
