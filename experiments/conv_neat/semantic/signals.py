"""Signal cards: each strong cell of the digit signatures (readout.py), shown on the images (see README.md).

A signal is one structure's term in one digit's score. For every cell of ``readout/signatures_structures.csv``
with |evidence| at least ``MIN_EVIDENCE`` logits, a card shows:
  - the vote: the structure's term in digit d's score, averaged over each digit's images (relative to the
    average image), so the card shows which other digits get the same vote;
  - the images: digit d's discovery images ranked by the structure's own per-image evidence for d (the exact
    term), the 8 with the most and the 8 with the least; images the network gets wrong are framed;
  - a viewing aid: the mean of the map that carries most of the signal on d's images, and minus its mean on
    all images (the map's own resolution, upsampled).

    uv run python experiments/conv_neat/semantic/signals.py compute
    uv run python experiments/conv_neat/semantic/signals.py figures
"""

import argparse
import gzip
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from atlas import RECORD, data  # noqa: E402
from readout import OUT as READOUT  # noqa: E402
from explaneat.conv.model_state import ConvModelStateEngine, load_record  # noqa: E402
from explaneat.conv.network import resample  # noqa: E402

torch.set_num_threads(2)
OUT = os.path.join(HERE, "signals")
MIN_EVIDENCE = 1.5   # design choice: logits of evidence for a cell to get a card
N_SHOW = 8


def compute():
    r = json.load(open(os.path.join(READOUT, "readout.json")))
    names, feeders, struct = r["structures"], r["feeders"], r["structure_of"]
    Es, Ep, Ea = (np.array(r[k]) for k in ("evidence_structures", "evidence_structures_presence", "evidence_structures_absence"))
    Em = np.array(r["evidence_maps"])

    _, g, cfg, _ = load_record(RECORD)
    st = ConvModelStateEngine.from_genome(g, cfg).state
    outs = list(st.structure.output_node_ids)
    conns = [c for c in st.structure.connections if c.enabled and c.to_node in outs]
    W = np.asarray(st.head_w, np.float64)
    X, y, val_rows, disc, _ = data()
    Xd, yd, rows = X[disc].astype(np.float64), y[disc], val_rows[disc]
    maps, logits = st.run(Xd, keep=set(feeders) | set(outs))
    pred = logits.numpy().argmax(1)
    T = np.zeros((len(Xd), len(feeders), 10))
    with torch.no_grad():
        for c in conns:
            lvl = st.level(c.to_node)
            src = resample(maps[c.from_node], st.level(c.from_node), lvl, cfg.level_size(lvl))
            k = torch.as_tensor(st.kernels[c.innovation], dtype=torch.float64)
            m = F.conv2d(src, k.view(1, 1, *k.shape), padding=k.shape[0] // 2).mean(dim=(1, 2, 3)).numpy()
            T[:, feeders.index(c.from_node), :] += m[:, None] * W[:, outs.index(c.to_node)][None, :]
    T = T - T.mean(2, keepdims=True)
    T = T - T.mean(0, keepdims=True)                    # relative to the average image
    S = np.stack([T[:, [i for i, f in enumerate(feeders) if struct[f] == s], :].sum(1) for s in names], 1)  # n x s x digit
    own = S[np.arange(len(yd)), :, yd]                  # n x s: evidence for the image's own digit
    votes = np.stack([[[float(S[yd == t, j, d].mean()) for t in range(10)] for j in range(len(names))] for d in range(10)])

    ink = Xd.reshape(len(Xd), -1).sum(1)               # amount of ink: sum of pixel values in [0, 1]
    from scipy.stats import spearmanr
    cells = []
    for d in range(10):
        for j, s in enumerate(names):
            if abs(Es[d, j]) < MIN_EVIDENCE:
                continue
            fi = [i for i, f in enumerate(feeders) if struct[f] == s]
            fstar = feeders[max(fi, key=lambda i: abs(Em[d, i]))]
            idx = np.flatnonzero(yd == d)
            o = idx[np.lexsort((idx, -own[idx, j]))]
            mm = maps[fstar][:, 0].numpy()
            ev, ik = own[idx, j], ink[idx]
            b = np.polyfit(ik, ev, 1)
            res = ev - np.polyval(b, ik)                # evidence beyond what the image's ink predicts
            oi = idx[np.lexsort((idx, -res))]
            rk = {int(i): float(v) for i, v in zip(idx, res)}
            cells.append({"digit": d, "structure": s, "evidence": float(Es[d, j]), "presence": float(Ep[d, j]),
                          "absence": float(Ea[d, j]), "kind": "present" if abs(Ep[d, j]) >= abs(Ea[d, j]) else "absent",
                          "map": fstar, "maps": [feeders[i] for i in fi],
                          "map_evidence": {feeders[i]: float(Em[d, i]) for i in fi},
                          "votes": votes[d, j].tolist(),
                          "most": [{"row": int(rows[i]), "evidence": float(own[i, j]), "pred": int(pred[i])} for i in o[:N_SHOW]],
                          "least": [{"row": int(rows[i]), "evidence": float(own[i, j]), "pred": int(pred[i])} for i in o[::-1][:N_SHOW][::-1]],
                          "ink_spearman": float(spearmanr(ik, ev).statistic), "ink_fit": [float(b[0]), float(b[1])],
                          "most_for_ink": [{"row": int(rows[i]), "evidence": float(own[i, j]), "beyond_ink": rk[int(i)],
                                            "ink": float(ink[i]), "pred": int(pred[i])} for i in oi[:N_SHOW]],
                          "least_for_ink": [{"row": int(rows[i]), "evidence": float(own[i, j]), "beyond_ink": rk[int(i)],
                                             "ink": float(ink[i]), "pred": int(pred[i])} for i in oi[::-1][:N_SHOW][::-1]],
                          "mean_map_digit": np.round(mm[yd == d].mean(0), 6).tolist(),
                          "mean_map_all": np.round(mm.mean(0), 6).tolist()})
    os.makedirs(OUT, exist_ok=True)
    json.dump({"record": os.path.relpath(RECORD, ROOT), "min_evidence": MIN_EVIDENCE, "structures": names,
               "cells": sorted(cells, key=lambda c: (c["digit"], -abs(c["evidence"])))},
              open(os.path.join(OUT, "signals.json"), "w"), indent=1)
    with gzip.GzipFile(os.path.join(OUT, "own_digit_evidence.csv.gz"), "wb", mtime=0) as gz:
        gz.write(("row,digit,pred," + ",".join(names) + "\n").encode())
        for i in range(len(yd)):
            gz.write((f"{rows[i]},{yd[i]},{pred[i]}," + ",".join(f"{v:.6f}" for v in own[i]) + "\n").encode())
    print(len(cells), "cells")


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from explaneat.conv.data import load_mnist_raw
    sig = json.load(open(os.path.join(OUT, "signals.json")))
    Xr, _ = load_mnist_raw()
    od = os.path.join(OUT, "cards")
    os.makedirs(od, exist_ok=True)
    manifest = []
    for c in sig["cells"]:
        d, s = c["digit"], c["structure"]
        fig = plt.figure(figsize=(11, 5.6))
        gs = fig.add_gridspec(3, 17, height_ratios=[2.2, 1.6, 1.6], hspace=0.45, wspace=0.08,
                              left=0.04, right=0.99, top=0.84, bottom=0.03)
        ax = fig.add_subplot(gs[0, 0:7])
        v = np.array(c["votes"])
        ax.bar(range(10), v, color=["#b2182b" if t == d else "#9aa5b3" for t in range(10)])
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xticks(range(10), [str(t) for t in range(10)], fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(f"its vote for '{d}', on each digit's images (logits)", fontsize=8.5)
        md, ma = np.array(c["mean_map_digit"]), np.array(c["mean_map_all"])
        for k, (M, ttl, cm, sym) in enumerate(((md, f"map {c['map']}: mean on {d}s", "magma", False),
                                               (ma, "mean on all images", "magma", False),
                                               (md - ma, f"{d}s minus all", "RdBu_r", True))):
            a2 = fig.add_subplot(gs[0, 8 + 3 * k:11 + 3 * k])
            lim = np.abs(md - ma).max() or 1.0
            a2.imshow(M, cmap=cm, vmin=-lim if sym else min(md.min(), ma.min()), vmax=lim if sym else max(md.max(), ma.max()))
            a2.set_xticks([])
            a2.set_yticks([])
            a2.set_title(ttl, fontsize=7.5)
        for rowk, (key, lab) in enumerate((("most", "most evidence"), ("least", "least evidence")), start=1):
            la = fig.add_subplot(gs[rowk, 0])
            la.axis("off")
            la.text(0.5, 0.5, lab.replace(" ", "\n"), ha="center", va="center", fontsize=7)
            for k, im in enumerate(c[key]):
                a3 = fig.add_subplot(gs[rowk, 1 + 2 * k:3 + 2 * k])
                a3.imshow(1 - Xr[im["row"]].reshape(28, 28) / 255.0, cmap="gray", vmin=0, vmax=1)
                a3.set_xticks([])
                a3.set_yticks([])
                wrong = im["pred"] != d
                for sp in a3.spines.values():
                    sp.set_color("#d7301f" if wrong else "0.6")
                    sp.set_linewidth(2.2 if wrong else 0.6)
                a3.set_title(f"{im['evidence']:+.1f}" + (f" →{im['pred']}" if wrong else ""), fontsize=6.5,
                             color="#d7301f" if wrong else "black", pad=1.5)
        word = "fires more than usual (present)" if c["kind"] == "present" else "fires less than usual (absent)"
        fig.suptitle(f"digit {d} · {s} {word} · {c['evidence']:+.1f} logits for '{d}'  "
                     f"(present {c['presence']:+.1f}, absent {c['absence']:+.1f}; maps {', '.join(c['maps'])})", fontsize=9.5)
        fn = f"d{d}_{s}.png"
        fig.savefig(os.path.join(od, fn), dpi=130, metadata={"Software": None})
        plt.close(fig)
        manifest.append({"file": f"cards/{fn}", **{k: c[k] for k in ("digit", "structure", "evidence", "kind", "map", "maps")}})
    json.dump(manifest, open(os.path.join(OUT, "cards.json"), "w"), indent=1)
    print(len(manifest), "cards in", od)
    ink_cards(plt, sig, Xr)


def ink_cards(plt, sig, Xr):
    """The same cells with the ink taken out: images ranked by evidence beyond what their ink predicts
    (residual of a straight-line fit of evidence on ink, within the digit)."""
    od = os.path.join(OUT, "cards_ink")
    os.makedirs(od, exist_ok=True)
    for c in sig["cells"]:
        d, s = c["digit"], c["structure"]
        fig = plt.figure(figsize=(11, 3.3))
        gs = fig.add_gridspec(2, 17, hspace=0.45, wspace=0.08, left=0.04, right=0.99, top=0.80, bottom=0.03)
        for rowk, (key, lab) in enumerate((("most_for_ink", "most for\nits ink"), ("least_for_ink", "least for\nits ink"))):
            la = fig.add_subplot(gs[rowk, 0])
            la.axis("off")
            la.text(0.5, 0.5, lab, ha="center", va="center", fontsize=7)
            for k, im in enumerate(c[key]):
                a3 = fig.add_subplot(gs[rowk, 1 + 2 * k:3 + 2 * k])
                a3.imshow(1 - Xr[im["row"]].reshape(28, 28) / 255.0, cmap="gray", vmin=0, vmax=1)
                a3.set_xticks([])
                a3.set_yticks([])
                wrong = im["pred"] != d
                for sp in a3.spines.values():
                    sp.set_color("#d7301f" if wrong else "0.6")
                    sp.set_linewidth(2.2 if wrong else 0.6)
                a3.set_title(f"{im['beyond_ink']:+.1f} · ink {im['ink']:.0f}" + (f" →{im['pred']}" if wrong else ""),
                             fontsize=6.3, color="#d7301f" if wrong else "black", pad=1.5)
        fig.suptitle(f"digit {d} · {s}, ink taken out: evidence beyond what the ink predicts  "
                     f"(within {d}s, Spearman r of evidence with ink = {c['ink_spearman']:+.2f})", fontsize=9.5)
        fig.savefig(os.path.join(od, f"d{d}_{s}.png"), dpi=130, metadata={"Software": None})
        plt.close(fig)
    print(len(sig["cells"]), "ink cards in", od)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["compute", "figures"])
    s = ap.parse_args().stage
    compute() if s == "compute" else figures()
