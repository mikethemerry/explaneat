"""Cases for the POC close-out (see README.md): positive and negative galleries, feature-space flips, stroke-edit flips.

Every digit score is an exact sum of a constant and one term per structure (readout.py). All three stages use
those exact terms, on the held-out half of the validation split (after the Phase 3 test).

    galleries  for each Phase 3 prediction that held: the 'with' and 'without' images (Claude's labels) where the
               structure's evidence agrees most and least with the prediction (four rows)
    flips      for every correctly read held-out image: move one structure's terms a fraction t of the way to
               their average on another digit's images; the smallest t that changes the read, over structures
               and rival digits (exact: the scores are linear in t)
    edits      two stroke edits with a control each: a bar closing the top of open-top 4s, a base under plain 1s;
               the change in the margin split exactly over the structures, and whether putting back the main
               structure's terms undoes each flip
    figures    reads the files above

    uv run python experiments/conv_neat/semantic/cases.py galleries
    uv run python experiments/conv_neat/semantic/cases.py flips
    uv run python experiments/conv_neat/semantic/cases.py edits
    uv run python experiments/conv_neat/semantic/cases.py figures
"""

import argparse
import csv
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

from atlas import RECORD  # noqa: E402
from phase3 import PRE, claude_labels, held_out  # noqa: E402

torch.set_num_threads(2)
OUT = os.path.join(HERE, "cases")
N_SHOW = 6
EDIT_SEED = 0


class Terms:
    """The network split into a constant and one 10-vector of score terms per structure (exact)."""

    def __init__(self):
        from explaneat.conv.model_state import ConvModelStateEngine, load_record
        r = json.load(open(os.path.join(HERE, "readout", "readout.json")))
        self.feeders, self.struct, self.names = r["feeders"], r["structure_of"], r["structures"]
        _, g, self.cfg, _ = load_record(RECORD)
        self.st = ConvModelStateEngine.from_genome(g, self.cfg).state
        self.outs = list(self.st.structure.output_node_ids)
        self.conns = [c for c in self.st.structure.connections if c.enabled and c.to_node in self.outs]
        self.W = np.asarray(self.st.head_w, np.float64)
        self.c0 = np.array([float(self.st.node(o).bias or 0.0) for o in self.outs]) @ self.W.T + np.asarray(self.st.head_b, np.float64)

    @torch.no_grad()
    def __call__(self, X):
        """X: images (N, 28, 28) in [0, 1] -> (terms (N, structures, 10), logits (N, 10))."""
        from explaneat.conv.network import resample
        X = np.asarray(X, np.float64).reshape(-1, 1, 28, 28)
        out = np.zeros((len(X), len(self.names), 10))
        for i in range(0, len(X), 500):
            maps, _ = self.st.run(X[i:i + 500], keep=set(self.feeders) | set(self.outs))
            for c in self.conns:
                lvl = self.st.level(c.to_node)
                src = resample(maps[c.from_node], self.st.level(c.from_node), lvl, self.cfg.level_size(lvl))
                k = torch.as_tensor(self.st.kernels[c.innovation], dtype=torch.float64)
                m = F.conv2d(src, k.view(1, 1, *k.shape), padding=k.shape[0] // 2).mean(dim=(1, 2, 3)).numpy()
                j = self.names.index(self.struct[c.from_node])
                out[i:i + 500, j, :] += m[:, None] * self.W[:, self.outs.index(c.to_node)][None, :]
        return out, self.c0 + out.sum(1)


def images(rows):
    _, X, y = held_out()
    return (X[rows].reshape(-1, 28, 28) / 255.0).astype(np.float32).astype(np.float64), y[rows].astype(int)


# =============================================================================== galleries
def galleries():
    L = claude_labels()
    res = json.load(open(os.path.join(HERE, "phase3", "results.json")))["results"]
    held = [r for r in res if r.get("holds")]
    rows = sorted({r for d in L.values() for r in d})
    X, y = images(np.array(rows))
    terms = Terms()
    T, _ = terms(X)
    names = terms.names
    Tc = T - T.mean(2, keepdims=True)
    ix = {r: i for i, r in enumerate(rows)}
    out = []
    for r in held:
        lab, s, d, sign = L[r["property"]], r["structure"], r["digit"], (-1 if r["predicted"] == "less" else 1)
        ev = {row: float(Tc[ix[row], names.index(s), d]) for row in lab}
        cell = {"property": r["property"], "structure": s, "digit": d, "predicted": r["predicted"], "auc": r["auc"]}
        for side in ("with", "without"):
            rs = sorted((row for row, v in lab.items() if v == side), key=lambda row: (sign * ev[row] * (1 if side == "with" else -1), row))
            # as predicted: 'with' images move the predicted way (sign), 'without' images the other way
            cell[f"{side}_as_predicted"] = [{"row": int(q), "evidence": ev[q]} for q in rs[::-1][:N_SHOW]]
            cell[f"{side}_against"] = [{"row": int(q), "evidence": ev[q]} for q in rs[:N_SHOW]]
        out.append(cell)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "galleries.json"), "w"), indent=1)
    print(len(out), "galleries")


# =============================================================================== flips
def first_flip(L, D, p):
    """Scores L + t D (t in [0, 1]); the smallest t at which another class overtakes p, and that class."""
    best_t, best_k = np.inf, -1
    for k in range(10):
        if k == p:
            continue
        gap, closing = L[p] - L[k], D[k] - D[p]
        if closing > 0:
            t = gap / closing
            if t <= 1 and t < best_t:
                best_t, best_k = t, k
    return best_t, best_k


def flips():
    rows = np.loadtxt(os.path.join(HERE, "atlas", "split_heldout.txt"), dtype=np.int64)
    X, y = images(rows)
    terms = Terms()
    T, logits = terms(X)
    names = terms.names
    pred = logits.argmax(1)
    tmpl = np.stack([T[y == j].mean(0) for j in range(10)])   # digit x structure x 10
    out = []
    for n in np.flatnonzero(pred == y):
        best = (np.inf, None, None, None)
        for si in range(len(names)):
            for j in range(10):
                if j == y[n]:
                    continue
                t, k = first_flip(logits[n], tmpl[j, si] - T[n, si], y[n])
                if t < best[0]:
                    best = (t, names[si], j, k)
        out.append({"row": int(rows[n]), "digit": int(y[n]), "t": None if not np.isfinite(best[0]) else float(best[0]),
                    "structure": best[1], "toward": best[2], "becomes": best[3]})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "flips.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["row", "digit", "t", "structure", "toward", "becomes"])
        w.writeheader()
        for o in out:
            w.writerow({**o, "t": "" if o["t"] is None else f"{o['t']:.4f}"})
    summ = {"n_correct": len(out), "n_heldout": int(len(rows)), "network_accuracy_heldout": float((pred == y).mean()),
            "share_flippable_by_one_structure": float(np.mean([o["t"] is not None for o in out])), "by_digit": {}}
    for d in range(10):
        od = [o for o in out if o["digit"] == d]
        fl = [o for o in od if o["t"] is not None]
        hinge = {}
        for o in fl:
            hinge[(o["structure"], o["becomes"])] = hinge.get((o["structure"], o["becomes"]), 0) + 1
        top = sorted(hinge.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        summ["by_digit"][str(d)] = {"n": len(od), "flippable": len(fl), "median_t": float(np.median([o["t"] for o in fl])) if fl else None,
                                    "top_hinges": [{"structure": k[0], "becomes": int(k[1]), "n": v} for k, v in top]}
    json.dump(summ, open(os.path.join(OUT, "flips_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "by_digit"}, indent=1))


# =============================================================================== edits
EDITS = [
    {"id": "close_top_4", "property": "P4", "digit": 4, "rival": 9, "structure": "S5", "from": "without",
     "test": {"kind": "line", "p0": [0.0, 0.0], "p1": [0.0, 1.0], "width": 2},
     "control": {"kind": "line", "p0": [1.0, 0.0], "p1": [1.0, 1.0], "width": 2},
     "words": "a bar joining the two upper strokes (closing the top)", "control_words": "the same bar along the bottom of the digit"},
    {"id": "base_on_1", "property": "P1", "digit": 1, "rival": None, "structure": "S2", "from": "without",
     "test": {"kind": "bar", "at": [1.0, 0.5], "length": 10, "angle": 0.0, "width": 2},
     "control": {"kind": "bar", "at": [0.5, 0.5], "length": 10, "angle": 90.0, "width": 2},
     "words": "a 10-pixel horizontal base under the stroke", "control_words": "the same 10-pixel stroke drawn upright through the middle"},
]


def edits():
    from explaneat.conv.explain.investigate import edit_one
    L = claude_labels()
    terms = Terms()
    names = terms.names
    rng = np.random.default_rng(EDIT_SEED)
    out = []
    os.makedirs(OUT, exist_ok=True)
    for e in EDITS:
        rows = np.array(sorted(r for r, v in L[e["property"]].items() if v == e["from"]))
        X, y = images(rows)
        T0, L0 = terms(X)
        keep = L0.argmax(1) == e["digit"]
        rows, X, T0, L0 = rows[keep], X[keep], T0[keep], L0[keep]
        res = {"id": e["id"], "n": int(len(rows)), "words": e["words"], "control_words": e["control_words"], "structure": e["structure"]}
        for arm in ("test", "control"):
            ed = [edit_one(x, e[arm], rng) for x in X]
            Xe = np.stack([x if v is None else v for x, v in zip(X, ed)])
            T1, L1 = terms(Xe)
            d = e["digit"]
            other = np.where(np.arange(10)[None, :] == d, -np.inf, L1)
            rival = other.argmax(1) if e["rival"] is None else np.full(len(L1), e["rival"])
            m0 = L0[np.arange(len(L0)), d] - L0[np.arange(len(L0)), rival]
            m1 = L1[np.arange(len(L1)), d] - L1[np.arange(len(L1)), rival]
            dT = (T1 - T0)[np.arange(len(L0)), :, d] - (T1 - T0)[np.arange(len(L0)), :, rival]   # margin change by structure
            flipped = L1.argmax(1) != d
            si = names.index(e["structure"])
            Lb = L1 - (T1[:, si] - T0[:, si])      # put the main structure's terms back
            undone = flipped & (Lb.argmax(1) == d)
            res[arm] = {"flip_rate": float(flipped.mean()), "flips_to": {str(k): int((L1.argmax(1)[flipped] == k).sum()) for k in range(10) if (L1.argmax(1)[flipped] == k).any()},
                        "margin_change_mean": float((m1 - m0).mean()),
                        "margin_change_by_structure": {nm: float(dT[:, k].mean()) for k, nm in enumerate(names)},
                        "share_of_margin_change_from_structure": float(dT[:, si].mean() / (m1 - m0).mean()) if (m1 - m0).mean() != 0 else None,
                        "put_back_undoes": float(undone.sum() / max(flipped.sum(), 1)), "n_flipped": int(flipped.sum())}
            ex = np.arange(min(8, len(X)))       # the first 8 images (row order), flipped or not
            res[arm]["examples"] = [{"row": int(rows[i]), "becomes": int(L1[i].argmax()), "margin_change": float(m1[i] - m0[i])} for i in ex]
        out.append(res)
    json.dump(out, open(os.path.join(OUT, "edits.json"), "w"), indent=1)
    for r in out:
        print(r["id"], r["n"], {a: {k: r[a][k] for k in ("flip_rate", "flips_to", "share_of_margin_change_from_structure", "put_back_undoes")} for a in ("test", "control")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["galleries", "flips", "edits", "figures"])
    s = ap.parse_args().stage
    if s == "figures":
        from cases_figures import figures
        figures()
    else:
        {"galleries": galleries, "flips": flips, "edits": edits}[s]()
