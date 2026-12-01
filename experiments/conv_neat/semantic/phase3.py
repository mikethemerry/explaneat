"""Phase 3: test the Checkpoint 2 properties on held-out images (see README.md, phase3/preregistration.json).

The labels are made before any held-out response is computed. Stages, in order:

    sample     draw the labelled sample: 150 held-out images per digit (seed in the preregistration)
    sheets     numbered contact sheets of the sampled images (images only) for labelling
    extend     amendment A1: every other held-out image of the digits of the rare properties, numbered
               from 150 on (sample_ext.csv), and their contact sheets
    subset     the second labeller's 20 per property (A1: 10 of Claude's 'with', 10 of 'without', shuffled),
               with the images inline (JSON, no labels)
    test       (only after the label files are committed) evidence and response on the sample, AUCs,
               bootstrap intervals, agreement between labellers, verdicts

    uv run python experiments/conv_neat/semantic/phase3.py sample
    uv run python experiments/conv_neat/semantic/phase3.py sheets
    uv run python experiments/conv_neat/semantic/phase3.py extend
    uv run python experiments/conv_neat/semantic/phase3.py subset
    uv run python experiments/conv_neat/semantic/phase3.py test
"""

import argparse
import base64
import csv
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

OUT = os.path.join(HERE, "phase3")
PRE = json.load(open(os.path.join(OUT, "preregistration.json")))
N_SUBSET = 20          # Mike's choice at Checkpoint 2
SUBSET_SEED = 2
PER_SHEET = 75


def held_out():
    rows = np.loadtxt(os.path.join(HERE, "atlas", "split_heldout.txt"), dtype=np.int64)
    from explaneat.conv.data import load_mnist_raw
    X, y = load_mnist_raw()
    return rows, X, y


def read_sample():
    with open(os.path.join(OUT, "sample.csv")) as fh:
        return [{"row": int(r["row"]), "digit": int(r["digit"]), "n": int(r["n"])} for r in csv.DictReader(fh)]


def sample():
    rows, X, y = held_out()
    rng = np.random.default_rng(PRE["sample"]["seed"])
    out = []
    for d in PRE["sample"]["digits"]:
        cand = rows[y[rows].astype(int) == d]
        pick = np.sort(rng.choice(cand, PRE["sample"]["per_digit"], replace=False))
        out += [{"row": int(r), "digit": d, "n": i} for i, r in enumerate(pick)]
    with open(os.path.join(OUT, "sample.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["row", "digit", "n"])
        w.writeheader()
        w.writerows(out)
    print(len(out), "images")


def sheets():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, X, _ = held_out()
    S = read_sample()
    od = os.path.join(OUT, "sheets")
    os.makedirs(od, exist_ok=True)
    for d in PRE["sample"]["digits"]:
        items = [s for s in S if s["digit"] == d]
        for k in range(0, len(items), PER_SHEET):
            part = items[k:k + PER_SHEET]
            fig, axs = plt.subplots(5, 15, figsize=(15 * 1.05, 5 * 1.2))
            for ax in axs.flat:
                ax.axis("off")
            for ax, s in zip(axs.flat, part):
                ax.imshow(1 - X[s["row"]].reshape(28, 28) / 255.0, cmap="gray", vmin=0, vmax=1)
                ax.set_title(str(s["n"]), fontsize=9, pad=2)
            fig.suptitle(f"held-out {d}s, images {part[0]['n']}-{part[-1]['n']}", fontsize=11)
            fig.tight_layout()
            fig.savefig(os.path.join(od, f"d{d}_{k // PER_SHEET}.png"), dpi=90, metadata={"Software": None})
            plt.close(fig)
    print(od)


EXT_PROPS = ["P1", "P4", "P5", "P6", "P7", "P9", "P12"]   # amendment A1


def read_ext():
    with open(os.path.join(OUT, "sample_ext.csv")) as fh:
        return [{"row": int(r["row"]), "digit": int(r["digit"]), "n": int(r["n"])} for r in csv.DictReader(fh)]


def extend():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, X, y = held_out()
    S = read_sample()
    taken = {s["row"] for s in S}
    digits = sorted({p["digit"] for p in PRE["properties"] if p["id"] in EXT_PROPS})
    out = []
    for d in digits:
        rest = sorted(int(r) for r in rows[y[rows].astype(int) == d] if int(r) not in taken)
        out += [{"row": r, "digit": d, "n": 150 + i} for i, r in enumerate(rest)]
    with open(os.path.join(OUT, "sample_ext.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["row", "digit", "n"])
        w.writeheader()
        w.writerows(out)
    od = os.path.join(OUT, "sheets_ext")
    os.makedirs(od, exist_ok=True)
    per = 100
    for d in digits:
        items = [s for s in out if s["digit"] == d]
        for k in range(0, len(items), per):
            part = items[k:k + per]
            fig, axs = plt.subplots(5, 20, figsize=(20 * 1.0, 5 * 1.15))
            for ax in axs.flat:
                ax.axis("off")
            for ax, s in zip(axs.flat, part):
                ax.imshow(1 - X[s["row"]].reshape(28, 28) / 255.0, cmap="gray", vmin=0, vmax=1)
                ax.set_title(str(s["n"]), fontsize=9, pad=2)
            fig.suptitle(f"held-out {d}s (extension), images {part[0]['n']}-{part[-1]['n']}", fontsize=11)
            fig.tight_layout()
            fig.savefig(os.path.join(od, f"d{d}_{k // per}.png"), dpi=85, metadata={"Software": None})
            plt.close(fig)
    print(len(out), "extension images;", od)


def png_b64(img):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray((255 - img).astype(np.uint8)).resize((84, 84), Image.NEAREST).save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode()


def claude_labels():
    """{property: {(digit, n): 'with' | 'without' | 'unsure'}} over the sample (and the A1 extension)."""
    S = read_sample()
    ext = read_ext() if os.path.exists(os.path.join(OUT, "sample_ext.csv")) else []
    main = json.load(open(os.path.join(OUT, "labels_claude.json")))["labels"]
    more = json.load(open(os.path.join(OUT, "labels_claude_ext.json")))["labels"] if ext else {}
    out = {}
    for p in PRE["properties"]:
        pid, d = p["id"], p["digit"]
        items = [s for s in S if s["digit"] == d] + ([s for s in ext if s["digit"] == d] if pid in more else [])
        w = set(main[pid]["with"]) | set(more.get(pid, {}).get("with", []))
        u = set(main[pid]["unsure"]) | set(more.get(pid, {}).get("unsure", []))
        out[pid] = {s["row"]: ("with" if s["n"] in w else "unsure" if s["n"] in u else "without") for s in items}
    return out


def subset():
    """A1: per property, 10 images from Claude's 'with' and 10 from Claude's 'without', in a seeded random order;
    the labels and the split are not written to the file the labelling page reads."""
    _, X, _ = held_out()
    L = claude_labels()
    rng = np.random.default_rng(SUBSET_SEED)
    out = []
    for p in PRE["properties"]:
        lab = L[p["id"]]
        pick = []
        for side in ("with", "without"):
            pool = sorted(r for r, v in lab.items() if v == side)
            pick += rng.choice(pool, N_SUBSET // 2, replace=False).tolist()
        pick = [pick[i] for i in rng.permutation(len(pick))]
        out += [{"property": p["id"], "row": int(r), "digit": p["digit"], "png": png_b64(X[r].reshape(28, 28))} for r in pick]
    with open(os.path.join(OUT, "mike_subset.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["property", "row", "digit"])
        w.writeheader()
        w.writerows([{k: o[k] for k in ("property", "row", "digit")} for o in out])
    json.dump(out, open(os.path.join(OUT, "mike_subset_images.json"), "w"))
    print(len(out), "images for the second labeller")


def mike_labels():
    """labels_mike.json: {property: {row: 'with' | 'without' | 'unsure'}}, exported from the labelling page."""
    f = os.path.join(OUT, "labels_mike.json")
    if not os.path.exists(f):
        return {}
    return {k: {int(r): v for r, v in d.items()} for k, d in json.load(open(f))["labels"].items()}


def auc(pos, neg):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot(pos, neg, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n)]
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def evidence(rows):
    """Each structure's exact evidence for the image's own digit (signals.py), and each structure's main-exit
    pooled response (atlas.py), for the given MNIST rows."""
    import torch
    import torch.nn.functional as F
    from atlas import RECORD
    from explaneat.conv.model_state import ConvModelStateEngine, load_record
    from explaneat.conv.network import resample
    torch.set_num_threads(2)
    r = json.load(open(os.path.join(HERE, "readout", "readout.json")))
    feeders, struct, names = r["feeders"], r["structure_of"], r["structures"]
    eng, g, cfg, _ = load_record(RECORD)
    st = ConvModelStateEngine.from_genome(g, cfg).state
    outs = list(st.structure.output_node_ids)
    conns = [c for c in st.structure.connections if c.enabled and c.to_node in outs]
    W = np.asarray(st.head_w, np.float64)
    _, X, y = held_out()
    Xr = (X[rows].reshape(-1, 1, 28, 28) / 255.0).astype(np.float32).astype(np.float64)
    yr = y[rows].astype(int)
    maps, _ = st.run(Xr, keep=set(feeders) | set(outs))
    T = np.zeros((len(rows), len(feeders), 10))
    with torch.no_grad():
        for c in conns:
            lvl = st.level(c.to_node)
            src = resample(maps[c.from_node], st.level(c.from_node), lvl, cfg.level_size(lvl))
            k = torch.as_tensor(st.kernels[c.innovation], dtype=torch.float64)
            m = F.conv2d(src, k.view(1, 1, *k.shape), padding=k.shape[0] // 2).mean(dim=(1, 2, 3)).numpy()
            T[:, feeders.index(c.from_node), :] += m[:, None] * W[:, outs.index(c.to_node)][None, :]
    T = T - T.mean(2, keepdims=True)
    ev = {s: T[np.arange(len(rows)), :, yr][:, [i for i, f in enumerate(feeders) if struct[f] == s]].sum(1) for s in names}
    mains = {a.name: a.evidence["main_exit"] for a in eng.annotations if a.name in names}
    resp = {}
    for i in range(0, len(rows), 500):
        m, _ = eng.state.forward(torch.as_tensor(Xr[i:i + 500]), only=set(mains.values()))
        for s, node in mains.items():
            resp.setdefault(s, []).append(m[node].reshape(m[node].shape[0], -1).mean(1).numpy())
    resp = {s: np.concatenate(v) for s, v in resp.items()}
    ink = Xr.reshape(len(rows), -1).sum(1)
    return ev, resp, ink


def test():
    L = claude_labels()
    M = mike_labels()
    rows = sorted({r for d in L.values() for r in d})
    ev, resp, ink = evidence(np.array(rows))
    ix = {r: i for i, r in enumerate(rows)}
    bar, mn = PRE["pass_bar"], PRE["min_per_class"]
    res = []
    for p in PRE["properties"]:
        lab = L[p["id"]]
        w = [ix[r] for r, v in sorted(lab.items()) if v == "with"]
        wo = [ix[r] for r, v in sorted(lab.items()) if v == "without"]
        testable = len(w) >= mn and len(wo) >= mn
        mk = M.get(p["id"], {})
        agree = {}
        if mk:
            both = [(lab[r], v) for r, v in mk.items() if r in lab]
            for side in ("with", "without"):
                mine = [v for c, v in both if c == side]
                agree[side] = {"n": len(mine), "same": sum(v == side for v in mine), "mike_unsure": sum(v == "unsure" for v in mine)}
            sure = [(c, v) for c, v in both if c != "unsure" and v != "unsure"]
            if sure:
                po = np.mean([c == v for c, v in sure])
                pc = sum(np.mean([c == k for c, _ in sure]) * np.mean([v == k for _, v in sure]) for k in ("with", "without"))
                agree["kappa"] = float((po - pc) / (1 - pc)) if pc < 1 else None
                agree["n_both_sure"] = len(sure)
        ink_auc = auc(ink[w], ink[wo]) if testable else None
        for s, d in p["predictions"]:
            row = {"property": p["id"], "digit": p["digit"], "structure": s, "predicted": d,
                   "n_with": len(w), "n_without": len(wo), "testable": testable, "ink_auc_with_vs_without": ink_auc}
            if testable:
                a, b = (ev[s][wo], ev[s][w]) if d == "less" else (ev[s][w], ev[s][wo])
                row["auc"] = auc(a, b)
                row["ci95"] = boot(a, b)
                row["holds"] = row["auc"] >= bar
                row["response_auc_with_vs_without"] = auc(resp[s][w], resp[s][wo])
                # post hoc (not preregistered; added after the first run): the same AUC on the evidence beyond what
                # the ink predicts (residual of a straight-line fit of evidence on ink over this digit's labelled images)
                idx = np.array(w + wo)
                b_ = np.polyfit(ink[idx], ev[s][idx], 1)
                rs = ev[s] - np.polyval(b_, ink)
                a3, b3 = (rs[wo], rs[w]) if d == "less" else (rs[w], rs[wo])
                row["auc_ink_adjusted_post_hoc"] = auc(a3, b3)
                mw = [ix[r] for r, v in mk.items() if v == "with" and r in ix]
                mwo = [ix[r] for r, v in mk.items() if v == "without" and r in ix]
                if len(mw) >= 3 and len(mwo) >= 3:
                    a2, b2 = (ev[s][mwo], ev[s][mw]) if d == "less" else (ev[s][mw], ev[s][mwo])
                    row["auc_on_mike_labels"] = auc(a2, b2)
                    row["mike_n"] = [len(mw), len(mwo)]
            row["agreement"] = agree
            res.append(row)
    json.dump({"preregistration": "phase3/preregistration.json", "pass_bar": bar, "results": res},
              open(os.path.join(OUT, "results.json"), "w"), indent=1)
    with open(os.path.join(OUT, "results.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["property", "digit", "structure", "predicted", "n_with", "n_without", "auc", "ci_low", "ci_high",
                     "holds", "auc_on_mike_labels", "response_auc", "ink_auc", "auc_ink_adjusted_post_hoc", "kappa"])
        for r in res:
            f = lambda v: "" if v is None else (f"{v:.3f}" if isinstance(v, float) else v)
            wr.writerow([r["property"], r["digit"], r["structure"], r["predicted"], r["n_with"], r["n_without"],
                         f(r.get("auc")), f(r.get("ci95", [None])[0]), f(r.get("ci95", [None, None])[1]),
                         r.get("holds", ""), f(r.get("auc_on_mike_labels")), f(r.get("response_auc_with_vs_without")),
                         f(r.get("ink_auc_with_vs_without")), f(r.get("auc_ink_adjusted_post_hoc")),
                         f(r["agreement"].get("kappa"))])
    print(open(os.path.join(OUT, "results.csv")).read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "sheets", "extend", "subset", "test"])
    s = ap.parse_args().stage
    {"sample": sample, "sheets": sheets, "extend": extend, "subset": subset, "test": test}[s]()
