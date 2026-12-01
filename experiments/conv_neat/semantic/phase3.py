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


def test():
    raise SystemExit("test: written after the label files are committed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "sheets", "extend", "subset", "test"])
    s = ap.parse_args().stage
    {"sample": sample, "sheets": sheets, "extend": extend, "subset": subset, "test": test}[s]()
