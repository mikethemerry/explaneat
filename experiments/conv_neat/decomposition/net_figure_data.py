"""Thumbnails for the Experiment 4 concept figure (thesis/ch7/ex4/net_figures.py): what fires each part's exit
and where, on the validation images.

    uv run python experiments/conv_neat/decomposition/net_figure_data.py

Writes net_figure_data_mnist10_ws50k.json in this folder: for every annotation except the root (the eight
structures and the eight sub-parts of S1 and S8), its main exit (`evidence.main_exit` in the record), the mean of its
100 strongest validation images (strongest = highest mean of the exit map over the image, ties by row order, as
semantic/strokes/strokes.py ranks them) and the mean of the exit map over those 100 images.

Images: the run's validation split, mnist_splits(0, 10 classes, n_val=10000)["X_val"] (the split the semantic
atlas uses); the test split is never read. Deterministic: float64 forward pass, fixed threads, values rounded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from explaneat.conv.data import mnist_splits  # noqa: E402
from explaneat.conv.model_state import load_record  # noqa: E402

RECORD = ROOT / "experiments/conv_neat/explanations/mnist10_ws50k.json"
OUT = HERE / "net_figure_data_mnist10_ws50k.json"
N_TOP = 100          # design choice: the strongest 100 images, as in the stroke pictures
BATCH = 1000

torch.set_num_threads(2)


def r6(a):
    return np.round(np.asarray(a, dtype=np.float64), 6).tolist()


@torch.no_grad()
def main() -> int:
    eng, _, _, _ = load_record(str(RECORD))
    d = mnist_splits(0, classes=tuple(range(10)), n_train=None, n_val=10000)
    X = d["X_val"].astype(np.float64)
    parts = [a for a in eng.annotations if a.name != "root"]
    exits = {a.name: a.evidence["main_exit"] for a in parts}
    maps = {n: [] for n in set(exits.values())}
    for i in range(0, len(X), BATCH):
        m, _ = eng.state.forward(torch.as_tensor(X[i:i + BATCH]))
        for n in maps:
            maps[n].append(m[n][:, 0].numpy())
    maps = {n: np.concatenate(v) for n, v in maps.items()}
    out = {"generated_by": "experiments/conv_neat/decomposition/net_figure_data.py",
           "images": {"split": "validation", "n": int(len(X)), "loader": "mnist_splits(0, 10 classes, n_val=10000)",
                      "test_split_read": False},
           "n_top": N_TOP, "parts": {}}
    for a in parts:
        A = maps[exits[a.name]]
        pooled = A.reshape(len(A), -1).mean(1)
        top = np.lexsort((np.arange(len(A)), -pooled))[:N_TOP]
        out["parts"][a.name] = {"exit": exits[a.name], "map_hw": list(A.shape[1:]),
                                "top_img": r6(X[top, 0].mean(0)), "top_map": r6(A[top].mean(0))}
    OUT.write_text(json.dumps(out) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
