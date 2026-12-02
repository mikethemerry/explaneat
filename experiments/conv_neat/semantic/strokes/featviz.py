"""The shape of each structure's feature independent of the data: composed kernels and optimised inputs (see README.md).

For each structure (main exit) and its most variable interior unit (the argmax of the standard deviation of its map
over the explore set, at least MARGIN_PX from the image border; border cells are moved by zero padding):

    composed kernel   the gradient of the unit with respect to the input pixels
                      (a) with every ReLU treated as open: the pure linear composition of all kernels along all paths
                          from the image (the "beta coefficients"; exact for a network without ReLUs, input-independent)
                      (b) at the mean explore image: the kernel with the paths open for an average digit
                      (c) averaged over the 200 explore images where the unit fires most: the effective kernel in use
    optimised inputs  smooth images (drawn at 14x14, upsampled, blurred; x = sigmoid) from seeded noise, Adam, jitter,
                      a total-variation penalty and a fixed ink budget (the mean ink of the 200 images where the unit
                      fires most), so the optimiser must choose where the ink goes; a leaky ReLU in the first half
                      of the steps lets a unit that starts off receive a gradient: maximise the unit (4 seeds) and
                      the whole map's mean. (Minimising is trivial, ink placed outside the unit's view; the negative
                      side is the blue part of the kernels.)

    uv run python experiments/conv_neat/semantic/strokes/featviz.py compute
    uv run python experiments/conv_neat/semantic/strokes/featviz.py figures
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from strokes import engine, load_set, structures  # noqa: E402

torch.set_num_threads(2)
OUT = os.path.join(HERE, "featviz")
# design choices
STEPS, LR, TV, JITTER, BUDGET_W, BLUR = 400, 0.05, 0.15, 1, 200.0, 0.8
SEEDS_MAX = (0, 1, 2, 3)
N_ACTIVE = 200
MARGIN_PX = 4      # the unit is chosen away from the image border (zero padding makes border cells vary for every image)


class _Leaky:
    """Stand-in with a leaky ReLU (slope 0.1): used only in the first half of the optimisation, so a unit that is off
    at the start still gets a gradient; the second half runs the true network."""

    def __getattr__(self, k):
        return getattr(torch.nn.functional, k)

    @staticmethod
    def relu(x):
        return torch.nn.functional.leaky_relu(x, 0.1)


class _Linear:
    """Stand-in for torch.nn.functional inside the model state with ReLU as the identity."""

    def __getattr__(self, k):
        return getattr(torch.nn.functional, k)

    @staticmethod
    def relu(x):
        return x


def unit_grad(eng, node, x, unit, linear=False):
    import explaneat.conv.model_state as MS
    saved = MS.F
    if linear:
        MS.F = _Linear()
    try:
        x = torch.as_tensor(np.asarray(x, np.float64).reshape(-1, 1, 28, 28)).clone().requires_grad_(True)
        m, _ = eng.state.forward(x, only={node})
        m[node][:, 0, unit[0], unit[1]].sum().backward()
        return x.grad[:, 0].numpy()
    finally:
        MS.F = saved


def _blur_kernel(sigma):
    r = np.arange(-2, 3)
    k = np.exp(-r ** 2 / (2 * sigma ** 2))
    k = np.outer(k, k)
    return torch.as_tensor(k / k.sum(), dtype=torch.float64).view(1, 1, 5, 5)


def render(u, kb):
    up = torch.nn.functional.interpolate(u, size=(28, 28), mode="bilinear", align_corners=False)
    return torch.sigmoid(torch.nn.functional.conv2d(up, kb, padding=2))


def optimise(eng, node, unit, sign, seed, budget, pooled=False):
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    kb = _blur_kernel(BLUR)
    u = (torch.randn(1, 1, 14, 14, generator=gen, dtype=torch.float64) - 1.5).requires_grad_(True)
    opt = torch.optim.Adam([u], lr=LR)
    import explaneat.conv.model_state as MS
    saved = MS.F
    for step in range(STEPS):
        MS.F = _Leaky() if step < STEPS // 2 else saved
        x = render(u, kb)
        dy, dx = rng.integers(-JITTER, JITTER + 1, 2)
        xj = torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))
        m, _ = eng.state.forward(xj, only={node})
        a = m[node][0, 0].mean() if pooled else m[node][0, 0, unit[0], unit[1]]
        reg = TV * ((x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()) \
            + BUDGET_W * (x.mean() - budget) ** 2
        loss = -sign * a + reg
        opt.zero_grad()
        loss.backward()
        opt.step()
    MS.F = saved
    with torch.no_grad():
        x = render(u, kb)
        m, _ = eng.state.forward(x, only={node})
        a = m[node][0, 0].mean() if pooled else m[node][0, 0, unit[0], unit[1]]
    return x[0, 0].numpy(), float(a)


def r6(a):
    return np.round(np.asarray(a, np.float64), 6).tolist()


def compute():
    X, y, _ = load_set("explore")
    eng = engine()
    os.makedirs(OUT, exist_ok=True)
    for s, node in structures(eng).items():
        with torch.no_grad():
            A = np.concatenate([eng.state.forward(torch.as_tensor(X[i:i + 500].reshape(-1, 1, 28, 28)), only={node})[0][node][:, 0].numpy()
                                for i in range(0, len(X), 500)])
        sd = A.std(0)
        h, w = sd.shape
        cpx = 28 / h                                   # image pixels per map cell
        rr = (np.arange(h) + 0.5) * cpx
        inner = (rr >= MARGIN_PX) & (rr <= 28 - MARGIN_PX)
        sd_in = np.where(inner[:, None] & inner[None, :], sd, -np.inf)
        unit = [int(v) for v in np.unravel_index(sd_in.argmax(), sd.shape)]
        act = np.lexsort((np.arange(len(A)), -A[:, unit[0], unit[1]]))[:N_ACTIVE]
        out = {"structure": s, "node": node, "map_hw": list(A.shape[1:]), "unit": unit,
               "unit_centre_px": [(unit[0] + 0.5) * 28 / A.shape[1], (unit[1] + 0.5) * 28 / A.shape[2]],
               "kernel_linear": r6(unit_grad(eng, node, np.zeros((28, 28)), unit, linear=True)[0]),
               "kernel_blank": r6(unit_grad(eng, node, X.mean(0), unit)[0]),
               "kernel_active": r6(unit_grad(eng, node, X[act], unit).mean(0)),
               "active_mean_image": r6(X[act].mean(0)),
               "max": []}
        budget = float(X[act].mean())
        out["ink_budget"] = budget
        for sd in SEEDS_MAX:
            img, a = optimise(eng, node, unit, +1, sd, budget)
            out["max"].append({"seed": sd, "image": r6(img), "activation": a, "start": "noise"})
        img, a = optimise(eng, node, unit, +1, 0, budget, pooled=True)
        out["max_map"] = {"seed": 0, "image": r6(img), "activation": a}
        json.dump(out, open(os.path.join(OUT, f"{s}.json"), "w"))
        print(s, node, unit, [round(m["activation"], 2) for m in out["max"]], round(out["max_map"]["activation"], 2))


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    fd = os.path.join(HERE, "figures", "featviz")
    os.makedirs(fd, exist_ok=True)
    for fn in sorted(f for f in os.listdir(OUT) if f.endswith(".json")):
        s = json.load(open(os.path.join(OUT, fn)))
        fig, axs = plt.subplots(2, 6, figsize=(6 * 1.75, 2 * 2.2))
        cy, cx = s["unit_centre_px"]
        for k, (key, ttl) in enumerate((("kernel_linear", "kernel, all paths open\n(pure linear composition)"),
                                         ("kernel_blank", "kernel at the average digit"),
                                         ("kernel_active", f"kernel in use\n(mean over {N_ACTIVE} images)"))):
            K = np.array(s[key])
            lim = np.abs(K).max() or 1
            ax = axs[0, k]
            ax.imshow(K, cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.add_patch(Circle((cx - 0.5, cy - 0.5), 0.8, fill=False, color="black", lw=1))
            ax.set_title(ttl, fontsize=7.5)
        ax = axs[0, 3]
        ax.imshow(1 - np.array(s["active_mean_image"]), cmap="gray", vmin=0, vmax=1)
        ax.add_patch(Circle((cx - 0.5, cy - 0.5), 0.8, fill=False, color="#d62728", lw=1.2))
        ax.set_title(f"mean of those {N_ACTIVE} images", fontsize=7.5)
        ax = axs[0, 4]
        ax.imshow(1 - np.array(s["max_map"]["image"]), cmap="gray", vmin=0, vmax=1)
        ax.set_title("optimised: whole map\nas high as possible", fontsize=7.5)
        K = np.array(s["kernel_active"])
        r0, c0 = int(max(0, min(28 - 14, round(cy) - 7))), int(max(0, min(28 - 14, round(cx) - 7)))
        lim = np.abs(K).max() or 1
        ax = axs[0, 5]
        ax.imshow(K[r0:r0 + 14, c0:c0 + 14], cmap="RdBu_r", vmin=-lim, vmax=lim, extent=(c0 - 0.5, c0 + 13.5, r0 + 13.5, r0 - 0.5))
        ax.add_patch(Circle((cx - 0.5, cy - 0.5), 0.5, fill=False, color="black", lw=1))
        ax.set_title("kernel in use, zoomed\n(14x14 around the unit)", fontsize=7.5)
        for k, m in enumerate(s["max"]):
            ax = axs[1, k]
            ax.imshow(1 - np.array(m["image"]), cmap="gray", vmin=0, vmax=1)
            ax.add_patch(Circle((cx - 0.5, cy - 0.5), 0.8, fill=False, color="#d62728", lw=1.2))
            ax.set_title(f"unit as high as possible\n(seed {m['seed']}; act {m['activation']:.2g})", fontsize=7.5)
        axs[1, 4].axis("off")
        axs[1, 5].axis("off")
        axs[1, 5].text(0, 0.5, "kernels: red = ink here raises\nthe unit, blue = lowers it\n\noptimised images: dark = ink;\nink fixed at the amount in\nthe images it fires on;\ncircle = the unit's position",
                       fontsize=7, va="center")
        for ax in axs.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"{s['structure']} (map {s['node']}, {s['map_hw'][0]}x{s['map_hw'][1]}, unit {tuple(s['unit'])}): "
                     "the feature independent of the data", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(fd, f"{s['structure']}_4_feature.png"), dpi=120, metadata={"Software": None})
        plt.close(fig)
        print(s["structure"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["compute", "figures"])
    {"compute": compute, "figures": figures}[ap.parse_args().stage]()
