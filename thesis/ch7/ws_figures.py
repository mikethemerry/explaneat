"""Chapter 7 worked example (Churn seed 5, the customer-service-call part): its figures and floats.

    uv run python thesis/ch7/ws_figures.py

The worked example verifies one part of churn100-s5 (Experiment 2, v4 run). Its figures are
- the network before and after explanation: thesis/ch7/exp2/figures/exp2/networks/churn100-s5-{raw,explained}.pdf
  (thesis/ch7/exp2/networks.py), placed again under their own ids so the worked example has its own labels and
  does not clash with the Experiment 2 appendix, which floats the same pictures;
- explorer screenshots taken during verification: thesis/ch7/screenshots/ch7-ws-0*.png (images of the UI;
  nothing regenerates them, thesis/ch7/PROVENANCE.md).
Each is written through thesis/ch7/figlib.py as figures/ch7/<id>.{pdf,png} with the float
sections/figures/used/<id>.tex. Captions are a title and the keys only; the result sentences the earlier
captions carried are in thesis/ch7/CAPTION_MOVED_TEXT.md ("Worked example"). The networks are landscape pages.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figlib  # noqa: E402

GEN = "thesis/ch7/ws_figures.py"
SHOTS = figlib.CH7 / "screenshots"
NETS = figlib.CH7 / "exp2" / "figures" / "exp2" / "networks"
STD = "Inputs in standardised units (z-scores)."
PAIRS_KEY = ("Diagonal: one input varies, the others held fixed; lower left: two inputs vary together "
             "(colour: the response); upper right: the interaction strength $H$ of each pair.")

# id -> (source file, ext, width, title, keys, env)
FIGURES = {
    "ws-net-raw": (NETS / "churn100-s5-raw.pdf", "pdf", r"\linewidth",
                   "Churn, seed 5: the network as trained, before any explanation", "", "landscape"),
    "ws-net-explained": (NETS / "churn100-s5-explained.pdf", "pdf", r"\linewidth",
                         "Churn, seed 5: the explained network, every unit nested by part", "", "landscape"),
    "ws-shap": (SHOTS / "ch7-ws-01-shap-part-exit.png", "png", r"0.75\textwidth",
                "Mean absolute SHAP value of each input at the exit of the customer-service-call part (churn100-s5)",
                "", "figure"),
    "ws-nh-line": (SHOTS / "ch7-ws-02-line-newhampshire.png", "png", r"0.7\textwidth",
                   "The service-call part's output against the New Hampshire indicator", STD, "figure"),
    "ws-core": (SHOTS / "ch7-ws-04-part-structure-core.png", "png", r"\textwidth",
                "The service-call part without its state adjusters",
                "Inputs: service calls and total day charge; units 104, 4834, 2963, 7506, 7664 and 9029; "
                "exit: the identity node $id_{cs}$.", "figure"),
    "ws-104-line": (SHOTS / "ch7-ws-05-line-104-daycharge.png", "png", r"0.8\textwidth",
                    "Unit 104 against total day charge", STD, "figure"),
    "ws-pairs-104": (SHOTS / "ch7-ws-06-pairs-104.png", "png", r"\textwidth",
                     "Pairs plot at unit 104 over total day charge, service calls and the New Hampshire, "
                     "Connecticut and Florida indicators", PAIRS_KEY, "figure"),
    "ws-pairs-idcs": (SHOTS / "ch7-ws-07-pairs-idcs.png", "png", r"0.85\textwidth",
                      "Pairs plot at the part's exit $id_{cs}$ over total day charge and service calls",
                      PAIRS_KEY, "figure"),
    "ws-nh-heatmap": (SHOTS / "ch7-ws-08-heatmap-calls-newhampshire.png", "png", r"0.75\textwidth",
                      "Unit response over service calls and the New Hampshire indicator", STD, "figure"),
    "ws-explorer": (SHOTS / "ch7-ws-00-explorer-overview.png", "png", r"\textwidth",
                    "The explorer on churn100-s5 during verification",
                    "Left: the annotation hierarchy; centre: the service-call part's graph with unit 104 selected; "
                    "right: its closed form and pairs plot; bottom: the record's summary and the verifier's record.",
                    "figure"),
}


def main() -> int:
    for fid, (src, ext, width, title, keys, env) in FIGURES.items():
        if not src.exists():
            print(f"missing {src.relative_to(figlib.REPO)}")
            return 1
        figlib.place(src, fid, ext)
        kw = dict(height=r"0.85\textheight", env="landscape") if env == "landscape" else {}
        p = figlib.write_float(fid, title, keys, generator=GEN, width=width, ext="." + ext, **kw)
        print(f"wrote {p.relative_to(figlib.REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
