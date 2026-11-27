"""Chapter 7 figures of the ExplaNEAT interface: the three lettered screenshots, placed as figures with floats.

    uv run python thesis/ch7/ui_figures.py

Reads thesis/ch7/screenshots/ch7-ui-detail{0,1,2}-panels.png (made by
thesis/ch7/screenshots/capture_ui_details.mjs against a running explorer; see its header) and writes, through
thesis/ch7/figlib.py, thesis/ch7/figures/figures/ch7/<id>.png and the float
thesis/ch7/figures/sections/figures/used/<id>.tex. The screenshots carry no generated numbers. Captions are a
title and the panel keys only. Each is a full landscape page (pdflscape: PDF viewers show it turned).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figlib  # noqa: E402

SHOTS = figlib.CH7 / "screenshots"
GEN = "thesis/ch7/ui_figures.py"
NODE_KEY = ("Nodes: green, inputs; grey, hidden units; blue, the output; yellow outline, selected. "
            "Edges: green, positive and red, negative weights; width, the weight's size.")

# id -> (screenshot, width, title, keys)
FIGURES = {
    "ui-experiment-setup": (
        "ch7-ui-detail0-panels.png", r"\textwidth",
        "ExplaNEAT: creating an experiment",
        "(A) Name and description; (B) template, dataset and split; (C) training settings (the advanced "
        "settings continue below with NEAT mutation and topology, and backpropagation)."),
    "ui-annotate-subgraph": (
        "ch7-ui-detail1-panels.png", r"\textwidth",
        "ExplaNEAT: selecting a subgraph to annotate (Churn)",
        "(A) Left-hand rail: the selection's entry, intermediate and exit nodes, and the name of the new "
        "annotation; (B) graph view; (C) tools drawer, checks and coverage. " + NODE_KEY),
    "ui-explore-part": (
        "ch7-ui-detail2-panels.png", r"\textwidth",
        r"ExplaNEAT: examining one part (Shape C, \emph{hypertension low hr gate})",
        "(A) Left-hand rail: node operations, operation history and annotation hierarchy; (B) graph view, "
        "coloured by part, with the selected part emphasised and the rest faded; (C) tools drawer, lineage; "
        "(D) evidence panel, the reference case; (E) evidence panel, a heatmap of the part's output over "
        "systolic pressure and heart rate."),
}


def main() -> int:
    for fid, (shot, width, title, keys) in FIGURES.items():
        src = SHOTS / shot
        if not src.exists():
            print(f"missing {src.relative_to(figlib.REPO)} (run capture_ui_details.mjs)")
            return 1
        figlib.place(src, fid, "png")
        # a full landscape page each, shown turned in PDF viewers
        p = figlib.write_float(fid, title, keys, generator=GEN, width=r"\linewidth", height=r"0.85\textheight",
                               ext=".png", env="landscape")
        print(f"wrote {p.relative_to(figlib.REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
