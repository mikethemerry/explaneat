"""Copy the Chapter 7 exports produced by experiment scripts into ``thesis/ch7/exports/``.

    uv run python thesis/scripts/sync_ch7_exports.py           # copy (prints what changed)
    uv run python thesis/scripts/sync_ch7_exports.py --check   # compare only; exit 1 on any difference

Experiment code never writes into ``thesis/`` (the dependency rule in ``thesis/README.md``):
each generator writes into its own study folder, and this script brings the files across.
The three ``ch7_experiment{1,2,3}_*.tex`` tables are written here directly by
``thesis/scripts/thesis_experiment_tables.py`` and are not listed.
"""
from __future__ import annotations

import filecmp
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPORTS = ROOT / "thesis" / "ch7" / "exports"

# source (relative to the repository root) -> name in thesis/ch7/exports
SOURCES = {
    # experiments/10seed/make_figures.py
    "experiments/10seed/ch7_table.tex": "ch7_table.tex",
    **{f"experiments/10seed/figures/{n}.pdf": f"{n}.pdf" for n in (
        "structure_prereg", "structure_supp", "cost_prereg", "cost_supp",
        "test_auc_prereg", "test_auc_supp", "coverage_time")},
    # experiments/xor/make_xor_figures.py
    **{f"experiments/xor/figures/{n}": n for n in (
        "xor_ridge_valley.pdf", "xor_ridge_valley.png", "xor_gates.pdf", "xor_gates.png")},
    # experiments/explanation_levels/make_tables.py
    "experiments/explanation_levels/ch7_levels_table.tex": "ch7_levels_table.tex",
    # experiments/survival/cox_case/tables.py and reference_explanation.py
    "experiments/survival/cox_case/ch7_cox_case_table.tex": "ch7_cox_case_table.tex",
    "experiments/survival/cox_case/ch7_cox_reference_table.tex": "ch7_cox_reference_table.tex",
    # experiments/thesis_datasets/make_table.py (tab:ch7-datasets)
    "experiments/thesis_datasets/ch7-datasets.tex": "ch7-datasets.tex",
    # experiments/thesis_run_config/make_table.py (tab:ch7-run-config)
    "experiments/thesis_run_config/ch7-run-config.tex": "ch7-run-config.tex",
    # experiments/churn/make_ch7_exp3_tables.py (tab:ch7-ex3-{prune,rescue,monk2}[-paired])
    **{f"experiments/churn/tables/ch7-ex3-{n}.tex": f"ch7-ex3-{n}.tex" for n in (
        "prune", "prune-paired", "rescue", "rescue-paired", "monk2", "monk2-paired")},
    # experiments/conv_neat/decomposition/structure_stats.py (Experiment 4 numbers as \newcommand macros)
    "experiments/conv_neat/decomposition/e4_numbers.tex": "e4_numbers.tex",
}


# figures made by experiment generators in the Overleaf layout -> thesis/ch7/figures (same relative path)
FIGURES = ROOT / "thesis" / "ch7" / "figures"
FIGURE_SOURCES = {
    # experiments/churn/make_ch7_exp3_figures.py (fig:ch7-ex3-prune-networks, -rescue-deltas, -monk2-cases)
    **{f"experiments/churn/figures/{rel}": rel for n in ("ex3-prune-networks", "ex3-rescue-deltas", "ex3-monk2-cases",
                                                                     "ex3-alias-realisations")
       for rel in (f"figures/ch7/{n}.pdf", f"figures/ch7/{n}.png", f"sections/figures/used/{n}.tex")},
}


def main(argv: list[str]) -> int:
    check = "--check" in argv
    differ = 0
    pairs = [(ROOT / s, EXPORTS / n, n) for s, n in SOURCES.items()] + \
        [(ROOT / s, FIGURES / n, n) for s, n in FIGURE_SOURCES.items()]
    for src, dst, name in pairs:
        src_rel = src.relative_to(ROOT)
        if not src.exists():
            print(f"MISSING  {src_rel}")
            differ += 1
            continue
        if dst.exists() and filecmp.cmp(src, dst, shallow=False):
            print(f"same     {name}")
            continue
        differ += 1
        if check:
            print(f"DIFFERS  {name}  (from {src_rel})")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f"copied   {name}  (from {src_rel})")
    return 1 if (check and differ) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
