#!/usr/bin/env bash
# Rebuild every Chapter 7 output in the Overleaf upload (thesis/scripts/build_overleaf_upload.sh) from
# committed results. See thesis/ch7/PROVENANCE.md for each output's chain.
#
#   bash thesis/scripts/reproduce_ch7.sh            # layer 3 only: generators from committed files (~3 min; the
#                                                   # explanation records from the records database, see below)
#   bash thesis/scripts/reproduce_ch7.sh --with-db  # also layer 2: analyses and extractors that READ the DB
#                                                   # (read-only transactions; explaneat_v4 / explaneat_dev; ~20 min)
#
# Afterwards `git status` should show no change at all. The Chapter 7 figures (thesis/ch7/figures/, written via
# thesis/ch7/figlib.py) are saved without a creation date, so their PDFs and PNGs are byte-identical on a rerun.
# The appendix network PDFs (Experiments 1 and 2) are rebuilt only when their TikZ source hash changes; when they
# are, pdflatex runs with SOURCE_DATE_EPOCH / FORCE_SOURCE_DATE (thesis/ch7/netfigs.py), so a recompile is
# byte-identical too. The Connect-4 plain-language layers (--with-db) take ~3 h.
#
# Explanation records and Mike's verifications: the database is the source of truth (22 Nov 2026). Every
# reader (make_assets.py, per_run.py, worked.py, exp1/extract_db.py, make_figures.py, explaining_time.py,
# build_explanations_csv.py, ...) goes through explaneat.analysis.explanation_records: the explanation_records
# table of $EXPLANEAT_RECORDS_DATABASE_URL (default explaneat_v4; only read), else the committed record
# files, which are a snapshot (`explaneat records export`). So the record-derived outputs (verification
# minutes and counts, recheck counts) reproduce from the database, like the layer-2 extractors; before the
# table exists (migration m6n7o8p9q0r1) or with EXPLANEAT_RECORDS_DB=0 they come from the files.
#
# Never runs migrations or `explaneat setup`; never writes to a database.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
export EXPLANEAT_RECORDS_DATABASE_URL="${EXPLANEAT_RECORDS_DATABASE_URL:-postgresql://localhost/explaneat_v4}"

if [[ "${1:-}" == "--with-db" ]]; then
  # ---------------------------------------------------------------- layer 2 (read-only DB)
  # Experiment 2 run metrics (seeded bootstrap, RandomState(42)) from the evolved genomes
  uv run python experiments/10seed/compute_runs.py --skip-paper                  # explaneat_dev -> runs.csv, runs_heart100.csv
  uv run python experiments/churn/compute_churn_runs.py --prefix churn100        # -> experiments/churn/runs_churn100.csv
  # Explaining minutes and annotation counts of the v4 records from the database (read-only explaneat_v4)
  DATABASE_URL=postgresql://localhost/explaneat_v4 uv run python experiments/10seed/explaining_time.py --dir explanations_v4
  # Explanation records (the records database's, else the files; + explaining_time_v4.csv) -> CSVs
  (cd experiments/10seed && uv run python build_explanations_csv.py --dir explanations_v4 --suffix _v4)
  # Signal analyses (read-only explaneat_v4)
  V4="DATABASE_URL=postgresql://localhost/explaneat_v4 EXPLANEAT_RECORDS_DIR=experiments/10seed/explanations_v4"
  env $V4 uv run python experiments/churn_signals/catalogue.py                   # ~3 min
  env $V4 uv run python experiments/adult_signals/catalogue.py --refresh         # ~5 min
  env $V4 uv run python experiments/heart100_audit/audit.py                      # ~5 min (uses committed cache/heart40.*)
  env $V4 uv run python experiments/heart100_audit/summarise.py
  # Size column of the tick tables: combined SD of the always-present linear terms (after the three analyses)
  env $V4 PGOPTIONS="-c default_transaction_read_only=on" OMP_NUM_THREADS=1 PYTHONHASHSEED=0 \
    uv run python experiments/signal_size/combined_linear.py                     # ~30 s -> combined_linear.csv
  # Signal checks: shared presence rule (explaneat/analysis/signal_presence.py) is applied by the three
  # analyses above; then the description checks and the completeness check
  env $V4 uv run python experiments/signal_completeness/load.py                  # read-only DB -> cache/*.pkl (~3 min)
  uv run python experiments/signal_descriptions/describe.py                      # -> descriptions.json, claims.csv, rewrites.csv
  uv run python experiments/signal_completeness/completeness.py                  # ~2 min -> csv/json + RESULTS.md
  # Benchmark inputs and PropNEAT rows of the comparator suite
  uv run python experiments/benchmarks/export_data.py                            # read-only DB -> cache/*.npz (+ data_manifest.json)
  uv run python experiments/benchmarks/propneat.py                               # read-only DB -> results/propneat.json
  uv run --extra survival python experiments/benchmarks/survival.py             # ~80 s, no DB -> results/survival.json
  uv run python experiments/benchmarks/make_csv.py                               # -> benchmarks.csv
  uv run python experiments/ushape_saddle/references.py                          # -> references.json
  # MONK-2 rule comparison: the suite's MONK-2 split (read-only explaneat_v4)
  PGOPTIONS='-c default_transaction_read_only=on' uv run python experiments/monk2_rule_comparison/extract_data.py   # -> data/monk2_split.json
  # Datasets tables: splits, raw records, Cox split files and run records (read-only explaneat_v4 + explaneat_dev);
  # MNIST from the ExConNEAT run records and split code (needs ~/.explaneat/data/mnist_784.npz, else one OpenML fetch)
  uv run --extra survival python experiments/thesis_datasets/extract.py         # ~10 s -> data.json
  # Run-configuration table: the stored config, run parameters and training code of the runs behind each presented network (read-only explaneat_dev
  # + explaneat_v4; git show of backproppop.py at each run's commit)
  uv run python experiments/thesis_run_config/extract.py                        # ~10 s -> data.json
  # Thesis-side DB caches
  uv run python thesis/ch7/exp1/extract_db.py                                    # ~3 min, explaneat_dev -> exp1/data/networks.json
                                                                                 # (+ coverage checks, explaining minutes; the original
                                                                                 # Adult network's and the Churn case's AUCs)
  DATABASE_URL=postgresql://localhost/explaneat_v4 uv run python thesis/ch7/exp2/extract_db.py --refresh   # exp2/data/*
  # Experiment 1 appendix networks: the two Connect-4 plain-language layers (the other Experiment 1 layers are
  # their studies' committed files), then the check of every layer against its genome's explanation
  PGOPTIONS='-c default_transaction_read_only=on' DATABASE_URL=postgresql://localhost/explaneat_dev \
    uv run python -m explaneat plain-language extract --genome 6ebf7e0c-55ec-4215-9852-0ac982e43c0e \
    --label c4lf-lines-heavy-s0 --dir experiments/c4_line_features/plain_language   # ~20 min
  PGOPTIONS='-c default_transaction_read_only=on' DATABASE_URL=postgresql://localhost/explaneat_dev \
    uv run python -m explaneat plain-language extract --genome f0eb7635-7f85-437b-815b-993c5ad6cc14 \
    --label c4cap-main-h10-e50-s1 --dir experiments/c4_capacity/plain_language      # ~3 h
  uv run python thesis/ch7/exp1/extract_networks.py                              # -> exp1/data/network_figs.json
  uv run python thesis/ch7/exp1/extract_capgain.py                               # -> exp1/data/capgain.json
  # Churn case: the check of the thesis text, then the probes of its two figures (read-only explaneat_v4)
  PGOPTIONS='-c default_transaction_read_only=on' uv run python experiments/churn_case/text_check.py   # -> text_check.json
  PGOPTIONS='-c default_transaction_read_only=on' uv run python thesis/ch7/exp1/extract_churn_case.py  # -> exp1/data/churn_case_probes.json
  # Connect-4 case: the cells network's direct edges and the lines network's probes (read-only explaneat_v4)
  PGOPTIONS='-c default_transaction_read_only=on' uv run python thesis/ch7/exp1/extract_c4_case.py     # -> exp1/data/c4_case.json
  uv run python thesis/ch7/exp1/heart_profiles.py                                # -> exp1/data/heart_profiles.json (proposal)
  # Figure caches: the synthetic shape sweeps (explaneat_dev) and the Adult / Heart-100 shapes and seed agreement (v4)
  PGOPTIONS='-c default_transaction_read_only=on' DATABASE_URL=postgresql://localhost/explaneat_dev \
    uv run python thesis/ch7/exp1/extract_shapes.py                              # -> exp1/data/shapes.json
  PGOPTIONS='-c default_transaction_read_only=on' env $V4 \
    uv run python thesis/ch7/figure_candidates/extract_db.py --refresh           # ~5 min -> figure_candidates/data/*.json
fi

# ------------------------------------------------------------------ layer 3 (generators; read files only)
uv run python thesis/ch7/exp1/make_tables.py            # exp1-networks.tex, exp1-benchmarks.tex
uv run python thesis/ch7/exp1/monk2_rule_table.py      # exp1-monk2-rules.tex (reads experiments/monk2_rule_comparison/results)
uv run python thesis/ch7/exp1/synthetic_recovery_table.py   # exp1-synthetic-recovery.tex (reads experiments/ushape_saddle: gt_grades, gt_probe, figures/*-shape.json)
uv run python thesis/ch7/exp1/sensitivity_table.py     # exp1-sensitivity.tex (reads experiments/propneat_sensitivity results + benchmarks.csv)
uv run python thesis/ch7/appendix/heart_splits_table.py # ch7-heart-splits.tex
uv run python thesis/ch7/exp2/make_assets.py            # exp2-benchmarks, exp2-runs-*, exp2-signals-*, exp2-signalticks-*,
                                                        # appendix_networks.tex + figures/exp2/networks/*.pdf, other exp2 assets
                                                        # + every Experiment 2 figure (exp2_figures.py, worked.py)
uv run python thesis/ch7/exp1/make_figures.py           # Experiment 1 figures (XOR, synthetic shapes, WHAS500,
                                                        # Adult capital gain, the Churn case, earlier ten-seed export)
                                                        # + bench_figures.py (benchmarks, cost)
uv run python thesis/ch7/exp1/networks.py               # Experiment 1 appendix: appendix_networks.tex +
                                                        # figures/exp1/networks/*.pdf (after make_figures.py: it
                                                        # inlines the appendix-group floats)
uv run python thesis/ch7/ui_figures.py                  # ExplaNEAT interface figures: the lettered screenshots
                                                        # (thesis/ch7/screenshots/ch7-ui-detail*-panels.png, made by
                                                        # capture_ui_details.mjs against a running explorer; not run here)
uv run python thesis/ch7/ws_figures.py                  # worked example (churn100-s5): network PDFs + the ch7-ws-*
                                                        # screenshots as floats with their own labels
uv run python thesis/scripts/ch7_figures_index.py       # thesis/ch7/FIGURES.md + thesis/ch7/figures/preview.tex
                                                        # (preview: cd thesis/ch7/figures && latexmk -pdf preview.tex)
uv run python thesis/ch7/exp2/completeness_table.py  # exp2-signal-completeness.tex (not in the Overleaf upload)
uv run python experiments/thesis_datasets/make_table.py # datasets.csv, ch7-datasets.tex (tab:ch7-datasets, tab:ch7-datasets-mnist)
uv run python experiments/thesis_run_config/make_table.py # run_config.csv, ch7-run-config.tex (tab:ch7-run-config)
uv run python thesis/scripts/sync_ch7_exports.py        # experiment outputs -> thesis/ch7/exports (incl. ch7-datasets.tex)
bash thesis/scripts/build_overleaf_upload.sh            # thesis/ch7/overleaf_upload/ + zip (screenshots copied as images;
                                                        # thesis-tablestyle.tex at the root: every generated table calls
                                                        # \thesistablestyle, so the thesis preamble needs \input{thesis-tablestyle})
# Preview of every upload table in the thesis table style (not run here; a PDF, not a result):
#   cd thesis/tablestyle && latexmk -pdf preview.tex && latexmk -c

# ------------------------------------------------------------------ layer 1 (expensive; NOT run here)
# Evolution (PYTHONHASHSEED=0 enforced by run_seed.py; torch threads 1; writes explaneat_dev):
#   for s in 0..9: PYTHONHASHSEED=0 uv run python experiments/10seed/run_seed.py adult $s
#                  PYTHONHASHSEED=0 uv run python experiments/10seed/run_seed.py heart100 $s
#                  PYTHONHASHSEED=0 uv run python experiments/10seed/run_seed.py churn $s --name churn100-s$s
#   (experiments/10seed/README.md, launch.sh, PREREG.md; explaneat_v4 is a createdb -T clone, V4_RUN.md)
# Experiment 1 networks: experiments/survival/cox_case/run_case.py, experiments/c4_capacity/, experiments/c4_line_features/,
#   experiments/ushape_saddle/, experiments/xor/run_xor.py; the AAAI paper genomes (experiments/aaai27/).
# Explanations (agent-authored by method, then Mike's verification in the review UI): V4_RUN.md; then
#   verify_record.py --out-dir explanations_v4 and `plain-language extract --dir plain_language_v4`.
# Comparator suite (~2.5 h; needs `interpret`, not in the uv env):
#   OMP_NUM_THREADS=2 <venv with interpret>/python experiments/benchmarks/classification.py   (skips models already in results/classification/)
#   OMP_NUM_THREADS=2 <venv with interpret>/python experiments/benchmarks/heart_splits.py     (~1 min) -> heart_splits.json
#   OMP_NUM_THREADS=2 <venv with interpret>/python experiments/monk2_rule_comparison/fit_models.py   (~45 s) -> results/monk2_rules.*
#     (rerun after classification.py changes MONK-2's EBM: it reads that file's CV-chosen settings)
# Heart-40 cache for the Heart audit's recurrence column: experiments/heart100_audit/heart40_signals.py (explaneat_dev)
echo "done: compare with git status / git diff"
