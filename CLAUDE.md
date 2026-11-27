# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

You are the long-running steward of this codebase, and its design is up to you. Mike is the owner of this work and this research.

## Project Overview

ExplaNEAT is a NEAT (NeuroEvolution of Augmenting Topologies) implementation with backpropagation capabilities for explainable AI research. It combines evolutionary neural networks with gradient-based training and provides tools for analyzing, visualizing, and annotating evolved network structures.

### Theoretical Framework: Functional Decomposition and Recomposition

ExplaNEAT treats neural network explanation as a two-phase process operating on the network's computational graph:

**Phase 1 — Functional Decomposition**: A NEAT network is a composition of primitive functions (sigmoid, relu, etc.) connected in a DAG. Every node computes `f(weighted_sum(inputs))`. The network as a whole computes some function `N(x₁,...,xₙ)` that is the composition of all these primitives. This composition is already implicit in the graph structure — ExplaNEAT makes it explicit by extracting the closed-form mathematical expression via `AnnotationFunction`. Any subgraph can be read as a function from its entry nodes to its exit nodes.

**Phase 2 — Recomposition through Annotation**: The researcher rewrites the fully-decomposed graph into a human-readable form using two operations:

1. **Identity operations** (node splitting, identity node insertion): Restructure the graph without changing its function. Analogous to algebraic identities — they make the structure amenable to annotation without altering the computed function. For example, splitting a dual-purpose node into two copies separates its roles.

2. **Function composition** (annotation/collapse): Replace a subgraph with a named function node. An annotation over entries {a,b,c} with exits {x,y} declares that the subgraph computes `(x,y) = F(a,b,c)`. Collapsing replaces the individual nodes with a single multi-input, multi-output function node carrying the closed-form expression.

The explanation process thus moves between levels of abstraction:

- **Fully decomposed**: all primitive NEAT nodes — the raw evolved network
- **Partially recomposed**: some subgraphs named as functions, e.g., `F(a,b,c) = G(a,b) + H(b,c)`
- **Fully recomposed**: the network expressed as a composition of named, interpretable functions

This is **term rewriting on a DAG** — substituting subexpressions with named functions — which is provably cycle-free. Hierarchical annotations compose naturally: if G and H are child annotations of F, then F's formula expresses how G and H combine. This supports both parallel composition (`F(a,b,c) = Combine(G(a,b), H(b,c))`) and serial composition (`F(a,b,c) = H(G(a,b), c)`).

The key insight is that the network *already is* a functional composition — the researcher's job is to find meaningful named groupings within it, not to impose structure that isn't there.

See `docs/theoretical_framework.md` for the full mathematical treatment.

## Commands

### Environment
**Always use `uv run` for Python commands** - this automatically uses the virtual environment.

```bash
# Install (see README.md; Windows: docs/install_windows.md; VARIANZ: docs/varianz_runbook.md)
# Python 3.12 via uv (.python-version); no Node: the built UI is committed in explaneat/static/react_explorer
uv sync --extra survival --extra dev
uv run python -m explaneat setup    # SQLite DB in ~/.explaneat (EXPLANEAT_HOME); uses the bundled UI
uv run python -m explaneat doctor   # environment check with fixes
uv run python -m explaneat demo     # hello world on synthetic data -> demo_output/report.md (PASS/FAIL per stage)
uv run pytest -m smoke              # ~3 s install smoke test

# Run tests
uv run pytest                           # All tests
uv run pytest tests/test_db/            # Database tests only
uv run pytest -m "not slow"             # Skip slow tests
uv run pytest tests/test_analysis/test_annotation_manager.py::TestAnnotationManager::test_create_annotation -v

# Run the genome explorer CLI
uv run python genome_explorer_cli.py --interactive
```

### Database (PostgreSQL)
```bash
uv run python -m explaneat db create-db   # Create database
uv run python -m explaneat db init        # Create all tables
uv run python -m explaneat db upgrade     # Apply migrations
uv run python -m explaneat db revision "message"  # Create migration
```

### API Server (also serves the built UI at http://127.0.0.1:8000/)
```bash
uv run python -m explaneat api              # 127.0.0.1:8000
uv run python -m explaneat api --port 8080  # Custom port
uv run python -m explaneat api --mark-orphans  # also mark 'running' experiments interrupted (off by default: scripts' runs are 'running' too)
uv run python -m explaneat api --read-only     # writes get 403, DB connection read only, UI hides editing (explaneat/api/readonly.py)
```

### Explanation records (database, with the study folders as fallback)
```bash
uv run python -m explaneat records list [--study cox_case]   # every record the explorer sees, and where it is stored
uv run python -m explaneat records import --dry-run          # JSON records -> explanation_records (idempotent; --force takes a differing file)
uv run python -m explaneat records export                    # DB -> the JSON files (a cache / milestone snapshot)
```
Records (`explaneat/analysis/explanation_records.py`): the `explanation_records` table (migration `m6n7o8p9q0r1`; verification edits appended to `explanation_record_events`, `entered_by` ui/chat/cli) of the records database (`$EXPLANEAT_RECORDS_DATABASE_URL`, else the process's `DATABASE_URL`) when it holds the record, else the files: `$EXPLANEAT_RECORDS_DIR` (several paths with `os.pathsep`; default `experiments/10seed/explanations`), then every `experiments/*/explanations*` folder (`EXPLANEAT_RECORDS_DISCOVER=0` turns that off; `EXPLANEAT_RECORDS_DB=0` forces files). Labels are unique: a taken label becomes `<study>.<label>` (e.g. `10seed.heart-s5` when the v4 set is configured). Writers write where the record was found; a record's layer is the sibling `plain_language<suffix>/<label>.json`. Import/export: `explaneat/records/`

### Static appendix (GitHub Pages, no server)
```bash
DATABASE_URL=postgresql://localhost/explaneat_v4 uv run python -m explaneat export site --study adult,churn100,heart100 --out site --stats thesis/ch7/book/e2_stats.json
```
The explorer built with `VITE_STATIC_DATA=1` (hash routing, `src/api/staticData.ts` answers `/api/...` from `data/`, keys mirrored in `explaneat/export/site_keys.py`; collapse in the browser by `src/api/collapse.ts`) plus precomputed JSON and a landing page. See `docs/static_appendix.md` (what is precomputed, publishing via a `gh-pages` branch). Replay: `GET /api/genomes/{id}/replay`, `GET /model?upto=k` (`explaneat/analysis/replay.py`, `ReplayBar.tsx`)

### React Explorer Frontend
```bash
cd web/react-explorer && npm install && npm run dev   # Dev server (port 3001, proxies /api to :8000)
cd web/react-explorer && npm ci && npx tsc --noEmit -p . && npm run build   # Type check + production build
uv run python -m explaneat setup --skip-db   # replaces explaneat/static/react_explorer with dist/ (only if built from current source)
# Then COMMIT explaneat/static/react_explorer: the clinical install has no Node. build-info.json records the
# source hash; doctor warns and tests/test_install/test_ui_bundle.py fails if the bundle is stale
```

### MCP Server
```bash
uv run python -m mcp_server   # Run MCP server (stdio transport)
```

To configure in Claude Code settings:
```json
{
  "mcpServers": {
    "explaneat": {
      "command": "uv",
      "args": ["run", "python", "-m", "mcp_server"],
      "cwd": "/path/to/explaneat",
      "env": {
        "DATABASE_URL": "postgresql://localhost/explaneat_dev"
      }
    }
  }
}
```

The MCP server exposes about 40 tools for model analysis (also the analysis tools check_explanation, linearise_annotations, unit_activity, suggest_candidates, category_offsets):
- **Discovery**: list_experiments, get_experiment, get_best_genome, list_genomes, get_genome
- **Structure**: get_phenotype, get_model_state, get_node_info
- **Operations**: list_operations, apply_operation, validate_operation, undo_operation, get_annotations
- **Evidence**: get_formula, compute_viz_data, render_visualization, get_viz_summary, compute_shap, compute_performance, get_input_distribution (on a `task_type: "survival"` dataset, `compute_performance` returns Harrell/Uno C, td-AUC, Brier/IBS and calibration at a horizon instead of AUC/accuracy)
- **Coverage**: classify_nodes, detect_splits, get_coverage (its `decomposition` block warns when one part holds a whole wide layer, or hidden units sit only in the root or only as entries: coverage can be 1.0 then)
- **Levels** (faithful / decomposed / understood, `docs/annotation_coverage_model.md`): probe_concept (does a concept from `explaneat/analysis/concepts.py` or an ad-hoc expression predict a part's exit; r2, AUC, MI, grade; also `explaneat verify concept`), set_meaning (store the returned `meaning` block on the annotation); `explaneat/analysis/explanation_levels.py` reports the three levels (export certificate, `build_explanations_csv.py`, `experiments/explanation_levels/`)
- **Datasets**: list_datasets, get_dataset, get_dataset_splits
- **Snapshots**: save_snapshot, update_narrative, add_evidence, amend_evidence, delete_evidence (moves the record to `evidence.deleted` with a reason), list_evidence
- **Queries** (verifier tools for the explaining agent, provenance-stamped): query_subgroup, query_probe (a one-hot input named `horTh=yes` is set as `"horTh=yes=1"`), query_enumerate (`bins=N` bins continuous inputs at N quantiles; refused otherwise), query_ablate (`direct=true` follows identity relays), query_linearise, query_hazard_ratios, get_query, list_queries, set_strict_mode. In strict mode, node ids under node-list payload keys (`entry_nodes`, `exit_nodes`, `subgraph_connections`, ...) are not bare numbers
- **Lineage**: get_lineage, get_ancestor, diff_genomes, detect_jumps (see `docs/ANCESTRY_TRACKING.md`)

Evidence and query tools default to the **full training split** (no sampling unless asked) and every result carries `split` (rows used) and `provenance.id`: an entry in the `evidence_log` table (tool, arguments, query: population, quantity, scope, unit; split, n, rows hash). Hypotheses and narratives reference numbers as `{{q:<id>.<path>|<fmt>}}`; writes are checked against the model at once (`explaneat/analysis/narrative_check.py`) and, in strict mode (`explanation_integrity`, on for explanations created from now on, off for existing ones), bare typed numbers and exact formulas that do not reproduce are refused. Tables added by migration `l5m6n7o8p9q0` (suggest `db upgrade`; never run it on `explaneat_dev` yourself). `explaneat verify recheck` (v3) is precise (`mismatch` only when confident, else `needs_review`) and checks the provenance; its `--summary` block is the record's `recheck_summary`. Drafts write numbers as claim slots `{{C086.risk.to|pct}}` (`plain_language_slots.py`): filled by code, citations derived. Plain-language documents open with a Feature key table and print raw feature names after code-filled labels and in tables (`explaneat/export/feature_key.py`).

## Repository layout

Four areas, plus docs and legacy:

- **Core code** (root, as Python packaging needs it): `explaneat/`, `mcp_server/`, `tests/`, `alembic/` + `alembic.ini`, `pyproject.toml`, `uv.lock`, `genome_explorer_cli.py`, `config-file.cfg` (the default NEAT config some analysis code opens from the working directory), `requirements.txt` (generated from the lock for pip users)
- **UI**: `web/react-explorer/` is the source. The production build is committed in `explaneat/static/react_explorer/`: the package serves it and the clinical install has no Node
- **Experiments**: `experiments/<study>/` holds every experiment's code, configs, run records, results and verification. Includes `aaai27/` (the AAAI paper's scripts and results; `aaai27/recheck/` recomputes the paper's numbers with the current code), `references/` (LR / gradient-boosting baselines, Heart benchmark, Rashomon counts), `reproducibility/` (the paper's offline bundle), `backache/` (Backache dataset provenance and configs)
- **Thesis write-up**: `thesis/` (index `thesis/README.md`): `ch7/book/` (the Chapter 7 experiment book), `ch7/exp2/` (Experiment 2 tables and figures), `ch7/exports/` (files the thesis includes), `scripts/`, `notes/` (`THESIS_EXPERIMENTS.md` manifest, `THESIS_FINAL_WORK.md`), `papers/` (paper LaTeX sources)
- **Docs**: `docs/` (code and method documentation). **Legacy**: `legacy/` (old root scripts, configs and ad-hoc `test_*.py`; not collected by pytest)

**Dependency rule**: `thesis/` may read from `experiments/` and the core code; `experiments/` and the core code never read from or write into `thesis/`. Experiment generators write their thesis tables and figures into their own study folder; `uv run python thesis/scripts/sync_ch7_exports.py` copies them into `thesis/ch7/exports/` (`--check` compares only).

**Results provenance rule (standard for every reported number)**: every number in a thesis table, figure, caption or results file must come from a deterministic chain of committed code that Mike can rerun from the CLI. Never type, paste or copy a result by hand (no literals copied from a csv or terminal output, no hand-written results `.txt`, no heredoc of printed output).
- **Three layers**: (1) analysis scripts in `experiments/<study>/` compute results and write them to files (csv/json) in that folder; (2) extractors read the database in read-only transactions into small caches; (3) table/figure generators only read those files and format them (summaries such as a median or range are fine; refitting or re-analysis is not).
- **Deterministic**: fix every source of randomness (`random_state` on every estimator and splitter, including liblinear solvers; `PYTHONHASHSEED=0` and fixed torch threads for training). Before committing a new analysis, run it twice and check the outputs are byte-identical.
- **Inputs by reference**: a script that needs another result reads it from its file (e.g. `benchmarks.csv`), never as a typed constant. Allowed literals are design choices (grids, seeds, thresholds, split sizes), stated as such.
- **Documented**: each results folder's README or RESULTS.md gives the exact commands, in order, that regenerate its files; generated `.tex` files carry a "Generated by <script>" header.
- **Explanation records come from the database**: the `explanation_records` table is the source of truth for the records and Mike's verifications (Mike, 22 Nov 2026). Every reader goes through the `explaneat.analysis.explanation_records` API (`load_record_file(path)` for a script that names a record file, `load_record`, `find_record_for_genome`, `list_records`: the database first, the file when the database does not hold the record), never `json.load` on a record file. Keep the records in one database and point every process (API, scripts) at it with `EXPLANEAT_RECORDS_DATABASE_URL` (`reproduce_ch7.sh` defaults it to `explaneat_v4`, read only). Record JSON files are caches/exports (`explaneat records export`), committed only as deliberate milestone snapshots, not after each verification; reproducing record-derived outputs needs the database, like the other layer-2 extractors.
- **Prose is the exception, and is checked**: book/narrative text (`thesis/ch7/book/data/*.py`) may quote numbers, but each must name its source file and match it; prefer reading the value from the file in code. Explanation hypotheses are agent-authored by method, with every number a provenance-stamped query reference (`{{q:...}}`) checked by recheck.

## Architecture

### Core Layer (`explaneat/core/`)

- **`explaneat.py`**: Main `ExplaNEAT` class - wraps a NEAT genome and provides network analysis (depth, density, skippiness), and methods to get genotype/phenotype `NetworkStructure` representations
- **`neuralneat.py`**: `NeuralNeat` class - converts NEAT genome to PyTorch `nn.Module` for forward passes and training. Uses `NodeMapping` to organize nodes into layers. Works with raw NEAT genomes (integer node IDs only)
- **`structure_network.py`**: `StructureNetwork` class - builds a layered feedforward network from a `NetworkStructure` and runs forward passes with per-node activation storage. Unlike `NeuralNeat`, works with string node IDs (identity nodes, split nodes, etc.). Handles: identity activation, split input nodes (maps to base node's tensor column), partial input connectivity (pruned phenotypes), skip connections
- **`model_state.py`**: `ModelStateEngine` - replays operations (split_node, add_identity_node, annotate, etc.) on the original phenotype to produce the current annotated model state. Stores operations as an ordered list; supports undo via `remove_operation(seq)`
- **`operations.py`**: Operation handlers (`apply_split_node`, `apply_add_identity_node`, `apply_add_node`, `apply_remove_node`, `apply_consolidate_node`) that modify `NetworkStructure` in place. Also contains `validate_operation()` which enforces the three preconditions for annotations
- **`backproppop.py`**: `BackpropPopulation` - extends NEAT's population with backpropagation training loop. Full-batch; minimises `self.criterion` (default `nn.BCELoss()`; any `criterion(pred, target)`, e.g. `CoxCriterion` on an `[N, 2]` survival target)
- **`genome_network.py`**: Data classes for network representation (`NetworkStructure`, `NetworkNode`, `NetworkConnection`, `NodeType`)

### Analysis Layer (`explaneat/analysis/`)

- **`genome_explorer.py`**: `GenomeExplorer` - main entry point for loading genomes from DB and exploring ancestry, performance, and visualization
- **`annotation_function.py`**: `AnnotationFunction` - extracts the mathematical function of an annotation subgraph from a `NetworkStructure`. Supports evaluation (`__call__`), dimensionality queries, and LaTeX formula generation via sympy. Use `from_structure(annotation, structure)` for annotated models
- **`activation_extractor.py`**: `ActivationExtractor` - runs forward passes through a network and extracts activations at annotation entry/exit nodes. Two modes: legacy (NEAT genome + config) and structure mode (`from_structure(structure)` for annotated models)
- **`activation_cache.py`**: LRU cache for activation data to avoid recomputing forward passes
- **`viz_data.py`**: Compute visualization-ready data for Observable Plot rendering: `compute_line_plot`, `compute_heatmap`, `compute_partial_dependence`, `compute_pca_scatter`, `compute_sensitivity`, `compute_pairs` (pairs plot: k×k grid over ≤ 8 inputs, 1-D/2-D response with others at median or averaged, data scatter, per-pair interaction H weighted by where the data lies; binary/discrete inputs only at their values)
- **`annotation_manager.py`**: `AnnotationManager` - CRUD operations for annotations (subgraph hypotheses with entry/exit nodes)
- **`explanation_manager.py`**: `ExplanationManager` - manages explanations (groups of annotations with coverage metrics)
- **`node_splitting.py`**: `NodeSplitManager` - handles node splits for dual-function nodes (e.g., node 5 splits into "5_a", "5_b")
- **`lineage.py`**: ancestor chains (`get_lineage`, fitter-parent or parent1 mode), `detect_jumps`, `diff_genomes`, `ancestor_at_generation`, `map_genes_to_annotations`. Reads DB `parent1_id`/`parent2_id`, else the replay sidecar `experiments/lineage/parents/<experiment>.csv.gz`
- **`coverage.py`**: `CoverageComputer` - computes structural and compositional coverage of explanations
- **`collapse_validator.py`**: `CollapseValidator` - validates collapse preconditions and performs collapse/expand operations (pure graph logic, no DB)
- **`subgraph_validator.py`**: `SubgraphValidator` - validates connectivity of annotation subgraphs
- **`visualization.py`**: `GenomeVisualizer`, `InteractiveNetworkViewer` - Pyvis and React-based network visualization

### Survival Layer (`explaneat/survival/`)

Cox proportional-hazards models. The network outputs a log-risk `g(x)` through an identity output, is trained full-batch on the Efron Cox partial likelihood, and gets a Breslow baseline: `S(t|x) = S0(t)^exp(g(x))`. User guide: `docs/survival.md`. Validation results: `experiments/survival/RESULTS.md`. The optional extra `uv sync --extra survival` installs scikit-survival and lifelines.

- **`cox.py`**: `CoxRiskSets` (build once per fold, from that fold's training rows), `cox_ph_loss` (Breslow/Efron, vectorised), `null_cox_loss`
- **`criterion.py`**: `CoxCriterion` for `BackpropPopulation(criterion=...)`; target `[N, 2]` = (time, event)
- **`fitness.py`**: `make_cox_fitness` (fitness = −loss − λ·k/D, never 1/loss), `cox_concordance_fitness` (ablation)
- **`breslow.py`**: `BreslowBaseline`, `fit_survival_predictor`
- **`metrics.py`**: Harrell/Uno C, time-dependent AUC, IPCW Brier, IBS, `calibration_at_horizon` (decile predicted vs KM observed risk), `survival_metrics` bundle
- **`data.py`**: targets, sksurv builtin loaders, `load_survival_csv` (cohort hook), event-stratified splits, DB storage (`task_type: "survival"`, `y_data` `[N, 2]`, no schema change)
- **`evidence.py`**: `survival_performance`, called by `compute_performance` (MCP + API) on survival datasets
- **`explain.py`**: hazard-ratio readings of output terms (direct edges, ReLU hinges)
- **`simulate.py`**: known-truth linear / non-linear simulations (run first)
- Runner and benchmark: `experiments/survival/run_seed.py`, `study.py`. A local SQLite DB for restricted data uses `explaneat/db/sqlite_compat.py`

### API Layer (`explaneat/api/`)

FastAPI REST API serving the React Explorer frontend:

- **`app.py`**: FastAPI app factory with CORS, static file serving, route registration
- **`schemas.py`**: Pydantic models for request/response validation
- **`routes/experiments.py`**: List experiments, link datasets, get experiment splits
- **`routes/genomes.py`**: Get genome details, model state (with operations applied), best genome per experiment
- **`routes/operations.py`**: Add/remove operations on the model state (split, identity, annotate, etc.)
- **`routes/evidence.py`**: Compute visualization data, get formulas, save/list evidence snapshots. Uses `StructureNetwork` via `_build_model_state()` to forward-pass through the fully annotated model
- **`routes/datasets.py`**: List datasets, download from PMLB, create splits
- **`routes/analysis.py`**: Annotation strategy analysis, coverage computation

Run the API: `uv run python -m explaneat api` (default port 8000)

### Database Layer (`explaneat/db/`)

SQLAlchemy models with PostgreSQL/SQLite support:

- **`Experiment`** -> **`Population`** (per generation) -> **`Genome`** (with parent tracking)
- **`Genome`** -> **`Explanation`** (with `operations` JSONB column storing the operation event stream)
- **`Dataset`** (with `x_data`/`y_data` stored as numpy arrays) -> **`DatasetSplit`** (train/test indices)
- **`GeneOrigin`** - tracks when each gene (innovation number) first appeared
- **`pmlb_loader.py`**: Downloads datasets from PMLB and stores them in the database

Key patterns:
- Use `db.session_scope()` context manager for transactions
- `Genome.from_neat_genome()` / `to_neat_genome()` for serialization
- All node IDs are strings to support split nodes (e.g., "5", "5_a"). Split copies are `<base>_<token>`: tokens `a`..`z`, then `Aa`..`Zz` past 26 copies; a consolidated node joins its tokens (`5_a` + `5_Ab` -> `5_aAb`). Parse ids with `explaneat/core/split_ids.py` (never a single-letter regex)
- Operations are stored as a JSONB array on `Explanation`, replayed by `ModelStateEngine`

### React Explorer Frontend (`web/react-explorer/`)

Single-page app built with React + TypeScript + Vite, served as static files:

- **`App.tsx`**: Top-level routing between experiment list and genome explorer
- **`ExperimentList.tsx`**: Lists experiments with dataset setup buttons; a star column marks favourite experiments and "Favourites only" filters to them (a favourite may name the genome to open, plus label, note, tags). A file, never the DB: `$EXPLANEAT_FAVOURITES_FILE` or `$EXPLANEAT_HOME/favourites.json`; library `explaneat/analysis/favourites.py`, routes `explaneat/api/routes/favourites.py` (`/api/favourites`), client `api/favourites.ts`, CLI `explaneat favourites list|add|remove`
- **`GenomeExplorer.tsx`**: Main explorer view with network graph, operations panel, and evidence panel
- **`NetworkViewer.tsx`**: React Flow-based network graph with annotation coloring and collapse support. "Colour by part" toggle (`?parts=1`, remembered in localStorage): fill = deepest annotation owning the node, rings on entry-only nodes, edges inside a part in its colour, legend tree with hover/click emphasis; logic `components/annotationColours.ts`, test `tests/test_ui/test_annotation_colours_ts.py`
- **`AnnotationListPanel.tsx`**: annotation tree (collapse, rename); its magnifying-glass button focuses one annotation: the graph shows only its part (own + descendants' nodes, induced edges, `n→`/`→n` boundary stubs, Exit focus/Esc), re-laid out; URL `?focus=<annotation id>`, works read-only and static. Logic `components/annotationFocus.ts`, test `tests/test_ui/test_annotation_focus_ts.py`
- **`OperationsPanel.tsx`**: Node selection, operation execution, annotation strategy wizard
- **`EvidencePanel.tsx`**: Evidence visualization for annotations (formula display, dataset selection, viz controls, snapshot management)
- **`ReferenceCasePanel.tsx`**: the case explorer strip in the evidence panel: the reference case the "others held fixed" plots use (off: each input's median, the default; on: one full input row, `params.reference = {x, spec}`), editable per input / one-hot group, or a dataset row; shows its labels, prediction, typicality and nearest training rows. State `components/referenceCase.ts` (one case per genome, `?case=` in the URL); library `explaneat/analysis/reference_case.py`; routes `evidence/reference-case`, `evidence/case-rows`; MCP `compute_viz_data` takes the same `params.reference`. See `docs/react_explorer_requirements.md` §4
- **`VizCanvas.tsx`**: Observable Plot renderer for line plots, heatmaps, PCA scatter, partial dependence, sensitivity; the pairs plot is one d3 SVG from `pairsPlot.ts` (snapshot-able; Enlarge opens it large)
- **`FormulaDisplay.tsx`**: KaTeX rendering of annotation formulas
- **`DatasetSelector.tsx`**: Dataset/split selection with auto-detection from experiment
- **`DatasetSetupModal.tsx`**: Modal for downloading PMLB datasets and creating splits
- **`EvidenceGallery.tsx`**: Display saved evidence snapshots
- **`ToolsDrawer.tsx`**: Tabbed drawer under the graph. Tabs: Model summary (`ModelSummary.tsx`: the genome's Chapter 7 Experiment 2 table row, `GET /api/genomes/{id}/summary`; the experiment list's **Summary** button opens the experiment / same-study view with median (IQR), `GET /api/experiments/summary`; definitions shared with the 10-seed scripts in `explaneat/analysis/model_summary.py`, routes `explaneat/api/routes/summary.py`), Feature key (every input: raw name, readable codebook label, what 1 means; `featureLabels.tsx` + `GET /api/genomes/{id}/feature-labels`, library `explaneat/analysis/feature_labels.py`: inputs are named `raw · label` across the explorer), Review & verify (`RecordPanel.tsx`: Claude record vs live checks, its study and storage and the genome's other records (`RecordIdentity.tsx`, also on the review page), `mike_verification` written where the record is stored, export/import; when there is no record it names the database and folders searched), Checks & coverage, Unit activity, Candidates, Restore gain, Categories (one-hot offsets), Lineage (`LineagePanel.tsx`)
- **`HypothesisEditor.tsx`**: Hypothesis write-up with the protocol's leaf template (evidence panel)
- **`RecordsPage.tsx`**: `/review`, the queue of explanation records of every study (grouped by study, with a study filter) and their verification status. **`ReviewPage.tsx`**: `/review/<label>`, the signoff-v1 review of one record (sentence verdicts with keys c/w/u, leaf verdicts, diff, sign-off, CSV rebuild); its Hierarchy tab (`HierarchyPanel.tsx`) walks the annotation tree with each node's hypothesis, formula, evidence records, on-demand viz and verifier findings (`GET /api/review/{label}/tree`, `/node/{id}`) on the same append-only store as `explaneat review`; API `explaneat/api/routes/review.py`, client `api/review.ts`; see `experiments/10seed/review/README.md`
- **`FeaturesPage.tsx`**: `/features`, features of interest pinned while exploring ("Pin as feature of interest" next to Compute in the evidence panel, "Pin this input" on an input; `PinFeatureModal.tsx`, badge in the genome header). A pin stores the genome, record label, scope, input(s) `raw · label`, the exact viz parameters (reopened via `/genome/<id>?...&pin=<id>`), note, tags, status (open/working/explained/dropped) and an optional dossier path (`explaneat dossier <genome_id> <input>`). Files, never the DB: `$EXPLANEAT_FEATURES_DIR` or `$EXPLANEAT_HOME/features` (one JSON per pin + `index.json`; edits append versions). Library `explaneat/analysis/feature_pins.py`, routes `explaneat/api/routes/features.py` (`/api/features`), client `api/features.ts`
- **`PortalPage.tsx`**: `/portal`, the "Run experiments" workflow: load a local CSV (survival/classification), launch a seed batch (worker processes, concurrency limit, cancel/resume), and a results table with a ridge Cox / LR comparator. Library: `explaneat/batch/` (`datasets`, `worker`, `jobs`, `results`, `common`; job state in `$EXPLANEAT_HOME/jobs`, default `~/.explaneat`); routes `explaneat/api/routes/portal.py`. `SurvivalEvidence.tsx`: survival metrics + hazard ratios in the evidence panel. User guide and governance: `docs/survival.md` §7–8
- **`api/tools.ts`**: Client for `/api/genomes/{id}/tools/*`, `/api/records`, lineage routes. Library side: `explaneat/analysis/explanation_tools.py`, `explanation_records.py`, `coverage_report.py`; routes `explain_tools.py`, `records.py`, `lineage.py`; governance `explaneat/governance.py`. See `docs/ui_audit.md`

### CLI (`genome_explorer_cli.py`)

Interactive shell for exploring genomes:
- `experiments` / `exp` - list experiments
- `genomes` / `g` - list genomes in current experiment
- `load <genome_id>` - load a genome
- `network-interactive` / `ni` - React visualization
- `annotate` - create annotations
- `splits` - manage node splits
- `coverage` - compute explanation coverage

## Key Patterns

### Network Representations
- **Genotype**: Full genome structure (all nodes/connections)
- **Phenotype**: Pruned to active subgraph (reachable from inputs to outputs)
- **Model State**: Phenotype with all operations (splits, identity nodes, annotations) applied via `ModelStateEngine`. This is the "real" model that the evidence system works on

### Two Forward-Pass Engines
- **`NeuralNeat`**: PyTorch `nn.Module` from raw NEAT genome. Integer node IDs only. Used for training
- **`StructureNetwork`**: NumPy/Torch forward-pass from `NetworkStructure`. String node IDs, handles identity nodes (`identity_5`), split nodes (`5_a`, `5_b`), and split input nodes (`-20_a`). Used for evidence visualization on annotated models
- **Parity**: `NeuralNeat` applies its configured output activation at the output layer (and its configured hidden activation, ReLU by default, on hidden layers), whatever the output gene says: sigmoid by default, `identity` for Cox survival models. The setting lives on the NEAT config as `config.output_activation` (`neuralneat.set_output_activation` / `get_output_activation`; absent = sigmoid), is recorded on experiments as `config_json["training"]["output_activation"]` and restored by `load_neat_config`. `ExplaNEAT.get_genotype_network()`/`get_phenotype_network()` set that activation on output nodes (and `metadata["output_activation"]` when non-default), so StructureNetwork, ActivationExtractor, AnnotationFunction and formulas compute the trained model's function. Evidence code must call `sn.override_output_activation(sn.model_output_activation)`, never a literal `"sigmoid"` (`tests/test_core/test_engine_parity.py`). Hidden layers likewise: `config.hidden_activation` ∈ {relu (default, absent), sigmoid} (`set_hidden_activation` / `get_hidden_activation`; standard logistic), recorded as `config_json["training"]["hidden_activation"]`, restored by `load_neat_config`, set on hidden nodes and `metadata["hidden_activation"]` when non-default; call `sn.override_hidden_activation(sn.model_hidden_activation)`, never a literal `"relu"`. Explanation heuristics that read ReLU hinges (claim generator, hazard readings, linearise, unit activity, regime map) still assume ReLU

### Operations-Based Model State
The model state is computed by replaying an ordered list of operations on the base phenotype. Operations are stored as JSONB on the `Explanation` model. Operation types: `split_node`, `consolidate_node`, `add_identity_node`, `add_node`, `remove_node`, `annotate`. The `ModelStateEngine` handles replay, undo, and validation.

### Annotation Hierarchy
Annotations can have parent-child relationships for compositional explanations. Coverage is computed based on how much of the phenotype is explained.

### Collapse vs Coverage
These are distinct concepts. **Coverage** (paper Def 10) measures whether a node's behavior is fully explained. **Collapsibility** measures whether an annotation can be validly replaced by a single node (requires three preconditions: entry-only ingress, exit-only egress, pure exits). See `docs/annotation_collapsing_model.md` for the formalization and `explaneat/analysis/collapse_validator.py` for the validation logic.

### Evidence Pipeline
The evidence system computes visualizations for annotations:
1. `_build_model_state()` replays operations on the phenotype to get the current `NetworkStructure`
2. `ActivationExtractor.from_structure()` runs a forward pass through the full network and extracts activations at annotation entry/exit nodes
3. `AnnotationFunction.from_structure()` builds the annotation's mathematical function from the subgraph
4. `viz_data` module computes visualization data (line plots, heatmaps, PCA, sensitivity, partial dependence)
5. Frontend `VizCanvas` renders using Observable Plot

### Test Markers
```bash
uv run pytest -m db           # Database tests
uv run pytest -m cli          # CLI tests
uv run pytest -m "not slow"   # Skip slow tests
```

## Documentation

**Keep documentation up to date** when making changes to annotation logic, coverage calculations, or UI behavior:

- **`docs/theoretical_framework.md`**: Core theoretical framework — functional decomposition and recomposition of neural networks, term rewriting, cycle freedom proofs, hierarchical composition
- **`docs/annotation_coverage_model.md`**: Mathematical definitions for coverage, annotation strategy (identity nodes, splits, blocking issues), node classification (entry/exit/intermediate)
- **`docs/annotation_collapsing_model.md`**: Mathematical formalization of the collapse operation, three preconditions, composition property, fix mechanisms
- **`docs/annotation_hierarchy_and_splitting.md`**: Node splitting mechanics, hierarchy structure
- **`docs/react_explorer_requirements.md`**: React Explorer UI requirements

When changing annotation strategy logic (in `OperationsPanel.tsx`), update the corresponding section in `annotation_coverage_model.md`. When changing collapse/annotation logic, update the corresponding math docs.

### Annotation Strategy Summary

The UI computes annotation strategies with these rules:

1. **Identity Nodes**: When single exit node has external inputs (partial coverage), add identity node to intercept connections and replace exit
2. **Split Nodes**: When entry/intermediate nodes have external outputs, split them
3. **Blocking Issues**: When intermediate/exit nodes have external inputs, user must expand selection

Execution order: identity nodes → splits → create annotation

## Important Notes

- Do NOT run database migration commands directly - suggest them to the user (latest: `m6n7o8p9q0r1`, the explanation records table; then `explaneat records import`)
- Database resolution: `DATABASE_URL` → `~/.explaneat/config.json` (written by `explaneat setup`, SQLite) → `postgresql://localhost/explaneat_dev`. Mike's research runs live in Postgres `explaneat_dev`; never run `setup` or migrations against it
- Lineage: runs record parents by default (`track_ancestry`); the pre-Nov-2026 runs were backfilled by exact replay (`experiments/lineage/`). API: `explaneat/analysis/lineage.py`
- Survival (Cox): `explaneat/survival/`, `docs/survival.md`. Restricted data (DAP/HDEC): `EXPLANEAT_RESTRICTED=1`; keep data outside the repo; the Claude/MCP path refuses restricted datasets unless explicitly allowed
- The API binds to 127.0.0.1; Swagger docs are off unless `EXPLANEAT_API_DOCS=1`
- Tests use in-memory SQLite for speed
