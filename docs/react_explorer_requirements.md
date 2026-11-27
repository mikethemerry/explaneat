# React Interactive Explorer Requirements

This document captures the functional and technical requirements for the React-based interactive network explorer.

## Architecture

The explorer is an API-backed single-page app:
- **Backend**: FastAPI server (`explaneat/api/`) serving REST endpoints, and the built UI at `/` (SPA fallback)
- **Frontend**: React + TypeScript + Vite (`web/react-explorer/`), built and deployed to `explaneat/static/react_explorer/`
- **Start**: `uv run python -m explaneat api` (binds 127.0.0.1:8000), then open http://127.0.0.1:8000/
- **Rendering**: React Flow for network graph, Observable Plot for visualizations, KaTeX for formulas

## Functional Requirements

### 1. Experiment Management

- **Experiment List** (`ExperimentList.tsx`): Table of experiments with columns for name, dataset, generations, best fitness. **Summary** (not in the static appendix) opens the experiment-level model summary (`ExperimentSummaryModal` in `ModelSummary.tsx`): *This experiment* lists every explained genome of the experiment (fittest first, the one with a record marked primary); *Same study* takes a name filter (prefilled by dropping the seed, e.g. `10seed-adult-s3` -> `10seed-adult-s`) and shows one row per matching experiment (its explained genome with a record, preferring the chosen record set, else the fittest explained genome, else the best genome) plus a Median (IQR) row, like the thesis tables (numpy linear quartiles; ties print to even as Python). *Records from* picks the record set whose minutes and label are shown when a genome has several records. Rows open the genome. API `GET /api/experiments/summary?ids=|q=&study=&all_genomes=1`
- **Dataset Setup** (`DatasetSetupModal.tsx`): Modal to download PMLB datasets, link to experiments, and create train/test splits
- **Genome Selection**: Click "Explore" on an experiment to load its best genome into the explorer (a favourite that names a genome opens that genome instead)
- **Favourite experiments**: a star column bookmarks an experiment (click to add or remove; read only shows the stars without editing; hidden in the static appendix). "Favourites only" (remembered in localStorage) lists just the starred experiments, fetched by id so they show whatever their position in the full list. A favourite can name the genome to open (the explained one, which need not be the best), a label, a note and tags, shown under the experiment's name. A file, never the DB: `$EXPLANEAT_FAVOURITES_FILE` or `$EXPLANEAT_HOME/favourites.json`; library `explaneat/analysis/favourites.py`; CLI `explaneat favourites list|add|remove` (`add --genome <id>` finds the experiment)

### 2. Graph Rendering

- **Network Viewer** (`NetworkViewer.tsx`): React Flow-based directed graph
  - Input, hidden, output, and identity nodes with distinct styling
  - Annotation-colored nodes and connections
  - Positive (blue) and negative (red) weighted edges
  - Custom layer-based layout with bezier curves
  - Click to select nodes, Shift+click for multi-select
- **Collapsed View**: annotations are collapsed into function nodes server-side (`GET /model?collapsed=...`)
- **Highlights**: `nodeHighlight`/`edgeHighlight` props mark nodes and edges as added / removed (ghosted) / changed (lineage diffs), uncovered (coverage checklist) or candidate
- **Node Types**: Input (green), Hidden (blue), Output (red), Identity (yellow), Annotation (purple)

### 3. Operations Panel

- **Operations Panel** (`OperationsPanel.tsx`): Node selection state, operation execution, annotation strategy
- **Operations**: Split node, consolidate, add identity node, add/remove node, create annotation
- **Annotation Strategy Wizard**: Analyzes selected nodes and computes required operations (identity nodes, splits) to create a valid annotation. Three-precondition validation (entry-only ingress, exit-only egress, pure exits)
- **Operation History**: Scrollable list of all applied operations with undo support

### 4. Evidence Panel

- **Evidence Panel** (`EvidencePanel.tsx`): Visualization and evidence management per annotation
- **Formula Display** (`FormulaDisplay.tsx`): Shows the closed-form mathematical formula of the annotation function, rendered with KaTeX. Fetched via `GET /api/genomes/{id}/evidence/formula?annotation_id=...`
- **Dataset Selector** (`DatasetSelector.tsx`): Select dataset split for visualization. Auto-detects linked split from experiment. Options for train/test/both data and sample fraction
- **Visualization Types** (`VizCanvas.tsx`):
  - **Line Plot**: Function curve with optional scatter overlay of actual data points
  - **Heatmap**: 2D function surface with scatter overlay
  - **Partial Dependence**: 1D or 2D sweep of the selected inputs with the others held at their median (or the reference case); it does not average over the data (the ICE plot's bold line does)
  - **PCA Scatter**: 2D PCA projection of entry activations colored by exit value
  - **Sensitivity**: Bar chart of per-input sensitivity scores
- **Reference case** (`ReferenceCasePanel.tsx`, state in `components/referenceCase.ts`, library `explaneat/analysis/reference_case.py`): line, heatmap, partial dependence, feature vs output and the pairs plot ("others at median") hold the inputs not on their axes at one point. Off (the default), that point is each input's median, as before; the strip still describes this per-column median case (for a one-hot group it usually sets no level, flagged as a pattern no row has). On ("Hold others at a reference case"), every plot of the genome holds them at one full input row, forward-passed to each part's entry nodes (the part's entries at the case are listed):
  - **Base**: median case (medians; most common value of binary inputs and of each one-hot group), per-column median, mean case, a percentile case, or a dataset row (by index, from the nearest rows, or from a row browser over train/test with an outcome filter and ordering by prediction)
  - **Edits**: a value per input in the data's units (with median / mean / q25 / q75 buttons), a toggle per binary input, a level per one-hot group (or none); edited rows are marked, each resets
  - **The case**: raw name and Feature key label per input, its percentile among the training rows, the model's prediction and its percentile, typicality (distance to the nearest training row, standardised, against the rows' own nearest-neighbour distances: typical / unusual / far from the data), warnings (outside the data's range, a one-hot pattern no row has), the 5 nearest training rows with outcome, prediction and the inputs they differ in most. All statistics are over the split's training rows; rows are shown on every dataset
  - **Plots** ring the case's own point ("case") on line, feature vs output and partial dependence curves, on heatmaps and on each pairs-plot heatmap; their descriptions say "others at the reference case (…)". ICE, sensitivity, distributions and the pairs plot's "averaged" mode do not use it
  - **Reproducible**: one case per genome, in the URL (`?case=<spec JSON>`, kept when the explorer rewrites its URL); pins and snapshots store `params.reference = {x, spec}` (the resolved row in raw units), and reopening a pin restores the case. The static appendix shows the strip read-only (per-column medians; choosing a case needs the live explorer)
- **Snapshot Management**: Save visualizations as evidence on annotations with narrative text
- **Evidence Gallery** (`EvidenceGallery.tsx`): View saved evidence snapshots per annotation

### 4b. Hypothesis editor

- **HypothesisEditor** (`HypothesisEditor.tsx`, in the evidence panel of a real annotation): edits the annotation's hypothesis. "Insert template" adds the explanation protocol's leaf fields (closed form, prefilled from the formula; hypothesis; evidence; caveats). Saving overwrites the hypothesis (`PUT /tools/annotations/{id}/hypothesis`, as MCP `update_narrative`).

### 5. Annotation Management

- **Annotation List**: Collapsible list of all annotations with entry/exit counts, leaf/composition badges
- **Annotation Toggling**: Click annotations to expand/collapse their nodes in the graph
- **Composition Annotations**: Parent-child relationships for hierarchical explanations
- **Focus on an annotation** (magnifying-glass button on each row; `aria-pressed` when active, `aria-label` "Focus on <name>"): the graph shows only that annotation's part, laid out afresh by the same layer layout and fitted to the canvas. The focus set is the annotation's entry, intermediate and exit nodes plus those of all its descendants (a composition is the union of its children's parts and its own); its connections are the model's connections between those nodes (the induced subgraph, as the collapse transform uses). Edges crossing the boundary are not drawn: a node taking inputs from outside carries a small `n→` stub on its left, a node feeding outside a `→n` stub on its right, and a panel on the graph gives the totals, the part's name and **Exit focus** (also Esc; the browser Back button too). Focusing a collapsed annotation (or one inside a collapsed parent) requests the model with it, its ancestors, its descendants and any part that would swallow one of its nodes expanded, without changing the user's collapse choices. Focusing selects the annotation, so the evidence panel and pairs plots work on it; focusing another annotation switches. Deep link: `?focus=<annotation id or name>` (`useUrlState.ts`), also `#/genome/<id>?...&focus=<id>` in the static build. It is a view, not an edit: available read-only and in the static build, where collapse runs in the browser and no extra request is made. Pure logic in `components/annotationFocus.ts` (tested by `tests/test_ui/test_annotation_focus_ts.py`)
- **Colour by part** (checkbox "Colour by part" in the graph toolbar, off by default; remembered per viewer in localStorage and carried in the URL as `?parts=1`, also in the static build's hash; read-only and static work, it is a view). Each node is filled with the colour of its **owner**: the deepest (leaf-most) annotation holding it as an exit or intermediate node (`exit_nodes ∪ (subgraph_nodes \ entry_nodes)`; ties at one depth go to the first in tree order), so a composition colours only its own combining nodes. Entry-only nodes (e.g. inputs) keep their type fill and get a ring per part they enter (border, then up to three outer rings; the leaf-most parts only: a composition is left out when a descendant lists the same entry); the tooltip lists them all. Nodes in no annotation are light grey. A collapsed function node takes its annotation's colour. An edge u→v takes the colour of v's owner A when u lies in A's part (A's and its descendants' nodes); every other edge is muted grey, so the weight sign is not shown while the mode is on (width still follows the weight; the label shows it). Palette: Okabe–Ito without black, then Paul Tol's muted set without grey (16 colours, then repeating), assigned in annotation-tree order (the list panel's), so a model always gets the same colours; node text is black or white by luminance. A legend panel (top right) lists every annotation, children indented under their composition; hovering a row, clicking it (click again or "clear" to release) or selecting the annotation in the list emphasises that part (its nodes and induced edges at full strength, the rest dimmed). Coverage/lineage/candidate highlights and selection stay the outline; the part colour is the fill. The minimap uses the part colours. Works inside focus mode. Pure logic in `components/annotationColours.ts` (tested by `tests/test_ui/test_annotation_colours_ts.py`)

### 6. Explanation tools drawer (`ToolsDrawer.tsx`)

A tabbed drawer under the network graph. Everything runs on the training split of the genome's experiment split, read-only unless stated.

- **Review & verify** (`RecordPanel.tsx`): the Claude explanation record for this genome (the `explanation_records` table once imported, else `$EXPLANEAT_RECORDS_DIR` and every `experiments/*/explanations*` folder; see `explaneat/analysis/explanation_records.py`), with its study and where it is stored (a badge and the database/file path) and, when the genome has several records (e.g. the v3 `adult-s3` and the v4 `10seed-v4.adult-s3`), a notice listing the others with links to their review pages and a "show here" button: summary, what resisted, tool notes, and recorded vs live checks. Without a record it names the database and folders searched. The **Mike's verification** form (verified, minutes with a timer, changes, notes) writes `mike_verification` where the record is stored (database row plus a history event, or its own file); rebuild the CSVs with `build_explanations_csv.py`. Export the explanation as JSON. Import an exported file or a list of operations: it is replayed in memory and checked first, and it only replaces a non-empty explanation after confirmation.
- **Model summary** (`ModelSummary.tsx`, `GET /api/genomes/{id}/summary[?study=]`; hidden in the static appendix): the genome's row of the Chapter 7 Experiment 2 tables, computed on demand and cached per operations stream. Train/test AUC from `compute_performance` on the experiment's split (survival: Harrell/Uno C, IBS, td-AUC); inputs used, hidden nodes, enabled connections, skip connections and depth from `model_summary.network_structure` (the 10-seed `compute_runs.py` definitions); skippiness, density and layers from `ExplaNEAT` (`model_summary.library_metrics`; depth = layers - 1); parts (leaf + composition), first-order parts (children of the root), splits and identity nodes from the operations; coverage and function preservation from `check_explanation` + `coverage_report` (training split); agent minutes from the database's timestamped writes (`model_summary.explanation_window`, as `experiments/10seed/explaining_time.py`), the record's own start-end minutes, and the verification minutes (`mike_verification.minutes`) with the record's study, location and the genome's other records.
- **Checks & coverage**: function preservation, structural/compositional coverage (paper Def 10–11), single root, root contains the output, every annotation under the root, full coverage; per-leaf numeric and displayed closed-form error. Uncovered nodes and edges are highlighted in the graph (orange dashed) and clickable.
- **Unit activity**: each hidden ReLU's status on train: dead, rare (≤ 5 rows), always on (affine on the data) or hinge, with mean/SD and direct logit SD.
- **Candidates**: candidate leaf subgraphs from the topology (hidden gate with its inputs; the hidden node's input closure), with the splits each needs. Also lists the direct input→output edges and the unconnected inputs, which must be root entries. Clicking a candidate selects its nodes, and the annotation strategy wizard takes over.
- **Restore gain**: linearise annotation units (least-squares affine fit of the exits on the entries, fitted on train). Shows the all-linear AUC, each unit linearised alone, and each unit's restore gain.
- **Categories**: one-hot inputs grouped by base feature (`state:*`). For each level: rows, rate, the model's logit effect, the empirical and warranted offsets, and a flag when a large effect is not supported by the level's Wilson interval.
- **Lineage** (`LineagePanel.tsx`): fitness along the ancestor chain (fitter-parent or parent-1 line) against the population best and mean per generation. Steps are coloured as structural, weights-only or elite copy, and jumps are shown as red bands. Click the chart, or type a generation, to show that ancestor's diff against the descendant, against its parent, or against that generation's best. The diff appears in the graph: added nodes and edges green, removed ones ghosted, weight/bias changes amber. The jump table lists each jump's added genes and the annotations of the final explanation that contain them. When the run has no recorded parents, the tab says so and points to the replay/backfill.

### 7. Review queue (`RecordsPage.tsx`, `/review`)

All explanation records with full coverage, agreement, closed-form error and verification status, filterable. **Review** opens the genome. A record whose genome has other records carries a "same genome as ..." pill. The review page (`ReviewPage.tsx`, `/review/<label>`) shows the record's study and storage under its header, and lists the genome's other records with links (`record_source`, `other_records` of `GET /api/review/{label}`); labels are assigned as before.

### 7b. Run experiments (`PortalPage.tsx`, `/portal`)

This is the portal workflow for survival and binary classification; the user guide is `docs/survival.md` §7.

1. **Load a local CSV.** The file is read by path and never uploaded. A column preview shows no raw rows. Pick a role for each column (numeric or one-hot feature, time/event or target, ignore), plus imputation, the time unit, the restricted flag, and stratified train/val/test fractions.
2. **Launch a batch.**
   - Templates: `survival-cox-v3` (protocol v3) and `classification-propneat`.
   - Settings: seeds, generations, population, epochs, parsimony λ, and the maximum number of concurrent processes.
   - Each run shows progress, cancel and resume.
3. **Results table.** For each seed, test metrics with bootstrap CIs, the comparator fitted on the same split, the paired Δ, and structure. The table ends with the across-seed mean and t-interval, and exports to CSV. **Explain** opens the selected network.

**Survival evidence** (`SurvivalEvidence.tsx`) is shown in the output node's evidence panel when the dataset is survival:
- Harrell's and Uno's C, td-AUC per horizon, IBS, Cox loss vs null, and the calibration plot at the horizon (E/O);
- hazard-ratio readings of the output terms and of each annotation exit (`GET /api/portal/genomes/{id}/hazard-ratios`).

### 8. Data governance

- The API binds to 127.0.0.1 by default. The UI bundle loads no external scripts or fonts (KaTeX fonts are bundled), and the UI calls only `/api`.
- `EXPLANEAT_RESTRICTED=1` disables the routes that make outbound calls (PMLB/UCI search and download) and the whole MCP path.
- A dataset with `additional_metadata.restricted = true` is refused on the MCP (Claude-assisted) path unless `EXPLANEAT_ALLOW_ASSISTED_RESTRICTED=1`. Explain it in the local UI.
- `GET /api/governance` reports the settings.

## API Endpoints

### Experiments
- `GET /api/experiments` - List all experiments (`q` name filter; `ids` comma-separated experiment ids, e.g. the favourites)
- `GET /api/favourites`, `PUT /api/favourites/{experiment_id}` (body: experiment_name, genome_id, label, note, tags; fields left out are kept), `DELETE /api/favourites/{experiment_id}` - favourite experiments
- `PUT /api/experiments/{id}/dataset` - Link dataset and create split
- `GET /api/experiments/{id}/split` - Get linked split info

### Genomes
- `GET /api/genomes/{id}` - Get genome details
- `GET /api/genomes/{id}/model-state` - Get model state with operations applied
- `GET /api/experiments/{id}/best-genome` - Get best genome for an experiment

### Operations
- `POST /api/genomes/{id}/operations` - Add operation (split, identity, annotate, etc.)
- `DELETE /api/genomes/{id}/operations/{seq}` - Undo operation and all subsequent

### Evidence
- `POST /api/genomes/{id}/evidence/viz-data` - Compute visualization data (`params.reference = {x}`: hold the inputs not on the axes at that case, raw units per dataset column; results carry `held`, `held_rule` and `case_point`)
- `POST /api/genomes/{id}/evidence/reference-case` - Resolve (`spec`) or describe (`x`) a reference case against the split's training rows; with `annotation_id` / `node_id` also the part's entry values at the case
- `POST /api/genomes/{id}/evidence/case-rows` - A page of dataset rows (index, outcome, prediction) to pick a case from
- `GET /api/genomes/{id}/evidence/formula` - Get LaTeX formula for annotation
- `POST /api/genomes/{id}/evidence/snapshot` - Save visualization snapshot
- `GET /api/genomes/{id}/evidence?annotation_id=...` - List evidence for annotation

### Explanation tools (`/api/genomes/{id}/tools`)
- `GET /check`, `POST /linearise`, `GET /unit-activity`, `GET /candidates`, `GET /category-offsets`
- `GET /record`, `GET /operations/export`, `POST /operations/import-preview`, `POST /operations/import`
- `GET|PUT /annotations/{annotation_id}/hypothesis`
- `GET /api/genomes/{id}/analyze/coverage`: paper coverage (same as MCP `get_coverage`)

### Portal (`/api/portal`)
- `POST /csv/preview`, `POST /datasets/csv`, `GET /datasets`, `GET /templates`
- `POST /batches`, `GET /batches`, `GET /batches/{id}`, `POST /batches/{id}/cancel[?run_id=]`, `POST /batches/{id}/resume[?run_id=]`
- `GET /batches/{id}/results`, `GET /batches/{id}/results.csv`, `GET /results?experiment_ids=`
- `GET /genomes/{id}/hazard-ratios`

### Records
- `GET /api/records`, `GET /api/records/{label}`, `PUT /api/records/{label}/verification`

### Lineage
- `GET /api/genomes/{id}/lineage?mode=`, `GET /api/genomes/{id}/lineage/jumps`, `GET /api/genomes/{id}/ancestor?generation=`
- `GET /api/genomes/{a}/diff/{b}`, `GET /api/genomes/{a}/diff/{b}/graph`

### Datasets
- `GET /api/datasets` - List all datasets
- `POST /api/datasets/pmlb` - Download dataset from PMLB
- `POST /api/datasets/{id}/splits` - Create train/test split

## Evidence Computation Pipeline

The evidence system works on the **fully annotated model** (with identity nodes, split nodes, etc.), not the raw NEAT genome:

1. `_build_model_state()` loads the phenotype and replays all operations via `ModelStateEngine`
2. `StructureNetwork` builds a layered feedforward network from the resulting `NetworkStructure`
3. `ActivationExtractor.from_structure()` runs a forward pass and extracts activations at annotation entry/exit nodes
4. `AnnotationFunction.from_structure()` builds the annotation's mathematical function from its subgraph weights/biases/activations
5. `viz_data` computes visualization-specific data (grid curves, heatmaps, PCA projections, sensitivity scores)
6. Frontend `VizCanvas` renders using Observable Plot

### Split Input Nodes

When `apply_split_node` splits an input node (e.g., `-20` → `-20_a`, `-20_b`), the split nodes inherit `NodeType.INPUT` but `input_node_ids` still lists the original. `StructureNetwork` detects these and maps them to the correct input tensor column via base node ID extraction.

## Non-Functional Requirements

- **Performance:** Handle NEAT genomes with ~70 nodes and ~70 connections smoothly
- **Build:** `npm run build` produces the static bundle. Deploy it by replacing `explaneat/static/react_explorer/` with `dist/`, removing old `assets/` first.
- **Type check:** `npx tsc --noEmit -p .` (clean)
- **Dev:** `npm run dev` on port 3001 (`vite.config.ts`), which proxies `/api` to the API on port 8000

## Layout

Custom layer-based layout algorithm in `NetworkViewer.tsx` (not dagre). Nodes positioned left-to-right by depth, with bezier curve edges.

### Depth Computation (`computeNodeDepths`)

Computes the maximum distance from any input node for each node:
- Input nodes get depth 0
- Each node's depth = max(predecessor depths) + 1
- Uses iterative relaxation until convergence

**Cycle detection:** Before computing depths, runs DFS from input nodes to identify back-edges (edges that form cycles). Back-edges are excluded from depth computation, producing a DAG. This handles cycles that can arise from collapsed annotation rerouting (e.g., when an entry node both feeds into and receives from the annotation proxy node). Cycles are logged as warnings.

### Within-Layer Ordering (`reorderByBarycenter`)

Nodes within each layer are ordered using the barycenter heuristic (Sugiyama-style) to minimize edge crossings:
1. **Forward pass** (layers 1→max): sort each layer by the average position of predecessors in the previous layer
2. **Backward pass** (layers max-1→0): refine by the average position of successors in the next layer
3. **Tiebreak:** node type (input < hidden < identity < annotation < output), then numeric ID

### Collapsed View Metadata

When annotations are collapsed (server-side, `?collapsed=`), the model metadata's `input_nodes` and `output_nodes` are filtered to only include nodes visible in the collapsed view. This ensures the depth computation receives correct input/output sets for layer assignment.
