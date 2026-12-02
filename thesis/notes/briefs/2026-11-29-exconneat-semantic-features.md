# Brief: Chapter 7, Experiment 4 (ExConNEAT), a bottom-up semantic explanation (29 Nov 2026)

You are joining Mike (PhD candidate; owner of this work and research) to re-explain one evolved
convolutional network. You are the codebase's steward; Mike owns the argument and writes the prose.
Read `CLAUDE.md` first (especially the **Results provenance rule**), then this brief.

**The training does not change. The network does not change. Only the explanation changes.**

## House rules

- **Provenance**: every number that may reach the thesis comes from committed code Mike can rerun
  (analysis script → results file → generator). Never type a result. Seed everything; run new
  analyses twice and check byte-identical output. Run the analysis on CPU in float64 (MPS is not
  bit-reproducible).
- **Data**: validation images only. The test split is never read. Get the splits from
  `explaneat.conv.data.mnist_splits(seed=0, classes=tuple(range(10)), n_val=10000)` (cache
  `~/.explaneat/data/mnist_784.npz`), the same validation rows the run selected on.
- **Git**: do not switch branches in the main checkout (`/Users/mike/dev/explaneat`); use a
  `git worktree` for branch work. Commit messages end with the Co-Authored-By line your session gives you.
- **Records**: do not overwrite `experiments/conv_neat/explanations/mnist10_ws50k.json`. Write the new
  reading as a new record (e.g. `mnist10_ws50k_semantic.json`); the operation stream stays identical.
- **Thesis text**: Mike writes the prose. Draft wording in chat only. Never print "Claude" or Mike's
  name in anything that could reach the thesis.
- **Keep it light**: the simplest thing that's correct.

## The network (fixed)

MNIST 10-class, 50k warm start with successive halving, generation 97: 38 hidden maps, 93 kernels,
test 0.9761 (read once, already reported).
- Genome: `experiments/conv_neat/results/mnist10_ws50k_halving/selected_genome.json` (+ `config.json`)
- Current record (decomposition + agent readings): `experiments/conv_neat/explanations/mnist10_ws50k.json`
- Decomposition: `experiments/conv_neat/decomposition/RESULTS.md`; code `explaneat/conv/` (`model_state.py`,
  `operations.py`, `decomposition.py`). 8 structures, 14 leaves, 17 annotations, fully collapsible.
- Previous reading method: `experiments/conv_neat/explanations/BEHAVIOUR_FIRST.md`

The decomposition was made by an automated driver (attribution-flow grouping + ports), not by an
agent or a person. The behaviour-first readings were written by an agent on top of it, and finished by
checking a fixed library of 24 concepts. Both lean top-down: they start from features we expect to find.

## Why redo it

The tabular explanations were strong because the vocabulary came from the data (named inputs) and
the evidence was analytical. The conv readings borrowed their vocabulary from a concept library, so
"proven" meant one chosen label passed its probes, not that the part means one thing. Mike wants the
reverse order: start from what a part responds to, then name it.

A semantic feature here is something like "digits that have horizontal bars". It is a question of
*which images* a part responds to, not *where* in the image (localisation is a separate question,
out of scope). The way it shows up: "this responds to these digits and not those, and within a digit
the strongest examples look like X and the weakest like Y".

## The protocol

Do the phases in order. Stop at each checkpoint for Mike.

**Phase 1: response atlas (no names, no concepts).**
For every annotation's exit (and every hidden map, as a secondary table), compute the pooled
response on every validation image. Produce:
1. A response profile: per digit, the response distribution, mean, and digit-vs-rest AUC.
   One heatmap: annotations × digits.
2. Exemplar grids: for each part, the top 16 images across all digits, and, for each digit it
   responds to, the top 8 and bottom 8 within that digit.

Use a seeded discovery half of the validation set (5,000 images) for Phases 1-2. Keep the other half
held out for Phase 3.

**Checkpoint 1**: send Mike the heatmap and grids. Write no hypotheses yet. He looks first.

**Phase 2: contrasts, then names.**
For each part, look at the grids (view the images) and write in plain words:
(a) which digits it responds to and ignores;
(b) within each responding digit, what separates the strongest from the weakest examples.
Only then propose a name that covers both (a) and (b). A part may honestly get "two stories"
(it responds to unrelated things) or "no story".

**Checkpoint 2**: Mike reviews the observations and names before any testing, and confirms the
Phase 3 thresholds below.

**Phase 3: test against natural variation on held-out images.**
For each named part, state a prediction in terms of a visible property that varies *within* a digit
(e.g. crossed vs plain 7s, closed vs open 4s, 1s with vs without a base). Then:
1. Label the property on held-out images of the relevant digits **blind to the part's response**
   (look at the images without the activations; write the labels to a file before computing anything).
2. Compute whether the labels separate high from low responders within the digit (within-digit AUC
   and effect size, with a bootstrap interval).
3. Proposed bar for "the feature exists in this part": within-digit AUC ≥ 0.75 on held-out images, in
   at least one digit where the property varies naturally. **Mike confirms or changes this at Checkpoint 2.**

Within-digit evidence carries the weight: any late map correlates with digit identity because the
network is trained to classify digits, so "responds to 2, 4, 5, 7" alone could be a partial class detector.

Image edits (the old probes) are optional, as confirmation only, after the natural-variation test.

**Phase 4: verdict and comparison.**
Per part, one of: *monosemantic* (one contrast explains the response across and within digits),
*polysemantic* (two or more unrelated stories), *no story*. Only now compare with the existing
behaviour-first reading and the 24-concept library: where they agree, where they differ, and where a
top-down label hid a second story (e.g. the earlier "no-stem detector" on another network turned out
to be what horizontal-stroke parts do to 1s).

If a structure is polysemantic because the automated carving put two features together, note which
maps carry which story and propose a different carving. **Do not apply it**: re-decomposition is
Mike's call.

## Deliverables

- Folder `experiments/conv_neat/semantic/` with scripts, `RESULTS.md` (exact regenerate commands, in
  order), the atlas heatmap and exemplar grids, the blind label files, and a per-part table:
  part, responding digits, within-digit contrast, name, held-out within-digit AUC [interval], verdict,
  agreement with the previous reading.
- The new record `mnist10_ws50k_semantic.json` with the semantic readings in the annotate ops
  (previous reading kept as `evidence.superseded`; function and replay unchanged).
- A short chat summary for Mike: how many parts are monosemantic, which features exist (named in the
  data's terms), and what that says about the conv explanation versus the tabular ones.

## Not in scope

Retraining, new runs, other networks, localisation (where in the image), the dense-CNN comparison,
and any thesis prose.
