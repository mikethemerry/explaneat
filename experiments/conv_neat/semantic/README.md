# Bottom-up semantic reading of the MNIST 10-class ExConNEAT network (ws50k, generation 97)

Brief: `thesis/notes/briefs/2026-11-29-exconneat-semantic-features.md`. The training, the network and the
decomposition (`experiments/conv_neat/explanations/mnist10_ws50k.json`) are unchanged; only the reading
changes. Validation images only (the run's 10,000, `mnist_splits(seed=0, n_val=10000)`); the test split is
never read. CPU, float64.

The validation set is split once, digit-stratified and seeded (`SPLIT_SEED = 0`), into a **discovery** half
(5,000 images, Phases 1-2) and a **held-out** half (5,000, Phase 3). The rows of each half (into the
70,000-image MNIST array) are in `atlas/split_discovery.txt` and `atlas/split_heldout.txt`.

## Phase 1: response atlas (no names, no concepts)

A part's response to an image is the spatial mean of its map. Parts: each annotation's main exit (the 14
leaves; the compositions S1 and S8 have a child's main exit, S1.3's and S8.3's, so they get no grid of their
own; the root's exits are the class scores), and, as a secondary table, all 38 hidden maps of the genome.

```bash
uv run python experiments/conv_neat/semantic/atlas.py compute   # ~5 s: splits, responses, profile
uv run python experiments/conv_neat/semantic/atlas.py figures   # ~20 s: heatmaps, distributions, grids
```

| File | What |
|---|---|
| `atlas/responses_discovery.csv.gz` | every part's pooled response on every discovery image (row, digit, one column per part) |
| `atlas/profile.json`, `profile_annotations.csv`, `profile_hidden_maps.csv` | per part and digit: n, mean, SD, mean in SDs of the part, quantiles, share of zero responses, digit-vs-rest AUC |
| `atlas/heatmap_annotations.png`, `heatmap_hidden_maps.png` | parts x digits: digit-vs-rest AUC, and the digit mean in SDs of the part |
| `atlas/distributions_annotations.png` | per-digit box plots of each annotation's response |
| `atlas/grids/<part>.png` | the 16 strongest images over all digits, then per digit (ordered by AUC) the 8 strongest and 8 weakest within the digit; a star marks digits with AUC at least 0.6 (a display flag only) |

Both stages were run twice and their outputs are byte-identical.

Note for the grids: S3 (map 320) is zero on 96 % of discovery images, so its weakest-8 columns are ties
(shown in row order).

## The readout: digit signatures

The ten score maps are identity-activated sums of convolutions, averaged over the image and passed through a
10x10 linear head, so each digit's score is an exact sum of one term per map that feeds the scores (16 maps:
the image and 15 hidden maps, owned by 10 leaves). `readout.py` reads those terms off the network (no
fitting) and writes, per digit, the evidence each feeding map and each structure gives for that digit on
the digit's own discovery images, relative to the average image (terms centred across digits, since softmax
ignores a shared shift). Each structure's evidence is split into **presence** (from its maps that fire more
than usual on that digit) and **absence** (from those that fire less).

It also checks the simpler claim that the scores are linear in *how much each map fires* (the plain spatial
mean): the weights from kernel sums x head, and a logistic regression on the 16 pooled maps.

```bash
uv run python experiments/conv_neat/semantic/readout.py compute   # ~5 s
uv run python experiments/conv_neat/semantic/readout.py figures
```

| File | What |
|---|---|
| `readout/readout.json` | the checks (exact split error; R², argmax agreement and accuracy of the kernel-sum approximation; 5-fold LR accuracy on the pooled maps; the network's accuracy), weights, signatures |
| `readout/signatures_structures*.csv`, `signatures_maps.csv` | digit x structure (total, presence, absence) and digit x feeding map evidence, logit units |
| `readout/weights_per_sd_maps.csv` | centred weight per SD of each feeding map's mean (the approximation) |
| `readout/signature_cards.png`, `signatures_structures.png`, `signatures_maps.png` | the figures |

Both stages were run twice and their outputs are byte-identical.

## Signal cards: each signature cell on the images

A signal is one structure's term in one digit's score. `signals.py` gives every cell of the signatures with
|evidence| at least 1.5 logits (a design choice; 36 cells) a card: how the signal votes for that digit on
each digit's images (who else gets the same vote); that digit's discovery images with the most and the least
per-image evidence from the signal (exact terms; images the network gets wrong are framed, with the predicted
digit); and, as a viewing aid, the mean of the map that carries most of the signal on that digit, on all
images, and the difference.

```bash
uv run python experiments/conv_neat/semantic/signals.py compute   # needs readout/readout.json
uv run python experiments/conv_neat/semantic/signals.py figures
```

Files: `signals/signals.json` (cells, votes, image rows, mean maps), `signals/own_digit_evidence.csv.gz`
(every discovery image's per-structure evidence for its own digit), `signals/cards/d<digit>_<structure>.png`,
`signals/cards.json` (index). `signals/cards_ink/` holds the same cells with the ink taken out: the digit's
images ranked by evidence beyond what their ink predicts (residual of a straight-line fit of evidence on ink,
ink = sum of pixel values, within the digit), with the within-digit Spearman r of evidence with ink in the
title (`ink_spearman` in `signals.json`). Both stages were run twice and their outputs are byte-identical.

## Phase 3: held-out test of the Checkpoint 2 properties

Preregistered in `phase3/preregistration.json` (12 properties, predictions, pass bar within-digit AUC >= 0.75,
at least 15 'with' and 15 'without'), with amendment A1 (extension of the 7 rare properties to every held-out
image of the digit; stratified second-labeller subset), made before any held-out response was computed. The
git history records the order: preregistration and sample, Claude's labels, A1, extension labels, the
second labeller's images, Mike's labels, then the first run of `test`.

```bash
uv run python experiments/conv_neat/semantic/phase3.py sample    # 150 held-out images per digit
uv run python experiments/conv_neat/semantic/phase3.py sheets    # contact sheets (images only)
uv run python experiments/conv_neat/semantic/phase3.py extend    # A1 extension and its sheets
uv run python experiments/conv_neat/semantic/phase3.py subset    # second labeller's 20 per property
uv run python experiments/conv_neat/semantic/phase3.py test      # results.json, results.csv
```

Labels are inputs, not results: `phase3/labels_claude.json`, `labels_claude_ext.json` (Claude, from the
sheets), `labels_mike.json` (Mike, from the blind labelling page; exported unchanged). `results.csv` per
prediction: n with / without, AUC (oriented so the prediction is > 0.5) with a bootstrap 95% interval, the
verdict, the AUC on Mike's labels, the main-exit response AUC, the ink AUC (with vs without), Cohen's kappa
between the labellers on the 20, and a **post-hoc** (not preregistered) AUC on the evidence beyond what the
ink predicts. `test` was run twice; the output is byte-identical.

## Explainer pictures

`uv run python experiments/conv_neat/semantic/explainer.py` draws the pictures of the plain-language explainer
from committed files: `explainer/P<k>.png` (8 held-out 'with' over 8 'without' images per tested property,
Claude's labels, seeded) and `explainer/top_<structure>.png` (the 10 discovery images with the strongest
main-exit response). Run twice; byte-identical.

## Cases: positive and negative galleries, flips, stroke edits

```bash
uv run python experiments/conv_neat/semantic/cases.py galleries   # cases/galleries.json
uv run python experiments/conv_neat/semantic/cases.py flips       # cases/flips.csv, flips_summary.json
uv run python experiments/conv_neat/semantic/cases.py edits       # cases/edits.json
uv run python experiments/conv_neat/semantic/cases.py figures     # galleries/*.png, flips_matrix.png, edit_*.png
```

* **Galleries**: per prediction that held, four rows of held-out images: with / without the property, where the
  structure's evidence agrees most and least with the prediction.
* **Feature-space flips**: for each correctly read held-out image, the smallest move of one structure's exact terms
  toward their average on another digit's images (fraction t of the way) that changes the read.
* **Stroke edits**: a bar closing the top of open-top 4s (control: the same bar along the bottom) and a 10-px base
  under plain 1s (control: the same stroke upright through the middle); flip rates, the margin change split exactly
  over the structures, and how many flips putting back the main structure's terms undoes.

All stages run twice; byte-identical.
