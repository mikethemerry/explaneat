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
