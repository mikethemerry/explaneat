# Strokes in context (exploration)

Brief: `thesis/notes/briefs/2026-12-02-exconneat-stroke-detectors.md`. Exploration of what each structure of the
ws50k network responds to and where, to support naming. Not a test. **Training images only** (the validation split,
used by the Phase 3 test, and the test split are not read). Network, decomposition and records unchanged.

```bash
uv run python experiments/conv_neat/semantic/strokes/strokes.py split                        # explore / contrast sets (10,000 each)
uv run python experiments/conv_neat/semantic/strokes/strokes.py compute                      # explore/<structure>.json
uv run python experiments/conv_neat/semantic/strokes/strokes.py figures --colour-by predicted
uv run python experiments/conv_neat/semantic/strokes/strokes.py figures --colour-by true
```

Per structure (main exit; all 14 leaves), in `figures/<predicted|true>/`:
1. `_1_top_bottom`: for the 100 explore images with the strongest and the weakest pooled response, **what** fires it
   (mean images, overall and per digit, with "Ns: k of 100" counts and misreads) and **where** it fires (mean activity
   maps on the same rows, one colour scale for the whole figure), plus a composite tinted by digit and each image's
   strongest point coloured by digit.
2. `_2_patches_all` / `_capped`: image patches around the strongest firing point of the 48 strongest images (at most
   6 per digit in the capped version). The window is the map's receptive field (support of the mean gradient of its
   most active unit, capped at 20 px); `+` marks the firing point.
3. `_3_within_digit` / `_3b_within_digit_equal_ink`: per digit (true label), the 30 strongest and 30 weakest images,
   raw or ranked by the response beyond what the ink predicts; ink and activity differences.

The contrast set is not used yet (contrasts follow after Mike has looked at the pictures). All stages run twice;
byte-identical.

## The feature on its own (independent of the data)

```bash
uv run python experiments/conv_neat/semantic/strokes/featviz.py compute   # featviz/<structure>.json (~1 min)
uv run python experiments/conv_neat/semantic/strokes/featviz.py figures   # figures/featviz/<structure>_4_feature.png
```

For one unit per structure (the most variable interior unit of its main-exit map):
* **Composed kernel** (the "beta coefficients"): the gradient of the unit with respect to the input pixels, (a) with
  every ReLU treated as open (the pure linear composition of all kernels along all paths; input-independent), (b) at
  the mean explore image, (c) averaged over the 200 explore images where the unit fires most (the kernel in use), plus
  a zoomed view of (c). Red = ink there raises the unit, blue = lowers it.
* **Optimised inputs**: smooth images (drawn at 14x14, upsampled, blurred) optimised from seeded noise to make the unit
  (4 seeds), and the whole map, as high as possible, with the amount of ink fixed at that of the images the unit fires
  on (so the optimiser chooses where the ink goes); a leaky ReLU in the first half of the steps lets units that start
  off get a gradient. Minimising is left out: it is trivially solved by putting the ink out of the unit's view.

Run twice; byte-identical.

## Probes of Mike's stroke readings (2 Dec 2026)

```bash
uv run python experiments/conv_neat/semantic/strokes/probes.py compute   # probes/probes.json
uv run python experiments/conv_neat/semantic/strokes/probes.py figures   # figures/probes/*.png
```

Drawn strokes (anti-aliased, averaged over 25 placements) and edited real explore 1s, on the pooled main-exit
response: S6 bars alone vs joined on the left (E) vs on the right; S2 diagonal vs horizontal at widths 1-4 px; S8.2
bowl vs flat bar in the bottom band; S5 on 1s with a drawn base, at their place and moved up 8 px, and on a lone bar
at three heights, a T and a bar with a stem rising above it. "Where": each structure's map on a blank image and how
well a 4-px shift of the image shifts its map. Exploration with drawn stimuli, not a preregistered test. Run twice;
byte-identical.
