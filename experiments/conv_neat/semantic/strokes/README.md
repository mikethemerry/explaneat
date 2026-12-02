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
1. `_1_top_bottom`: mean image and mean activity of the 100 explore images with the strongest and the weakest pooled
   response; the same split by digit (with misreads counted); a composite tinted by digit.
2. `_2_patches_all` / `_capped`: image patches around the strongest firing point of the 48 strongest images (at most
   6 per digit in the capped version). The window is the map's receptive field (support of the mean gradient of its
   most active unit, capped at 20 px); `+` marks the firing point.
3. `_3_within_digit` / `_3b_within_digit_equal_ink`: per digit (true label), the 30 strongest and 30 weakest images,
   raw or ranked by the response beyond what the ink predicts; ink and activity differences.

The contrast set is not used yet (contrasts follow after Mike has looked at the pictures). All stages run twice;
byte-identical.
