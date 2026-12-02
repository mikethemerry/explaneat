# Brief: ExConNEAT, which strokes-in-context does each structure detect? (2 Dec 2026)

You are helping Mike understand one evolved convolutional network (ExConNEAT, MNIST 10-class, the ws50k
generation-97 network). This is exploration to understand the model, not a preregistered test. Keep it light
and visual. Read `CLAUDE.md` (Results provenance rule) and `experiments/conv_neat/semantic/README.md` first.

**The training, the network and the decomposition do not change.** Work in a new folder
`experiments/conv_neat/semantic/strokes/`.

## House rules (short)

- **Training images only** (Mike, 2 Dec 2026): the validation split (used by the Phase 3 test) and the test split are
  not read. Use the run's training images (`explaneat.conv.data.mnist_splits(0, classes=tuple(range(10)), n_train=None,
  n_val=10000)["X_train"]`) and split them once, seeded and digit-stratified, into an **explore** set (figures) and
  a disjoint **contrast** set (contrasts); write both row lists to files.
- Everything from committed scripts; seed everything; CPU float64; run each stage twice and check byte-identical output.
- Don't overwrite existing files or records. No thesis prose. Never print "Claude" or Mike's name in figures.
- Draw Mike the pictures first. Don't name a structure before he has looked.

## The idea (Mike)

Handwriting has a real-world grammar: strokes **in context**. Position alone (a 7- or 11-segment display) is too coarse.
Example: the middle stroke of a 5 hangs off the upright above it and is open below; the middle stroke of a 6 is
the top of a closed loop. Same rough place, different stroke. The question is which of these strokes-in-context the
network has detectors for, and whether a structure follows the same stroke across digits (a g-9's curled tail, a
based 1, a 2's base: one "bottom stroke" detector?).

Grammar elements to keep in mind (descriptive, not a list to impose): kind (straight / curved); orientation
(horizontal, vertical, rising, falling); band (top / middle / bottom, left / centre / right); ends (free, joined
from above, joined from below, corner, crossing); loop membership (part of a closed upper or lower loop, or open).
A static image shows attachment, not pen direction.

Leads already in the files (activity = the structure's map; `atlas/profile_annotations.csv`):
- **S6** fires on 2, 3, 5 (open horizontal strokes) and little on 6, 9, 0, 8 (horizontals that are loop tops or
  bottoms). Candidate: open horizontal stroke, not a loop top.
- **S2**: a similar profile.
- **S8.2** fires on 0, 2, 3; quiet on 4, 7, 9, 1; fires more on g-9s (P7) and on based 1s (P1), and on short-tail 4s
  (P5), whose lower strokes sit lower in the image (Mike). Candidate: a stroke in the bottom band.

Start with S6, S2 and S8.2; then do every leaf if it's cheap.

## Visualisations (Checkpoint: show Mike all of these before any naming)

Activity here is the structure's map before pooling (its main exit; for structures that feed the scores through
several maps, also each feeding map). **Colour switch** (Mike): every figure that groups or colours by digit takes
`--colour-by predicted|true` (the network's final classification, or the image's true label), writes to its own
subfolder, and marks misread images in either mode. Produce both.

1. **Top-100 average image, by digit (switch).** For each structure, the 100 explore images with the
   strongest pooled activity: (a) their mean pixel image, with the mean activity map overlaid; (b) the same
   split by digit (switch) into a grid (one small mean image per digit, with the count), so you can see which
   digits the top images are and what they share; (c) one colour composite: each top image's pixels tinted by its
   digit (switch) (fixed 10-colour palette with a legend), averaged. Repeat (a)-(b) for the bottom 100 as a contrast.
2. **Patch galleries (where it fires).** For each structure, the strongest activation *locations* over all
   explore images (not pooled): crop the image patch around each location (window = the map's receptive field
   on the image, computed from the genome; cap it sensibly), 48 patches, labelled with the digit (switch),
   with the activation location marked. Also a version limited to at most 6 patches per digit, so one digit
   can't dominate.
3. **Within-digit top-vs-bottom averages.** For each structure and each digit: mean image of the digit's 30
   strongest and 30 weakest explore images, and their difference, with the mean activity map. This shows
   what *within a digit* turns the structure on.
4. **Activity-map differences for contrasts** (contrast set; see below): mean activity map with minus without,
   on the mean image.

## Context contrasts (contrast set of training images)

Compare the structure's activity *at the relevant location* (mean of the map over a fixed region: say which
region and why), not only the pooled mean:
- the middle stroke of 5s vs the middle stroke of 6s (same band, different context);
- looped vs Z-shaped 2s (Phase 3 P10 definition);
- g-9s vs straight 9s (P7), based vs plain 1s (P1), short- vs long-tail 4s (P5): does S8.2 follow the
  bottom-band stroke in all of them, and at the same location?
- if needed, 6s with an open (unclosed) lower loop vs closed ones.

The Phase 3 labels are on validation images, so they are **not reused**. Label the contrast-set images afresh with
the same definitions (`phase3/preregistration.json`): the automated labeller labels from image-only contact sheets
and writes the labels to a committed file before any activity on those images is computed; Mike spot-checks a
balanced 20 per property, blind, as in Phase 3.

Report effect sizes (AUC with a bootstrap interval is fine) and the location maps. No pass bars.

## Deliverables

- `strokes/` scripts, figures and a short `README.md` with the regenerate commands in order.
- A chat summary for Mike: for each structure, what the pictures show (in the grammar's terms, plainly), which
  contrasts it follows, and where the same stroke drives it across digits. Flag what is a reading of pictures
  versus a measured contrast.

## Not in scope

Retraining, other networks, thesis text, the dense-CNN comparison.
