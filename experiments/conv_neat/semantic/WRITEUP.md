# ExConNEAT on MNIST: what we did and what we found (working write-up, 2 Dec 2026)

A plain summary of the Chapter 7 Experiment 4 work on explaining one evolved convolutional network, for drafting.
Every number names the file it comes from (paths under `experiments/conv_neat/` unless stated). Readings of
features are Mike's, from the pictures and probes; "working names" are drafts.

## 1. The network and how it was trained

* ExConNEAT: NEAT-style evolution of a convolutional graph (feature maps at three resolutions, 28x28, 14x14 and 7x7;
  kernels of size 1, 3 or 5 on the edges; global average pooling into a 10-way linear head), with every candidate
  trained by backpropagation (config: `results/mnist10_ws50k_halving/config.json`; method: `RESULTS.md`).
* The network explained here is a warm-start continuation of a 10k-image run, trained on all 50,000 training images
  with successive halving of the training budget (labelled in `RESULTS.md` as a warm-start continuation, not a clean
  run). Selected at generation 97 of 106 by validation accuracy (stop: 720-minute wall budget;
  `results/mnist10_ws50k_halving/results.json`).
* Size and accuracy (`results/mnist10_ws50k_halving/results.json`, `selected`): 38 hidden maps, 93 enabled kernel
  edges, 1,283 parameters; validation 0.9765, **test 0.9761** (read once, at selection; never used in the
  explanation). For context, this sits with the classic non-convolutional baselines and below LeNet-1 (to verify
  against LeCun et al. 1998 before citing).

## 2. Decomposition (unchanged from the earlier work)

* The automated decomposition split the network into 8 structures, 14 leaves, 17 annotations, all collapsible; the
  decomposed model computes the same function (max |logit difference| 1.4e-14) (`explanations/mnist10_ws50k.json`,
  `summary`; `decomposition/RESULTS.md`).
* **The readout is exact and almost linear.** Each digit score is an exact sum of one term per structure (split
  error 2.5e-14). A logistic regression on how much each of the 16 score-feeding maps fires, averaged over the image,
  reaches 0.973 against the network's 0.978 on the same images (`semantic/readout/readout.json`, `check`). So a
  digit is decided by a signed vote over how strongly each feature fires: some must fire, some must stay quiet
  ("digit signatures", `semantic/readout/signature_cards.png`).

## 3. Methods: the techniques used to read a feature

Images: validation images (a seeded half to look at, the other half for tests) for the first round; the run's
training images only for the stroke work (an explore set and a separate contrast set). The test split was never read.

**Looking (what fires it, where it fires)**
1. *Response atlas*: each structure's response per digit (`semantic/atlas/heatmap_annotations.png`).
2. *Strongest and weakest images*, with **what** fires it (mean images, overall and per digit, with counts) and
   **where** it fires (mean activity maps on the same rows), coloured by the predicted or the true digit, misreads
   marked (`semantic/strokes/figures/{predicted,true}/<S>_1_top_bottom.png`).
3. *Patch galleries*: the image around each strongest firing point (`..._2_patches_*.png`).
4. *Within a digit*: the strongest against the weakest images of the same digit, raw and with the amount of ink
   taken out (ranked by response beyond what the ink predicts), because heavy strokes raise almost every feature
   (`..._3_within_digit*.png`).
5. *Signal cards*: for each strong cell of the digit signatures, how the vote works on that digit's images, with
   the images where it helps most and least (`semantic/signals/cards*/`).

**The feature on its own, independent of the data**
6. *Composed kernel* ("beta coefficients"): the network's weights combined along every path from the image to one
   unit; red = ink there raises it, blue = lowers it; shown with every ReLU open, at an average digit, and averaged
   over the images it fires on (`semantic/strokes/figures/featviz/<S>_4_feature.png`).
7. *Optimised images* ("most activated"): smooth images optimised from noise to make the unit fire as much as
   possible, with the amount of ink fixed (same files).

**Testing**
8. *Within-digit properties*: properties seen in the cards (e.g. 4s with a closed top) were written down with a
   predicted direction, then held-out images were labelled with or without the property **without seeing the
   network**, by two labellers (an automated labeller on all of them, Mike on a balanced 20 per property), and the
   prediction checked as a within-digit AUC (pass at 0.75). Labeller agreement (Cohen's kappa) flags properties too
   vague to decide (`semantic/phase3/`).
9. *Flips*: the smallest change to one feature, toward another digit's typical level, that changes the read
   (`semantic/cases/flips_matrix.png`), and stroke edits to real images with a control edit, checking which feature
   carries the change by putting it back (`semantic/cases/edit_*.png`).
10. *Drawn probes*: simple drawn strokes (bars, joins, diagonals of several widths, bowls, stems) to test a reading
    directly (`semantic/strokes/figures/probes/`).

## 4. Results: four leaves explained reasonably well

Coverage first: the four structures below carry about 42% of the evidence in the digit signatures (S5 20%, S8.2 11%,
S6 7%, S2 4%; `semantic/verdicts.json`, `share_of_vote`). S4 (19%) and S8.3, S7, S1.4 remain unexplained.

| Leaf | Mike's reading | Main evidence |
|---|---|---|
| **S5** | a horizontal bar with nothing above it, strongest high on the left: the tops of 2s and 3s, a 7's bar | blind test held in 3 digits; causal edit; probes; kernel |
| **S2** | a horizontal stroke without a vertical line through it; thick diagonals fire through their smudgy core | blind test on 1s; probes; kernel |
| **S6** | horizontal bars with free ends; a joining upright lowers it | blind test on 1s; probes (revised reading) |
| **S8.2** | a curved lower stroke (a cup), not the bottom of a vertical stroke | blind test in 3 digits; probes; kernel |

Numbers (`semantic/phase3/results.csv`: AUC [95% interval], AUC on Mike's labels, kappa):
* S5: 4s with a closed top lose S5 evidence, 0.809 [0.720, 0.888], 0.896, kappa 0.886; 6s whose top curls over, 0.762
  [0.654, 0.856], 0.830, kappa 0.800; 7s with a hook at the left of the bar, 0.754 [0.638, 0.850], 0.750, kappa 0.550.
  Not supported: Z-shaped vs looped 2s, 0.526 (labels agreed perfectly, so a real negative).
* S2: 1s with a base or serif, 0.963 [0.937, 0.983], 0.929, kappa 0.900.
* S6: 1s with a base or serif, 0.925 [0.859, 0.976], 0.879, kappa 0.900.
* S8.2: 9s whose tail curls left, 0.961 [0.889, 0.997], 1.000, kappa 1.000; 1s with a base, 0.880 [0.815, 0.938],
  0.788; 4s with a short tail, 0.826 [0.765, 0.886], 0.781, kappa 0.400 (moderate agreement). Not supported: hooked 7s,
  0.508.

Probes (`semantic/strokes/probes/probes.json`, drawn strokes, mean over 25 placements):
* S5: lone bar at the top 2.13, middle 1.64, bottom 1.37; top bar with a stem hanging below 1.43; a bar with a stem
  rising above it 0.63, the same as a blank image (0.68). On 300 real 1s, a drawn base barely moves S5 (0.71 to 0.73)
  and moving the based 1 up by 8 px does not help (0.74): the stem standing on the base vetoes it, not position.
* S2: a diagonal fires more as it thickens (0.03 at 1 px to 0.12 at 4 px) but less than a horizontal (0.12 to 0.31).
  The "vertical line through it" reading comes from the kernel (blue above the red core) and is not yet tested
  directly; on real 1s a drawn base raises S2 (0.07 to 0.19).
* S6: three bars 1.31; joined by an upright on the right 1.02, on the left (an E) 0.90: joins lower it on either side
  (the side-specific reading was not supported).
* S8.2: a bowl in the bottom band 0.36 against a flat bar 0.21; a flat base on real 1s still raises it (0.08 to 0.36),
  so the main reason 7s, 4s and 1s do not fire it is that they have no stroke along the bottom. Adding a stem above
  did not lower it (bowl 0.36 to 0.37, flat bar 0.21 to 0.27), so the "riser limits it" reading from the kernel is
  not supported by this probe.

Where a feature fires: a convolution applies the same filter everywhere, but biases with zero padding on coarse maps
give some structures a built-in pattern on a blank image (strongest for S4 and S5), and a 4-px shift of the image
shifts the maps of S5, S6 and S7 less faithfully (correlation 0.89, 0.81, 0.79) than those of S2 or S8.2 (0.999,
0.967) (`semantic/strokes/probes/probes.json`, `where`).

Wider results: 97% of correctly read held-out images change their read if one feature moves toward another digit's
typical level, and the hinges are the classic confusions: S5 decides 4 vs 9 and 7, 6 vs 0; S4 decides 3 vs 5
(`semantic/cases/flips_summary.json`).

## 5. Case study: S5, "a bar with nothing above it"

The strongest single example of the method; suggested images:
* what and where: `semantic/strokes/figures/predicted/S5_1_top_bottom.png` (the strongest 100 are 2s and 3s, firing
  along the top bar; the weakest are 4s and 6s);
* the feature on its own: `semantic/strokes/figures/featviz/S5_4_feature.png` (kernel: ink here, nothing just above;
  the optimised image draws a top stroke);
* tested on new handwriting: `semantic/cases/galleries/P4_S5.png` (4s with and without a closed top, where the claim
  works and where it breaks);
* causal: `semantic/cases/edit_close_top_4.png`: a bar closing the top of 416 open-top 4s turns 99% of them into a
  9 (220) or a 7 (168); the same bar along the bottom turns 3%; S5 carries all of the change and putting it back
  undoes 98% of the flips (`semantic/cases/edits.json`);
* why not 1s: `semantic/strokes/figures/probes/S5_drawn.png` and `S5_ones_moved_up.png` (the stem veto).

Story: S5 votes for 2, 3 and 7 when it fires and for 4 and 6 when quiet; a 4 or 6 whose top closes or curls over wakes
it and drifts toward 9 or 0; a stem standing on a bar silences it, which is why 1s with a base do not fire it.

## 6. Appendix material (the other three leaves)

For S2, S6 and S8.2: `semantic/strokes/figures/predicted/<S>_1_top_bottom.png`,
`semantic/strokes/figures/featviz/<S>_4_feature.png`, `semantic/strokes/figures/probes/<S>_drawn.png`, and the
galleries `semantic/cases/galleries/P1_S2.png`, `P1_S6.png`, `P1_S8.2.png`, `P7_S8.2.png`, `P5_S8.2.png`.

## 7. Limits (for the discussion)

* One network from one (warm-start) run; generality is not shown.
* Four of 14 leaves explained, about 42% of the vote; S4 (19%) has no reading.
* Readings are tested within one to three digits each and with drawn probes, not as names across all ten digits.
* Some readings are partly revised by their probes (S6 sidedness, the S8.2 riser).
* Structural explainability transfers from ExplaNEAT unchanged (decomposition, collapse, exact readout); grounding the
  meaning on pixels is the new, labour-intensive step: it needed images, pictures and labelling, where the tabular
  studies had named inputs.

## Where everything is

`semantic/README.md` (every stage and command), `semantic/RESULTS.md` (per-structure table), `semantic/strokes/README.md`
(the stroke pictures and probes), `explanations/mnist10_ws50k_semantic.json` (the record with the readings).
