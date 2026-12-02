# Brief: writing up Chapter 7, Experiment 4 (ExConNEAT), short version (2 Dec 2026)

You are helping Mike (PhD candidate; he owns the work and writes the thesis) write up Experiment 4: explaining one
evolved convolutional network (ExConNEAT) on MNIST. The work is finished; this is writing, not analysis. Keep it
simple and short.

Repository: `/Users/mike/dev/explaneat`. Start from **`experiments/conv_neat/semantic/WRITEUP.md`** (the plain summary
of everything done, with every number tagged with its source file). Read `CLAUDE.md` (Results provenance rule) too.

## The shape Mike wants

1. **Methods**
   - how the network was trained (briefly);
   - a short list of the visualisation techniques, one or two sentences each: response atlas; strongest and weakest
     images with what fires it and where it fires; patch galleries; within-digit comparisons (raw and with the ink
     taken out); signal cards; composed kernels; optimised ("most activated") images; flips and stroke edits; drawn
     probes;
   - the labelling, briefly: properties seen in the pictures were written down with a predicted direction, held-out
     images were labelled with or without them without seeing the network, by two labellers, and checked with a
     within-digit AUC. **No pre-registration framing**: describe what was done in plain words, no more.
2. **Results**: "we were able to explain four leaves reasonably well" (S2, S5, S6, S8.2), with the short evidence for
   each, the coverage (about 42% of the vote) and what stayed unexplained.
3. **Discussion as a small case study**: S5 ("a horizontal bar with nothing above it"), told as a story with its
   images (listed in WRITEUP.md section 5). The other three leaves' images go to the appendix (section 6).
4. A few honest limits (WRITEUP.md section 7). Then stop.

## Rules

- **Mike writes the prose.** You draft for him to rewrite. Draft text that goes into LaTeX is wrapped in the Thesis
  Draft review markers (`thesis-draft-markers` skill if you have it, otherwise ask Mike). Edit thesis files only
  when he asks.
- **Numbers only from the files** named in WRITEUP.md; never from memory. With each draft, hand over a short
  ledger: number → file → field.
- **No names in thesis text**: never "Claude" or Mike's name. Ask Mike how to describe the two labellers (suggested:
  "an automated labeller (a language model labelling images only)" and "the author").
- **Captions: title and keys only**; method and results go in the body.
- **Figures**: use the existing generated PNGs (paths in WRITEUP.md). Don't make new figures by hand; if one needs
  changing, say which script makes it.
- The LeNet comparison is to be checked by Mike against LeCun et al. (1998) before it is cited.
- Plain, precise wording; short.

## First step

Propose a one-page outline (headings and one line each, and which images go where). Wait for Mike's go, then draft
Methods, Results and the S5 case study in that order.

## Out of scope

New analysis, new figures, code changes, the dense-CNN comparison.
