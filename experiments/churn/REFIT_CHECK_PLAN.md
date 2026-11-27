# Refit check for D2 (knockout and rescue with algorithmic aliases): Newton refit vs masked backprop

Written 2026-11-28, before any code for this check was run. Requested by Mike.

## Question

D2 (`RESCUE2_REINIT_PLAN.md`, `run_rescue2.py`) refits each graft's readout with `genome_surgery.refit_readout`:
a damped-Newton logistic fit on the training rows. PropNEAT itself fits weights by backprop. Does fitting the
same parameters by masked backprop instead give the same refit, so that D2's no-fine-tune conditions do not depend
on the optimiser?

## Cases

The 35 D2 cases of the committed `rescue2_selection.csv` (`include` true) whose three grafts (alias, sham,
wrong-family) all succeed. The 36th case fails its alias and sham grafts (collision) and is left out, as in D2.
Cases, knockouts, grafts and the Newton refits are rebuilt with D2's own code (`run_rescue2.load_pool`,
`select`, `prepare_grafts` through `run_rescue.refit_graft`); the rebuilt selection is checked against the
committed file (`run_rescue2.check_against_committed`). Each case gives three refits: conditions 4 (alias),
8 (sham) and 9 (wrong-family). The alias refit is the primary comparison; sham and wrong are reported beside it.

## The two refits

- **Newton (as D2):** `run_rescue.refit_graft` -> `refit_readout`: the grafted readout weights, one scale factor
  per grafted identity exit's input->output edges (`scaled_groups`) and the output bias; L2 of 1e-6 on the readout
  parameters (not the bias); damped Newton from the grafted values on the training rows.
- **Masked backprop (this check):** the same parameters, every other weight and bias frozen; the same starting
  values (the grafted genome); binary cross-entropy on the training rows, full batch, no penalty (as fine-tuning);
  Adadelta, learning rate 1.5 (PropNEAT's backprop settings); float64; stop when the train log-loss changes by
  less than 1e-8 between epochs, or at 20,000 epochs.
- **Implementation.** With everything upstream frozen, the output pre-activation is `z = offset + F theta`, with
  `F` the readout sources' activations (`refit_readout`'s own decomposition) and `theta` the trainable parameters,
  so masked backprop through the network is gradient descent on `theta` with `F` fixed. The trained `theta` is
  written into a copy of the genome and the network's output recomputed from the genome
  (`output_preactivation_terms`); the run stops if that differs from `offset + F theta` by more than 1e-9, which
  confirms the reduced form is the network.

## Outcomes (per case and condition)

- train log-loss, unpenalised, backprop minus Newton;
- readout parameters: largest absolute difference over the readout weights and scales, and the output bias
  difference;
- test AUC, backprop minus Newton (the test rows are touched only here, after both refits are fixed);
- epochs and whether the backprop run met the stopping tolerance.

Reported as median and maximum of the absolute differences, per condition and over all 105 refits, in
`REFIT_CHECK.md`; per-case rows in `refit_check.csv`. No thesis exports.

## Determinism

No randomness (full batch, fixed start, Adadelta is deterministic); `torch.set_num_threads(1)`; float64. Run twice;
`refit_check.csv` must be byte-identical. Read-only on the database (`PGOPTIONS` read-only transactions);
nothing is written to it.

## Commands

    PGOPTIONS='-c default_transaction_read_only=on' DATABASE_URL=postgresql://localhost/explaneat_dev \
      uv run python experiments/churn/refit_check.py
