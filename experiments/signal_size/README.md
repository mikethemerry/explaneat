# Signal size: combined contribution of the always-present linear terms (Experiment 2)

The Experiment 2 signal tick tables (`thesis/ch7/exp2/signal_ticks.py`) give each signal a
"Size": its logit-contribution SD (clipped to the 1st-99th percentiles, `contribution_sd` in
`explaneat/analysis/signal_presence.py`, the same quantity as the tick rule) over the seeds that
carry it. Single signals read the analyses' stored values (`sd_robust` in
`experiments/adult_signals/matrix.csv` and `experiments/churn_signals/matrix.csv`,
`sd_contribution` in `experiments/heart100_audit/linear_core.csv`, `sd` in
`experiments/heart100_audit/family_presence.csv`).

The row "Linear terms present in every seed, same direction" names several terms; its size is the
size of their **combined** contribution: per seed, the per-training-row sum of the contributions
of all the terms in the row, then the clipped SD of that sum. The analyses did not save per-row
contributions, so `combined_linear.py` rebuilds them with each set's own analysis code (imported:
Adult `catalogue.py`, Churn `basis.py` + `catalogue.Proj`, Heart-100 `audit.linear_basis` /
`audit.ols`) and asserts that every single term's clipped SD it recomputes equals the stored value
(to 1e-9; it is exact) in every seed. The group is the terms whose state is "ok" (used, same
direction) in all ten seeds, read from the analysis files.

## Run

```bash
PGOPTIONS='-c default_transaction_read_only=on' DATABASE_URL=postgresql://localhost/explaneat_v4 \
EXPLANEAT_RECORDS_DIR=experiments/10seed/explanations_v4 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 \
uv run python experiments/signal_size/combined_linear.py     # about 30 s; reads the networks (read only)
```

Inputs: the outputs of `experiments/adult_signals/catalogue.py`, `experiments/churn_signals/catalogue.py`
and `experiments/heart100_audit/audit.py` (run those first) and the ten networks of each set
(`explaneat_v4`, read only). Deterministic (least squares, no randomness): two runs, with and
without the cache, give byte-identical output.

## Files

| file | content |
|---|---|
| `combined_linear.csv` | set, network, seed, terms (the always-present linear terms), `sd_robust_combined` (clipped SD of their summed contribution, training rows) |
| `combined_linear.py` | the script |
| `cache/adult/` | Adult forward passes (`adult_signals.catalogue.load_all`, redirected here); delete to re-read |
