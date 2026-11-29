# International-plan graft: plan and results

> **Exploratory, just for us; not for the thesis** (Mike, 28 Nov 2026). Plan written and
> committed before any test evaluation. Results are appended below.

## Question

Can an explained churn network approach EBM (test AUC 0.926, `experiments/benchmarks/benchmarks.csv`)
once it is given the one strong signal that none of the ten networks has? The churn signal
catalogue found it (`experiments/churn_signals/CATALOGUE.md`): international-plan holders churn
when they make ≤ 2 international calls or use > 13 international minutes.

On train (4,000 rows):
- 69 of 69 plan holders with ≤ 2 international calls churn;
- 66 of 66 with > 13 minutes churn;
- the other 252 plan holders churn at 13%.

These counts were recomputed by the script (`results/intl_rule_train.csv`).

## The part (`intl_graft.py`)

A hand-built leaf of four ReLU units, grafted with `genome_surgery.graft` like any donor part.
It reads only `international plan`, `total intl calls` and `total intl minutes`, and its weights
are written in z-units with the split's scaler.

- **Gate:** g = M·(plan_z − z(plan = 1)), with M set so that g = 0 for plan holders and −100
  otherwise.
- **Calls step**, rising from 0 at 3 calls to 1 at 2 calls:
  - `calls_a` = relu((3 − calls) + g);
  - `calls_b` = relu((3 − calls) − 1 + g);
  - a − b = clamp(3 − calls, 0, 1).
- **Minutes step**, rising from 0 at 13.0 minutes to 1 at 13.5 minutes:
  - `mins_a` = relu(2·(minutes − 13) + g);
  - `mins_b` = relu(2·(minutes − 13) − 1 + g).
- **Readout:** the four exits connect to the output with weight 0, and the refit sets them. Each
  unit's readout is free, so the refit can use hinges as well as steps.
- **Thresholds:** 2 calls and 13 minutes are the catalogue's train-only knots (`basis.py`).
  The step widths (1 call, 0.5 minute) are design choices.
- **Check:** before any refit, the part's units must reproduce these formulas on train to 1e-9.

**Control (`nogate`):** the same four units without the plan gate (g = 0), i.e. international-usage
steps for every customer. It tests whether the *interaction* matters, rather than international
usage alone.

## Builds (each refit only)

For every build, the readout refit is the Frankenstein study's: L2 logistic over every
connection into the output plus the bias, C chosen on the validation split
(`experiments/churn/val_split.json`), then fitted on the 4,000 train rows. The builds are:

1. each churn100 seed s0–s9, as base (refit) / + intl / + nogate;
2. the LR backbone (71 direct edges only), as base / + intl / + nogate, and + intl with the state
   direct edges removed;
3. the deduplicated Frankenstein (its 3 kept parts, `results/dedup_steps.csv`), as base / + intl /
   + nogate, and + intl with the state direct edges removed;
4. the standalone Frankenstein (all 21 parts), as base / + intl / + nogate.

"Base (refit)" is the same build refit without the part, so the deltas isolate the part. There
is no fine-tuning: it added nothing in the Frankenstein study.

## Outcomes (test, 1,000 rows)

- Test AUC with a 95% bootstrap CI (10,000 resamples, seed 42).
- Paired deltas:
  - + intl against base, and against + nogate;
  - each against the best-by-train seed and the 10-seed ensemble;
  - over the ten seeds: the median and the sign counts.
- **EBM** (0.926), GB and the catalogue's ridge fit on its signal list (0.922,
  `experiments/churn_signals/cache/meta.json`) are compared unpaired, by AUC and CI only. Their
  test predictions are not stored.
- Size: hidden units and connections.

Runs are deterministic, and the outputs are checked byte-identical over two runs. The database
is only read.

## Results

Plan committed in 63f6df12 before any test evaluation. The script ran twice and its four CSVs
were byte-identical: `results/intl_conditions.csv`, `intl_summary.csv`, `intl_references.csv`
and `intl_rule_train.csv`.

**One bug was fixed after the first run.** The per-seed summary also counted the `standalone`
build (n = 11). After the fix, everything was rerun twice.

### Headline

- **The missing signal is worth about two AUC points on every network.** + intl against the same
  build refit without it:
  - all ten seeds: median +0.023, 10/0, 10/10 CIs above 0;
  - against the ungated control (international usage alone): median +0.019, 10/0, 7/10 CIs above
    0. So the *interaction* is what helps.
  - The seeds go from a median of 0.886 to 0.913; the best is s1 + intl at 0.923.
- **The best explained network is level with EBM, within noise.**
  - The deduplicated Frankenstein + intl, with the state direct edges removed, reaches **0.922
    [0.888, 0.953]**. It has 17 hidden units and 62 connections, against 14 / 59 for the best
    seed.
  - Against the best seed: +0.022 [0.002, 0.042].
  - It equals the catalogue's ridge fit on the signal list (0.922).
  - EBM is 0.926 [0.891, 0.957] and GB 0.925. Both comparisons are unpaired.
- **Not better than EBM, and this split cannot show "better".** The gap of −0.004 is far inside
  the CIs (about ±0.03).
- **Selection caveat.** 0.922 is the best of 28 pre-specified grafted variants *on test*. Selecting on
  validation instead picks s8 + intl (validation AUC 0.942), which scores 0.909 on test. The
  honest summary is "0.91–0.92 for explained networks with this signal, against 0.926 for EBM".

| Build (refit only) | Test AUC [95% CI] | Δ vs same build without intl | Δ vs ungated | Hidden / connections |
|---|---|---|---|---|
| Ten seeds, base (median) | 0.886 | | | |
| Ten seeds + intl (median; range 0.897–0.923) | 0.913 | +0.023, 10/0 (10 CIs > 0) | +0.019, 10/0 (7) | |
| s7 (best seed) + intl | 0.916 [0.879, 0.949] | +0.014 [0.003, 0.025] | | 18 / 71 |
| LR backbone + intl | 0.852 [0.816, 0.884] | +0.033 [0.018, 0.048] | +0.034 | 4 / 83 |
| Dedup (3 parts) + intl | 0.916 [0.882, 0.946] | +0.012 [−0.005, 0.028] | +0.015 | 17 / 113 |
| **Dedup + intl, no state direct edges** | **0.922 [0.888, 0.953]** | +0.019 [0.001, 0.036] | | 17 / 62 |
| Standalone (21 parts) + intl | 0.917 | +0.008 | | 80 / 287 |
| EBM (benchmarks.csv) | 0.926 [0.891, 0.957] | | | |
| GB (benchmarks.csv) | 0.925 [0.890, 0.957] | | | |
| Catalogue ridge on the signal list | 0.922 | | | |

### What it means

- **The networks' gap to EBM on churn was mostly one missed signal.** It is a sharp rule:
  128/128 plan holders with ≤ 2 international calls or > 13 minutes churn on train, against 13%
  for the other plan holders.
- **With that signal added, a 17-unit explained network matches EBM within noise.** Every part is
  either an explained evolved leaf or a four-unit rule with a one-line meaning, and the readout
  is a linear refit.
- **Removing the state direct edges helps the small model**: +0.007 over dedup + intl. That fits
  the catalogue's reading that the per-state offsets overfit.
- **The refit reads the part as a rule.**
  - In s7 + intl, both of the calls and minutes `_a` units get readout weights around +9 to +10,
    and the `_b` units about 0. That is a hinge with a very large slope: any plan holder past
    either threshold is predicted to churn.
  - This is the same as the step, because all such customers churn.
- **Open question.** Why evolution never finds this rule is untested. Its own budget (5 backprop
  epochs per generation, ReLU hinges, 380 plan holders in train) is the obvious suspect.

### Caveats

- **Test size:** 1,000 rows, so the CIs are about ±0.03. EBM is compared by its published AUC
  only, since its test predictions are not stored.
- **The part is hand-built from the catalogue's knowledge,** not found by search. The thresholds
  came from a train-only look at churn rates. This shows what the architecture *can* represent,
  not what PropNEAT finds.
- **The intl-nostate variant was run only on the backbone and dedup builds,** as planned.

### Reproduce

```bash
DATABASE_URL=postgresql://localhost/explaneat_dev PYTHONHASHSEED=0 \
    uv run python experiments/frankenstein/intl_graft.py          # writes results/intl_*.csv (~10 min)
```
