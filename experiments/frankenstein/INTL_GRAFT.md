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
