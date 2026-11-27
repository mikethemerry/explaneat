# Paper re-run: the AAAI paper networks and the churn case, explained again with the frozen v4 method

Started 27 Nov 2026 on branch `exp/paper-rerun`. The three networks of the AAAI paper (Adult, Heart, MONK-2)
were explained by hand; the churn case (`experiments/churn_case/`) by an agent on 13 Nov with a post-freeze
checkout and a different prompt. Each is explained once more exactly as Experiment 2's v4 run
(`experiments/10seed/V4_RUN.md`), so every network Chapter 7 presents can have an explanation made the same way.
The first explanations are kept and compared (`COMPARISON.md`), not replaced.

## Method

- **Twin genomes, not cleared rows.** The tools hold one explanation per genome. Instead of deleting the first
  explanations, `clone_genomes.py` copies each genome into a twin in `explaneat_v4` (a new experiment,
  population and genome; same config, dataset, split and genome data; `config_json["clone_of"]` names the
  original). `check.csv` shows each twin has the original's phenotype and split and identical training
  predictions. `explaneat_dev` is never written; nothing in `explaneat_v4` was deleted.
- **Frozen code.** A worktree at tag `methodology-v4-freeze-2026-11-11` (commit `0fcd63a`), the checkout the v4
  run used (here `.claude/worktrees/v4-freeze-paper`).
- **Agents.** One fresh explaining agent per twin with the explaining prompt of
  `experiments/10seed/PROMPTS_V4.md` verbatim (placeholders filled: label, twin genome id, dataset id, scratch
  directory, frozen checkout); training split only, 3-hour box. Then, as in `V4_RUN.md`: `verify_record.py`, the
  plain-language extract, and one drafting agent with the drafting prompt verbatim. At most three agents ran at
  once; every agent ran on `claude-opus-5-5`.
- **Labels.** `adult-paper-v4`, `heart-paper-v4`, `monk2-paper-v4`, `churn-case-v4` (study `paper_rerun`).

The original and twin genome ids, dataset and split of each label are in `clones.csv`.

## Files

| File | What it is | Made by |
|---|---|---|
| `clones.csv`, `check.csv` | twins and the identity check | `clone_genomes.py` (writes to `explaneat_v4`), `--check` (read only) |
| `explanations/<label>.json` | the four records (snapshot; the database's `explanation_records` table is the source of truth) | `verify_record.py` in the frozen checkout, copied here |
| `plain_language/<label>.json` | the claim layers with their drafts | `plain-language extract` and the drafting agents, in the frozen checkout, copied here |
| `explaining_time.csv` | explaining minutes from the database's timestamped writes | `experiments/10seed/explaining_time.py` (read only) |
| `explanations_paper_rerun.csv` | the records in the columns of `explanations_v4.csv` | `experiments/10seed/build_explanations_csv.py` (the same builder; `--labels/--name/--times` added, defaults byte-identical) |
| `compare.json` | both explanations of each network, their checks, part matching | `compare_extract.py` (read only on both databases) |
| `country_excision.csv`, `country_edges.csv` | Adult: removing country in stages (pathway, direct edges, category units, all), train and test | `country_excision.py` (read only on `explaneat_dev`) |
| `summary.csv`, `COMPARISON.md` | the run's summary and the comparison | `make_comparison.py` (files only; `notes.md` holds the reviewer's number-free flags) |

## Regenerate, in order

```bash
# 0. frozen checkout (once)
git worktree add --detach .claude/worktrees/v4-freeze-paper methodology-v4-freeze-2026-11-11
F=$PWD/.claude/worktrees/v4-freeze-paper

# 1. twins (writes explaneat_v4 only; idempotent) and the identity check (read only)
DATABASE_URL=postgresql://localhost/explaneat_v4 uv run python experiments/paper_rerun/clone_genomes.py
DATABASE_URL=postgresql://localhost/explaneat_v4 PGOPTIONS='-c default_transaction_read_only=on' \
  uv run python experiments/paper_rerun/clone_genomes.py --check

# 2. per label (agents): the explaining prompt of PROMPTS_V4.md with <FROZEN_CHECKOUT>=$F, then
DATABASE_URL=postgresql://localhost/explaneat_v4 uv run --directory $F python experiments/10seed/verify_record.py <SCRATCH>/<label>/report.json
mkdir -p $F/experiments/10seed/explanations_v4 && mv $F/experiments/10seed/explanations/<label>.json $F/experiments/10seed/explanations_v4/
DATABASE_URL=postgresql://localhost/explaneat_v4 EXPLANEAT_RECORDS_DIR=$F/experiments/10seed/explanations_v4 \
  uv run --directory $F python -m explaneat plain-language extract --label <label> --dir experiments/10seed/plain_language_v4
#    then the drafting prompt of PROMPTS_V4.md (one agent per label)

# 3. snapshot the records and layers here, and load the records into explaneat_v4
cp $F/experiments/10seed/explanations_v4/*-v4.json experiments/paper_rerun/explanations/
cp $F/experiments/10seed/plain_language_v4/*-v4.json experiments/paper_rerun/plain_language/
DATABASE_URL=postgresql://localhost/explaneat_v4 uv run python -m explaneat records import --from experiments/paper_rerun/explanations

# 4. derived files (read only on the databases), each run twice: byte-identical
export EXPLANEAT_RECORDS_DATABASE_URL=postgresql://localhost/explaneat_v4 PGOPTIONS='-c default_transaction_read_only=on'
DATABASE_URL=postgresql://localhost/explaneat_v4 uv run python experiments/10seed/explaining_time.py \
  --dir ../paper_rerun/explanations --out $PWD/experiments/paper_rerun/explaining_time.csv
DATABASE_URL=postgresql://localhost/explaneat_v4 uv run python experiments/10seed/build_explanations_csv.py \
  --dir ../paper_rerun/explanations --labels adult-paper-v4,heart-paper-v4,monk2-paper-v4,churn-case-v4 \
  --name ../paper_rerun/explanations_paper_rerun.csv --times ../paper_rerun/explaining_time.csv
uv run python experiments/paper_rerun/compare_extract.py
uv run python experiments/paper_rerun/make_comparison.py

# 5. Adult: what removing country of origin costs (original genome, explaneat_dev, read only)
DATABASE_URL=postgresql://localhost/explaneat_dev uv run python experiments/paper_rerun/country_excision.py
```

## Notes

- **Not changed:** anything under `thesis/`, the thesis exports, the first explanations, `explaneat_dev`.
- **Independence:** the explaining prompt is verbatim, so its list of folders not to read does not name
  `experiments/aaai27/`, `thesis/papers/` or `experiments/churn_case/`; its general rule ("Do NOT read earlier
  explanations of any genome") covers them. The frozen checkout predates `experiments/churn_case/`.
- **Tool notes from the agents** (in each record's `tool_bugs`): a leaf may not take another leaf's exit as
  an entry, so serial hand-offs go into compositions; `query_ablate(direct=true)` reports no direct edges once
  an identity node takes them over; `get_input_distribution` provenance not stored on Adult (NaN in the
  correlation matrix); `xn.py --render` has no `allow_numbers`.
- **Not verified by Mike.** The four records and drafts are agent-written and orchestrator-checked; verify
  them at `/review/<label>` (explorer on `explaneat_v4`).
