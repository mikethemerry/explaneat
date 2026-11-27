/**
 * Model summary: the Chapter 7 Experiment 2 statistics of a genome (Tools drawer tab) and of a
 * set of experiments (modal from the experiment list: this experiment's explained genomes, or
 * one row per experiment of a study such as the ten seeds adult-s0..s9 with a median (IQR) row).
 * Numbers come from GET /api/genomes/{id}/summary and /api/experiments/summary, which reuse the
 * thesis tables' definitions (explaneat/analysis/model_summary.py). Computed on demand, read-only.
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  getExperimentsSummary,
  getGenomeSummary,
  type Agg,
  type ExperimentsSummary,
  type GenomeSummary,
  type SummaryMetrics,
} from "../api/summary";
import { OtherRecordsNotice, RecordSourceLine } from "./RecordIdentity";
import { dec, int, sci } from "./summaryFormat";

type Col = { key: keyof SummaryMetrics; label: string; title: string; fmt: (v: number | null | undefined) => string };

/** The columns of the thesis tables, in their order. */
export const COLUMNS: Col[] = [
  { key: "train_auc", label: "Train AUC", title: "AUC on the experiment's training split (whole split)", fmt: dec(3) },
  { key: "test_auc", label: "Test AUC", title: "AUC on the experiment's test split", fmt: dec(3) },
  { key: "train_c", label: "Train C", title: "Harrell's C on the training split (survival)", fmt: dec(3) },
  { key: "test_c", label: "Test C", title: "Harrell's C on the test split (survival)", fmt: dec(3) },
  { key: "inputs_connected", label: "Inputs used", title: "Inputs with at least one enabled phenotype edge", fmt: int },
  { key: "hidden_nodes", label: "Hidden", title: "Hidden nodes of the phenotype", fmt: int },
  { key: "enabled_connections", label: "Enabled conn.", title: "Enabled phenotype connections", fmt: int },
  { key: "skip_connections", label: "Skip conn.", title: "Enabled edges skipping a layer, direct input→output edges excluded", fmt: int },
  { key: "skippiness", label: "Skippiness", title: "ExplaNEAT.skippines(): mean layers skipped per connection gene", fmt: dec(2) },
  { key: "density", label: "Density", title: "ExplaNEAT.density(): genes over a dense net of the same layer widths", fmt: dec(3) },
  { key: "depth", label: "Depth", title: "Longest input→output path in edges (= layers − 1)", fmt: int },
  { key: "n_parts", label: "Parts", title: "Annotations: leaf + composition", fmt: int },
  { key: "n_first_order", label: "First-order", title: "Direct children of the root annotation", fmt: int },
  { key: "n_splits", label: "Splits", title: "split_node operations", fmt: int },
  { key: "n_identity", label: "Id. nodes", title: "add_identity_node operations", fmt: int },
  { key: "structural_coverage", label: "Cov. struct.", title: "Structural coverage", fmt: dec(2) },
  { key: "compositional_coverage", label: "Cov. comp.", title: "Compositional coverage", fmt: dec(2) },
  { key: "function_preservation_max_abs_err", label: "Function pres. err", title: "max |output(model state) − output(phenotype)| on the training split", fmt: sci },
  { key: "agent_minutes", label: "Agent min", title: "Explaining minutes from the database's timestamped writes (experiments/10seed/explaining_time.py)", fmt: dec(1) },
  { key: "record_minutes", label: "Record min", title: "The record's own start–end minutes (for audit)", fmt: dec(1) },
  { key: "verification_minutes", label: "Verif. min", title: "The record's mike_verification.minutes", fmt: dec(0) },
];

const aggText = (a: Agg | undefined, fmt: Col["fmt"]) =>
  !a ? "—" : `${fmt(a.median)} (${fmt(a.q1)}–${fmt(a.q3)})`;

// ------------------------------------------------------------------ one genome (Tools drawer tab)
export function GenomeSummaryTab({ genomeId }: { genomeId: string }) {
  const [study, setStudy] = useState<string | undefined>(undefined);
  const [data, setData] = useState<GenomeSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = useCallback(() => {
    setLoading(true);
    setError(null);
    getGenomeSummary(genomeId, study)
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false));
  }, [genomeId, study]);
  useEffect(load, [load]);

  if (loading && !data) return <p className="hint">Computing the summary (forward passes on the train and test splits)…</p>;
  if (error) return <p className="error-text">{error}</p>;
  if (!data) return null;
  const m = data.metrics;
  const surv = data.performance?.task_type === "survival";
  const tr = data.performance?.train;
  const te = data.performance?.test;
  const row = (label: string, value: string, title?: string) => (
    <tr key={label}>
      <td title={title}>{label}</td>
      <td className="num">{value}</td>
    </tr>
  );
  const col = (k: keyof SummaryMetrics) => COLUMNS.find((c) => c.key === k)!;
  const v = (k: keyof SummaryMetrics) => col(k).fmt(m[k] as number | null);
  return (
    <div className="model-summary" data-testid="model-summary">
      <p className="hint">
        {data.experiment.name} · genome {data.genome.neat_key} (generation {data.genome.generation}
        {data.genome.fitness != null ? `, fitness ${data.genome.fitness.toFixed(4)}` : ""}). The definitions of the
        Chapter 7 Experiment 2 tables.{" "}
        <button className="op-btn secondary small" onClick={load} disabled={loading}>{loading ? "Computing…" : "Recompute"}</button>
      </p>
      <div className="tools-grid">
        <div>
          <h5>Performance</h5>
          <table className="tools-table kv">
            <tbody>
              {surv ? (
                <>
                  {row("Train C (Harrell)", dec(3)(tr?.harrell_c), `${tr?.n ?? "—"} rows`)}
                  {row("Test C (Harrell)", dec(3)(te?.harrell_c), `${te?.n ?? "—"} rows`)}
                  {row("Test C (Uno)", dec(3)(te?.uno_c))}
                  {row("Test IBS", dec(3)(te?.ibs))}
                  {row("Test td-AUC (mean)", dec(3)(te?.td_auc_mean))}
                </>
              ) : (
                <>
                  {row("Train AUC", v("train_auc"), `${tr?.n ?? "—"} rows`)}
                  {row("Test AUC", v("test_auc"), `${te?.n ?? "—"} rows`)}
                  {row("Test accuracy (p > 0.5)", dec(3)(te?.accuracy))}
                </>
              )}
              {row("Rows (train / test)", `${tr?.n ?? "—"} / ${te?.n ?? "—"}`)}
            </tbody>
          </table>
        </div>
        <div>
          <h5>Network</h5>
          <table className="tools-table kv">
            <tbody>
              {row("Inputs used", `${int(m.inputs_connected)} / ${int(m.n_inputs)}`, col("inputs_connected").title)}
              {row("Hidden nodes", v("hidden_nodes"))}
              {row("Enabled connections", v("enabled_connections"), col("enabled_connections").title)}
              {row("Skippiness (skip conn.)", `${v("skippiness")} (${v("skip_connections")})`, `${col("skippiness").title}; ${col("skip_connections").title}`)}
              {row("Direct input→output edges", int(m.direct_io_edges))}
              {row("Density", v("density"), col("density").title)}
              {row("Depth (layers)", `${v("depth")} (${int(m.layers)})`, col("depth").title)}
            </tbody>
          </table>
        </div>
        <div>
          <h5>Explanation</h5>
          {data.explanation.n_operations === 0 ? (
            <p className="hint">Not explained (no operations).</p>
          ) : (
            <table className="tools-table kv">
              <tbody>
                {row("Parts (leaf + comp.)", `${int(m.n_parts)} (${int(m.n_leaf)} + ${int(m.n_composition)})`)}
                {row("First-order parts", v("n_first_order"), `${col("n_first_order").title}${data.explanation.root ? `: ${data.explanation.root}` : ""}`)}
                {row("Splits", v("n_splits"))}
                {row("Identity nodes", v("n_identity"))}
                {row("Coverage struct. / comp.", `${v("structural_coverage")} / ${v("compositional_coverage")}`)}
                {row("Hierarchy complete", data.checks ? (data.checks.hierarchy_complete ? "yes" : "no") : "—")}
                {row("Function preservation error", v("function_preservation_max_abs_err"), col("function_preservation_max_abs_err").title)}
              </tbody>
            </table>
          )}
        </div>
        <div>
          <h5>Time and record</h5>
          <table className="tools-table kv">
            <tbody>
              {row("Agent explaining min", v("agent_minutes"), col("agent_minutes").title)}
              {row("Record's own min", v("record_minutes"), col("record_minutes").title)}
              {row("Verification min (author)", v("verification_minutes"), col("verification_minutes").title)}
              {row("Record", m.record_label || "none")}
            </tbody>
          </table>
          {data.record && <RecordSourceLine source={data.record} />}
          {data.other_records.length > 0 && (
            <>
              <OtherRecordsNotice others={data.other_records} current={data.record?.label} />
              <label className="hint">
                Minutes from the record set{" "}
                <select value={study || ""} onChange={(e) => setStudy(e.target.value || undefined)}>
                  <option value="">default ({data.record?.study})</option>
                  {[data.record, ...data.other_records].filter(Boolean).map((r) => (
                    <option key={r!.label} value={r!.study}>{r!.study} ({r!.label})</option>
                  ))}
                </select>
              </label>
            </>
          )}
        </div>
      </div>
      {data.notes.length > 0 && (
        <ul className="hint">{data.notes.map((n) => <li key={n}>{n}</li>)}</ul>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ experiments (modal)
/** "adult-s3" -> "adult-s"; "10seed-heart100-s7" -> "10seed-heart100-s"; else the name. */
export const studyFilterOf = (name: string) => {
  const m = name.match(/^(.*-s)\d+$/);
  return m ? m[1] : name;
};

export function ExperimentSummaryModal({
  experiment,
  onClose,
  onOpenGenome,
}: {
  experiment: { id: string; name: string };
  onClose: () => void;
  onOpenGenome: (genomeId: string, experimentId: string, experimentName: string) => void;
}) {
  const sameStudy = studyFilterOf(experiment.name);
  const [mode, setMode] = useState<"experiment" | "study">("experiment");
  const [filter, setFilter] = useState(sameStudy);
  const [study, setStudy] = useState("");
  const [data, setData] = useState<ExperimentsSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = useCallback(
    (m: "experiment" | "study", q: string, st: string) => {
      setLoading(true);
      setError(null);
      const p = m === "experiment" ? { ids: [experiment.id], allGenomes: true, study: st || undefined } : { q, study: st || undefined };
      getExperimentsSummary(p)
        .then(setData)
        .catch((e) => setError(e instanceof Error ? e.message : String(e)))
        .finally(() => setLoading(false));
    },
    [experiment.id],
  );
  useEffect(() => load("experiment", "", ""), [load]);

  // record sets (studies) seen on the genomes, for the "minutes from" choice
  const studies = useMemo(() => {
    const s = new Set<string>();
    data?.experiments.forEach((e) => e.genomes.forEach((g) => g.records.forEach((r) => s.add(r.study))));
    return [...s].sort();
  }, [data]);

  const rows = useMemo(() => {
    if (!data) return [];
    return data.experiments.flatMap((e) =>
      (e.summaries.length ? e.summaries : [null]).map((s) => ({ e, s })),
    );
  }, [data]);
  // columns with at least one value (classification hides the C columns, survival the AUC ones)
  const cols = useMemo(
    () => COLUMNS.filter((c) => rows.some(({ s }) => s?.metrics && s.metrics[c.key] != null)),
    [rows],
  );

  return (
    <div className="wizard-overlay" onClick={onClose}>
      <div className="wizard-content summary-modal" onClick={(e) => e.stopPropagation()} data-testid="experiment-summary">
        <div className="dataset-setup-header">
          <h3>Model summary</h3>
          <span className="hint">{mode === "experiment" ? experiment.name : `experiments matching “${filter}”`}</span>
          <button className="op-btn" onClick={onClose}>Close</button>
        </div>
        <div className="summary-controls">
          <label>
            <input type="radio" checked={mode === "experiment"} onChange={() => { setMode("experiment"); load("experiment", "", study); }} /> This
            experiment (every explained genome)
          </label>
          <label>
            <input type="radio" checked={mode === "study"} onChange={() => { setMode("study"); load("study", filter, study); }} /> Same study:
            experiments whose name contains{" "}
            <input
              type="search"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && (setMode("study"), load("study", filter, study))}
              style={{ width: 200 }}
              aria-label="Study name filter"
            />
          </label>
          {mode === "study" && (
            <button className="op-btn primary small" onClick={() => load("study", filter, study)} disabled={loading}>
              {loading ? "Computing…" : "Compute"}
            </button>
          )}
          {studies.length > 1 && (
            <label className="hint">
              Records from{" "}
              <select
                value={study}
                onChange={(e) => {
                  setStudy(e.target.value);
                  load(mode, filter, e.target.value);
                }}
              >
                <option value="">default record set</option>
                {studies.map((s) => <option key={s} value={s}>{s}</option>)}
              </select>
            </label>
          )}
        </div>
        {loading && <p className="hint">Computing summaries (forward passes, checks; about a second per genome)…</p>}
        {error && <p className="error-text">{error}</p>}
        {data && !loading && (
          <div className="summary-table-wrap">
            <table className="tools-table summary-table">
              <thead>
                <tr>
                  <th>{mode === "study" ? "Experiment" : "Genome"}</th>
                  {cols.map((c) => <th key={c.key} title={c.title}>{c.label}</th>)}
                  <th>Record</th>
                </tr>
              </thead>
              <tbody>
                {rows.map(({ e, s }) => {
                  const g = s ? e.genomes.find((x) => x.genome_id === s.genome_id) : undefined;
                  const primary = s?.genome_id === e.primary_genome_id;
                  return (
                    <tr key={`${e.experiment_id}:${s?.genome_id || "none"}`} className={mode === "experiment" && !primary ? "secondary-row" : ""}>
                      <td>
                        {s && !s.error ? (
                          <button className="link-btn" title={`${e.name}, genome ${s.genome_id}: open in the explorer`} onClick={() => onOpenGenome(s.genome_id, e.experiment_id, e.name)}>
                            {mode === "study" ? (e.seed != null ? `s${e.seed}` : e.name) : s.genome_id.slice(0, 8)}
                          </button>
                        ) : (
                          e.name
                        )}
                        {!e.explained && <span className="hint"> (not explained: best genome)</span>}
                        {mode === "experiment" && g && <span className="hint"> fitness {g.fitness?.toFixed(4) ?? "—"}{primary ? " · primary" : ""}</span>}
                        {s?.error && <span className="error-text"> {s.error}</span>}
                      </td>
                      {cols.map((c) => (
                        <td key={c.key} className="num">
                          {c.key === "inputs_connected" && s?.metrics
                            ? `${int(s.metrics.inputs_connected)}/${int(s.metrics.n_inputs)}`
                            : c.fmt((s?.metrics?.[c.key] as number | null) ?? null)}
                        </td>
                      ))}
                      <td>
                        {s?.record ? (
                          <span title={s.record.location}>
                            {s.record.label}
                            {s.other_records.length > 0 && <span className="check-pill warn" title={`Also: ${s.other_records.map((o) => o.label).join(", ")}`}> +{s.other_records.length}</span>}
                          </span>
                        ) : (
                          <span className="hint">—</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
              {mode === "study" && data.n > 1 && (
                <tfoot>
                  <tr>
                    <th>Median (IQR), n = {data.n}</th>
                    {cols.map((c) => <td key={c.key} className="num">{aggText(data.aggregate[c.key], c.fmt)}</td>)}
                    <td />
                  </tr>
                </tfoot>
              )}
            </table>
            <p className="hint">
              One row per {mode === "study" ? "experiment (its explained genome with a record, else the fittest explained genome)" : "explained genome"}.
              Quartiles are numpy's linear interpolation, as the thesis tables. Hover a column for its definition.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
