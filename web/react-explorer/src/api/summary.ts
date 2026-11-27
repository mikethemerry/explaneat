/**
 * Client for the model summary: GET /api/genomes/{id}/summary and
 * GET /api/experiments/summary (explaneat/api/routes/summary.py). Read-only.
 */
import { ToolsApiError } from "./tools";

export type RecordRef = {
  label: string;
  study: string;
  storage: "db" | "file";
  source: string;
  records_dir: string;
  verified: boolean;
  location: string;
};

export type SummaryMetrics = {
  train_auc: number | null;
  test_auc: number | null;
  train_c: number | null;
  test_c: number | null;
  inputs_connected: number | null;
  n_inputs: number | null;
  hidden_nodes: number | null;
  enabled_connections: number | null;
  skip_connections: number | null;
  direct_io_edges: number | null;
  skippiness: number | null;
  density: number | null;
  layers: number | null;
  depth: number | null;
  n_parts: number | null;
  n_leaf: number | null;
  n_composition: number | null;
  n_first_order: number | null;
  n_splits: number | null;
  n_identity: number | null;
  structural_coverage: number | null;
  compositional_coverage: number | null;
  function_preservation_max_abs_err: number | null;
  agent_minutes: number | null;
  record_minutes: number | null;
  verification_minutes: number | null;
  record_label: string | null;
};

export type PerfSplit = {
  n: number;
  auc?: number | null;
  accuracy?: number | null;
  harrell_c?: number | null;
  uno_c?: number | null;
  ibs?: number | null;
  td_auc_mean?: number | null;
};

export type GenomeSummary = {
  genome_id: string;
  experiment: { id: string; name: string; dataset_name: string | null; split_id: string | null };
  genome: { id: string; neat_key: number; fitness: number | null; generation: number };
  performance: { task_type: "classification" | "survival"; train?: PerfSplit; test?: PerfSplit } | null;
  explanation: { root: string | null; n_operations: number; explanation_id: string | null };
  checks: { split: string; n_rows: number; hierarchy_complete: boolean } | null;
  agent_window: { minutes: number; start: string; end: string; n_log_entries: number } | null;
  record: (RecordRef & { record_minutes: number | null; verification_minutes: number | null }) | null;
  other_records: RecordRef[];
  notes: string[];
  metrics: SummaryMetrics;
  error?: string;
};

export type Agg = { median: number; q1: number; q3: number; min: number; max: number; n: number } | null;

export type ExperimentSummaryRow = {
  experiment_id: string;
  name: string;
  dataset_name: string | null;
  seed: number | null;
  best_genome_id: string | null;
  primary_genome_id: string | null;
  explained: boolean;
  genomes: { genome_id: string; fitness: number | null; n_operations: number; records: { label: string; study: string }[] }[];
  summaries: GenomeSummary[];
};

export type ExperimentsSummary = {
  experiments: ExperimentSummaryRow[];
  columns: (keyof SummaryMetrics)[];
  aggregate: Record<string, Agg>;
  n: number;
  study: string | null;
};

async function get<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) {
    let detail = await r.text();
    try {
      const j = JSON.parse(detail);
      if (j && typeof j.detail === "string") detail = j.detail;
    } catch {
      /* not JSON */
    }
    throw new ToolsApiError(r.status, detail);
  }
  return r.json();
}

export const getGenomeSummary = (genomeId: string, study?: string) =>
  get<GenomeSummary>(`/api/genomes/${genomeId}/summary${study ? `?study=${encodeURIComponent(study)}` : ""}`);

export const getExperimentsSummary = (p: { ids?: string[]; q?: string; study?: string; allGenomes?: boolean }) => {
  const s = new URLSearchParams();
  if (p.ids?.length) s.set("ids", p.ids.join(","));
  if (p.q) s.set("q", p.q);
  if (p.study) s.set("study", p.study);
  if (p.allGenomes) s.set("all_genomes", "1");
  return get<ExperimentsSummary>(`/api/experiments/summary?${s.toString()}`);
};
