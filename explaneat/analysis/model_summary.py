"""Model summary: the per-run statistics of the Chapter 7 Experiment 2 tables for one genome.

The definitions are the ones the thesis tables use; this module holds the pure parts so the
explorer (``GET /api/genomes/{id}/summary``) and the experiment scripts share them:

- ``network_structure``: inputs used, hidden nodes, enabled connections, depth (longest path in
  edges) and skip connections of the phenotype, moved verbatim from
  ``experiments/10seed/compute_runs.py`` (``structure``, which now calls it);
- ``library_metrics``: ``ExplaNEAT.density()``, ``.skippines()`` and ``.depth()`` (layers), as
  ``thesis/ch7/exp2/extract_db.py`` (``structure_metrics``) calls them. The tables print
  ``depth = layers - 1``, which equals ``network_structure``'s depth;
- ``stream_writes`` / ``annotation_counts`` / ``explanation_window``: the explaining agent's
  minutes read from the database's timestamped writes, moved from
  ``experiments/10seed/explaining_time.py`` (which now imports them);
- ``explanation_counts``: parts (leaf + composition), first-order parts (direct children of the
  root annotation), splits and identity nodes from the operations stream;
- ``median_iqr`` / ``aggregate``: one study's median (IQR) per column.

Nothing here writes; the database reads take the caller's session.
"""
from __future__ import annotations

import statistics as st
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

# evidence categories written by the explorer API (explaneat/api/schemas.py), not by the agent's tools
API_CATEGORIES = ("analytical_methods", "visualizations", "counterfactuals", "other_evidence")


# --------------------------------------------------------------------------- structure
def _feature_of(name):
    return name.split(":", 1)[0]


def network_structure(genome, config, feature_names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Size and shape of the genome's phenotype (the pre-registered 10-seed definitions):

    - phenotype: ``ExplaNEAT(genome, config).get_phenotype_network()`` (enabled edges on some
      input->output path);
    - connected inputs: input nodes with >=1 enabled phenotype edge; unused = rest;
    - genome genes: node genes (hidden+output) + connection genes incl. disabled;
    - depth(node): longest path (edges) from any input, inputs depth 0; network depth = max
      depth over output nodes;
    - skip connections: enabled phenotype edges with depth(to) > depth(from) + 1, excluding
      direct input->output edges (``direct_io_edges``);
    - fan-in and the structural monosemanticity proxy (features upstream of each hidden node;
      one-hot columns map to their feature via the name before ':').

    ``feature_names`` (data column i <-> input key i) only feeds the proxy; without them each
    input counts as its own feature."""
    from ..core.explaneat import ExplaNEAT
    from ..core.genome_network import NodeType

    ph = ExplaNEAT(genome, config).get_phenotype_network()
    input_keys = [str(k) for k in config.genome_config.input_keys]
    if feature_names is None:
        feature_names = input_keys
    assert len(input_keys) == len(feature_names), "inputs != features"
    # input key i <-> data column i (NeuralNeat input order)
    feat = {k: _feature_of(feature_names[i]) for i, k in enumerate(input_keys)}
    inputs = set(input_keys)
    outputs = {str(k) for k in config.genome_config.output_keys}
    edges = [(c.from_node, c.to_node) for c in ph.connections if c.enabled]
    hidden = [n.id for n in ph.nodes if n.type == NodeType.HIDDEN]
    nodes = {n.id for n in ph.nodes} | inputs

    succ, pred = defaultdict(list), defaultdict(list)
    for a, b in edges:
        succ[a].append(b)
        pred[b].append(a)

    # topological order (Kahn) over nodes touched by edges
    indeg = {n: len(pred[n]) for n in nodes}
    order, queue = [], [n for n in nodes if indeg[n] == 0]
    while queue:
        n = queue.pop()
        order.append(n)
        for m in succ[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                queue.append(m)
    assert len(order) == len(nodes), "phenotype is not a DAG"

    depth = {n: 0 for n in nodes}
    for n in order:
        for m in succ[n]:
            depth[m] = max(depth[m], depth[n] + 1)
    # nodes with no inputs in the phenotype other than inputs should not exist
    for n in hidden:
        assert pred[n], f"hidden node {n} without incoming edge"

    net_depth = max(depth[o] for o in outputs if o in depth)
    direct_io = [(a, b) for a, b in edges if a in inputs and b in outputs]
    skips_all = [(a, b) for a, b in edges if depth[b] > depth[a] + 1]
    skips = [e for e in skips_all if not (e[0] in inputs and e[1] in outputs)]

    fanin = [len(pred[h]) for h in hidden]

    # upstream original features per hidden node
    upstream = {}
    for n in order:
        s = {feat[n]} if n in inputs else set()
        for p in pred[n]:
            s |= upstream[p]
        upstream[n] = s
    nfeat = [len(upstream[h]) for h in hidden]

    connected = {a for a, _ in edges if a in inputs}
    nan = float("nan")
    conn_genes = list(genome.connections.values())
    return {
        "n_inputs": len(inputs),
        "inputs_connected": len(connected),
        "inputs_unused": len(inputs) - len(connected),
        "hidden_nodes": len(hidden),
        "phenotype_connections_enabled": len(edges),
        "genome_node_genes": len(genome.nodes),
        "genome_conn_genes_total": len(conn_genes),
        "genome_conn_genes_enabled": sum(1 for c in conn_genes if c.enabled),
        "genome_genes_total": len(genome.nodes) + len(conn_genes),
        "depth": net_depth,
        "skip_connections": len(skips),
        "direct_io_edges": len(direct_io),
        "skip_connections_incl_direct": len(skips_all),
        "hidden_fanin_mean": float(np.mean(fanin)) if fanin else nan,
        "hidden_fanin_max": int(max(fanin)) if fanin else nan,
        "structproxy_share_hidden_le2_features":
            float(np.mean([k <= 2 for k in nfeat])) if nfeat else nan,
        "structproxy_median_features_per_hidden":
            float(np.median(nfeat)) if nfeat else nan,
    }


def library_metrics(genome, config) -> Dict[str, Any]:
    """``ExplaNEAT.density()`` (genome node + connection genes over a dense layered net of the
    same layer widths), ``ExplaNEAT.skippines()`` (mean layers skipped per connection gene) and
    ``ExplaNEAT.depth()`` (layers of NeuralNeat's longest-path layering), as
    ``thesis/ch7/exp2/extract_db.py`` computes them."""
    from ..core.explaneat import ExplaNEAT

    e = ExplaNEAT(genome, config)
    return {"density": float(e.density()), "skippiness": float(e.skippines()), "layers": int(e.depth())}


# --------------------------------------------------------------------------- explanation counts
def explanation_counts(operations: Sequence[dict]) -> Dict[str, Any]:
    """Parts and refactoring operations of an explanation's stream.

    An ``annotate`` operation with ``child_annotation_ids`` is a composition, any other a leaf
    (as ``annotation_counts``). First-order parts are the direct children of the root
    annotation (the one annotation no other lists as a child; keys as
    ``explanation_tools.hierarchy_check``); ``None`` without a single root."""
    leaf, comp = annotation_counts(operations)
    anns: Dict[str, List[str]] = {}
    for op in operations:
        if op.get("type") != "annotate":
            continue
        p = op.get("params") or {}
        anns[p.get("name") or f"ann_{op.get('seq', 0)}"] = list(p.get("child_annotation_ids") or [])
    child_ids = {c for ch in anns.values() for c in ch}
    roots = [a for a in anns if a not in child_ids]
    oc = Counter(op.get("type") for op in operations)
    return {
        "n_leaf": leaf, "n_composition": comp, "n_parts": leaf + comp,
        "root": roots[0] if len(roots) == 1 else None,
        "n_first_order": len(anns[roots[0]]) if len(roots) == 1 else None,
        "n_splits": oc.get("split_node", 0), "n_identity": oc.get("add_identity_node", 0),
        "n_consolidate": oc.get("consolidate_node", 0), "n_operations": len(operations),
    }


# --------------------------------------------------------------------------- explaining time
def ts(s) -> datetime:
    """An ISO timestamp (or datetime) as an aware UTC datetime; naive values are UTC."""
    d = s if isinstance(s, datetime) else datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def _record_times(rec, out):
    for k in ("timestamp", "amended_at"):
        if rec.get(k):
            out.append(ts(rec[k]))
    for h in rec.get("history") or []:
        if h.get("replaced_at"):
            out.append(ts(h["replaced_at"]))


def stream_writes(operations):
    """(included, n_excluded, n_evidence_records): timestamps of the agent's writes in an operations stream."""
    inc, n_excl, n_rec = [], 0, 0
    for op in operations:
        if op.get("created_at"):
            inc.append(ts(op["created_at"]))
        ev = (op.get("params") or {}).get("evidence")
        if not isinstance(ev, dict):
            continue
        for r in ev.get("records") or []:
            n_rec += 1
            _record_times(r, inc)
            n_excl += bool(r.get("provenance_fixed_at"))
        for d in ev.get("deleted") or []:
            if d.get("deleted_at"):
                inc.append(ts(d["deleted_at"]))
            _record_times(d.get("record") or {}, inc)
        n_excl += sum(len(ev.get(c) or []) for c in API_CATEGORIES)
    return inc, n_excl, n_rec


def annotation_counts(operations):
    """(leaf, composition) annotate operations in the stream."""
    c = Counter("composition" if (o.get("params") or {}).get("child_annotation_ids") else "leaf"
                for o in operations if o.get("type") == "annotate")
    return c["leaf"], c["composition"]


def explanation_window(session, ex) -> Dict[str, Any]:
    """The explaining window of one explanation row (``experiments/10seed/explaining_time.py``):
    minutes = (last of the agent's timestamped writes: operations, evidence records, the
    genome's ``evidence_log`` entries from the explanation's creation on) -
    ``explanations.created_at``. A lower bound on the agent's wall-clock time."""
    from sqlalchemy import select
    from ..db.models import EvidenceLogEntry

    gid = ex.genome_id if isinstance(ex.genome_id, uuid.UUID) else uuid.UUID(str(ex.genome_id))
    ops = list(ex.operations or [])
    start = ts(ex.created_at)
    log = [ts(t) for t in session.execute(select(EvidenceLogEntry.created_at)
                                          .where(EvidenceLogEntry.genome_id == gid)).scalars()]
    inc, n_excl, n_rec = stream_writes(ops)
    inc += [t for t in log if t >= start]
    end = max(inc) if inc else start
    leaf, comp = annotation_counts(ops)
    return {"explanation_id": str(ex.id), "start": start, "end": end,
            "minutes": round((end - start).total_seconds() / 60, 1),
            "n_operations": len(ops), "n_evidence_records": n_rec, "n_log_entries": len(log),
            "n_log_before_start": sum(t < start for t in log), "n_excluded_writes": n_excl,
            "writes": inc, "leaf": leaf, "composition": comp}


def record_minutes(rec: Dict[str, Any]) -> Optional[float]:
    """The record's own start-end minutes (``claude_minutes`` of ``build_explanations_csv.py``)."""
    try:
        return round((ts(rec["end"]) - ts(rec["start"])).total_seconds() / 60, 1)
    except (KeyError, TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- study aggregate
def median_iqr(values: Iterable[Any]) -> Optional[Dict[str, float]]:
    """Median, quartiles (numpy's default linear interpolation), range and n of the finite numbers."""
    v = [float(x) for x in values if isinstance(x, (int, float)) and not isinstance(x, bool)
         and np.isfinite(x)]
    if not v:
        return None
    q1, q3 = np.percentile(v, [25, 75])
    return {"median": float(st.median(v)), "q1": float(q1), "q3": float(q3),
            "min": min(v), "max": max(v), "n": len(v)}


def aggregate(rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> Dict[str, Optional[Dict[str, float]]]:
    """``median_iqr`` of each key over the rows."""
    return {k: median_iqr(r.get(k) for r in rows) for k in keys}
