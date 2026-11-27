"""Model summary: the Chapter 7 Experiment 2 statistics of a genome and of a set of experiments.

    GET /api/genomes/{genome_id}/summary[?study=...]
    GET /api/experiments/summary?ids=<id>,<id>... | q=<name filter> [&study=...&all_genomes=1]

Read-only (GETs; nothing is written). The numbers reuse the thesis tables' definitions:

- train / test AUC: ``evidence.compute_performance`` on the experiment's split (whole split, no
  sampling); survival datasets: its survival bundle (Harrell / Uno C, IBS, td-AUC) instead;
- inputs used, hidden nodes, enabled connections, skip connections, depth:
  ``model_summary.network_structure`` (``experiments/10seed/compute_runs.py``'s definitions);
- skippiness, density, layers: ``model_summary.library_metrics`` (``ExplaNEAT``; depth = layers - 1);
- parts, first-order parts, splits, identity nodes: ``model_summary.explanation_counts``;
- coverage and function preservation: ``explanation_tools.check_explanation`` (training split,
  no closed forms) and ``coverage_report``, as the Tools drawer's Checks tab;
- agent minutes: ``model_summary.explanation_window`` (``experiments/10seed/explaining_time.py``);
  verification minutes: the record's ``mike_verification.minutes``
  (``explanation_records``; ``study=`` picks the record set when a genome has several).

The heavy part (forward passes, checks) is cached per genome and operations stream.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query

from ...analysis import explanation_records as er
from ...analysis import explanation_tools as et
from ...analysis import model_summary as ms
from ...analysis.coverage_report import coverage_report
from ...core.config_utils import load_neat_config
from ...db import db
from ...db.models import Experiment, Explanation, Genome, Population
from ..schemas import PerformanceRequest
from . import evidence

genome_router = APIRouter()
experiments_router = APIRouter()

# the columns of the study table, in the thesis tables' order (aggregated as median (IQR))
COLUMNS = [
    "train_auc", "test_auc", "train_c", "test_c", "inputs_connected", "hidden_nodes",
    "enabled_connections", "skip_connections", "skippiness", "density", "depth", "n_parts",
    "n_leaf", "n_composition", "n_first_order", "n_splits", "n_identity", "structural_coverage",
    "compositional_coverage", "function_preservation_max_abs_err", "agent_minutes",
    "record_minutes", "verification_minutes",
]

_CACHE: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()
_CACHE_MAX = 256
MAX_EXPERIMENTS = 60
WORKERS = 4


def _ops_hash(ops) -> str:
    return hashlib.sha1(json.dumps(ops, sort_keys=True, default=str).encode()).hexdigest()


def _finite(x):
    return x if isinstance(x, (int, float)) and x == x else None


# ------------------------------------------------------------------------------ one genome
async def _heavy(genome_id: str) -> Dict[str, Any]:
    """Structure, explanation checks and performance of a genome (cached)."""
    with db.session_scope() as session:
        try:
            g = session.get(Genome, uuid.UUID(genome_id))
        except ValueError:
            g = None
        if g is None:
            raise HTTPException(status_code=404, detail="Genome not found")
        exp = g.population.experiment
        ex = session.query(Explanation).filter(Explanation.genome_id == g.id).first()
        ops = list(ex.operations or []) if ex else []
        sid = str(exp.split_id) if exp.split_id else None
        key = (genome_id, _ops_hash(ops), sid)
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
        notes: List[str] = []
        cfg = load_neat_config(exp.neat_config_text or "", exp.config_json)
        neat_genome = g.to_neat_genome(cfg)
        out: Dict[str, Any] = {
            "experiment": {"id": str(exp.id), "name": exp.name, "dataset_name": exp.dataset_name,
                           "split_id": sid},
            "genome": {"id": genome_id, "neat_key": g.genome_id, "fitness": _finite(g.fitness),
                       "generation": g.population.generation},
        }
        try:
            # NaN (fan-in of a net without hidden nodes) is not JSON
            out["structure"] = {k: _finite(v) if isinstance(v, float) else v
                                for k, v in ms.network_structure(neat_genome, cfg).items()}
        except Exception as e:  # report, don't hide
            out["structure"] = None
            notes.append(f"structure: {e}")
        try:
            out["library"] = ms.library_metrics(neat_genome, cfg)
        except Exception as e:
            out["library"] = None
            notes.append(f"density / skippiness / layers: {e}")
        if out["structure"] and out["library"] and out["library"]["layers"] - 1 != out["structure"]["depth"]:
            notes.append(f"layers - 1 ({out['library']['layers'] - 1}) differs from the longest path "
                         f"({out['structure']['depth']})")
        out["explanation"] = {**ms.explanation_counts(ops), "explanation_id": str(ex.id) if ex else None}
        out["checks"] = None
        if ops and sid:
            try:
                engine = evidence._build_engine(session, genome_id)
                X, *_ = evidence._load_split_data(session, sid, "train", 1.0, 10**9)
                res = et.check_explanation(engine, ops, X, closed_form=False)
                cov = coverage_report(engine.current_state, engine.annotations)
                out["checks"] = {
                    "split": "train", "n_rows": res["n_rows"],
                    "function_preservation_max_abs_err": res["function_preservation_max_abs_err"],
                    "hierarchy_complete": res["hierarchy"]["complete"],
                    "structural_coverage": cov["structural_coverage"],
                    "compositional_coverage": cov["compositional_coverage"],
                }
            except HTTPException as e:
                notes.append(f"checks: {e.detail}")
            except Exception as e:
                notes.append(f"checks: {e}")
        out["agent_window"] = None
        if ex is not None and ops:
            try:
                w = ms.explanation_window(session, ex)
                out["agent_window"] = {"minutes": w["minutes"], "start": w["start"].isoformat(timespec="seconds"),
                                       "end": w["end"].isoformat(timespec="seconds"),
                                       "n_log_entries": w["n_log_entries"]}
            except Exception as e:
                notes.append(f"agent minutes: {e}")
    out["performance"] = await _performance(genome_id, sid, notes)
    out["notes"] = notes
    _CACHE[key] = out
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return out


async def _performance(genome_id: str, sid: Optional[str], notes: List[str]) -> Optional[Dict[str, Any]]:
    if not sid:
        notes.append("performance: the experiment has no dataset split")
        return None
    out: Dict[str, Any] = {"task_type": "classification"}
    for split in ("train", "test"):
        try:
            r = await evidence.compute_performance(PerformanceRequest(dataset_split_id=sid, split=split),
                                                   genome_id=genome_id)
        except HTTPException as e:
            notes.append(f"performance ({split}): {e.detail}")
            continue
        except Exception as e:
            notes.append(f"performance ({split}): {e}")
            continue
        if r.survival:
            s = r.survival
            out["task_type"] = "survival"
            out[split] = {"n": r.n_samples, "harrell_c": _finite(s.get("harrell_c")),
                          "uno_c": _finite(s.get("uno_c")), "ibs": _finite(s.get("ibs")),
                          "td_auc_mean": _finite((s.get("td_auc") or {}).get("mean_auc"))}
        else:
            out[split] = {"n": r.n_samples, "auc": _finite(r.auc_roc), "accuracy": _finite(r.accuracy)}
    return out


def _record_for(genome_id: str, study: Optional[str]):
    entries = er.entries_for_genome(genome_id)
    if not entries:
        return None, []
    e = next((x for x in entries if x.study == study), None) if study else None
    e = e or entries[0]
    return e, [x for x in entries if x.label != e.label]


def _record_block(genome_id: str, study: Optional[str]) -> Dict[str, Any]:
    try:
        e, others = _record_for(genome_id, study)
    except Exception as exc:  # records unavailable: the rest of the summary still stands
        return {"record": None, "other_records": [], "note": f"records: {exc}"}
    if e is None:
        return {"record": None, "other_records": []}
    rec = er.load_record(e.label)
    mv = rec.get("mike_verification") or {}
    return {"record": {**er.record_ref(e), "record_minutes": ms.record_minutes(rec),
                       "verification_minutes": _finite(mv.get("minutes")),
                       "verified": bool(mv.get("verified"))},
            "other_records": [er.record_ref(x) for x in others]}


def _metrics(h: Dict[str, Any], rb: Dict[str, Any]) -> Dict[str, Any]:
    """The flat row of the study table."""
    s, lib, c, x = h.get("structure") or {}, h.get("library") or {}, h.get("checks") or {}, h["explanation"]
    perf = h.get("performance") or {}
    tr, te = perf.get("train") or {}, perf.get("test") or {}
    rec = rb.get("record") or {}
    return {
        "train_auc": tr.get("auc"), "test_auc": te.get("auc"),
        "train_c": tr.get("harrell_c"), "test_c": te.get("harrell_c"),
        "inputs_connected": s.get("inputs_connected"), "n_inputs": s.get("n_inputs"),
        "hidden_nodes": s.get("hidden_nodes"), "enabled_connections": s.get("phenotype_connections_enabled"),
        "skip_connections": s.get("skip_connections"), "direct_io_edges": s.get("direct_io_edges"),
        "skippiness": lib.get("skippiness"), "density": lib.get("density"), "layers": lib.get("layers"),
        "depth": s.get("depth"),
        "n_parts": x["n_parts"] if x["n_operations"] else None,
        "n_leaf": x["n_leaf"] if x["n_operations"] else None,
        "n_composition": x["n_composition"] if x["n_operations"] else None,
        "n_first_order": x["n_first_order"], "n_splits": x["n_splits"] if x["n_operations"] else None,
        "n_identity": x["n_identity"] if x["n_operations"] else None,
        "structural_coverage": c.get("structural_coverage"), "compositional_coverage": c.get("compositional_coverage"),
        "function_preservation_max_abs_err": c.get("function_preservation_max_abs_err"),
        "agent_minutes": (h.get("agent_window") or {}).get("minutes"),
        "record_minutes": rec.get("record_minutes"), "verification_minutes": rec.get("verification_minutes"),
        "record_label": rec.get("label"),
    }


async def genome_summary(genome_id: str, study: Optional[str] = None) -> Dict[str, Any]:
    h = await _heavy(genome_id)
    rb = _record_block(genome_id, study)
    notes = list(h["notes"]) + ([rb["note"]] if rb.get("note") else [])
    return {"genome_id": genome_id, **{k: v for k, v in h.items() if k != "notes"},
            "record": rb["record"], "other_records": rb["other_records"], "notes": notes,
            "metrics": _metrics(h, rb)}


@genome_router.get("/{genome_id}/summary")
async def get_genome_summary(genome_id: str, study: Optional[str] = None):
    """The model summary of one genome (see the module docstring for the definitions)."""
    return await genome_summary(genome_id, study)


# ------------------------------------------------------------------------------ experiments
SEED = re.compile(r"-s(\d+)$")


def _explained_genomes(session, exp_id) -> List[Dict[str, Any]]:
    rows = (session.query(Genome.id, Genome.fitness, Explanation.operations)
            .join(Population, Genome.population_id == Population.id)
            .join(Explanation, Explanation.genome_id == Genome.id)
            .filter(Population.experiment_id == exp_id).all())
    return [{"genome_id": str(gid), "fitness": _finite(fit), "n_operations": len(ops or [])}
            for gid, fit, ops in rows if ops]


def _best_genome(session, exp_id) -> Optional[str]:
    from .experiments import BEST_ORDER

    g = (session.query(Genome.id).join(Population)
         .filter(Population.experiment_id == exp_id, Genome.fitness.isnot(None))
         .order_by(*BEST_ORDER).first())
    return str(g[0]) if g else None


@experiments_router.get("/summary")
async def get_experiments_summary(
    ids: Optional[str] = Query(None, description="comma-separated experiment ids"),
    q: Optional[str] = Query(None, description="experiment name filter (substring, case-insensitive)"),
    study: Optional[str] = Query(None, description="record set to prefer (e.g. 10seed-v4)"),
    all_genomes: bool = False,
):
    """For each experiment: its explained genomes and the summary of one of them (the one with a
    record, in ``study`` when given, else the fittest explained genome, else the best genome; all
    of them with ``all_genomes=1``), and the median (IQR) of every column over the experiments."""
    if not ids and not q:
        raise HTTPException(status_code=400, detail="pass ids=<id>,<id>... or q=<name filter>")
    with db.session_scope() as session:
        query = session.query(Experiment)
        if ids:
            try:
                want = [uuid.UUID(i.strip()) for i in ids.split(",") if i.strip()]
            except ValueError:
                raise HTTPException(status_code=400, detail="ids must be experiment UUIDs")
            query = query.filter(Experiment.id.in_(want))
        if q:
            query = query.filter(Experiment.name.ilike(f"%{q}%"))
        exps = query.order_by(Experiment.name).limit(MAX_EXPERIMENTS + 1).all()
        if len(exps) > MAX_EXPERIMENTS:
            raise HTTPException(status_code=400, detail=f"more than {MAX_EXPERIMENTS} experiments match; narrow the filter")
        plan = []
        for exp in exps:
            explained = _explained_genomes(session, exp.id)
            plan.append({"experiment_id": str(exp.id), "name": exp.name, "dataset_name": exp.dataset_name,
                         "seed": int(m.group(1)) if (m := SEED.search(exp.name or "")) else None,
                         "explained": explained, "best_genome_id": _best_genome(session, exp.id)})
    out = []
    for p in plan:
        for gg in p["explained"]:
            try:
                ents = er.entries_for_genome(gg["genome_id"])
            except Exception:
                ents = []
            gg["records"] = [{"label": e.label, "study": e.study} for e in ents]
        explained = p.pop("explained")

        def rank(gg):
            in_study = any(r["study"] == study for r in gg["records"]) if study else False
            return (not in_study, not gg["records"], -(gg["fitness"] or float("-inf")))
        explained.sort(key=rank)
        primary = explained[0]["genome_id"] if explained else p["best_genome_id"]
        targets = [gg["genome_id"] for gg in explained] if all_genomes and explained else ([primary] if primary else [])
        out.append({**p, "genomes": explained, "primary_genome_id": primary,
                    "explained": bool(explained), "targets": targets})
    # the genomes' summaries in worker threads (the event loop stays free for other requests)
    sem = asyncio.Semaphore(WORKERS)

    async def one(gid):
        async with sem:
            try:
                return await asyncio.to_thread(lambda: asyncio.run(genome_summary(gid, study)))
            except HTTPException as e:
                return {"genome_id": gid, "error": e.detail}
    jobs = [(i, gid) for i, e in enumerate(out) for gid in e.pop("targets")]
    done = await asyncio.gather(*(one(gid) for _, gid in jobs))
    for e in out:
        e["summaries"] = []
    for (i, _), s in zip(jobs, done):
        out[i]["summaries"].append(s)
    rows = [next((s["metrics"] for s in e["summaries"] if s.get("genome_id") == e["primary_genome_id"]
                  and "metrics" in s), None) for e in out]
    rows = [r for r in rows if r]
    return {"experiments": out, "columns": COLUMNS, "aggregate": ms.aggregate(rows, COLUMNS),
            "n": len(rows), "study": study}
