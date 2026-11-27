"""Read both explanations of each re-run network and write compare.json (read-only on both databases).

    uv run python experiments/paper_rerun/compare_extract.py

For each row of clones.csv:
- the hand explanation: the original genome's explanation in explaneat_dev (Mike's; never written);
- the agent explanation: the twin genome's explanation in explaneat_v4 (frozen methodology v4).

Both are replayed with the current code on their own genome (the twin's phenotype is identical to the original's;
check.csv) and checked on the training split with explaneat.analysis.explanation_tools.check_explanation and
coverage_report, the checks verify_record.py runs. Per explanation: operation and annotation counts, coverage,
hierarchy, function-preservation and closed-form errors, and every annotation (name, leaf or composition, parent,
hypothesis text as stored, entry / exit / subgraph nodes, and the hidden units it holds as base node ids, i.e. split
copies and identity relays mapped back to the evolved node).

Part matching (design choice): a hand leaf and an agent leaf match when they hold the same hidden units (Jaccard 1 on
base hidden ids), overlap when they share some, and are one-sided when no leaf of the other explanation shares a
hidden unit; for a one-sided leaf, ``held_by`` lists the other explanation's annotations (leaf or composition) whose
own subgraph holds those units. Leaves with no hidden unit (direct-edge terms) are compared on their input base ids
instead (for ``held_by`` too: a root that takes the direct edges as entries holds them).
Both connections use read-only transactions.
"""
from __future__ import annotations

import csv
import json
import os
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
HAND_DB = os.environ.get("HAND_DATABASE_URL", "postgresql://localhost/explaneat_dev")
AGENT_DB = os.environ.get("AGENT_DATABASE_URL", "postgresql://localhost/explaneat_v4")
os.environ["PGOPTIONS"] = "-c default_transaction_read_only=on"


def _session(url):
    from explaneat.db.base import Database
    d = Database(url)
    d.init_db(url)
    return d


def explanation(db, genome_id):
    from explaneat.analysis.coverage_report import coverage_report
    from explaneat.analysis.explanation_tools import check_explanation
    from explaneat.api.routes.evidence import _load_genome_and_config, _load_split_data
    from explaneat.core.explaneat import ExplaNEAT
    from explaneat.core.genome_network import NodeType
    from explaneat.core.model_state import ModelStateEngine
    from explaneat.core.split_ids import base_id
    from explaneat.db.models import Explanation
    with db.session_scope() as s:
        gdb, ng, config = _load_genome_and_config(s, genome_id)
        phen = ExplaNEAT(ng, config).get_phenotype_network()
        ex = s.query(Explanation).filter(Explanation.genome_id == uuid.UUID(genome_id)).one()
        ops = list(ex.operations or [])
        ex_id = str(ex.id)
        X, *_ = _load_split_data(s, str(gdb.population.experiment.split_id), "train", 1.0, None)
        s.rollback()
    engine = ModelStateEngine(phen)
    engine.load_operations({"operations": ops})
    chk = check_explanation(engine, ops, X)
    cov = coverage_report(engine.current_state, engine.annotations)
    hidden = {str(n.id) for n in phen.nodes if n.type == NodeType.HIDDEN}
    inputs = {str(n.id) for n in phen.nodes if n.type == NodeType.INPUT}

    def to_base(nid):
        nid = str(nid)
        if nid.startswith("identity_"):
            return None
        return base_id(nid) or nid

    anns = []
    kids = {}   # parent_annotation_id holds the parent's canonical name
    for a in engine.annotations:
        if a.parent_annotation_id:
            kids.setdefault(a.parent_annotation_id, []).append(a.name)
    for a in engine.annotations:
        sub = [str(n) for n in a.subgraph_nodes]
        hid = sorted({b for b in map(to_base, sub) if b in hidden})
        ins = sorted({b for b in map(to_base, list(a.entry_nodes) + sub) if b in inputs})
        anns.append(dict(id=a.annotation_id, name=a.display_name or a.name, canonical_name=a.name,
                         kind="composition" if kids.get(a.name) else "leaf",
                         parent=a.parent_annotation_id, hypothesis=a.hypothesis or "",
                         entry_nodes=[str(n) for n in a.entry_nodes], exit_nodes=[str(n) for n in a.exit_nodes],
                         subgraph_nodes=sub, hidden_base=hid, input_base=ins))
    oc = chk["op_counts"]
    return dict(
        genome_id=genome_id, explanation_id=ex_id, n_operations=len(ops),
        n_leaf=sum(a["kind"] == "leaf" for a in anns), n_composition=sum(a["kind"] == "composition" for a in anns),
        n_splits=oc.get("split_node", 0), n_identity=oc.get("add_identity_node", 0),
        n_consolidate=oc.get("consolidate_node", 0), n_rename=oc.get("rename_node", 0),
        structural_coverage=cov["structural_coverage"], compositional_coverage=cov["compositional_coverage"],
        hierarchy_complete=chk["hierarchy"]["complete"],
        function_preservation_max_abs_err=chk["function_preservation_max_abs_err"],
        closed_form_max_abs_err=chk["closed_form_max_abs_err"], train_rows=chk["n_rows"],
        hidden_units=sorted(hidden), annotations=anns)


def match(hand, agent):
    """Leaf-to-leaf matching on hidden base ids (inputs for leaves with none)."""
    def key(a):
        return ("hidden", set(a["hidden_base"])) if a["hidden_base"] else ("inputs", set(a["input_base"]))
    hl = [a for a in hand["annotations"] if a["kind"] == "leaf"]
    al = [a for a in agent["annotations"] if a["kind"] == "leaf"]
    pairs, seen_a = [], set()
    for h in hl:
        kh, sh = key(h)
        for a in al:
            ka, sa = key(a)
            if kh != ka or not (sh & sa):
                continue
            j = len(sh & sa) / len(sh | sa)
            pairs.append(dict(hand=h["name"], agent=a["name"], on=kh, jaccard=round(j, 4),
                              shared=sorted(sh & sa), hand_only=sorted(sh - sa), agent_only=sorted(sa - sh),
                              relation="same units" if j == 1 else "overlap"))
            seen_a.add(a["id"])
    seen_h = {p["hand"] for p in pairs}

    def elsewhere(leaf, other):
        """Where a one-sided leaf's units (or inputs) sit in the other explanation: every annotation, leaf or
        composition, whose own subgraph holds them."""
        k, s = key(leaf)
        out = []
        for o in other["annotations"]:
            so = set(o["hidden_base"]) if k == "hidden" else set(o["input_base"])
            if s & so:
                out.append(dict(name=o["name"], kind=o["kind"], shared=sorted(s & so)))
        return out
    return dict(pairs=pairs,
                hand_only=[dict(name=h["name"], held_by=elsewhere(h, agent)) for h in hl if h["name"] not in seen_h],
                agent_only=[dict(name=a["name"], held_by=elsewhere(a, hand)) for a in al if a["id"] not in seen_a])


def main():
    hand_db, agent_db = _session(HAND_DB), _session(AGENT_DB)
    out = {}
    for r in csv.DictReader(open(HERE / "clones.csv")):
        hand = explanation(hand_db, r["original_genome_id"])
        try:
            agent = explanation(agent_db, r["twin_genome_id"])
        except Exception as e:  # not explained yet
            print(f"{r['label']}: no agent explanation ({type(e).__name__})")
            continue
        out[r["label"]] = dict(hand=hand, agent=agent, matching=match(hand, agent),
                               hand_source=HAND_DB.rsplit("/", 1)[-1], agent_source=AGENT_DB.rsplit("/", 1)[-1])
        m = out[r["label"]]["matching"]
        print(f"{r['label']}: hand {hand['n_leaf']}+{hand['n_composition']}, agent {agent['n_leaf']}+"
              f"{agent['n_composition']}; {len(m['pairs'])} leaf pairs, {len(m['hand_only'])} hand-only, "
              f"{len(m['agent_only'])} agent-only")
    (HERE / "compare.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    print(f"wrote {HERE / 'compare.json'}")


if __name__ == "__main__":
    main()
