"""Structure numbers of the explained ExConNEAT network (Chapter 7 Experiment 4), from the genome and the record.

    uv run python experiments/conv_neat/decomposition/structure_stats.py

Writes, in this folder:
  structure_stats_mnist10_ws50k.json   every number below, by field name
  e4_numbers.tex                       \\newcommand macros of the numbers the thesis prose quotes
                                       (copied to thesis/ch7/exports/ by thesis/scripts/sync_ch7_exports.py)

Inputs: results/mnist10_ws50k_halving/{selected_genome,results}.json and explanations/mnist10_ws50k.json
(the genome, its operations and `summary`). No images are read.

Counting rules (design choices): the network is the evolved genome's phenotype, enabled kernels only (38 hidden
maps, 93 kernels). Structure membership is `summary.structures[*].maps` (evolved maps; the decomposition's ports and
split copies are bookkeeping and never counted), leaves by the base maps of their nodes in the replayed record.
A kernel belongs to a structure when both its ends do; it crosses from A to B otherwise, with the image and the
10 output maps ("scores") as their own ends. Depth is the core NodeMapping's (longest path from the image, every
output in one final layer) and skippiness ExplaNEAT.skippines (layers skipped per kernel, averaged), both run on
the conv genome through an adapter. Decomposition counts are copied from the record's `summary`.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from explaneat.conv.model_state import load_record  # noqa: E402
from explaneat.core.explaneat import ExplaNEAT  # noqa: E402
from explaneat.core.neuralneat import NodeMapping  # noqa: E402
from explaneat.core.operations import _get_base_node_id  # noqa: E402

LABEL = "mnist10_ws50k"
RECORD = ROOT / "experiments/conv_neat/explanations/mnist10_ws50k.json"
RESULTS = ROOT / "experiments/conv_neat/results/mnist10_ws50k_halving/results.json"
OUT_JSON = HERE / f"structure_stats_{LABEL}.json"
OUT_TEX = HERE / "e4_numbers.tex"
RES = {0: 28, 1: 14, 2: 7}          # genome level -> map side in pixels
IMAGE, SCORES = "image", "scores"


def node_mapping(g):
    """The core NodeMapping on the conv genome: NEAT-shaped genome (nodes, connections keyed (src, dst) with
    .enabled) and config (genome_config.input_keys / output_keys)."""
    # weights and biases are placeholders: NodeMapping also builds dense layer matrices, unused here
    conns = {(c.src, c.dst): SimpleNamespace(enabled=True, weight=0.0) for c in g.enabled_conns()}
    neat_like = SimpleNamespace(nodes={k: SimpleNamespace(bias=0.0) for k in g.nodes if g.nodes[k].kind != "input"},
                                connections=conns)
    cfg = SimpleNamespace(genome_config=SimpleNamespace(input_keys=g.input_keys(), output_keys=g.output_keys()))
    return neat_like, NodeMapping(neat_like, cfg)


def longest_chain(nodes, edges):
    """Longest path (in nodes) of a DAG, ties broken by node order; returns the path."""
    succ = defaultdict(list)
    for a, b in edges:
        succ[a].append(b)
    best = {}

    def walk(n):
        if n not in best:
            tails = [walk(m) for m in sorted(succ[n], key=nodes.index)]
            best[n] = [n] + max(tails, key=len, default=[])
        return best[n]
    return max((walk(n) for n in nodes), key=len)


def main() -> int:
    eng, g, cfg, rec = load_record(str(RECORD))
    summ = rec["summary"]
    sel = json.loads(RESULTS.read_text())["selected"]
    orig = eng.original
    ins, outs = list(orig.structure.input_node_ids), list(orig.structure.output_node_ids)
    hidden = [n for n in orig.node_ids() if n not in ins and n not in outs]
    conns = [c for c in g.enabled_conns() if str(c.src) in orig.levels and str(c.dst) in orig.levels]
    assert len(conns) == len(g.enabled_conns()) == sel["n_enabled_edges"]
    assert len(hidden) == sel["n_hidden"]
    level = {str(k): n.level for k, n in g.nodes.items()}

    # ---- maps, kernels, parameters
    maps_by_res = {str(RES[r]): sum(1 for n in hidden if level[n] == r) for r in RES}
    kernels_by_size = {str(k): sum(1 for c in conns if c.k == k) for k in sorted({c.k for c in conns})}
    weights_by_size = {str(k): sum(c.k * c.k for c in conns if c.k == k) for k in sorted({c.k for c in conns})}
    params = {
        "kernel_weights_by_size": weights_by_size,
        "kernel_weights": sum(weights_by_size.values()),
        "biases_hidden": len(hidden),
        "biases_output": len(outs),
        "head_weights": int(g.head_w.size),
        "head_biases": int(g.head_b.size),
    }
    params["total"] = (params["kernel_weights"] + params["biases_hidden"] + params["biases_output"]
                       + params["head_weights"] + params["head_biases"])
    assert params["total"] == sel["n_params"] == g.n_params(), (params["total"], sel["n_params"])

    # ---- depth and skippiness (core code)
    neat_like, nm = node_mapping(g)
    depth = {k: v["depth"] for k, v in nm.node_mapping.items()}
    shim = SimpleNamespace(genome=neat_like, node_depth=lambda k: depth[k])
    skippiness = ExplaNEAT.skippines(shim)
    skips = [depth[c.dst] - depth[c.src] - 1 for c in conns]
    out_depth = {depth[o] for o in g.output_keys()}
    assert len(out_depth) == 1
    resampling = Counter("down" if level[str(c.dst)] > level[str(c.src)] else
                         "up" if level[str(c.dst)] < level[str(c.src)] else "none" for c in conns)

    # ---- structures
    tops = [s["name"] for s in summ["structures"]]
    top_of = {m: s["name"] for s in summ["structures"] for m in s["maps"]}
    assert sorted(top_of) == sorted(hidden), "every hidden map in exactly one structure"
    leaves = [a.name for a in eng.annotations if a.name != "root" and not eng.children_of(a.name)]
    leaf_of = {}
    for lf in leaves:
        for n in eng.expanded_nodes(lf):
            if eng.state.meta.get(n, {}).get("identity"):
                continue
            b = _get_base_node_id(n)
            assert leaf_of.get(b, lf) == lf, f"map {b} in two leaves"
            leaf_of[b] = lf
    assert sorted(leaf_of) == sorted(hidden)
    assert all(top_of[m] == lf.split(".")[0] for m, lf in leaf_of.items())

    def owner(n, by):
        return IMAGE if n in ins else SCORES if n in outs else by[n]

    def crossing(by):
        q = Counter()
        for c in conns:
            a, b = owner(str(c.src), by), owner(str(c.dst), by)
            if a != b:
                q[(a, b)] += 1
        return q

    q_top = crossing(top_of)
    q_leaf = crossing(leaf_of)
    s_edges = [(a, b) for (a, b) in q_top if a in tops and b in tops]
    chain = longest_chain(tops, s_edges)

    def part_row(name, maps, kind, children, by, q):
        row = {
            "kind": kind,
            "children": children,
            "maps": len(maps),
            "maps_by_res": {str(RES[r]): sum(1 for m in maps if level[m] == r) for r in RES},
            "map_ids": sorted(maps, key=int),
            "kernels_inside": sum(1 for c in conns if by.get(str(c.src)) == name and by.get(str(c.dst)) == name),
            "kernels_in": sum(k for (a, b), k in q.items() if b == name),
            "kernels_out": sum(k for (a, b), k in q.items() if a == name),
            "kernels_from_image": q.get((IMAGE, name), 0),
            "kernels_to_scores": q.get((name, SCORES), 0),
            "kernel_sizes_inside": dict(sorted(Counter(str(c.k) for c in conns if by.get(str(c.src)) == name
                                                       and by.get(str(c.dst)) == name).items())),
            "depth_range": [min(depth[int(m)] for m in maps), max(depth[int(m)] for m in maps)],
        }
        return row

    srec = {s["name"]: s for s in summ["structures"]}
    structures = {}
    for t in tops:
        s = srec[t]
        row = part_row(t, s["maps"], s["kind"], list(s.get("children") or []), top_of, q_top)
        row.update({
            "n_entry_nodes": len(s["entries"]),
            "n_exit_nodes": len(s["exits"]),
            "entry_source_maps": sorted({_get_base_node_id(src) for v in s["entry_sources"].values() for src in v}, key=int),
            "exit_maps": sorted({_get_base_node_id(x) for x in s["exits"]}, key=int),
            "feeds_scores": q_top.get((t, SCORES), 0) > 0,
        })
        row["n_entry_source_maps"] = len(row["entry_source_maps"])
        row["n_exit_maps"] = len(row["exit_maps"])
        structures[t] = row
    leaf_rows = {lf: part_row(lf, [m for m in hidden if leaf_of[m] == lf], "leaf", [], leaf_of, q_leaf)
                 for lf in leaves}

    inside_total = sum(r["kernels_inside"] for r in structures.values())
    between_total = sum(q_top.values())
    assert inside_total + between_total == len(conns)

    stats = {
        "generated_by": "experiments/conv_neat/decomposition/structure_stats.py",
        "sources": {"record": str(RECORD.relative_to(ROOT)), "results": str(RESULTS.relative_to(ROOT))},
        "network": {
            "generation": sel["generation"],
            "val_acc": sel["val_acc"],
            "maps_hidden": len(hidden),
            "maps_output": len(outs),
            "maps_by_res": maps_by_res,
            "kernels": len(conns),
            "kernels_by_size": kernels_by_size,
            "kernels_resampling": {k: resampling.get(k, 0) for k in ("none", "down", "up")},
            "params": params,
            "longest_path_kernels": out_depth.pop(),
            "skippiness_mean_layers_skipped": skippiness,
            "kernels_skipping": sum(1 for s in skips if s >= 1),
            "max_layers_skipped": max(skips),
            "kernels_image_to_structures": sum(k for (a, b), k in q_top.items() if a == IMAGE and b in tops),
            "kernels_image_to_scores": q_top.get((IMAGE, SCORES), 0),
            "kernels_from_image": sum(1 for c in conns if str(c.src) in ins),
            "kernels_to_scores": sum(1 for c in conns if str(c.dst) in outs),
        },
        "structure_graph": {
            "order": tops,
            "edges": {f"{a}->{b}": k for (a, b), k in sorted(q_top.items(), key=lambda e: (
                ([IMAGE] + tops + [SCORES]).index(e[0][0]), ([IMAGE] + tops + [SCORES]).index(e[0][1])))},
            "n_structure_edges": len(s_edges),
            "kernels_inside_structures": inside_total,
            "kernels_between_structures_or_to_scores": between_total,
            "longest_chain": chain,
            "longest_chain_structures": len(chain),
            "feed_scores": [t for t in tops if q_top.get((t, SCORES), 0) > 0],
        },
        "structures": structures,
        "leaves": leaf_rows,
        "decomposition": {
            "from": "summary of " + str(RECORD.relative_to(ROOT)),
            "n_operations": summ["n_operations"],
            "n_ports": summ["n_identity_nodes"],
            "n_split_ops": summ["n_split_ops"],
            "n_split_copies_added": summ["n_split_copies_added"],
            "n_structures": summ["n_structures"],
            "n_leaves": summ["n_leaves"],
            "n_annotations": summ["n_annotations"],
            "crossing_edges_before": summ["boundaries"]["before"]["crossing_edges"],
            "unclean_edges_before": summ["boundaries"]["before"]["unclean_crossing_edges"],
            "unclean_edges_after": summ["boundaries"]["after_structures"]["unclean_crossing_edges"],
            "unclean_edges_after_leaves": summ["boundaries"]["after_leaves"]["unclean_crossing_edges"],
            "collapsible_before": summ["boundaries"]["before"]["collapsible_groups"],
            "collapsible_after": summ["boundaries"]["after_structures"]["collapsible_groups"],
            "function_preserved_max_abs_logit_diff": summ["function_preserved_max_abs_logit_diff"],
        },
    }
    OUT_JSON.write_text(json.dumps(stats, indent=1) + "\n")
    OUT_TEX.write_text(macros(stats))
    print(f"wrote {OUT_JSON.relative_to(ROOT)} and {OUT_TEX.relative_to(ROOT)}")
    return 0


WORDS = {"28": "TwentyEight", "14": "Fourteen", "7": "Seven", "1": "One", "3": "Three", "5": "Five"}


def num(v) -> str:
    return f"{v:,}".replace(",", "{,}") if isinstance(v, int) else v


def macros(s: dict) -> str:
    n, sg, d, p = s["network"], s["structure_graph"], s["decomposition"], s["network"]["params"]
    m = {
        "EfourMaps": n["maps_hidden"], "EfourOutputMaps": n["maps_output"],
        **{f"EfourMaps{WORDS[r]}": v for r, v in n["maps_by_res"].items()},
        "EfourKernels": n["kernels"],
        **{f"EfourKernels{WORDS[k]}": v for k, v in n["kernels_by_size"].items()},
        "EfourKernelsDown": n["kernels_resampling"]["down"], "EfourKernelsUp": n["kernels_resampling"]["up"],
        "EfourParams": p["total"], "EfourParamsKernels": p["kernel_weights"],
        "EfourParamsBiases": p["biases_hidden"] + p["biases_output"],
        "EfourParamsHead": p["head_weights"] + p["head_biases"],
        "EfourDepth": n["longest_path_kernels"],
        "EfourSkippiness": f"{n['skippiness_mean_layers_skipped']:.2f}",
        "EfourKernelsSkipping": n["kernels_skipping"],
        "EfourImageToStructures": n["kernels_image_to_structures"], "EfourImageToScores": n["kernels_image_to_scores"],
        "EfourKernelsInside": sg["kernels_inside_structures"],
        "EfourKernelsBetween": sg["kernels_between_structures_or_to_scores"],
        "EfourChainLength": sg["longest_chain_structures"], "EfourStructuresToScores": len(sg["feed_scores"]),
        "EfourOperations": d["n_operations"], "EfourPorts": d["n_ports"], "EfourSplits": d["n_split_ops"],
        "EfourSplitCopies": d["n_split_copies_added"], "EfourStructures": d["n_structures"],
        "EfourLeaves": d["n_leaves"], "EfourAnnotations": d["n_annotations"],
        "EfourUncleanBefore": d["unclean_edges_before"], "EfourUncleanAfter": d["unclean_edges_after"],
        "EfourCollapsibleBefore": d["collapsible_before"],
    }
    lines = [f"% Generated by {s['generated_by']} -- do not edit by hand.",
             f"% Values from {OUT_JSON.name} (field names there).",
             r"% \providecommand: a second \input of this file is harmless."]
    lines += [f"\\providecommand{{\\{k}}}{{{num(v)}}}" for k, v in m.items()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
