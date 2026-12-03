"""Turn a ConvNEAT genome with a fixed head into one whose classification is part of the genome
(``cfg.head = "dense"``, genome.py), and seed a population from it.

Conversion (``to_dense_tail``):
* each old output map o (identity, level 0) becomes a hidden map h_o (ReLU, level 0) with the same
  bias and the same incoming kernels (new innovation numbers, since the target changed);
* the 10 class nodes become the outputs, scalars at ``DENSE_LEVEL``, with bias head_b[c];
* the old head becomes 100 tail connections h_o -> c, each a 1 x 1 kernel holding head_w[c, o]
  (GAP of h_o, times the weight: the head's own computation);
* ``head_w`` / ``head_b`` are dropped.
Not exact: the old output maps were linear and are now ReLU, so GAP(relu(pre)) replaces GAP(pre)
(``conversion_check`` measures the change; the first round of training adapts to it).

Seeding (``seeded_population``): a population whose first genome is the converted genome and whose
others are copies with one round of the run's mutation, the innovation tracker primed with every
gene of the seed (so mutations that recreate an existing gene reuse its number).
"""

from __future__ import annotations

import copy
from typing import Dict

import numpy as np

from .genome import DENSE_LEVEL, ConnGene, ConvGenome, ConvNeatConfig, InnovationTracker, NodeGene, is_valid


def to_dense_tail(g: ConvGenome, cfg: ConvNeatConfig, tracker: InnovationTracker) -> ConvGenome:
    assert cfg.dense, "cfg.head must be 'dense'"
    assert g.head_w is not None, "already headless"
    prime_tracker(tracker, g)
    outs = g.output_keys()
    base = max(max(g.nodes) + 1, tracker.next_node)
    hid = {o: base + i for i, o in enumerate(outs)}          # old output map o -> hidden map
    tracker.next_node = base + len(outs)
    h = ConvGenome(key=g.key, disable_log=[], history=list(g.history) + ["convert:dense_tail"])
    for k, n in g.nodes.items():
        if n.kind == "output":
            h.nodes[hid[k]] = NodeGene(hid[k], "hidden", n.level, n.bias)
        else:
            h.nodes[k] = NodeGene(k, n.kind, n.level, n.bias)
    for c in range(cfg.n_classes):
        h.nodes[c] = NodeGene(c, "output", DENSE_LEVEL, float(g.head_b[c]))
    old_log = {e["innov"]: e for e in g.disable_log}
    for c in sorted(g.conns.values(), key=lambda c: c.innov):
        dst = hid.get(c.dst, c.dst)
        inn = tracker.get_conn(c.src, dst) if dst != c.dst else c.innov
        h.conns[inn] = ConnGene(inn, c.src, dst, c.kernel.copy(), c.enabled)
        if not c.enabled and c.innov in old_log:
            h.disable_log.append(dict(old_log[c.innov], innov=inn))
    for ci in range(cfg.n_classes):
        for j, o in enumerate(outs):
            inn = tracker.get_conn(hid[o], ci)
            h.conns[inn] = ConnGene(inn, hid[o], ci, np.array([[g.head_w[ci, j]]], dtype=np.float32))
    h.head_w = h.head_b = None
    ok, why = is_valid(h, cfg)
    assert ok, why
    return h


def prime_tracker(tracker: InnovationTracker, g: ConvGenome) -> None:
    """Register every gene of ``g`` so the tracker never hands out a clashing number or node id."""
    for c in g.conns.values():
        tracker.conn_innov.setdefault((c.src, c.dst), c.innov)
    tracker.next_innov = max(tracker.next_innov, max(g.conns, default=-1) + 1)
    tracker.next_node = max(tracker.next_node, max(g.nodes, default=-1) + 1)


def seeded_population(pop, seed_genome: ConvGenome) -> Dict[str, int]:
    """Replace a fresh population's genomes by the seed and mutated copies of it (in place)."""
    cfg = pop.cfg
    prime_tracker(pop.tracker, seed_genome)
    new = []
    for i in range(cfg.pop_size):
        g = seed_genome.copy(pop._key())
        g.history = list(seed_genome.history)
        g.disable_log = list(seed_genome.disable_log)
        if i > 0:
            for ev in pop._mutate(g, seed_genome, None):
                pop.event_counts["mutation:" + ev] += 1
        ok, why = is_valid(g, cfg)
        assert ok, why
        new.append(g)
    pop.population = new
    return {"population_size": len(new)}


def conversion_check(g_old: ConvGenome, g_new: ConvGenome, cfg_old: ConvNeatConfig, cfg_new: ConvNeatConfig,
                     X: np.ndarray, y: np.ndarray) -> dict:
    """Accuracy of the genome before and after conversion (no training), on the given images."""
    import torch
    from .network import accuracy, build_engine, predict
    out = {}
    for name, g, c in (("before", g_old, cfg_old), ("after", g_new, cfg_new)):
        net = build_engine(copy.deepcopy(g), c)
        out[f"acc_{name}"] = accuracy(predict(net, torch.tensor(X)), y)
    return out
