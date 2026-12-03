"""Dense tail (cfg.head = "dense"): scalar nodes after global average pooling, the classification in
the genome (explaneat/conv/genome.py, mutation.py, dense_tail.py)."""
import copy

import numpy as np
import torch

from explaneat.conv.crossover import crossover
from explaneat.conv.dense_tail import to_dense_tail
from explaneat.conv.genome import DENSE_LEVEL, ConvNeatConfig, InnovationTracker, is_valid, minimal_genome
from explaneat.conv.mutation import mutate, mutate_add_node
from explaneat.conv.network import NaiveConvNet, build_engine


def _grown(seed=0, steps=8):
    cfg = ConvNeatConfig(image_hw=(16, 16), n_classes=4, p_add_node=1.0, p_add_conn=1.0, p_kernel_size=0.5)
    tr = InnovationTracker(cfg.n_out_maps)
    rng = np.random.default_rng(seed)
    g = minimal_genome(0, cfg, tr, rng)
    for _ in range(steps):
        mutate(g, cfg, tr, rng)
    for c in g.conns.values():
        if not c.kernel.any():
            c.kernel = (rng.standard_normal(c.kernel.shape) * 0.3).astype(np.float32)
    return g, cfg, tr, rng


def _dense(cfg):
    d = copy.deepcopy(cfg)
    d.head = "dense"
    return d


def test_conversion_structure_and_validity():
    g, cfg, tr, _ = _grown()
    cd = _dense(cfg)
    h = to_dense_tail(g, cd, tr)
    assert is_valid(h, cd)[0] and h.head_w is None
    outs = h.output_keys()
    assert all(h.nodes[o].level == DENSE_LEVEL for o in outs)
    tail = [c for c in h.conns.values() if c.dst in outs]
    assert len(tail) == cfg.n_classes * cfg.n_out_maps and all(c.k == 1 for c in tail)
    # the head's weights moved onto the tail connections
    assert np.isclose(sum(float(c.kernel[0, 0]) for c in tail), float(g.head_w.sum()))
    assert len(h.hidden_keys()) == len(g.hidden_keys()) + cfg.n_out_maps


def test_engines_agree_and_mutations_stay_valid():
    g, cfg, tr, rng = _grown(1)
    cd = _dense(cfg)
    h = to_dense_tail(g, cd, tr)
    x = torch.rand(8, 1, 16, 16, dtype=torch.float64)
    pop = [copy.deepcopy(h) for _ in range(4)]
    for _ in range(10):
        for p in pop:
            mutate(p, cd, tr, rng)
            assert is_valid(p, cd)[0]
        assert is_valid(crossover(pop[0], pop[1], 99, cd, rng), cd)[0]
    for p in pop:
        a = NaiveConvNet(copy.deepcopy(p), cd, dtype=torch.float64)(x)
        b = build_engine(copy.deepcopy(p), cd, dtype=torch.float64)(x)
        assert torch.allclose(a, b, atol=1e-10)
        for c in p.conns.values():   # scalars: 1 x 1 inputs, never feed a map
            if p.nodes[c.dst].level == DENSE_LEVEL:
                assert c.k == 1
            if p.nodes[c.src].level == DENSE_LEVEL:
                assert p.nodes[c.dst].level == DENSE_LEVEL


def test_add_node_into_a_scalar_is_exact():
    g, cfg, tr, rng = _grown(2)
    cd = _dense(cfg)
    h = to_dense_tail(g, cd, tr)
    x = torch.rand(8, 1, 16, 16, dtype=torch.float64)
    for _ in range(20):
        before = NaiveConvNet(copy.deepcopy(h), cd, dtype=torch.float64)(x)
        mutate_add_node(h, cd, tr, rng, coarse=False)
        after = NaiveConvNet(copy.deepcopy(h), cd, dtype=torch.float64)(x)
        assert torch.allclose(before, after, atol=1e-10)
