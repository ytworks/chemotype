"""Synthetic fingerprints: inverted index, block matching and CPU kernel against the oracle."""

import random

import numpy as np
import pytest

from chemotype import fpbits, kernel_cpu, reference, scan
from chemotype.queries import QuerySet
from chemotype.reference import IDENTITY, ONE_EDIT, SIMILARITY
from chemotype.threshold import Threshold


def make_queries(fps, kinds, keys, groups):
    order = sorted(range(len(keys)), key=lambda i: (kinds[i], keys[i].encode()))
    fps, kinds, keys, groups = ([x[i] for i in order] for x in (fps, kinds, keys, groups))
    words = fpbits.words_from_list(fps)
    n_groups = max(groups) + 1
    return QuerySet(path=None, manifest={}, kinds=kinds, keys=keys,
                    kind_codes=np.array([0 if k == "ACYCLIC" else 1 for k in kinds], dtype=np.uint8),
                    group_of_ref=np.array(groups, dtype=np.int64),
                    group_ids=[f"G{g + 1:04d}" for g in range(n_groups)],
                    words=words, counts=fpbits.popcount_rows(words), fps=fps)


def random_world(seed, n_refs=60, n_targets=400, n_groups=12, universe=160):
    rng = random.Random(seed)
    ref_bits = [set(rng.sample(range(universe), rng.randint(3, 40))) for _ in range(n_refs)]
    kinds = [rng.choice(["RING", "RING", "ACYCLIC"]) for _ in range(n_refs)]
    keys = [f"ref{i:03d}" for i in range(n_refs)]
    groups = [rng.randrange(n_groups) for _ in range(n_refs)]
    for g in range(n_groups):            # every group index is used
        groups[g] = g
    targets = []
    for i in range(n_targets):
        base = set(rng.choice(ref_bits))
        for _ in range(rng.randint(0, 6)):
            base.symmetric_difference_update({rng.randrange(universe)})
        if not base:
            base = {0}
        key = keys[rng.randrange(n_refs)] if rng.random() < 0.05 else f"tgt{i:03d}"
        targets.append((rng.choice(["RING", "RING", "ACYCLIC"]), key, fpbits.pack_onbits(base)))
    # Exact copies of references (identity) and duplicated fingerprints under other keys.
    for i in range(0, n_refs, 7):
        targets.append((kinds[i], keys[i], fpbits.pack_onbits(ref_bits[i])))
        targets.append((kinds[i], f"twin{i:03d}", fpbits.pack_onbits(ref_bits[i])))
    unique = {}
    for kind, key, fp in targets:        # a key has exactly one fingerprint
        if kind == "RING" and key.startswith("ref") or kind == "ACYCLIC" and key.startswith("ref"):
            j = keys.index(key)
            if kinds[j] == kind:
                fp = fpbits.pack_onbits(ref_bits[j])
        unique[(kind, key)] = fp
    targets = [(kind, key, fp) for (kind, key), fp in sorted(unique.items())]
    qs = make_queries([fpbits.pack_onbits(b) for b in ref_bits], kinds, keys, groups)
    edit_table = []
    ring_targets = [t for t in targets if t[0] == "RING"]
    ring_refs = [i for i, k in enumerate(qs.kinds) if k == "RING"]
    for _ in range(40):
        src = rng.choice(ring_refs)
        edit_table.append((int(qs.group_of_ref[src]), "AROM_CH_N_1", src, rng.choice(ring_targets)[1]))
    return qs, targets, sorted(set(edit_table))


def oracle(qs, targets, thr, edit_table):
    refs = [reference.RefScaffold(k, key, fp, int(g)) for k, key, fp, g in
            zip(qs.kinds, qs.keys, qs.fps, qs.group_of_ref)]
    table = [(g, rule, qs.keys[src], "RING", edited) for g, rule, src, edited in edit_table]
    hits, evidence = reference.judge(refs, targets, thr.p, thr.q, table)
    return ({(h.group, h.kind, h.key): (h.score_num, h.score_den, h.best_reference_key, h.reasons) for h in hits},
            {(e.group, e.key, e.rule, e.source_key) for e in evidence})


def via_judge(qs, targets, thr, edit_table, strategy, bit_freq=None):
    judge = scan.Judge(qs, thr, edit_table, bit_freq)
    pending = {(0 if kind == "ACYCLIC" else 1, key): fp for kind, key, fp in targets}
    stats = {"pairs_scored": 0, "block_keys": 0, "inverted_keys": 0}
    results = scan._evaluate(judge, strategy, pending, stats)
    hits, evidence = {}, set()
    for (code, key), (key_hits, key_evidence) in results.items():
        kind = "ACYCLIC" if code == 0 else "RING"
        for g, num, den, ref, reasons in key_hits:
            hits[(g, kind, key)] = (num, den, qs.keys[ref], reasons)
        for g, rule, source in key_evidence:
            evidence.add((g, key, rule, qs.keys[source]))
    return hits, evidence, stats


@pytest.mark.parametrize("threshold", ["0.2", "0.5", "0.65", "0.7", "0.75", "0.9", "1"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_inverted_index_and_block_matching_equal_the_oracle(seed, threshold):
    qs, targets, edit_table = random_world(seed)
    thr = Threshold.parse(threshold)
    want_hits, want_evidence = oracle(qs, targets, thr, edit_table)
    assert want_hits, "fixture should produce hits"
    for strategy in ("inverted", "block", "auto"):
        hits, evidence, _ = via_judge(qs, targets, thr, edit_table, strategy)
        assert hits == want_hits, strategy
        assert evidence == want_evidence, strategy
    # Bit frequencies only steer which bits are indexed; any estimate gives the same result.
    rng = random.Random(seed)
    freq = [[rng.randrange(50) for _ in range(fpbits.FP_BITS)] for _ in range(2)]
    hits, evidence, _ = via_judge(qs, targets, thr, edit_table, "inverted", freq)
    assert hits == want_hits and evidence == want_evidence


def test_fixture_exercises_every_reason_combination():
    qs, targets, edit_table = random_world(1)
    hits, _ = oracle(qs, targets, Threshold.parse("0.7"), edit_table)
    seen = {h[3] for h in hits.values()}
    assert {SIMILARITY, IDENTITY | SIMILARITY, ONE_EDIT, SIMILARITY | ONE_EDIT} <= seen


def test_inverted_index_prunes(  ):
    qs, targets, edit_table = random_world(2)
    _, _, inverted = via_judge(qs, targets, Threshold.parse("0.9"), edit_table, "inverted")
    _, _, block = via_judge(qs, targets, Threshold.parse("0.9"), edit_table, "block")
    assert inverted["pairs_scored"] < block["pairs_scored"] / 4


def test_cpu_kernel_equals_brute_force():
    rng = random.Random(5)
    refs = [set(rng.sample(range(120), rng.randint(1, 50))) for _ in range(40)]
    tgts = sorted((set(rng.sample(range(120), rng.randint(1, 60))) for _ in range(500)), key=len)
    R = fpbits.words_from_list([fpbits.pack_onbits(s) for s in refs])
    T = fpbits.words_from_list([fpbits.pack_onbits(s) for s in tgts])
    a, b = fpbits.popcount_rows(R), fpbits.popcount_rows(T)
    for text in ["0.1", "0.5", "0.75", "1"]:
        thr = Threshold.parse(text)
        r, t, c = kernel_cpu.similarity_hits(T, b, R, a, thr, tile_refs=7, tile_cells=64)
        got = {(int(i), int(j)): int(k) for i, j, k in zip(r, t, c)}
        want = {}
        for i, rs in enumerate(refs):
            for j, ts in enumerate(tgts):
                common = len(rs & ts)
                if common * thr.q >= thr.p * len(rs | ts):
                    want[(i, j)] = common
        assert got == want


def test_boundary_17_17_through_the_kernel():
    thr = Threshold.parse("0.70")
    ref = set(range(17))
    targets = {13: set(range(13)) | set(range(100, 104)), 14: set(range(14)) | set(range(100, 103)),
               15: set(range(15)) | set(range(100, 102))}
    R = fpbits.words_from_list([fpbits.pack_onbits(ref)])
    T = fpbits.words_from_list([fpbits.pack_onbits(targets[c]) for c in (13, 14, 15)])
    r, t, c = kernel_cpu.similarity_hits(T, fpbits.popcount_rows(T), R, fpbits.popcount_rows(R), thr)
    assert sorted(c.tolist()) == [14, 15]          # 14/20 = 0.70 accepted, 13/21 rejected


def test_tie_break_is_stable_under_reference_order():
    fps = {"a-key": {1, 2, 5, 6}, "b-key": {1, 2, 3, 4}}
    target = [("RING", "X", fpbits.pack_onbits({1, 2, 3, 5}))]
    for names in (["a-key", "b-key"], ["b-key", "a-key"]):
        qs = make_queries([fpbits.pack_onbits(fps[n]) for n in names], ["RING", "RING"], names, [0, 0])
        hits, _, _ = via_judge(qs, target, Threshold.parse("0.5"), [], "inverted")
        assert hits[(0, "RING", "X")] == (3, 5, "a-key", SIMILARITY)
        hits, _, _ = via_judge(qs, target, Threshold.parse("0.5"), [], "block")
        assert hits[(0, "RING", "X")] == (3, 5, "a-key", SIMILARITY)


def test_best_per_group_prefers_higher_score_then_smaller_reference():
    group = np.array([0, 0, 0, 1])
    target = np.array([7, 7, 7, 7])
    ref = np.array([5, 2, 9, 1])
    num = np.array([1, 2, 3, 1])
    den = np.array([2, 4, 7, 3])       # 1/2 == 2/4 > 3/7
    keep = kernel_cpu.best_per_group(group, target, ref, num, den)
    assert ref[keep].tolist() == [2, 1]
