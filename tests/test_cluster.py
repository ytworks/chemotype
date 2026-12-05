import numpy as np

from chemotype import cluster, fpbits
from chemotype.threshold import Threshold


def make(bitsets):
    words = fpbits.words_from_list([fpbits.pack_onbits(b) for b in bitsets])
    return words, fpbits.popcount_rows(words)


def run(bitsets, thr="0.5"):
    words, counts = make(bitsets)
    codes = np.ones(len(bitsets), dtype=np.uint8)
    return cluster.cluster_references(codes, words, counts, Threshold.parse(thr))


def test_singletons():
    group, centers = run([{1, 2}, {10, 11}, {20, 21}])
    assert group.tolist() == [0, 1, 2] and centers.tolist() == [0, 1, 2]


def test_center_is_the_most_connected_and_counts_are_updated():
    # 0-1, 1-2, 2-3 chain plus 3-4: degrees 1,2,2,2,1. Tie on degree -> smallest index (1).
    # Taking {0,1,2} leaves 3 with one neighbour (4): second cluster {3,4} centered at 3.
    fps = [{1, 2, 3, 4}, {3, 4, 5, 6}, {5, 6, 7, 8}, {7, 8, 9, 10}, {9, 10, 11, 12}]
    words, counts = make(fps)
    adj = cluster.adjacency(words, counts, Threshold.parse("0.3"))
    assert adj.sum(axis=1).tolist() == [1, 2, 2, 2, 1]
    assert cluster.butina(adj) == [(1, [0, 1, 2]), (3, [3, 4])]
    group, centers = run(fps, "0.3")
    assert group.tolist() == [0, 0, 0, 1, 1] and centers.tolist() == [1, 3]


def test_kinds_never_mix_and_groups_follow_center_order():
    words, counts = make([{1, 2}, {1, 2}, {1, 2}])
    codes = np.array([0, 1, 1], dtype=np.uint8)
    group, centers = cluster.cluster_references(codes, words, counts, Threshold.parse("0.5"))
    assert group.tolist() == [0, 1, 1] and centers.tolist() == [0, 1]


def test_group_id_format():
    assert cluster.format_group_id(0, cluster.group_id_width(3)) == "G0001"
    assert cluster.format_group_id(12344, cluster.group_id_width(20000)) == "G12345"
