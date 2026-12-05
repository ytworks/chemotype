from chemotype import fpbits, reference
from chemotype.reference import IDENTITY, ONE_EDIT, SIMILARITY, RefScaffold


def fp(bits):
    return fpbits.pack_onbits(bits)


def test_group_maximum_not_center_decides():
    # Target is far from member A but identical in bits to member B of the same group.
    refs = [RefScaffold("RING", "A", fp(range(0, 10)), 0), RefScaffold("RING", "B", fp(range(8, 18)), 0)]
    hits, _ = reference.judge(refs, [("RING", "X", fp(range(8, 18)))], 3, 4)
    assert len(hits) == 1
    h = hits[0]
    assert (h.score_num, h.score_den, h.best_reference_key, h.reasons) == (10, 10, "B", SIMILARITY)


def test_same_fingerprint_different_key_is_not_identity():
    refs = [RefScaffold("RING", "A", fp({1, 2, 3}), 0)]
    hits, _ = reference.judge(refs, [("RING", "A", fp({1, 2, 3})), ("RING", "Z", fp({1, 2, 3}))], 3, 4)
    assert {h.key: h.reasons for h in hits} == {"A": IDENTITY | SIMILARITY, "Z": SIMILARITY}


def test_kinds_are_never_compared():
    refs = [RefScaffold("RING", "A", fp({1, 2, 3}), 0)]
    hits, _ = reference.judge(refs, [("ACYCLIC", "A", fp({1, 2, 3}))], 3, 4)
    assert hits == []


def test_tie_goes_to_smallest_reference_key_in_any_order():
    a = RefScaffold("RING", "b-key", fp({1, 2, 3, 4}), 0)
    b = RefScaffold("RING", "a-key", fp({1, 2, 5, 6}), 0)
    target = [("RING", "X", fp({1, 2, 3, 5}))]  # 3/5 with a, 3/5 with b
    for refs in ([a, b], [b, a]):
        hits, _ = reference.judge(refs, target, 1, 2)
        assert hits[0].best_reference_key == "a-key"
        assert (hits[0].score_num, hits[0].score_den) == (3, 5)


def test_edit_only_adoption_reports_the_group_maximum_from_another_member():
    # Edit source S shares nothing with the target; member M gives the best sub-threshold score.
    refs = [RefScaffold("RING", "S", fp(range(100, 110)), 0), RefScaffold("RING", "M", fp(range(0, 10)), 0)]
    table = [(0, "AROM_CH_N_1", "S", "RING", "X")]
    hits, evidence = reference.judge(refs, [("RING", "X", fp(range(5, 15)))], 3, 4, table)
    h = hits[0]
    assert h.reasons == ONE_EDIT
    assert (h.score_num, h.score_den, h.best_reference_key) == (5, 15, "M")
    assert [(e.rule, e.source_key) for e in evidence] == [("AROM_CH_N_1", "S")]


def test_a_target_can_belong_to_several_groups():
    refs = [RefScaffold("RING", "A", fp({1, 2, 3, 4}), 0), RefScaffold("RING", "B", fp({1, 2, 3, 5}), 1)]
    hits, _ = reference.judge(refs, [("RING", "X", fp({1, 2, 3}))], 3, 4)
    assert [(h.group, h.score_num, h.score_den) for h in hits] == [(0, 3, 4), (1, 3, 4)]
