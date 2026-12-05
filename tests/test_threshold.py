import pytest

from chemotype.errors import ScafError
from chemotype.threshold import Threshold


def test_parse_reduces_the_fraction():
    t = Threshold.parse("0.75")
    assert (t.p, t.q) == (3, 4)
    assert (Threshold.parse("0.650000").p, Threshold.parse("0.650000").q) == (13, 20)
    assert (Threshold.parse("1").p, Threshold.parse("1").q) == (1, 1)


@pytest.mark.parametrize("bad", [0.75, "0", "0.0", "1.5", "0.1234567", "abc", ".5", "-0.5", "1e-1"])
def test_parse_rejects(bad):
    with pytest.raises(ScafError) as err:
        Threshold.parse(bad)
    assert err.value.code == "CONFIG_INVALID"


def test_boundary_a_b_17():
    t = Threshold.parse("0.70")
    assert t.accept(17, 17, 14)       # 14/20 == 0.70
    assert not t.accept(17, 17, 13)   # 13/21
    assert t.accept(17, 17, 15)       # 15/19


def test_bounds_never_exclude_a_hit():
    for text in ["0.3", "0.65", "0.7", "0.75", "0.8", "1"]:
        t = Threshold.parse(text)
        for a in range(1, 60):
            lo, hi = t.bounds(a)
            for b in range(1, 140):
                best_c = min(a, b)  # the most common bits this pair could have
                assert t.accept(a, b, best_c) == (lo <= b <= hi)


def test_prefix_example_from_the_spec():
    t = Threshold.parse("0.8")
    assert 40 - t.min_common(40) + 1 == 9
