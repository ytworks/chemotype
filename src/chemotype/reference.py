"""All-pairs reference implementation: the oracle every other path must equal.

Deliberately naive and independent of the optimized code: plain Python
integers, ``int.bit_count`` for popcount, ``fractions``-free cross products,
and a full loop over (target scaffold x group x reference). Use it on small
data only.

Adoption contract for target scaffold ``x`` and group ``G``:

    IDENTITY   (1)  G holds a reference with the same (kind, key) as x
    SIMILARITY (2)  max over same-kind references q in G of Tanimoto(x, q) >= threshold
    ONE_EDIT   (4)  an enabled rule turns some ring scaffold of G into x's key in one edit

``x`` is adopted when any of them holds; all that hold are OR-ed together. The
group maximum and the reference that attains it are always reported, even when
it is below the threshold (edit-only adoption). Ties go to the smallest
reference key in UTF-8 byte order.
"""

from __future__ import annotations

from dataclasses import dataclass

IDENTITY = 1
SIMILARITY = 2
ONE_EDIT = 4
REASON_NAMES = {IDENTITY: "IDENTITY", SIMILARITY: "SIMILARITY", ONE_EDIT: "ONE_EDIT"}


def reason_names(bits: int) -> list[str]:
    return [name for bit, name in REASON_NAMES.items() if bits & bit]


@dataclass(frozen=True)
class RefScaffold:
    kind: str
    key: str
    fp: bytes
    group: int  # 0-based group index


@dataclass(frozen=True)
class Hit:
    group: int
    kind: str
    key: str
    score_num: int
    score_den: int
    best_reference_key: str
    reasons: int


@dataclass(frozen=True)
class EditEvidence:
    group: int
    kind: str
    key: str
    rule: str
    source_key: str


def judge(refs: list[RefScaffold], targets, p: int, q: int,
          edit_table=()) -> tuple[list[Hit], list[EditEvidence]]:
    """Evaluate every target scaffold against every group.

    ``targets`` yields unique ``(kind, key, fp_bytes)``. ``edit_table`` yields
    ``(group, rule, source_key, edited_kind, edited_key)``. Results are sorted
    by (group, kind, key) and evidence by (group, kind, key, rule, source_key),
    keys compared as UTF-8 bytes.
    """
    groups: dict[int, list[tuple[RefScaffold, int, int]]] = {}
    for ref in refs:
        value = int.from_bytes(ref.fp, "little")
        groups.setdefault(ref.group, []).append((ref, value, value.bit_count()))
    edits: dict[tuple[str, str], list[tuple[int, str, str]]] = {}
    for group, rule, source_key, edited_kind, edited_key in edit_table:
        edits.setdefault((edited_kind, edited_key), []).append((group, rule, source_key))

    hits: list[Hit] = []
    evidence: list[EditEvidence] = []
    for kind, key, fp in targets:
        x = int.from_bytes(fp, "little")
        b = x.bit_count()
        for group, members in groups.items():
            reasons = 0
            best = None  # (num, den, reference key bytes, reference key)
            for ref, value, a in members:
                if ref.kind != kind:
                    continue
                if ref.key == key:
                    reasons |= IDENTITY
                c = (x & value).bit_count()
                den = a + b - c
                cand = (c, den, ref.key.encode("utf-8"), ref.key)
                if best is None:
                    best = cand
                else:
                    left, right = c * best[1], best[0] * den
                    if left > right or (left == right and cand[2] < best[2]):
                        best = cand
            if best is not None and best[0] * q >= p * best[1]:
                reasons |= SIMILARITY
            for edit_group, rule, source_key in edits.get((kind, key), ()):
                if edit_group == group:
                    reasons |= ONE_EDIT
                    evidence.append(EditEvidence(group, kind, key, rule, source_key))
            if reasons:
                hits.append(Hit(group, kind, key, best[0], best[1], best[3], reasons))
    hits.sort(key=lambda h: (h.group, h.kind, h.key.encode("utf-8")))
    evidence = sorted(set(evidence), key=lambda e: (
        e.group, e.kind, e.key.encode("utf-8"), e.rule, e.source_key.encode("utf-8")))
    return hits, evidence
