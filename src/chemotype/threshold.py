"""Exact integer Tanimoto thresholds.

A threshold is given as a finite decimal *string* and turned into a reduced
fraction ``p/q``. Every accept/reject decision is an integer comparison, so the
CPU kernel, the GPU kernel, the inverted index and the reference
implementation cannot disagree at a boundary.

With ``a`` and ``b`` the ON-bit counts of reference and target and ``c`` the
number of common bits:

    lo = ceil(p*a / q)            hi = floor(q*a / p)      (b outside [lo, hi] cannot hit)
    accept  <=>  (p + q) * c >= p * (a + b)                (c/(a+b-c) >= p/q)
    score   =   c / (a + b - c)                            (stored unreduced)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from .errors import ScafError

_DECIMAL = re.compile(r"^(?:0|1)(?:\.\d{1,6})?$")


@dataclass(frozen=True)
class Threshold:
    text: str
    p: int
    q: int

    @classmethod
    def parse(cls, text, what: str = "threshold") -> "Threshold":
        if not isinstance(text, str):
            raise ScafError(
                "CONFIG_INVALID",
                f"{what} must be a quoted decimal string, got {type(text).__name__} {text!r}",
                hint=f'Write it with quotes, e.g. {what}: "0.75". Floats are rejected so the '
                     "threshold is exact.",
            )
        text = text.strip()
        if not _DECIMAL.match(text):
            raise ScafError(
                "CONFIG_INVALID",
                f"{what} {text!r} is not a decimal in (0, 1] with at most 6 fractional digits",
                hint='Examples of valid values: "0.75", "0.650000", "1".',
            )
        frac = Fraction(text)
        if not 0 < frac <= 1:
            raise ScafError("CONFIG_INVALID", f"{what} {text!r} must satisfy 0 < t <= 1")
        return cls(text=text, p=frac.numerator, q=frac.denominator)

    def bounds(self, a: int) -> tuple[int, int]:
        """Inclusive range of target ON-bit counts that can reach the threshold."""
        return (self.p * a + self.q - 1) // self.q, (self.q * a) // self.p

    def min_common(self, a: int) -> int:
        """Smallest number of common bits any hit of a reference with ``a`` bits has."""
        return (self.p * a + self.q - 1) // self.q

    def accept(self, a: int, b: int, c: int) -> bool:
        return (self.p + self.q) * c >= self.p * (a + b)

    def to_json(self) -> dict:
        return {"text": self.text, "p": self.p, "q": self.q}


def score_gt(num1: int, den1: int, num2: int, den2: int) -> bool:
    """num1/den1 > num2/den2 by integer cross product."""
    return num1 * den2 > num2 * den1


def score_eq(num1: int, den1: int, num2: int, den2: int) -> bool:
    return num1 * den2 == num2 * den1
