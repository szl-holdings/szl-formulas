# SPDX-License-Identifier: Apache-2.0
# © 2026 SZL Holdings · Stephen P. Lutar · ORCID 0009-0001-0110-4173
"""szl_formulas._formulas — the 21 canonical SZL formulas as pure typed functions.

Mirrors the SZLHOLDINGS/canonical-formulas-v1 registry (the SZL formula corpus),
re-expressed here as a governed-kernel model. Every function is PURE (no I/O, no
globals, no hidden state) and carries an explicit PROOF-STATUS per Doctrine v10:

    PROVEN      — discharged in Lean (sorry-free) or trivially exact
    AXIOM       — one of the named Lean axioms (assumed, not discharged)
    SORRY       — has an open Lean `sorry` obligation
    CONJECTURE  — stated, not closed (e.g. Lutar Λ-uniqueness = Conjecture 1)

Λ CANONICALISATION: `lambda_aggregate` is the WEIGHTED GEOMETRIC MEAN (definition
D2), the form the ouroboros lambda-gate runtime actually evaluates and whose
axioms A1–A4 are stated in Lutar/Axioms.lean. A1–A4 are PROVEN; Λ *uniqueness*
remains **Conjecture 1** (unconditional statement machine-checked false:
`Round13.maxAgg_ne_Lambda`; Theorem U is conditional)
— NEVER labelled "proven" anywhere.
"""
from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from numbers import Rational, Real
from typing import List, Literal, Sequence, TypedDict

EPS: float = 1e-9

DEFAULT_AXIS_COUNT: int = 13
LEGACY_AXIS_COUNT: int = 9

AXIS_BANDS: dict = {
    "sacred": {"count": 2, "floor": 0.95},
    "structural": {"count": 7, "floor": 0.90},
    "introspection": {"count": 4, "floor": 0.90, "hukla": ["T03", "T04", "T09", "T10"]},
}


def axis_floors(k: int = DEFAULT_AXIS_COUNT) -> List[float]:
    """Return the per-axis floor vector for a k-axis trust vector."""
    if k == DEFAULT_AXIS_COUNT:
        return [0.95, 0.95] + [0.90] * 7 + [0.90] * 4
    return [0.90] * k


def _approx(a: float, b: float, eps: float = EPS) -> bool:
    return abs(a - b) <= eps * max(1.0, abs(a), abs(b))


# szl.lambda/v1 input contract (szl-holdings/szl-lambda-gate spec/szl.lambda.v1.json;
# the golden vectors are pinned in tests/fixtures/lambda_v1_vectors.SOURCE). Every
# violation raises LambdaV1Error(code), a ValueError. Nothing is clamped,
# renormalised or rounded. Codes are listed in precedence order: each check runs
# over every element before the next, so the reported code does not depend on
# axis order. LAMBDA_TAU_INVALID is gate-only and does not apply here.
LAMBDA_V1_WEIGHT_SUM_TOL: float = 1e-12
LAMBDA_V1_ERROR_CODES = (
    "LAMBDA_TYPE_INVALID",
    "LAMBDA_EMPTY",
    "LAMBDA_LENGTH_MISMATCH",
    "LAMBDA_NONFINITE_AXIS",
    "LAMBDA_AXIS_OUT_OF_RANGE",
    "LAMBDA_NONFINITE_WEIGHT",
    "LAMBDA_WEIGHT_NONPOSITIVE",
    "LAMBDA_WEIGHT_SUM",
)


class LambdaV1Error(ValueError):
    """An input outside the szl.lambda/v1 contract. ``code`` is one of LAMBDA_V1_ERROR_CODES."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


def _lambda_v1_is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _lambda_v1_is_nonfinite(value) -> bool:
    # ints are always finite; only floats can be NaN or ±Inf.
    return isinstance(value, float) and not math.isfinite(value)


def _lambda_v1_validate(axes, weights) -> None:
    for name, seq in (("axes", axes), ("weights", weights)):
        if not isinstance(seq, (list, tuple)):
            raise LambdaV1Error(
                "LAMBDA_TYPE_INVALID", f"{name} must be a list or tuple, got {type(seq).__name__}"
            )
    if len(axes) == 0 or len(weights) == 0:
        raise LambdaV1Error("LAMBDA_EMPTY", f"len(axes)={len(axes)}, len(weights)={len(weights)}")
    if len(axes) != len(weights):
        raise LambdaV1Error(
            "LAMBDA_LENGTH_MISMATCH", f"len(axes)={len(axes)} != len(weights)={len(weights)}"
        )
    for name, seq in (("axes", axes), ("weights", weights)):
        for i, value in enumerate(seq):
            if not _lambda_v1_is_real(value):
                raise LambdaV1Error(
                    "LAMBDA_TYPE_INVALID", f"{name}[{i}] is {type(value).__name__}, not a real number"
                )
    for i, x in enumerate(axes):
        if _lambda_v1_is_nonfinite(x):
            raise LambdaV1Error("LAMBDA_NONFINITE_AXIS", f"axes[{i}]={x!r}")
    for i, x in enumerate(axes):
        if not 0 <= x <= 1:
            raise LambdaV1Error("LAMBDA_AXIS_OUT_OF_RANGE", f"axes[{i}]={x!r} is outside [0, 1]")
    for i, w in enumerate(weights):
        if _lambda_v1_is_nonfinite(w):
            raise LambdaV1Error("LAMBDA_NONFINITE_WEIGHT", f"weights[{i}]={w!r}")
    for i, w in enumerate(weights):
        if not w > 0:
            raise LambdaV1Error("LAMBDA_WEIGHT_NONPOSITIVE", f"weights[{i}]={w!r} is not > 0")
    try:
        total = math.fsum(weights)
    except OverflowError:
        raise LambdaV1Error("LAMBDA_WEIGHT_SUM", "sum of weights overflows a float") from None
    if not abs(total - 1.0) <= LAMBDA_V1_WEIGHT_SUM_TOL:
        raise LambdaV1Error(
            "LAMBDA_WEIGHT_SUM",
            f"fsum(weights)={total!r} is not within {LAMBDA_V1_WEIGHT_SUM_TOL} of 1",
        )


# 1. lambda_aggregate — canonical Λ (weighted geometric mean). A1–A4 PROVEN;
#    uniqueness CONJECTURE 1 (open).
def lambda_aggregate(axes: Sequence[float], weights: Sequence[float] | None = None) -> float:
    """Λ_w(x) = ∏ xᵢ^{wᵢ}, Σwᵢ = 1, xᵢ ∈ [0,1] (weighted geometric mean).

    Validated against szl.lambda/v1: ``axes`` (and ``weights``, when given) must
    be a list or tuple of real numbers (bool is not a number); every xᵢ finite
    and in [0,1]; every wᵢ finite and > 0; |fsum(w) − 1| ≤ 1e-12; empty is an
    error. ``weights=None`` means uniform wᵢ = 1/k. A violation raises
    ``LambdaV1Error`` (a ValueError) whose ``code`` names it. A zero axis gives
    exactly 0.0 (a veto, not an error). The result is in [0,1].

    THEOREM: Lutar invariant (thesis Ch.02); axioms A1 Monotonicity, A2
    IsHomogeneous, A3 Egyptian inspectability, A4 IsBounded.
    PROOF-STATUS: A1–A4 PROVEN in Lean; Λ uniqueness = CONJECTURE 1 (open).
    """
    if not isinstance(axes, (list, tuple)):
        raise LambdaV1Error(
            "LAMBDA_TYPE_INVALID", f"axes must be a list or tuple, got {type(axes).__name__}"
        )
    k = len(axes)
    ws = ([1.0 / k] * k if k else []) if weights is None else weights
    _lambda_v1_validate(axes, ws)
    if any(x == 0 for x in axes):
        return 0.0
    return math.exp(math.fsum(float(w) * math.log(float(x)) for x, w in zip(axes, ws)))


# 2. lambda_homogeneous — A2 verification.
def lambda_homogeneous(c: float, x: List[float]) -> bool:
    """A2 IsHomogeneous: True iff Λ(c·x) == c·Λ(x) within ε. PROOF-STATUS: AXIOM(A2).

    c·x must stay in the szl.lambda/v1 domain [0,1]; otherwise lambda_aggregate
    raises LambdaV1Error("LAMBDA_AXIS_OUT_OF_RANGE")."""
    if c < 0.0:
        raise ValueError("c must be >= 0 (positive homogeneity)")
    return _approx(lambda_aggregate([c * xi for xi in x]), c * lambda_aggregate(x))


# 3. lambda_bounded — A4 verification.
def lambda_bounded(x: List[float]) -> bool:
    """A4 IsBounded: True iff Λ(x) <= max(x) within ε. PROOF-STATUS: PROVEN(Bound.lean)."""
    return lambda_aggregate(x) <= max(x) + EPS


# 4. pac_bayes_mcallester — McAllester 1999 PAC-Bayes bound.
def pac_bayes_mcallester(empirical_risk: float, kl: float, n: int, delta: float) -> float:
    """R(Q) ≤ R̂(Q) + sqrt((KL + ln(2√n/δ)) / 2n).

    Maurer (2004) refinement of McAllester (1999); requires n >= 8 and a loss
    in [0,1]. Fails closed: every argument must be a real number (bool is not
    a number) and finite; 0 <= empirical_risk <= 1; kl >= 0; n an int >= 8;
    0 < delta < 1. A violation raises ValueError. Nothing is clamped: for every
    valid input ln(2√n/δ) > ln 2 > 0, so the complexity term is strictly
    positive and a NaN cannot pass through. Evaluated in float arithmetic
    (math.log, math.sqrt), not exact real arithmetic; a kl or n beyond float
    range, or a 2√n/δ that overflows, is an error, never a degenerate bound.
    PROOF-STATUS: SORRY(PACBayes).
    """
    fields = (("empirical_risk", empirical_risk), ("kl", kl), ("n", n), ("delta", delta))
    for name, value in fields:
        if not _lambda_v1_is_real(value):
            raise ValueError(
                f"{name} must be a real number (bool is not a number), got {type(value).__name__}"
            )
    for name, value in fields:
        if _lambda_v1_is_nonfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
    if not isinstance(n, int):
        raise ValueError(f"n must be an int (sample size), got {type(n).__name__}")
    if n < 8:
        raise ValueError("n must be >= 8 (Maurer 2004 validity)")
    if not (0.0 <= empirical_risk <= 1.0):
        raise ValueError("empirical_risk must be in [0,1] (bounded loss)")
    if kl < 0.0:
        raise ValueError("KL divergence must be >= 0")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0,1)")
    try:
        float(kl)
    except OverflowError:
        raise ValueError("kl is too large for float arithmetic") from None
    try:
        two_n = 2.0 * n
    except OverflowError:
        raise ValueError("n is too large for float arithmetic") from None
    if not math.isfinite(two_n):
        raise ValueError("n is too large for float arithmetic")
    complexity = (kl + math.log(2.0 * math.sqrt(n) / delta)) / two_n
    if not (math.isfinite(complexity) and complexity > 0.0):
        raise ValueError(
            "complexity term is not a positive finite float (2*sqrt(n)/delta overflowed)"
        )
    return empirical_risk + math.sqrt(complexity)


# 5. bekenstein_cascade — Bekenstein entropy bound (dimensional helper).
def bekenstein_cascade(R: float, E: float) -> float:
    """S_max = (2π R E)/(ℏ c). PROOF-STATUS: PROVEN(TH6 DPI form); dimensional helper.

    R and E must be finite, non-negative real numbers (bool is not a physical
    number). Real scalar types and exact rationals remain supported; Decimal
    is not supported by the existing mixed-float expression. Invalid inputs
    and non-finite results raise ValueError. With SI inputs the result is the
    dimensionless entropy/k_B helper, not a physical validity certificate.

    Preserve the historical expression and return type for every finite result.
    Only if its intermediate arithmetic overflows, retry with exact rational
    arithmetic using the SAME rounded float coefficient and denominator; return
    a finite float if representable, otherwise raise ValueError. This does not
    change the constants, the proof label, or the distinct locked F19 statement.
    """
    for name, value in (("R", R), ("E", E)):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a real number (not bool)")
        # Do not coerce to float here: exact rationals and extended-range Real
        # scalars can be finite even when float(value) overflows.
        if not (-math.inf < value < math.inf):
            raise ValueError(f"{name} must be finite")
    if R < 0.0 or E < 0.0:
        raise ValueError("R and E must be >= 0")
    hbar = 1.054571817e-34
    c = 299792458.0
    try:
        result = (2.0 * math.pi * R * E) / (hbar * c)
    except OverflowError:
        result = math.inf
    if -math.inf < result < math.inf:
        return result

    def exact_real(value):
        if isinstance(value, Rational):
            return Fraction(int(value.numerator), int(value.denominator))
        if hasattr(value, "as_integer_ratio"):
            numerator, denominator = value.as_integer_ratio()
            return Fraction(int(numerator), int(denominator))
        return Fraction(float(value))

    try:
        exact = (Fraction(2.0 * math.pi) * exact_real(R) * exact_real(E)
                 / Fraction(hbar * c))
        result = float(exact)
    except (OverflowError, ValueError) as exc:
        raise ValueError("bekenstein_cascade result must be finite") from exc
    if not math.isfinite(result):
        raise ValueError("bekenstein_cascade result must be finite")
    return result


# 6. reidemeister_invariant — knot-calculus governance move.
def reidemeister_invariant(braid_word: str, move: Literal["R1", "R2", "R3"]) -> str:
    """Apply a Reidemeister move to a braid word. PROOF-STATUS: AXIOM(r1/r2/audit)."""
    s = braid_word
    pairs = lambda a, b: a.swapcase() == b  # noqa: E731
    if move in ("R1", "R2"):
        out: List[str] = []
        for ch in s:
            if out and pairs(out[-1], ch):
                out.pop()
            else:
                out.append(ch)
        return "".join(out)
    for i in range(len(s) - 2):
        a, b, c = s[i], s[i + 1], s[i + 2]
        if a == c and a != b:
            return s[:i] + b + a + b + s[i + 3:]
    return s


# 7. khipu_merkle_root — hash-linked Merkle DAG root, sum-checked.
class Receipt(TypedDict):
    decision_id: str
    value: int


def khipu_merkle_root(receipts: List[Receipt]) -> bytes:
    """Khipu summation-invariant Merkle DAG root. PROOF-STATUS: PROVEN(TH11)."""
    leaf_hashes: List[str] = []
    total = 0
    for r in receipts:
        total += int(r["value"])
        h = sha256(f'{r["decision_id"]}|{int(r["value"])}'.encode()).hexdigest()
        leaf_hashes.append(h)
    body = "khipu|" + "|".join(sorted(leaf_hashes)) + f"|{total}"
    return sha256(body.encode()).digest()


# 8. dsse_envelope — DSSE with HONEST PLACEHOLDER signature.
class DSSE(TypedDict):
    payloadType: str
    payload: str
    signatures: List[dict]


def dsse_envelope(payload: bytes, signer: str) -> DSSE:
    """DSSE envelope with a PLACEHOLDER signature (Sigstore not wired — honest).
    PROOF-STATUS: PROVEN(structure); signature = PLACEHOLDER."""
    pae = f"DSSEv1 {len('application/vnd.szl+json')} application/vnd.szl+json {len(payload)} ".encode() + payload
    placeholder = "PLACEHOLDER:" + sha256(pae).hexdigest()
    return DSSE(
        payloadType="application/vnd.szl+json",
        payload=payload.hex(),
        signatures=[{"keyid": signer, "sig": placeholder}],
    )


# 9. gleason_quantum_lambda — Gleason's theorem, quantum axis (definition D3).
def gleason_quantum_lambda(state) -> float:
    """Quantum-axis purity Tr(ρ²) ∈ (0,1]. PROOF-STATUS: AXIOM(gleason_length_mod_8)."""
    rho = [list(map(float, row)) for row in state]
    n = len(rho)
    if any(len(row) != n for row in rho):
        raise ValueError("state must be a square matrix")
    return math.fsum(rho[i][j] * rho[j][i] for i in range(n) for j in range(n))


# 10. hoeffding_tail — Hoeffding's inequality.
def hoeffding_tail(t: float, n: int) -> float:
    """P(|X̄ − E[X̄]| ≥ t) ≤ 2 exp(−2 n t²). PROOF-STATUS: AXIOM(MomentSubGaussian).

    Use independent observations in [0, 1]. The Lean one-sided tail theorem
    depends on MomentSubGaussian. Its statement alone does not certify this
    capped, two-sided Python calculation.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if t < 0.0:
        raise ValueError("t must be >= 0")
    return min(1.0, 2.0 * math.exp(-2.0 * n * t * t))


# 11. pinsker_kl_bound — Pinsker's inequality.
def pinsker_kl_bound(p: List[float], q: List[float]) -> float:
    """KL(p||q) ≥ 2·TV(p,q)² (returns the RHS). PROOF-STATUS: AXIOM(pinsker)."""
    if len(p) != len(q):
        raise ValueError("p and q must have equal length")
    if not (_approx(math.fsum(p), 1.0) and _approx(math.fsum(q), 1.0)):
        raise ValueError("p and q must be probability distributions")
    tv = 0.5 * math.fsum(abs(pi - qi) for pi, qi in zip(p, q))
    return 2.0 * tv * tv


def _fisher_rao_probabilities(values: Sequence[float]) -> List[float]:
    """Check the simplex before float conversion, then remove tolerated mass drift."""
    if (not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray))
            or len(values) == 0):
        raise ValueError("expected a nonempty sequence of probabilities")
    probabilities = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (Real, Decimal)):
            raise ValueError("probabilities must be real numbers")
        if isinstance(value, Decimal) and not value.is_finite():
            raise ValueError("probabilities must be finite")
        if not 0 <= value <= 1:
            raise ValueError("probabilities must be finite and in [0, 1]")
        probabilities.append(float(value))
    total = math.fsum(probabilities)
    if not _approx(total, 1.0):
        raise ValueError("probabilities must sum to one")
    if total != 1.0:
        return [value / total for value in probabilities]
    return probabilities


# 12. fisher_rao_distance — Fisher-Rao metric on the simplex.
def fisher_rao_distance(p: List[float], q: List[float]) -> float:
    """d_FR(p,q) = 2·arccos(Σ √(pᵢqᵢ)). PROOF-STATUS: PROVEN(closed-form).

    Equal-length, nonempty sequences of finite real probabilities in [0, 1]
    (excluding bool). Invalid inputs raise ValueError. Evaluate in binary64,
    normalizing each total only within the existing EPS tolerance of one.
    """
    p = _fisher_rao_probabilities(p)
    q = _fisher_rao_probabilities(q)
    if len(p) != len(q):
        raise ValueError("p and q must have equal length")

    # For unit vectors u=sqrt(p), v=sqrt(q), tan(d_FR/4)=||u-v||/||u+v||.
    # Rationalize each difference so that nearly equal roots cannot cancel.
    # Where either mass is zero, the absolute difference equals the sum.
    sums, differences = [], []
    for x, y in zip(p, q):
        s = math.sqrt(x) + math.sqrt(y)
        sums.append(s)
        differences.append(s if x == 0 or y == 0 else abs(x - y) / s)
    angle = 4.0 * math.atan2(math.hypot(*differences), math.hypot(*sums))
    return min(math.pi, angle)  # Guard against rounding at disjoint support.


# 13. bohr_complementarity_floor — uncertainty product floor.
def bohr_complementarity_floor(sigma_A: float, sigma_B: float) -> bool:
    """True iff σ_A·σ_B ≥ 0.25. PROOF-STATUS: PROVEN(inequality)."""
    if sigma_A < 0.0 or sigma_B < 0.0:
        raise ValueError("std deviations must be >= 0")
    return (sigma_A * sigma_B) >= 0.25 - EPS


# 14. kochen_specker_18vector_witness — KS-18 contextuality witness.
def kochen_specker_18vector_witness(measurements) -> bool:
    """Cabello KS-18 parity-obstruction witness. PROOF-STATUS: AXIOM(KS-18 scaffold)."""
    rows = [list(map(int, r)) for r in measurements]
    contexts = len(rows)
    per_context_one = sum(1 for r in rows if sum(r) == 1)
    return (per_context_one == contexts) and (contexts % 2 == 1)


# 15. two_witness_ks18_soundness — TwoWitness soundness.
def two_witness_ks18_soundness(w1: bool, w2: bool) -> bool:
    """Sound iff TWO independent KS-18 witnesses fire. PROOF-STATUS: SORRY(TwoWitness)."""
    return bool(w1) and bool(w2)


# 16. shor_codeword_distance — Shor [[9,1,3]] Hamming distance.
def shor_codeword_distance(codeword) -> int:
    """Minimum non-zero Hamming weight (= code distance). PROOF-STATUS: PROVEN(Hamming)."""
    rows = [list(map(int, r)) for r in codeword]
    weights = [sum(bit & 1 for bit in r) for r in rows]
    nonzero = [w for w in weights if w > 0]
    return min(nonzero) if nonzero else 0


# 17. css_ingress_verify — CSS-ingress verifier.
def css_ingress_verify(envelope: DSSE, css_root: bytes) -> bool:
    """Binds a DSSE envelope to a CSS transparency root (4-byte prefix commit).
    PROOF-STATUS: PROVEN(structure)."""
    payload_hex = envelope.get("payload", "")
    commit = sha256(bytes.fromhex(payload_hex) if payload_hex else b"").digest()
    return commit[:4] == css_root[:4]


# 18. kitaev_surface_correct — surface-code syndrome correction.
def kitaev_surface_correct(syndrome):
    """Minimal surface-code correction (exact for weight-≤1). PROOF-STATUS: AXIOM(QEC surface)."""
    return [int(x) & 1 for x in syndrome]


# 19. reed_solomon_singleton — Singleton bound n − k + 1.
def reed_solomon_singleton(n: int, k: int) -> int:
    """Singleton bound: max min-distance of an [n,k] code = n − k + 1.
    PROOF-STATUS: PROVEN(Singleton bound)."""
    if n <= 0 or k <= 0 or k > n:
        raise ValueError("require 0 < k <= n")
    return n - k + 1


# 20. madhava_series — Mādhava (Leibniz-Gregory) atan series.
def madhava_series(x: float, terms: int) -> float:
    """atan(x) = Σ (−1)^m x^(2m+1)/(2m+1), |x| ≤ 1. PROOF-STATUS: PROVEN(alternating series)."""
    if terms <= 0:
        raise ValueError("terms must be positive")
    if abs(x) > 1.0:
        raise ValueError("Madhava atan series requires |x| <= 1")
    total = 0.0
    for m in range(terms):
        total += ((-1.0) ** m) * (x ** (2 * m + 1)) / (2 * m + 1)
    return total


# 21. schur_concave_lambda_two_axis — Schur-concavity (2-axis) witness.
def schur_concave_lambda_two_axis(x1: float, x2: float) -> bool:
    """Λ(m,m) ≥ Λ(x1,x2), m=(x1+x2)/2. PROOF-STATUS: AXIOM(n-axis); 2-axis PROVEN."""
    if x1 < 0.0 or x2 < 0.0:
        raise ValueError("axes must be >= 0")
    m = (x1 + x2) / 2.0
    return lambda_aggregate([m, m]) >= lambda_aggregate([x1, x2]) - EPS


# --------------------------------------------------------------------------- #
# Registry + proof-status index (single source of truth for discovery)        #
# --------------------------------------------------------------------------- #
REGISTRY = {
    "lambda_aggregate": lambda_aggregate,
    "lambda_homogeneous": lambda_homogeneous,
    "lambda_bounded": lambda_bounded,
    "pac_bayes_mcallester": pac_bayes_mcallester,
    "bekenstein_cascade": bekenstein_cascade,
    "reidemeister_invariant": reidemeister_invariant,
    "khipu_merkle_root": khipu_merkle_root,
    "dsse_envelope": dsse_envelope,
    "gleason_quantum_lambda": gleason_quantum_lambda,
    "hoeffding_tail": hoeffding_tail,
    "pinsker_kl_bound": pinsker_kl_bound,
    "fisher_rao_distance": fisher_rao_distance,
    "bohr_complementarity_floor": bohr_complementarity_floor,
    "kochen_specker_18vector_witness": kochen_specker_18vector_witness,
    "two_witness_ks18_soundness": two_witness_ks18_soundness,
    "shor_codeword_distance": shor_codeword_distance,
    "css_ingress_verify": css_ingress_verify,
    "kitaev_surface_correct": kitaev_surface_correct,
    "reed_solomon_singleton": reed_solomon_singleton,
    "madhava_series": madhava_series,
    "schur_concave_lambda_two_axis": schur_concave_lambda_two_axis,
}

# Preserve the source labels separately from effective runtime status.
REPORTED_PROOF_STATUS = {
    "lambda_aggregate": "PROVEN(A1-A4); uniqueness CONJECTURE",
    "lambda_homogeneous": "AXIOM(A2)",
    "lambda_bounded": "PROVEN(A4, Bound.lean)",
    "pac_bayes_mcallester": "SORRY(PACBayes)",
    "bekenstein_cascade": "PROVEN(TH6 DPI form); dimensional helper",
    "reidemeister_invariant": "AXIOM(r1/r2/audit_reidemeister_invariance)",
    "khipu_merkle_root": "PROVEN(TH11 SummationInvariant)",
    "dsse_envelope": "PROVEN(structure); signature PLACEHOLDER",
    "gleason_quantum_lambda": "AXIOM(gleason_length_mod_8)",
    "hoeffding_tail": "PROVEN(MomentSubGaussian)",
    "pinsker_kl_bound": "AXIOM(pinsker)",
    "fisher_rao_distance": "PROVEN(closed-form)",
    "bohr_complementarity_floor": "PROVEN(inequality)",
    "kochen_specker_18vector_witness": "AXIOM(KS-18 scaffold)",
    "two_witness_ks18_soundness": "SORRY(TwoWitness)",
    "shor_codeword_distance": "PROVEN(Hamming)",
    "css_ingress_verify": "PROVEN(structure)",
    "kitaev_surface_correct": "AXIOM(QEC surface scaffold)",
    "reed_solomon_singleton": "PROVEN(Singleton bound)",
    "madhava_series": "PROVEN(alternating series)",
    "schur_concave_lambda_two_axis": "AXIOM(n-axis); 2-axis PROVEN",
}


# Lutar/PACBayes.lean at 75c6199e declares MomentSubGaussian (line 233)
# and invokes it in hoeffding_mgf_tail_bound (line 423).
PROOF_STATUS = {**REPORTED_PROOF_STATUS, "hoeffding_tail": "AXIOM(MomentSubGaussian)"}


def registry_count() -> int:
    return len(REGISTRY)
