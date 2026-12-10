# SPDX-License-Identifier: Apache-2.0
"""Fisher-Rao regression cases for the source and both generated Hub variants."""
import importlib.util
import math
import sys
from decimal import Decimal
from fractions import Fraction

import pytest


COPIES = ["torch-ext", "build/torch-cpu", "build/torch-universal"]


@pytest.fixture(scope="module", params=COPIES)
def package(request, shipped_root):
    path = shipped_root(request.param) / "szl_formulas"
    name = "_fr_distance_" + str(COPIES.index(request.param))
    spec = importlib.util.spec_from_file_location(
        name, path / "__init__.py", submodule_search_locations=[str(path)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_close_binary_distributions_keep_their_distance(package):
    # For p=(1/2,1/2), q=(1/2+t,1/2-t), cos(d) = sqrt(1-4t²).
    # Hence d=asin(2t). At t=2^-26 the old rounded overlap became 1.
    distance = package.fisher_rao_distance
    p = [0.5, 0.5]
    previous = math.inf
    for k in range(2, 54):
        t = 2.0 ** -k
        q = [0.5 + t, 0.5 - t]
        expected = math.asin(2 * t)
        actual = distance(p, q)
        assert 0 < actual < previous, k
        assert abs(actual - expected) <= 6 * math.ulp(expected), k
        assert actual == distance(q, p)
        previous = actual


@pytest.mark.parametrize("p,q,expected", [
    ([1], [1], 0.0),
    ((0, 1, 0), [1, 0, 0], math.pi),
    ([0.3, 0.7, 0], [0, 0, 1], math.pi),
    ([0, 1, 0], [0.5, 0.5, 0], math.pi / 2),
    ([0.25] * 4, [1, 0, 0, 0], 2 * math.pi / 3),
    ([Fraction(1, 2), 0.5], [Decimal("0.5"), 0.5], 0.0),
])
def test_simplex_geometry(package, p, q, expected):
    distance = package.REGISTRY["fisher_rao_distance"]
    assert distance is package.fisher_rao_distance
    assert package.proof_status("fisher_rao_distance") == "PROVEN(closed-form)"
    assert distance(p, p) == 0.0
    assert distance(q, q) == 0.0
    actual = distance(p, q)
    assert actual == distance(q, p)
    assert 0.0 <= actual <= math.pi
    assert abs(actual - expected) <= 4 * math.ulp(expected)


def test_subnormal_mass_survives_at_boundary(package):
    tiny = math.ulp(0.0)
    expected = 2 * math.sqrt(tiny)
    actual = package.fisher_rao_distance([1.0, tiny, 0], [1.0, 0, 0])
    assert actual == expected


def test_roundoff_in_unit_mass_is_normalized_without_mutation(package):
    d = package.fisher_rao_distance
    p = [0.5 - package.EPS / 8] * 2
    before = p.copy()
    assert d(p, [0.5, 0.5]) == 0.0
    assert p == before
    with pytest.raises(ValueError):
        d([0.5 - package.EPS] * 2, p)


@pytest.mark.parametrize("bad", [
    None, "10", b"\x01\x00", [True, 0], [False, 1], [1j, 0], ["1", 0],
    [math.inf, 0], [-math.inf, 1], [math.nan, 1], [Decimal("sNaN"), 1],
    [10**400, 0], [0, 0], [0.25, 0.25], [-1e-12, 1.0], [1 + 1e-12, 0],
    [Fraction(-1, 10**400), 1], [1.25, -0.25],
])
def test_reject_invalid_components_on_either_side(package, bad):
    for p, q in ((bad, [1, 0]), ([1, 0], bad)):
        with pytest.raises(ValueError):
            package.fisher_rao_distance(p, q)


def test_empty_or_mismatched_vectors(package):
    with pytest.raises(ValueError):
        package.fisher_rao_distance([], [])
    with pytest.raises(ValueError):
        package.fisher_rao_distance([1], [1, 0])


def test_governed_step_rejects_negative_mass_before_receipt(package):
    name = "fisher_rao_distance"
    result = package.run_governed_loop([
        {"formula_name": name, "args": [[-0.25, 1.25], [0, 1]]}
    ])
    assert result["halted"]
    assert result["halt_reason"].startswith(f"step 0 ({name}) raised:")
    assert result["receipts"] == []
