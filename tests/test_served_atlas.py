# SPDX-License-Identifier: Apache-2.0
"""Exercise the publisher hook on deliberately inconsistent served metadata."""
from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path

import pytest
import szl_formulas as kernel

smoke = runpy.run_path(str(Path(__file__).resolve().parents[1] / "hf/kernel_smoke.py"))["smoke"]


def serve(monkeypatch, atlas, *, refresh=True):
    if refresh:
        core = dict(atlas)
        core.pop("payload_sha256")
        raw = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
        atlas["payload_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    monkeypatch.setattr(kernel, "load_formula_atlas", lambda: atlas)


def test_served_atlas_accepts_reordering(monkeypatch):
    atlas = kernel.load_formula_atlas()
    atlas["executable_formulas"].reverse()
    atlas["authority"]["locked_proven_ids"].reverse()
    serve(monkeypatch, atlas)
    assert smoke(kernel)["atlas_attributed"] == 30


def test_stale_digest_fails(monkeypatch):
    atlas = kernel.load_formula_atlas()
    atlas["payload_sha256"] = "0" * 64
    serve(monkeypatch, atlas, refresh=False)
    with pytest.raises(AssertionError, match="digest"):
        smoke(kernel)


@pytest.mark.parametrize("change", ["duplicate", "extra", "missing", "blank", "non-string", "lookalike"])
def test_rejects_invalid_served_names(monkeypatch, change):
    atlas = kernel.load_formula_atlas()
    rows = atlas["executable_formulas"]
    if change == "extra":
        rows.append(dict(rows[0], name="unexpected"))
    elif change == "missing":
        rows.pop()
    else:
        rows[0]["name"] = {
            "duplicate": rows[1]["name"], "blank": " ", "non-string": [],
            "lookalike": rows[0]["name"] + "\u200b",
        }[change]
    serve(monkeypatch, atlas)
    with pytest.raises(AssertionError, match="exactly once"):
        smoke(kernel)


@pytest.mark.parametrize("location", ["atlas", "reported", "listing", "lookup"])
def test_rejects_diverging_status_paths(monkeypatch, location):
    atlas = kernel.load_formula_atlas()
    if location == "atlas":
        row = next(r for r in atlas["executable_formulas"] if r["name"] == "hoeffding_tail")
        row["proof_status"] = kernel.REPORTED_PROOF_STATUS["hoeffding_tail"]
        serve(monkeypatch, atlas)
    elif location == "reported":
        monkeypatch.setattr(kernel, "REPORTED_PROOF_STATUS", dict(kernel.PROOF_STATUS))
    elif location == "listing":
        rows = kernel.list_formulas()
        rows[0]["proof_status"] = "incorrect"
        monkeypatch.setattr(kernel, "list_formulas", lambda: rows)
    else:
        lookup = kernel.proof_status
        monkeypatch.setattr(kernel, "proof_status", lambda n: "incorrect" if n == "lambda_bounded" else lookup(n))
    with pytest.raises(AssertionError, match="proof (status|labels)"):
        smoke(kernel)


@pytest.mark.parametrize("change", ["duplicate", "count", "mapping", "membership", "admission"])
def test_rejects_changed_authority(monkeypatch, change):
    atlas = kernel.load_formula_atlas()
    authority = atlas["authority"]
    if change == "duplicate":
        authority["locked_proven_ids"].append("F4")
    elif change == "count":
        authority["locked_proven_count"] = 9
    elif change == "mapping":
        authority["lean_theorem_to_python_function_mapping"] = "VERIFIED"
    elif change == "membership":
        atlas["attributed_formulas"][0]["locked_proven_membership"] = "INFERRED"
    else:
        row = next(r for r in atlas["attributed_formulas"] if r["class"] == "CONJECTURE")
        row["admission"] = "EXECUTE"
    serve(monkeypatch, atlas)
    with pytest.raises(AssertionError, match="locked ids|authority"):
        smoke(kernel)


@pytest.mark.parametrize("value", [0, None, True, "false", "missing"])
def test_reference_authority_requires_explicit_false(monkeypatch, value):
    reference = kernel.load_locked_formula_reference()
    if value == "missing":
        del reference["authority"]["execution"]
    else:
        reference["authority"]["execution"] = value
    monkeypatch.setattr(kernel, "load_locked_formula_reference", lambda: reference)
    with pytest.raises(AssertionError, match="locked reference"):
        smoke(kernel)
