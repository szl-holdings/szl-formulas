# szl-formulas

Software kernel for SZL formula composition. **Not a model. No weights.**

<!-- szl:header v1 -->
<!-- Native identity: szl-brand@4309f6fce89179331b0b3ed8c99494e76c5be256; Orbit v2 icon. -->
<p>
  <a href="https://github.com/szl-holdings">
    <img src="https://raw.githubusercontent.com/szl-holdings/szl-brand/4309f6fce89179331b0b3ed8c99494e76c5be256/kit/logos/orbit-v2/suite/szl-icon-32.svg" alt="SZL Holdings — Orbit v2" width="32" height="32" />
  </a>
</p>

**Control before action. Evidence after.**

[Product](https://a-11-oy.com) · [Proof](https://a11oy.net) · [GitHub organization](https://github.com/szl-holdings)
<!-- /szl:header -->

This GitHub tree is the source. The Hub package is the publish mirror: [`kernels/SZLHOLDINGS/szl-formulas`](https://huggingface.co/kernels/SZLHOLDINGS/szl-formulas). Card: [`SZLHOLDINGS/szl-formulas`](https://huggingface.co/SZLHOLDINGS/szl-formulas).

The only writer of both Hub repositories is [`hf-kernel-publish`](.github/workflows/hf-kernel-publish.yml), configured in [`.github/hf-kernels.json`](.github/hf-kernels.json). A published release builds `build/torch-cpu` and `build/torch-universal` from `torch-ext/` at the release commit, pushes them fast-forward to the kernel repo's `main` and `v1` branches with a `SZL_KERNEL_SOURCE.json` binding that names that commit, verifies the result through `get_kernel` in a fresh job, and only then turns the model repository into a pointer card to the kernel repo. A weekly job re-verifies what the Hub serves. Nothing under `build/` is committed here; the tests run against `torch-ext` and both generated variants ([`tests/conftest.py`](tests/conftest.py)).

## Scope and data boundary

This repository is a software kernel for SZL formula composition: a Python formula composer and canonical formula table. It is not a model and has no weights.

The excerpt does not state what input data the composer accepts or define a general data boundary; those properties are UNKNOWN. Clinical scope is UNKNOWN: the excerpt does not state that the repository is non-clinical or not for clinical use.

`model.joblib` is **QUARANTINED** executable serialization. Do not `joblib.load` any copy; GitHub source is the approved path. Hub loading with `trust_remote_code=True` permits execution of the selected repository's Python, and importing local source also executes Python. Review the exact revision, its provenance and publication evidence before enabling it.

## What

Python package under `torch-ext/szl_formulas/`. Formula composer + canonical formula table. Apache-2.0.

## What this is NOT

- `model.joblib` is **QUARANTINED** executable serialization. It is absent from the Hub model repository and `hf-kernel-publish` keeps it pruned. Do not `joblib.load` any copy. GitHub source is the approved path.

- Not trained weights, not a LoRA, not GGUF
- Not a CUDA/Triton speedup claim (no MEASURED benches in this repo)
- Not the TypeScript product `ouroboros` and not `lutar-lean`

## Load

Set `SZL_FORMULAS_HF_REVISION` to the immutable **first-class Kernel Hub** commit
from a verified publication of [`kernels/SZLHOLDINGS/szl-formulas`](https://huggingface.co/kernels/SZLHOLDINGS/szl-formulas). Use the `kernels`
client version qualified with that publication. The GitHub source commit,
model-repository commit, and Kernel Hub commit are separate identities.
An observed head, a branch name, or a successful import does not qualify a release.
A qualifying revision is a commit of the kernel repo's `v1` branch written by a
`hf-kernel-publish` run whose `verify` job passed; `SZL_KERNEL_SOURCE.json` at that
commit names the GitHub source commit. `version=1` (shown on the
[kernel card](hf/kernel-card.md)) resolves the moving head of that branch, not a
qualified release.

`trust_remote_code=True` permits execution of the selected repository's Python.
Review that exact revision, its provenance and publication evidence before enabling it.
The format check below only rejects missing or mutable revision inputs; it does not
verify hashes, publisher authorization or compatibility. If that evidence is unavailable,
stop the Hub load and use separately reviewed local source for development.

```python
import os
import re

hf_revision = os.environ.get("SZL_FORMULAS_HF_REVISION", "")
if re.fullmatch(r"[0-9a-f]{40}", hf_revision) is None:
    raise ValueError("A verified immutable Kernel Hub revision is required")

from kernels import get_kernel

get_kernel("SZLHOLDINGS/szl-formulas", revision=hf_revision, trust_remote_code=True)
```


## Source-only development

Take the exact 40-character GitHub source revision from the qualifying publication
receipt, then review `https://github.com/szl-holdings/szl-formulas/tree/<SOURCE_SHA>/torch-ext/szl_formulas`
at that immutable revision, separately from any Hub release.
With the source's dependencies already available, run from the reviewed checkout root:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("torch-ext").resolve()))
import szl_formulas as local_kernel
```

This selects local Python source rather than calling the Hub loader. Importing local
source also executes Python. This documentation check does not run that import,
install dependencies, qualify a runtime or establish a Hub publication.
## EML single-operator research (source-only, no new locked formula)

[Odrzywołek (2026), arXiv:2603.21852v2](https://arxiv.org/html/2603.21852v2)
shows that the binary operator `EML(x,y) = exp(x) - ln(y)` and the
constant `1` generate the 36-primitives scientific-calculator basis
under the paper's complex/extended-real assumptions. The
[author's research toolkit](https://github.com/VA00/SymbolicRegressionPackage)
is separately attributed; no upstream code has been copied.

The independent SZL stdlib-only module
[`szl_formulas.eml_research`](torch-ext/szl_formulas/eml_research.py)
is a **bounded real-domain numerical witness** of three published shallow
identities (exp, ln and e). It records EML tree RPN, costs, SHA3-256
structural checksums, sample denominators and explicit refusal codes for
invalid real logs, overflow and malformed inputs. The numerical matches
are not Lean proofs, source signatures, general symbolic regression,
trained models, production endpoints or GPU validation. It is **not** a
22nd canonical formula or a ninth locked-proven F-ID.

Run `PYTHONPATH=torch-ext python -m szl_formulas.eml_research` on
reviewed local source. See [the study, equations, domain constraints,
attribution, tests and SZL ecosystem integration contract](docs/EML_SINGLE_OPERATOR_RESEARCH_2603_21852.md).
No Hugging Face, PyPI or Cloudflare release follows from the source alone.

## Honesty

| Claim | Label |
|---|---|
| Source on GitHub | REACHABLE |
| CUDA benches | UNAVAILABLE |
| Weights | not applicable |
| Λ | Conjecture 1 (advisory, never a theorem) |
| NVIDIA Nemotron 3 Nano | NVIDIA result, arXiv:2512.20848. Not an SZL formula. |

## Revision-bound Lean reference

`load_locked_formula_reference()` exposes a deterministic reference to the
24 named Lean carrier declarations for the locked eight at exact `lutar-lean`
commit `c4c42baf107f2cd5ec11ac3958fbd8fd06a875c8`. The repository vendors the
exact workflow evidence and its external receipt, validates their byte digests,
source tree, toolchain, carrier set, and axiom sets, and ships the derived
reference with every kernel variant.

The observed level is build/elaboration plus `Lean.collectAxioms` at that pin.
`lean4checker --fresh` and comparator/external-checker validation are `NOT_RUN`.
The reference keeps F-number-to-registry mapping, Lean-to-Python refinement, and
informal claim semantics `UNVERIFIED`; it grants no execution, paper-promotion,
publication, deployment, or runtime authority. See Lean's official
[proof-validation ladder](https://lean-lang.org/doc/reference/latest/ValidatingProofs/)
and [axiom guidance](https://lean-lang.org/doc/reference/latest/Axioms/).

Doctrine v11 LOCKED. Owner: Stephen Lutar / SZL Holdings. The locked formulas stay SZL's. Nemotron stays NVIDIA's published model.

## License

Apache-2.0. Copyright 2026 SZL Holdings.
