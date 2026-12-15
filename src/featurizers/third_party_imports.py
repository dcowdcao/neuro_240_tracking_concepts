"""Imports of the cloned official code in third_party/ (both MIT; see third_party/README.md).

- ``bsf``: the official Block-Sparse Featurizer package, goodfire-ai/block-sparse-featurizer at commit
  219f121ea82d2b19200d1dac918396e6058d7eb9 (Fel et al. 2026a). Installed editable into the venv with
  ``uv pip install --python .venv/bin/python --no-deps -e third_party/block-sparse-featurizer``. If it is not
  installed (e.g. a fresh clone or a Modal image), the clone directory is put on ``sys.path`` instead.
- ``subspace_capture``: Bhalla et al. 2026, goodfire-ai/sae-manifold at commit
  f2632ddbb25f4c670254ceea999058b9ba4b0450. Its module imports its siblings as top-level ``data`` and
  ``saes``. This repo has a ``data/`` directory at the root, so a plain ``sys.path`` import could pick up the
  wrong ``data``. We therefore load the three files explicitly and restore ``sys.modules`` afterwards.

The clones are gitignored (only third_party/README.md is committed). Re-create them at the pinned commits
with the commands in third_party/README.md.
"""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
BLOCK_SPARSE_FEATURIZER_DIRECTORY = REPO_ROOT / "third_party" / "block-sparse-featurizer"
SAE_MANIFOLD_DIRECTORY = REPO_ROOT / "third_party" / "sae-manifold"
BLOCK_SPARSE_FEATURIZER_COMMIT = "219f121ea82d2b19200d1dac918396e6058d7eb9"
SAE_MANIFOLD_COMMIT = "f2632ddbb25f4c670254ceea999058b9ba4b0450"


def import_bsf() -> ModuleType:
    """The official ``bsf`` package (installed, or from the clone directory as a fallback)."""
    try:
        import bsf  # noqa: F401
    except ModuleNotFoundError:
        if not (BLOCK_SPARSE_FEATURIZER_DIRECTORY / "bsf" / "__init__.py").is_file():
            raise ModuleNotFoundError(
                "The official BSF code is missing. Clone goodfire-ai/block-sparse-featurizer at commit "
                f"{BLOCK_SPARSE_FEATURIZER_COMMIT} into {BLOCK_SPARSE_FEATURIZER_DIRECTORY} (third_party/README.md), "
                "then `uv pip install --python .venv/bin/python --no-deps -e third_party/block-sparse-featurizer`."
            ) from None
        sys.path.insert(0, str(BLOCK_SPARSE_FEATURIZER_DIRECTORY))
    import bsf

    return bsf


def _load_module_from_file(module_name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def load_bhalla_subspace_capture() -> ModuleType:
    """Bhalla et al.'s ``subspace_capture`` module (``find_support_greedy``, ``find_support_greedy_codes``)."""
    if not (SAE_MANIFOLD_DIRECTORY / "subspace_capture.py").is_file():
        raise ModuleNotFoundError(
            f"Clone goodfire-ai/sae-manifold at commit {SAE_MANIFOLD_COMMIT} into {SAE_MANIFOLD_DIRECTORY} "
            "(see third_party/README.md)."
        )
    sibling_names = ("data", "saes")
    previous_modules = {name: sys.modules.get(name) for name in sibling_names}
    try:
        for name in sibling_names:  # subspace_capture.py does `from data import ...` and `from saes import ...`
            _load_module_from_file(name, SAE_MANIFOLD_DIRECTORY / f"{name}.py")
        module = _load_module_from_file("bhalla_sae_manifold_subspace_capture", SAE_MANIFOLD_DIRECTORY / "subspace_capture.py")
    finally:
        for name, previous in previous_modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module
