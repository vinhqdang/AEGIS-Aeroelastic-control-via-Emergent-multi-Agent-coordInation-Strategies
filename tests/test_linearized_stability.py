"""Unit tests for the boundary search used by scripts/linearized_stability.py.

The closed-loop linearisation itself needs a trained checkpoint and is exercised
by running the script; these tests cover the pure margin-search logic.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "linearized_stability.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("linearized_stability", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_margin_interval_brackets_the_stable_band():
    module = _load_script()

    def evaluate(alpha, warm):
        stable = 0.3 <= alpha <= 2.5
        return stable, (np.zeros(1) if stable else None)

    result = module.margin_interval(evaluate)
    assert result["contains_one"] is True
    assert result["saturated"] is False
    assert 0.3 <= result["lo"] <= 0.3 + module.GAIN_TOLERANCE
    assert 2.5 - module.GAIN_TOLERANCE <= result["hi"] <= 2.5


def test_margin_interval_reports_instability_at_nominal():
    module = _load_script()

    def evaluate(alpha, warm):
        return alpha > 1.5, (np.zeros(1) if alpha > 1.5 else None)

    result = module.margin_interval(evaluate)
    assert result["contains_one"] is False


def test_authority_boundary_finds_loss_threshold():
    module = _load_script()

    def evaluate(beta, warm):
        stable = beta >= 0.6
        return stable, (np.zeros(1) if stable else None)

    margin = module.authority_boundary(evaluate)
    assert 0.6 <= margin <= 0.6 + module.AUTHORITY_TOLERANCE + 1e-9


def test_authority_boundary_is_one_when_nominal_unstable():
    module = _load_script()
    assert module.authority_boundary(lambda beta, warm: (False, None)) == 1.0
