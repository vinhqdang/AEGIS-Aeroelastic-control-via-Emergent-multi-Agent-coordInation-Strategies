"""The fast UVLM growth rate used by the structured re-tune must equal ``linear_growth``.

The re-tune optimises one batched Jacobian of the closed-loop step map instead of the
Newton fixed-point search of ``uvlm_closed_loop.linear_growth``. For design A at one speed
the two must agree, and the value must reproduce the stored UVLM result.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import structured_uvlm_retune as rt  # noqa: E402
import uvlm_closed_loop as C  # noqa: E402
from aegis.control.structured_a import design_a_controller  # noqa: E402

TOLERANCE = 1.0e-3


@pytest.fixture(scope="module")
def setup():
    return C.aegis_setup()


def test_fast_sigma_matches_linear_growth_for_design_a(setup):
    uvlm_flutter = float(json.loads(rt.META.read_text(encoding="utf-8"))["flutter_speed_rom"])
    plant = C.UVLMPlant(rt.NPZ, rt.META, 2, rt.SIGN)  # U / U_f,UVLM = 1.05
    controller = design_a_controller(setup.model, C.CONTROL_DT)

    reference = C.linear_growth(plant, setup, controller, "own", uvlm_flutter)["sigma"]
    fast = rt.fast_sigma(plant, setup, controller, uvlm_flutter)

    assert abs(fast - reference) < TOLERANCE
    stored = json.loads((rt.STORED_UVLM).read_text(encoding="utf-8"))
    stored_sigma = stored["per_controller"]["structured_a"]["seeds"][0]["2"]["growth"]["sigma"]
    assert abs(fast - stored_sigma) < TOLERANCE
