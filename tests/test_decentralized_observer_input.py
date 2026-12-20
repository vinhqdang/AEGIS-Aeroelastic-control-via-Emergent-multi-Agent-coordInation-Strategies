"""The "own" observer structure must equal the implemented BatchedDecentralizedLQG loop."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import structured_classical as sc  # noqa: E402

from aegis.analysis.decentralized_robustness import (  # noqa: E402
    _synthesize_agent,
    control_authority_margin,
    decentralized_closed_loop_matrix,
)
from aegis.control.batched_baselines import BatchedDecentralizedLQG  # noqa: E402
from aegis.physics.aeroelastic import AeroelasticModel  # noqa: E402
from aegis.physics.wing import GOLAND_WING  # noqa: E402

DT = 0.005


@pytest.fixture(scope="module")
def setup():
    model = AeroelasticModel(GOLAND_WING)
    cache = sc.PlantCache(model, DT)
    designs = lambda speed: [  # noqa: E731
        _synthesize_agent(model, a, speed, DT, 2.0e4, 1.0e2, 1.0e-4, 1.0e-6) for a in range(3)
    ]
    return model, cache, designs


def test_own_matches_implemented_controller_with_authority_loss(setup):
    model, cache, designs = setup
    ratio = 1.25  # a grid point of the implemented controller, so the blend is exact
    speed = ratio * cache.uf
    controller = BatchedDecentralizedLQG(model, (cache.uf, 1.5 * cache.uf), DT)
    for beta in (1.0, 0.4):
        mine = decentralized_closed_loop_matrix(
            model, designs(speed), speed, DT, authority_scale=beta, observer_input="own"
        )
        reference = sc.decentralised_loop(model, controller, ratio, cache, beta=beta)
        assert np.max(np.abs(mine - reference)) < 1e-9


def test_full_is_still_the_default_and_differs(setup):
    model, cache, designs = setup
    speed = 1.45 * cache.uf
    d = designs(speed)
    default = decentralized_closed_loop_matrix(model, d, speed, DT)
    full = decentralized_closed_loop_matrix(model, d, speed, DT, observer_input="full")
    own = decentralized_closed_loop_matrix(model, d, speed, DT, observer_input="own")
    assert np.array_equal(default, full)
    assert np.max(np.abs(own - full)) > 1e-3
    assert control_authority_margin(model, d, speed, DT, observer_input="own") == 1.0


def test_invalid_mode_rejected(setup):
    model, cache, designs = setup
    with pytest.raises(ValueError):
        decentralized_closed_loop_matrix(model, designs(cache.uf), cache.uf, DT, observer_input="x")
