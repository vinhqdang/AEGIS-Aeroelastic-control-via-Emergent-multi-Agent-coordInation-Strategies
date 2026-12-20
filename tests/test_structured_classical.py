"""Checks for the structured classical controller analysis.

The linear closed loop used to optimise and report the structured design must agree with
the existing decentralised closed-loop model where that model describes the same
controller. These tests pin that agreement, so a change to either side fails loudly.
"""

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
    decentralized_closed_loop_matrix,
)
from aegis.control.batched_baselines import (  # noqa: E402
    BatchedDecentralizedLQG,
    _discrete_observer_gain,
    _measurement_model,
)
from aegis.physics.aeroelastic import AeroelasticModel  # noqa: E402
from aegis.physics.wing import GOLAND_WING  # noqa: E402

CONTROL_DT = 0.005


@pytest.fixture(scope="module")
def model() -> AeroelasticModel:
    return AeroelasticModel(GOLAND_WING)


@pytest.fixture(scope="module")
def cache(model) -> sc.PlantCache:
    return sc.PlantCache(model, CONTROL_DT)


def test_full_input_loop_matches_existing_exact_design(model, cache):
    """At a design grid point the assembly reproduces decentralized_closed_loop_matrix exactly."""
    controller = BatchedDecentralizedLQG(
        model, (cache.uf * 1.0, cache.uf * 1.5), CONTROL_DT
    )
    ratio = 1.25  # grid point 4 of linspace(1.0, 1.5, 9): the blend is exact there
    assert np.isclose(controller.speeds[4], ratio * cache.uf)
    designs = [
        _synthesize_agent(model, agent, ratio * cache.uf, CONTROL_DT, 2.0e4, 1.0e2, 1.0e-4, 1.0e-6)
        for agent in range(model.wing.n_surfaces)
    ]
    reference = decentralized_closed_loop_matrix(model, designs, ratio * cache.uf, CONTROL_DT)
    assembled = sc.decentralised_loop(model, controller, ratio, cache, observer_full_input=True)
    assert np.max(np.abs(assembled - reference)) < 1e-9


def test_fixed_design_rows_match_synthesis_at_unit_scale(model, cache):
    """Scale factors of one leave the Riccati gain and the Kalman observer unchanged."""
    theta = sc.objective_matched_start()
    gain_rows, observers = sc.design_agent_rows(model, cache, 1.25, theta)
    speed = 1.25 * cache.uf
    for agent in range(model.wing.n_surfaces):
        design = _synthesize_agent(model, agent, speed, CONTROL_DT, 10 ** theta[0],
                                   10 ** theta[1], 10 ** theta[2], 10 ** theta[3])
        assert np.allclose(gain_rows[agent], design.gain_row, rtol=1e-8, atol=1e-12)
        local = _measurement_model(model, speed)[[2 * agent, 2 * agent + 1], :]
        observer = _discrete_observer_gain(model, speed, CONTROL_DT, local,
                                           10 ** theta[2], 10 ** theta[3])
        assert np.allclose(observers[agent], observer, rtol=1e-8, atol=1e-12)


def test_objective_matched_dlqg_is_stable_at_low_speed(model, cache):
    """A sanity check on the sign convention: the implemented LQG is stable at 1.05 Uf."""
    tuned = sc.json.loads(sc.OBJECTIVE_JSON.read_text(encoding="utf-8"))["best"]["params"]
    controller = BatchedDecentralizedLQG(
        model, (cache.uf * 1.0, cache.uf * 1.5), CONTROL_DT, **tuned
    )
    sigma = sc.spectral_abscissa(sc.decentralised_loop(model, controller, 1.05, cache), CONTROL_DT)
    assert np.isfinite(sigma)
    assert sigma < 0.0


def test_authority_margin_in_unit_interval(model, cache):
    controller = BatchedDecentralizedLQG(model, (cache.uf * 1.0, cache.uf * 1.5), CONTROL_DT)
    margin = sc.authority_margin(
        lambda beta: sc.decentralised_loop(model, controller, 1.05, cache, beta), CONTROL_DT
    )
    assert 0.0 <= margin <= 1.0


def test_log_sum_exp_bounds_the_maximum():
    values = np.array([-2.0, 0.5, 0.49, -7.0])
    smooth = sc.log_sum_exp(values)
    assert values.max() <= smooth <= values.max() + np.log(values.size) / sc.LSE_BETA + 1e-12
