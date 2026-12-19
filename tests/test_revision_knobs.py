"""Tests for the optional revision knobs.

The central guarantee is that every new knob, at its default, leaves behaviour
bit-for-bit unchanged, including random-number consumption.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from aegis.envs.batched import BatchedFlutterEnv
from aegis.envs.flutter_marl import EnvConfig
from aegis.physics.aeroelastic import AeroelasticModel
from aegis.physics.wing import GOLAND_WING

REPO_ROOT = Path(__file__).resolve().parents[1]

SMALL = dict(n_envs=4, seed=3)


def _explicit_defaults() -> EnvConfig:
    return EnvConfig(
        control_authority_scale=1.0,
        plant_authority_mismatch=1.0,
        sensor_noise_std=0.0,
        actuator_tau_scale=1.0,
        actuator_rate_scale=1.0,
    )


def test_defaults_reproduce_original_trajectories_bitwise():
    default_env = BatchedFlutterEnv(EnvConfig(), **SMALL)
    explicit_env = BatchedFlutterEnv(_explicit_defaults(), **SMALL)

    obs_a = default_env.reset()
    obs_b = explicit_env.reset()
    assert np.array_equal(obs_a, obs_b)

    action_rng = np.random.default_rng(11)
    for _ in range(50):
        actions = action_rng.uniform(-1.0, 1.0, size=(SMALL["n_envs"], default_env.n_agents))
        out_a = default_env.step(actions)
        out_b = explicit_env.step(actions)
        assert np.array_equal(out_a[0], out_b[0])  # observations
        assert np.array_equal(out_a[1], out_b[1])  # rewards
        assert np.array_equal(out_a[2], out_b[2])  # dones


def test_control_authority_scale_halves_control_influence():
    base = AeroelasticModel(GOLAND_WING)
    scaled = AeroelasticModel(GOLAND_WING, control_authority_scale=0.5)
    speed = 1.2 * base.flutter_point().airspeed

    np.testing.assert_allclose(
        scaled.control_influence(speed), 0.5 * base.control_influence(speed), rtol=1e-12
    )
    assert scaled.control_authority_scale == 0.5
    assert base.control_authority_scale == 1.0


def test_control_authority_scale_reaches_env_model():
    base_env = BatchedFlutterEnv(EnvConfig(), **SMALL)
    scaled_env = BatchedFlutterEnv(EnvConfig(control_authority_scale=0.5), **SMALL)
    np.testing.assert_allclose(
        scaled_env._control_matrix, 0.5 * base_env._control_matrix, rtol=1e-12
    )
    np.testing.assert_allclose(
        scaled_env._credit_force_matrix, 0.5 * base_env._credit_force_matrix, rtol=1e-12
    )


def test_plant_authority_mismatch_leaves_credit_belief_unchanged():
    base_env = BatchedFlutterEnv(EnvConfig(), **SMALL)
    mismatch_env = BatchedFlutterEnv(EnvConfig(plant_authority_mismatch=0.5), **SMALL)

    np.testing.assert_allclose(
        mismatch_env._control_matrix, 0.5 * base_env._control_matrix, rtol=1e-12
    )
    assert np.array_equal(mismatch_env._credit_force_matrix, base_env._credit_force_matrix)
    assert np.array_equal(mismatch_env._force_matrix, base_env._force_matrix)
    speed = base_env.flutter_speed
    assert np.array_equal(
        mismatch_env.model.control_influence(speed), base_env.model.control_influence(speed)
    )


def test_sensor_noise_changes_measured_channels_only():
    base_env = BatchedFlutterEnv(EnvConfig(), **SMALL)
    noisy_env = BatchedFlutterEnv(EnvConfig(sensor_noise_std=0.1), **SMALL)

    # Pin identical conditions: reset() draws random episodes, and the noisy env's
    # generator has already advanced, so compare on explicit conditions instead.
    speeds = np.full(SMALL["n_envs"], 1.2 * base_env.flutter_speed)
    plunge = np.full(SMALL["n_envs"], 0.04)
    base_obs = base_env.reset_to(speeds, plunge)
    noisy_obs = noisy_env.reset_to(speeds, plunge)

    assert not np.array_equal(base_obs[..., :5], noisy_obs[..., :5])
    # Deflection and airspeed channels are not touched by sensor noise.
    assert np.array_equal(base_obs[..., 5:7], noisy_obs[..., 5:7])


def test_sensor_noise_default_draws_no_random_numbers():
    env = BatchedFlutterEnv(EnvConfig(), **SMALL)
    state_before = env.rng.bit_generator.state
    env._observations()
    assert env.rng.bit_generator.state == state_before


def test_actuator_scales_apply_to_true_actuator_only():
    base_env = BatchedFlutterEnv(EnvConfig(), **SMALL)
    scaled_env = BatchedFlutterEnv(
        EnvConfig(actuator_tau_scale=2.0, actuator_rate_scale=0.5), **SMALL
    )
    np.testing.assert_allclose(scaled_env._tau, 2.0 * base_env._tau)
    np.testing.assert_allclose(scaled_env._max_rate, 0.5 * base_env._max_rate)
    np.testing.assert_array_equal(scaled_env._travel, base_env._travel)


@pytest.mark.parametrize(
    "overrides",
    [
        {"control_authority_scale": 0.0},
        {"plant_authority_mismatch": -1.0},
        {"actuator_tau_scale": 0.0},
        {"actuator_rate_scale": -0.5},
        {"sensor_noise_std": -0.1},
    ],
)
def test_invalid_knob_values_are_rejected(overrides):
    with pytest.raises(ValueError):
        EnvConfig(**overrides)


def test_invalid_control_authority_scale_rejected_by_model():
    with pytest.raises(ValueError):
        AeroelasticModel(GOLAND_WING, control_authority_scale=0.0)


def test_train_agents_help_lists_authority_scale():
    result = subprocess.run(
        [sys.executable, "scripts/train_agents.py", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert "--authority-scale" in result.stdout
