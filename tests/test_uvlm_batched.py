"""Checks for BatchedUVLMEnv against the verified UVLMPlant (fast, a few seconds)."""

from __future__ import annotations

import numpy as np
import pytest

from aegis.envs.flutter_marl import EnvConfig
from aegis.envs.uvlm_batched import BatchedUVLMEnv, credit_gains, load_uvlm_plants


@pytest.fixture(scope="module")
def plants():
    return load_uvlm_plants((1, 2, 3, 4))


def _env(plants, n_envs=2, **kwargs):
    return BatchedUVLMEnv(EnvConfig(), n_envs=n_envs, seed=0, plants=plants, **kwargs)


def test_zero_action_episode_reproduces_uvlm_plant(plants):
    plant = plants[2]
    env = _env(plants, n_envs=2, auto_reset=False)
    plunge = np.array([0.05, -0.03])
    env.reset_to(np.full(2, plant.speed), plunge)

    X = plant.initial_state(plunge)
    D = np.zeros((2, 3))
    zero = np.zeros((2, 3))
    for _ in range(60):
        env.step(zero)
        X, D = plant.step(X, D, zero)
        np.testing.assert_allclose(env._X, X, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(env.deflection, D, rtol=0.0, atol=1e-10)


def test_observation_matches_uvlm_plant(plants):
    env = BatchedUVLMEnv(EnvConfig(), n_envs=6, seed=3, plants=plants)
    rng = np.random.default_rng(7)
    for _ in range(15):
        env.step(rng.uniform(-1.0, 1.0, size=(6, 3)))
    observation = env._observations()
    feature = env.airspeed / env.flutter_speed - 1.0
    sc = env.scales
    for row in range(env.n_envs):
        plant = plants[env.speed_index[row]]
        expected = plant.observation(
            env._X[row : row + 1], env._deflection[row : row + 1],
            feature[row : row + 1],
            sc.acceleration, sc.velocity, sc.twist, sc.twist_rate,
        )
        np.testing.assert_array_equal(observation[row : row + 1], expected)
    assert observation.dtype == np.float32
    assert observation.shape == (6, 3, 7)


def test_control_power_is_additive_over_surfaces(plants):
    env = _env(plants, n_envs=4)
    rng = np.random.default_rng(1)
    for _ in range(5):
        env.step(rng.uniform(-1.0, 1.0, size=(4, 3)))
    per_surface = env.control_power()
    qd = env.plant_state[:, env.n_modes:]
    gains = np.stack([credit_gains(plants[i]) for i in env.speed_index])
    expected = np.einsum("ni,nik,nk->n", qd, gains, env.deflection)
    np.testing.assert_allclose(per_surface.sum(axis=1), expected, rtol=1e-12, atol=1e-14)
    assert np.all(np.isfinite(per_surface))


def test_credit_gains_sanity_against_static_response(plants):
    """Print how far the credit gains are from the elastic static response (not asserted)."""
    lines = []
    for index in sorted(plants):
        plant = plants[index]
        b = credit_gains(plant)
        assert np.all(np.isfinite(b))
        static = np.linalg.solve(-plant.Ac, plant.Bc[:, :3])[plant.qi]
        reference = (plant.omega**2)[:, None] * static
        relative = np.linalg.norm(b - reference) / np.linalg.norm(reference)
        scaled = reference / plant.time_scale
        relative_scaled = np.linalg.norm(b - scaled) / np.linalg.norm(scaled)
        lines.append(
            f"speed index {index} U={plant.speed:.2f}: |b - w^2 q_s| / |w^2 q_s| = "
            f"{relative:.3f}; with 1/time_scale = {relative_scaled:.3f}; "
            f"b sign pattern {np.sign(b).astype(int).tolist()}"
        )
    print("\n" + "\n".join(lines))


def test_jam_holds_deflection_fixed(plants):
    env = _env(plants, n_envs=3, auto_reset=False)
    speeds = np.full(3, plants[2].speed)
    angles = np.array([0.14, -0.10, 0.0])
    env.reset_to(
        speeds, np.full(3, 0.04),
        jam_surface=np.array([1, 1, -1]), jam_angle=angles,
    )
    rng = np.random.default_rng(2)
    for _ in range(50):
        env.step(rng.uniform(-1.0, 1.0, size=(3, 3)))
    np.testing.assert_array_equal(env.deflection[0, 1], 0.14)
    np.testing.assert_array_equal(env.deflection[1, 1], -0.10)
    assert np.all(env.deflection[2] != 0.0)


def test_mixed_speed_batch_equals_single_index_runs(plants):
    indices = [1, 2, 3, 4]
    actions = np.random.default_rng(5).uniform(-1.0, 1.0, size=(20, 4, 3))
    plunge = np.array([0.05, -0.04, 0.03, 0.06])

    mixed = _env(plants, n_envs=4, auto_reset=False)
    mixed.reset_to(np.array([plants[i].speed for i in indices]), plunge)
    mixed_obs, mixed_rew, mixed_state = [], [], []
    for step in range(20):
        obs, rew, _, _ = mixed.step(actions[step])
        mixed_obs.append(obs)
        mixed_rew.append(rew)
        mixed_state.append(mixed.plant_state.copy())

    for row, index in enumerate(indices):
        single = _env(plants, n_envs=1, auto_reset=False)
        single.reset_to(np.array([plants[index].speed]), plunge[row : row + 1])
        for step in range(20):
            obs, rew, _, _ = single.step(actions[step, row : row + 1])
            np.testing.assert_allclose(obs, mixed_obs[step][row : row + 1], rtol=0, atol=1e-6)
            np.testing.assert_allclose(
                rew, mixed_rew[step][row : row + 1], rtol=1e-10, atol=1e-10
            )
            np.testing.assert_allclose(
                single.plant_state, mixed_state[step][row : row + 1], rtol=1e-10, atol=1e-12
            )


def test_difficulty_restricts_sampling_to_lowest_speed(plants):
    env = _env(plants, n_envs=64)
    env.set_task_difficulty(0.0)
    env.reset()
    assert set(env.speed_index.tolist()) == {1}
    env.set_task_difficulty(1.0)
    env.reset()
    assert len(set(env.speed_index.tolist())) > 1


def test_energy_scale_is_first_bending_mode_energy(plants):
    env = _env(plants, n_envs=1)
    reference = plants[1]
    expected = 0.5 * reference.omega[0] ** 2 * (0.05 / reference.P_tip[0]) ** 2
    assert env.energy_scale == pytest.approx(expected, rel=1e-12)
