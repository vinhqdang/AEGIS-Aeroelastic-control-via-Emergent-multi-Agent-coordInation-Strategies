"""Tests for the revision's identification, residual-loop and run-time monitor code.

The tests use a stub policy and the model itself, so they run without the trained
checkpoints. The heavier studies are run as scripts (see their docstrings).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aegis.analysis.residual_loop import ResidualLoop
from aegis.analysis.runtime_assurance import (
    MonitorConfig,
    ResidualPowerMonitor,
    residual_power,
)
from aegis.envs.batched import BatchedFlutterEnv
from aegis.envs.flutter_marl import EnvConfig
from aegis.learning.evaluate import LearnedController

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class StubPolicy(torch.nn.Module):
    """Feed-forward residual with a fixed linear readout, bounded by tanh."""

    def __init__(self, obs_dim: int, seed: int = 0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.weight = torch.nn.Parameter(0.8 * torch.randn(obs_dim, generator=generator))
        self.spec = SimpleNamespace(central_state_dim=None)

    def initial_hidden(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch, 1, device=device)

    def forward(self, observation, hidden, central_state=None):
        mean = torch.tanh(observation @ self.weight)
        return mean, torch.zeros_like(mean), torch.zeros_like(mean), hidden


def test_identification_recovers_columns_from_exact_noise_free_test():
    module = _load("residue_identification")
    model = module.AeroelasticModel(module.GOLAND_WING, 1.225)
    family = module.PlantFamily(model)
    sensor = module.station_channel_matrix(model)
    check = module.validation(model, family, sensor)
    assert check["max_abs_plant_matrix_gap_to_model_state_space"] < 1e-9
    assert max(check["relative_b_error_at_test_speeds"].values()) < 1e-8
    assert max(check["relative_b_error_extrapolated"].values()) < 1e-8
    assert check["fitted_inertial_part_max_abs"] < 1e-8


def test_residual_loop_reproduces_environment_step():
    config = EnvConfig(base_controller="dlqg", residual_authority=0.3, episode_duration=2.0)
    n_rows = 3
    probe = BatchedFlutterEnv(config, n_envs=n_rows, seed=0, auto_reset=False)
    policy = StubPolicy(probe.obs_dim, seed=1)
    device = torch.device("cpu")
    loop = ResidualLoop(config, policy, device, n_rows=n_rows, seed=0)
    speeds = np.array([1.05, 1.25, 1.45])
    plunge = np.array([0.05, -0.04, 0.03])
    x = loop.condition(speeds, plunge)

    env = BatchedFlutterEnv(config, n_envs=n_rows, seed=0, auto_reset=False)
    observation = env.reset_to(env.flutter_speed * speeds, plunge)
    controller = LearnedController(policy, device, deterministic=True)
    controller.reset(n_rows)
    worst = 0.0
    for _ in range(60):
        action = controller(env, observation)
        observation, _, _, _ = env.step(action)
        x, _ = loop.advance(x)
        plant, deflection, _ = loop.unpack(x)
        worst = max(worst, float(np.max(np.abs(plant - env._plant))),
                    float(np.max(np.abs(deflection - env._deflection))))
    assert worst < 1e-10


def test_residual_gate_zero_recovers_base_law():
    config = EnvConfig(base_controller="dlqg", residual_authority=0.3, episode_duration=2.0)
    probe = BatchedFlutterEnv(config, n_envs=2, seed=0, auto_reset=False)
    policy = StubPolicy(probe.obs_dim, seed=2)
    loop = ResidualLoop(config, policy, torch.device("cpu"), n_rows=2, seed=0)
    x = loop.condition(np.array([1.25, 1.25]), np.array([0.05, 0.05]))
    x_full, diag_full = loop.advance(x)
    x_base, diag_base = loop.advance(x, gate=np.zeros((2, loop.n_agents)))
    np.testing.assert_allclose(diag_base["applied_residual"], 0.0, atol=0)
    np.testing.assert_allclose(diag_base["base_command"], diag_full["base_command"])
    assert not np.allclose(x_full, x_base)


def test_monitor_alarms_only_after_a_full_window_and_persistence():
    dt = 0.005
    config = MonitorConfig(window_s=0.1, threshold=0.0, attenuation=0.5)
    monitor = ResidualPowerMonitor(1, 1, config, dt)
    gates = []
    for _ in range(45):
        gates.append(float(monitor.update(np.array([[1.0]]))[0, 0]))
    # The first full window completes at step 20; the smoothed power must then stay
    # above the threshold for another window before the residual is attenuated.
    assert all(g == 1.0 for g in gates[:38])
    assert all(g == 0.5 for g in gates[38:])


def test_monitor_ignores_oscillating_power_with_zero_window_mean():
    dt = 0.005
    config = MonitorConfig(window_s=0.1, threshold=0.0, attenuation=0.5)
    monitor = ResidualPowerMonitor(1, 1, config, dt)
    # One flutter period is about 0.09 s, so a 0.1 s window cancels a pure oscillation.
    period_steps = int(round(2 * np.pi / 69.34 / dt))
    phase = np.arange(400) * 2.0 * np.pi / period_steps
    gates = [float(monitor.update(np.array([[np.sin(p)]]))[0, 0]) for p in phase]
    assert min(gates) == 1.0


def test_residual_power_is_positive_when_residual_adds_energy():
    config = EnvConfig(base_controller="dlqg", residual_authority=0.3, episode_duration=2.0)
    probe = BatchedFlutterEnv(config, n_envs=1, seed=0, auto_reset=False)
    loop = ResidualLoop(config, StubPolicy(probe.obs_dim), torch.device("cpu"), n_rows=1, seed=0)
    loop.condition(np.array([1.25]), np.array([0.05]))
    bhat = loop.env._force_matrix.copy()
    qdot = np.zeros((1, loop.n_agents, loop.n_modes))
    qdot[0, :, 0] = 1.0  # modal rate along the first mode for every observer
    residual = np.zeros((1, loop.n_agents))
    residual[0, 0] = 0.1
    diagnostics = {
        "qdot_observer": qdot,
        "qdot_plant": qdot[:, 0],
        "residual_deflection": residual,
    }
    power = residual_power(loop, diagnostics, bhat, "observer", 1.0)
    expected = bhat[0, 0, 0] * 0.1
    assert power[0, 0] == pytest.approx(expected)
    assert power[0, 1] == pytest.approx(0.0)
