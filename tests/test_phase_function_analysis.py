"""Tests for scripts/phase_function_analysis.py: the per-surface delay wrapper,
run discovery, and the Holm adjustment used for the paired comparisons."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aegis.control.batched_baselines import BatchedLocalFeedback
from aegis.envs.batched import BatchedFlutterEnv
from aegis.envs.flutter_marl import EnvConfig

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script():
    path = REPO_ROOT / "scripts" / "phase_function_analysis.py"
    spec = importlib.util.spec_from_file_location("phase_function_analysis", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


pfa = _load_script()


class _Ramp:
    """Wrapped controller whose action at step t on surface k is 10*t + k."""

    def __init__(self, n_agents: int = 3) -> None:
        self.n_agents = n_agents
        self.t = 0

    def reset(self, n_envs: int) -> None:
        self.t = 0

    def __call__(self, env, observation) -> np.ndarray:
        row = 10.0 * self.t + np.arange(self.n_agents, dtype=float)
        self.t += 1
        return np.tile(row, (env.n_envs, 1))


def _episode(controller, n_envs: int, n_steps: int) -> np.ndarray:
    env = SimpleNamespace(n_envs=n_envs)
    controller.reset(n_envs)
    return np.stack([controller(env, None) for _ in range(n_steps)])


@pytest.mark.parametrize("delays", [(0, 2, 4), (4, 2, 0), (3, 2, 1), (1, 0, 3)])
def test_delay_is_exact_per_surface(delays):
    n_envs, n_steps = 3, 12
    wrapper = pfa.DelayedController(_Ramp(), delays)
    out = _episode(wrapper, n_envs, n_steps)

    for t in range(n_steps):
        for k, d in enumerate(delays):
            expected = 10.0 * (t - d) + k if t >= d else 0.0
            assert np.all(out[t, :, k] == expected), (t, k)


def test_reset_clears_queues_between_episodes():
    wrapper = pfa.DelayedController(_Ramp(), (2, 0, 3))
    first = _episode(wrapper, n_envs=2, n_steps=8)
    # Start a new episode without draining the queues: the delayed commands
    # from the first episode must not appear in the second.
    second = _episode(wrapper, n_envs=2, n_steps=8)
    assert np.array_equal(first, second)
    assert np.all(second[:2, :, 0] == 0.0)
    assert np.all(second[:3, :, 2] == 0.0)


def test_negative_delay_rejected():
    with pytest.raises(ValueError):
        pfa.DelayedController(_Ramp(), (0, -1, 0))


def _real_rollout(controller, config: EnvConfig, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    n_envs = 4
    env = BatchedFlutterEnv(config, n_envs=n_envs, seed=3, auto_reset=False)
    speeds = np.full(n_envs, env.flutter_speed * 1.15)
    signs = np.where(np.arange(n_envs) % 2 == 0, 1.0, -1.0)
    observation = env.reset_to(speeds, signs * 0.05, gust_seed=3)
    controller.reset(n_envs)
    actions = np.zeros((n_steps, n_envs, env.n_agents))
    deflections = np.zeros((n_steps, n_envs, env.n_agents))
    for step in range(n_steps):
        actions[step] = controller(env, observation)
        observation, _, _, _ = env.step(actions[step])
        deflections[step] = env.deflection
    return actions, deflections


def test_zero_delay_reproduces_unwrapped_controller_bitwise():
    config = EnvConfig(episode_duration=2.0, speed_ratio_range=(1.0, 1.5))
    plain_actions, plain_defl = _real_rollout(BatchedLocalFeedback(), config, n_steps=40)
    wrapped_actions, wrapped_defl = _real_rollout(
        pfa.DelayedController(BatchedLocalFeedback(), (0, 0, 0)), config, n_steps=40
    )
    assert np.array_equal(plain_actions, wrapped_actions)
    assert np.array_equal(plain_defl, wrapped_defl)


class _Recorder:
    """Records what the inner controller produced, within one closed-loop run."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.log: list[np.ndarray] = []

    def reset(self, n_envs: int) -> None:
        self.inner.reset(n_envs)
        self.log = []

    def __call__(self, env, observation) -> np.ndarray:
        out = np.array(self.inner(env, observation), copy=True)
        self.log.append(out)
        return out


def test_nonzero_delay_shifts_each_surface_in_the_real_closed_loop():
    # The delayed run changes the plant, so the check compares the commands the
    # env received against the inner controller's outputs from the same run.
    config = EnvConfig(episode_duration=2.0, speed_ratio_range=(1.0, 1.5))
    delays = (0, 1, 3)
    recorder = _Recorder(BatchedLocalFeedback())
    actions, _ = _real_rollout(pfa.DelayedController(recorder, delays), config, n_steps=40)
    produced = np.stack(recorder.log)

    for k, d in enumerate(delays):
        if d == 0:
            assert np.array_equal(actions[:, :, k], produced[:, :, k])
            continue
        assert np.all(actions[:d, :, k] == 0.0)
        assert np.array_equal(actions[d:, :, k], produced[:-d, :, k])


def _write_run(directory: Path, name: str, payload: dict) -> None:
    (directory / f"{name}.pt").write_bytes(b"")
    (directory / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_discovery_keeps_only_three_surface_runs(tmp_path: Path):
    base = {"variant": {"name": "ippo_blended"}, "seed": 0}
    _write_run(tmp_path, "ippo_blended_s0", base)
    _write_run(tmp_path, "ippo_blended_s1", {**base, "seed": 1, "n_surfaces": 5})
    _write_run(tmp_path, "ippo_blended_n4_s2", base)  # filename tag from --surfaces 4
    _write_run(tmp_path, "mocca_residual_s3", {**base, "surfaces": [1, 2, 3]})
    (tmp_path / "ippo_blended_s4.pt").write_bytes(b"")  # no sibling json

    found, skipped = pfa.discover_policies([tmp_path], max_runs=0, log=lambda _m: None)

    assert [(p.variant, p.seed) for p in found] == [("ippo_blended", 0), ("mocca_residual", 3)]
    assert all(p.n_surfaces == 3 for p in found)
    assert len(skipped) == 3


def test_discovery_respects_max_runs(tmp_path: Path):
    base = {"variant": {"name": "ippo_blended"}}
    for seed in range(5):
        _write_run(tmp_path, f"ippo_blended_s{seed}", {**base, "seed": seed})
    found, _ = pfa.discover_policies([tmp_path], max_runs=2, log=lambda _m: None)
    assert [p.seed for p in found] == [0, 1]


def test_holm_adjustment_is_monotone_and_skips_nan():
    adjusted = pfa._holm([0.01, 0.04, 0.03, float("nan")])
    assert adjusted[0] == pytest.approx(0.03)
    assert adjusted[2] == pytest.approx(0.06)
    assert adjusted[1] == pytest.approx(0.06)
    assert np.isnan(adjusted[3])
