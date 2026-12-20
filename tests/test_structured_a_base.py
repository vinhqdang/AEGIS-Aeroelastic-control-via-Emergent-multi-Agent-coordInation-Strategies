"""With a zero residual, the environment on base "structured_a" must be design A.

The residual is added to the base command, so a zero correction should leave the
closed loop exactly the one design A produces when it is run on the plain environment
with no base law. Any mismatch means the base option wraps a different controller, or
the observation timing differs from the classical path.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from aegis.control.structured_a import design_a_controller
from aegis.envs.batched import BatchedFlutterEnv
from aegis.envs.flutter_marl import EnvConfig

FIXED = dict(
    speed_ratio_range=(1.25, 1.25),
    tip_plunge_range=(0.05, 0.05),
    tip_twist_range=(0.0, 0.0),
    jam_probability=0.0,
    episode_duration=0.4,
)
N_ENVS = 2
N_STEPS = 60  # the episode is 80 control steps, so no environment finishes


def test_structured_a_zero_residual_reproduces_design_a() -> None:
    base_config = EnvConfig(**FIXED)
    structured = BatchedFlutterEnv(
        replace(base_config, base_controller="structured_a", residual_authority=1.0),
        n_envs=N_ENVS,
        seed=0,
    )
    plain = BatchedFlutterEnv(base_config, n_envs=N_ENVS, seed=0)
    design = design_a_controller(plain.model, base_config.control_dt)
    design.reset(N_ENVS)

    obs_structured = structured.reset()
    obs_plain = plain.reset()
    np.testing.assert_array_equal(obs_structured, obs_plain)

    zero_residual = np.zeros((N_ENVS, structured.n_agents))
    for step in range(N_STEPS):
        # Design A's normalised command on the plain env, computed from the same
        # observation the structured env used to form its base command.
        command = design(plain, obs_plain)
        # The env computes its base command at the end of each step, for the next
        # one, so the command used by this step is read before stepping.
        base_used = structured._base_command.copy()
        obs_structured, _, dones_structured, _ = structured.step(zero_residual)
        obs_plain, _, dones_plain, _ = plain.step(command)

        assert not dones_structured.any() and not dones_plain.any(), step
        np.testing.assert_array_equal(base_used, command, err_msg=f"step {step}")
        np.testing.assert_array_equal(structured.deflection, plain.deflection, err_msg=f"step {step}")
        np.testing.assert_array_equal(structured.plant_state, plain.plant_state, err_msg=f"step {step}")
        np.testing.assert_array_equal(obs_structured, obs_plain, err_msg=f"step {step}")


def test_structured_a_matches_script_builder() -> None:
    """The env's base law is the controller scripts/structured_classical.py builds."""
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import structured_classical as sc

    from aegis.control.structured_a import load_design_a

    model = BatchedFlutterEnv(EnvConfig(**FIXED), n_envs=1, seed=0).model
    ratio, theta, control_dt = load_design_a()
    script_controller = sc.build_fixed_controller(
        model, sc.PlantCache(model, control_dt), ratio, theta
    )
    env_controller = design_a_controller(model, control_dt)
    for agent in range(len(script_controller.gains)):
        np.testing.assert_array_equal(script_controller.gains[agent], env_controller.gains[agent])
        np.testing.assert_array_equal(
            script_controller.observer_gains[agent], env_controller.observer_gains[agent]
        )
