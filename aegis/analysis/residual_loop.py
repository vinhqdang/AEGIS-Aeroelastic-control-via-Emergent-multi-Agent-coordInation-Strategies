"""Explicit closed-loop map of a residual policy on the batched AEGIS plant.

A residual policy sits on top of the decentralised LQG (dLQG) base law. The base
law is *stateful*: each surface runs a Kalman-type observer whose estimate of the
full augmented state persists between control steps. A linearisation that treats
the closed loop as a function of ``(plant, deflection)`` alone is therefore wrong
for residual policies (the observer dynamics are silently frozen or reset).

This module builds the closed loop with the observer states included:

    x = [plant (n_plant), deflection (K), estimate_0 (n_plant+K), ..., estimate_{K-1}]

and advances it by one control interval with the same semantics as
:meth:`aegis.envs.batched.BatchedFlutterEnv.step`:

1. the observation is formed from the plant state (sensor faults may corrupt it),
2. the base law consumes the observation and updates its own observer,
3. the policy's residual is added to the base command, scaled by the per-agent
   residual authority and an optional gain ``alpha``,
4. the actuator and plant are integrated with the environment's own RK4 routine.

The map is a pure function of ``x`` (the policy is feed-forward), so it can be
differentiated by central differences, and it can be stepped in time for
simulation with arbitrary per-step residual overrides and gates.
"""

from __future__ import annotations

import numpy as np
import torch

from aegis.envs.batched import BatchedFlutterEnv
from aegis.envs.flutter_marl import EnvConfig
from aegis.learning.evaluate import LearnedController


class ResidualLoop:
    """Vectorised augmented closed loop for ``n_rows`` independent copies."""

    def __init__(
        self,
        config: EnvConfig,
        policy,
        device: torch.device,
        n_rows: int,
        seed: int = 0,
    ):
        if config.base_controller != "dlqg":
            raise ValueError("ResidualLoop needs a residual policy on the dlqg base")
        self.env = BatchedFlutterEnv(config, n_envs=n_rows, seed=seed, auto_reset=False)
        if self.env._base is None:  # pragma: no cover - guarded above
            raise ValueError("environment has no base controller")
        self.base = self.env._base
        self.config = config
        self.n_rows = n_rows
        self.n_plant = self.env.n_plant
        self.n_modes = self.env.n_modes
        self.n_agents = self.env.n_agents
        self.est_dim = self.base.dimension  # n_plant + K
        self.dim = self.n_plant + self.n_agents + self.n_agents * self.est_dim
        self.controller = LearnedController(policy, device, deterministic=True)
        self.authority = np.full(self.n_agents, float(config.residual_authority))
        self.sensor_fault: tuple[int, tuple[int, ...]] | None = None
        self.travel = np.asarray(self.env._travel, dtype=float)
        self.divergence_limit = float(config.divergence_limit)

    # ------------------------------------------------------------- state I/O
    def pack(self, plant: np.ndarray, deflection: np.ndarray, estimates: list[np.ndarray]) -> np.ndarray:
        return np.concatenate([plant, deflection, *estimates], axis=1)

    def unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        n_p, k = self.n_plant, self.n_agents
        plant = x[:, :n_p]
        deflection = x[:, n_p : n_p + k]
        estimates = [
            x[:, n_p + k + a * self.est_dim : n_p + k + (a + 1) * self.est_dim]
            for a in range(k)
        ]
        return plant, deflection, estimates

    def _load_estimates(self, x: np.ndarray) -> list[np.ndarray]:
        _, _, estimates = self.unpack(x)
        for a, est in enumerate(estimates):
            self.base._estimates[a][:] = est
        return [est.copy() for est in estimates]

    # ------------------------------------------------------------ conditions
    def condition(
        self,
        speed_ratio: np.ndarray,
        tip_plunge: np.ndarray,
        tip_twist: np.ndarray | None = None,
        jam_surface: np.ndarray | None = None,
        jam_angle: np.ndarray | None = None,
        beta: float = 1.0,
    ) -> np.ndarray:
        """Set flight/failure conditions per row and return the initial state.

        ``beta`` scales the TRUE control influence (plant authority), as in the
        authority-margin analysis. The estimates start at zero, as after a reset.
        """
        speeds = self.env.flutter_speed * np.asarray(speed_ratio, dtype=float)
        n = self.n_rows
        if speeds.shape != (n,):
            speeds = np.broadcast_to(speeds, (n,)).copy()
        self.env.reset_to(
            speeds,
            np.asarray(tip_plunge, dtype=float) * np.ones(n),
            None if tip_twist is None else np.asarray(tip_twist, dtype=float) * np.ones(n),
            jam_surface=None if jam_surface is None else np.asarray(jam_surface, dtype=int) * np.ones(n, dtype=int),
            jam_angle=None if jam_angle is None else np.asarray(jam_angle, dtype=float) * np.ones(n),
        )
        if beta != 1.0:
            self.env._control_matrix[:] = self.env._control_matrix * beta
        plant = self.env._plant.copy()
        deflection = self.env._deflection.copy()
        zeros = [np.zeros((n, self.est_dim)) for _ in range(self.n_agents)]
        return self.pack(plant, deflection, zeros)

    def set_authority(self, authority: float | np.ndarray) -> None:
        self.authority = np.broadcast_to(np.asarray(authority, dtype=float), (self.n_agents,)).copy()

    # ------------------------------------------------------------ one step
    def _observe(self) -> np.ndarray:
        """Observation with the optional sensor fault applied BEFORE the base law sees it."""
        env = self.env
        base = env._base
        env._base = None  # parent returns the observation without touching the base
        try:
            observation = env._observations()
        finally:
            env._base = base
        if self.sensor_fault is not None:
            agent, channels = self.sensor_fault
            observation[:, agent, list(channels)] = 0.0
        env._base_command = base(env, observation)
        return observation

    def advance(
        self,
        x: np.ndarray,
        alpha: float = 1.0,
        gate: np.ndarray | None = None,
        raw_transform=None,
        authority: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        """One control interval. Returns ``(x_next, diagnostics)``.

        ``alpha`` scales the residual output, ``gate`` (rows, K) multiplies it per
        agent (a run-time monitor's attenuation), ``raw_transform`` may replace the
        raw policy output (fault injection), and ``authority`` overrides the
        per-agent residual bound. The residual is ``authority * alpha * gate * raw``
        and the total command is clipped to [-1, 1], as in the environment.
        """
        env = self.env
        x = np.asarray(x, dtype=float)
        if x.shape != (self.n_rows, self.dim):
            raise ValueError(f"expected state shape {(self.n_rows, self.dim)}, got {x.shape}")
        plant, deflection, _ = self.unpack(x)
        env._plant[:] = plant
        env._deflection[:] = deflection
        env._step_count[:] = 0
        pre_estimates = self._load_estimates(x)

        observation = self._observe()
        post_estimates = [self.base._estimates[a].copy() for a in range(self.n_agents)]
        base_command = env._base_command.copy()

        raw = np.asarray(self.controller(env, observation), dtype=float).reshape(self.n_rows, self.n_agents)
        if raw_transform is not None:
            raw = np.asarray(raw_transform(raw), dtype=float)
        bound = self.authority if authority is None else np.asarray(authority, dtype=float)
        residual = alpha * bound[None, :] * raw
        if gate is not None:
            residual = residual * gate
        action = np.clip(base_command + residual, -1.0, 1.0)
        applied_residual = action - base_command
        command = action * self.travel[None, :]

        offset = np.zeros(self.n_rows, dtype=int)
        for _ in range(env.substeps):
            env._rk4(command, offset)

        new_plant = env._plant.copy()
        new_deflection = env._deflection.copy()
        tip = new_plant[:, : self.n_modes] @ env.model.tip_rows()[0]
        diverged = ~np.isfinite(tip) | (np.abs(tip) > self.divergence_limit)

        x_next = self.pack(new_plant, new_deflection, post_estimates)
        diagnostics = {
            "raw": raw,
            "base_command": base_command,
            "applied_residual": applied_residual,
            "residual_deflection": applied_residual * self.travel[None, :],
            "qdot_observer": np.stack(
                [pre_estimates[a][:, self.n_modes : 2 * self.n_modes] for a in range(self.n_agents)],
                axis=1,
            ),
            "qdot_plant": plant[:, self.n_modes : 2 * self.n_modes].copy(),
            "diverged": diverged,
            "deflection_after": new_deflection,
        }
        return x_next, diagnostics

    # ------------------------------------------------------------- energies
    def structural_energy(self, x: np.ndarray) -> np.ndarray:
        """Modal energy of the plant part of ``x`` (same definition as the env)."""
        plant, _, _ = self.unpack(x)
        n = self.n_modes
        q = plant[:, :n]
        r = plant[:, n : 2 * n]
        mass, stiffness = self.env.model.mass, self.env.model.stiffness
        return 0.5 * np.einsum("ni,ij,nj->n", r, mass, r) + 0.5 * np.einsum(
            "ni,ij,nj->n", q, stiffness, q
        )
