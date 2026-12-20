"""Batched AEGIS-style environment on the linearised SHARPy UVLM plant.

:class:`~aegis.envs.batched.BatchedFlutterEnv` integrates the strip-theory
aeroelastic model. This class exposes the same public interface and the same
reward, penalty, divergence, reset and evaluation semantics, but the plant is the
order-12 Krylov ROM exported from SHARPy (``paper/revision/uvlm_plant_rom12.npz``),
loaded through :class:`scripts/uvlm_closed_loop.UVLMPlant`, which is the already
verified UVLM closed-loop plant. Policies trained here therefore see the same
observation channels, scalings and actuator as the strip-theory policies evaluated
on UVLM.

Conventions, and the decisions taken here:

* The UVLM plant exists only at discrete airspeeds. Each environment holds one of
  ``speed_indices`` (default 1..4 -> 1.00, 1.05, 1.25, 1.45 x U_f). Environments
  at different speeds have different Krylov bases, so the state is integrated per
  speed group and states are never mixed across indices.
* The actuator is the AEGIS first-order lag with rate and travel limits, integrated
  with RK4 inside each control interval, exactly as ``UVLMPlant.step``. A jam mask
  is applied here (``UVLMPlant`` has no jam): a jammed surface has zero actuator
  rate, so its deflection is held exactly.
* Observations use ``UVLMPlant.observation`` with the AEGIS ``NormalizationScales``.
* Reward energy is the UVLM modal energy (``UVLMPlant.modal_energy`` convention).
  Its scale is the energy of the reference tip plunge carried by the first bending
  mode alone at rest, from the speed-index-1 plant. The AEGIS energy scale is not
  used because its units differ.
* Credit: ``P_k = qdot . b_k * delta_k`` with ``b_k`` the quasi-steady modal force
  per radian of surface ``k``, computed per speed index (see :func:`credit_gains`).
* Initial twist is mapped to the torsion mode (the mode with the largest
  ``|T_tip| / |P_tip|``, see ``_torsion``), so that the tip twist equals the draw.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from aegis.envs.flutter_marl import _LOCAL_OBS_SIZE, EnvConfig, NormalizationScales
from aegis.physics.aeroelastic import AeroelasticModel

REPO = Path(__file__).resolve().parents[2]
DEFAULT_NPZ = REPO / "paper" / "revision" / "uvlm_plant_rom12.npz"
DEFAULT_META = REPO / "paper" / "revision" / "uvlm_plant_rom12_meta.json"
# Sign of the anti-symmetric flap combination (see scripts/uvlm_closed_loop.py).
UVLM_SIGN = 1.0
REFERENCE_SPEED_INDEX = 1  # speed used for the energy scale (U = U_f)
SPEED_MATCH_TOLERANCE = 1.0e-3  # relative tolerance when snapping reset speeds to plant speeds
DEFAULT_SPEED_INDICES = (1, 2, 3, 4)


def load_uvlm_plants(indices, npz_path: Path = DEFAULT_NPZ, meta_path: Path = DEFAULT_META):
    """Return ``{speed_index: UVLMPlant}`` for the requested indices."""
    scripts = str(REPO / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from uvlm_closed_loop import UVLMPlant  # noqa: E402  (import needs scripts/ on sys.path)

    return {
        int(i): UVLMPlant(Path(npz_path), Path(meta_path), int(i), sign=UVLM_SIGN)
        for i in indices
    }


def flutter_speed_from_meta(meta_path: Path = DEFAULT_META) -> float:
    return float(json.loads(Path(meta_path).read_text(encoding="utf-8"))["flutter_speed_rom"])


def credit_gains(plant) -> np.ndarray:
    """Quasi-steady modal force per radian of each surface, shape (n_modes, n_surfaces).

    With the structural states clamped, the aero states settle at
    ``x_a = -A_aa^{-1} Bc_a,k``. The modal force is then the qdot rows of
    ``Ac x + Bc delta`` at that aero state, scaled to physical time as in
    ``UVLMPlant.modal_views``.
    """
    aero = np.arange(plant.qi[0])
    rows = plant.qdi
    bc_deflection = plant.Bc[:, :3]
    x_aero = -np.linalg.solve(plant.Ac[np.ix_(aero, aero)], bc_deflection[aero])
    force = plant.Ac[np.ix_(rows, aero)] @ x_aero + bc_deflection[rows]
    return plant.time_scale * force


def _check_supported(config: EnvConfig) -> None:
    if config.comm_mode != "none":
        raise NotImplementedError("BatchedUVLMEnv supports comm_mode='none' only")
    if config.base_controller != "none":
        raise NotImplementedError("BatchedUVLMEnv supports base_controller='none' only")
    unsupported = {
        "turbulence_intensity": config.turbulence_intensity != 0.0,
        "credit_identification_error": config.credit_identification_error != 0.0,
        "credit_surface_error": config.credit_surface_error is not None,
        "control_authority_scale": config.control_authority_scale != 1.0,
        "plant_authority_mismatch": config.plant_authority_mismatch != 1.0,
    }
    active = [name for name, on in unsupported.items() if on]
    if active:
        raise NotImplementedError(f"BatchedUVLMEnv does not implement {active}")


class BatchedUVLMEnv:
    """A batch of independent AEGIS-style episodes on the UVLM ROM plant."""

    def __init__(
        self,
        config: EnvConfig,
        n_envs: int = 64,
        seed: int | None = None,
        auto_reset: bool = True,
        speed_indices=DEFAULT_SPEED_INDICES,
        plants: dict | None = None,
        npz_path: Path = DEFAULT_NPZ,
        meta_path: Path = DEFAULT_META,
    ):
        if n_envs < 1:
            raise ValueError(f"n_envs must be positive, got {n_envs}")
        _check_supported(config)
        self.config = config
        self.auto_reset = auto_reset
        self.n_envs = n_envs

        self.speed_indices = tuple(int(i) for i in speed_indices)
        if not self.speed_indices or len(set(self.speed_indices)) != len(self.speed_indices):
            raise ValueError(f"speed_indices must be non-empty and distinct: {speed_indices}")
        self.flutter_speed = flutter_speed_from_meta(meta_path)

        needed = sorted(set(self.speed_indices) | {REFERENCE_SPEED_INDEX})
        if plants is None:
            plants = load_uvlm_plants(needed, npz_path, meta_path)
        loaded = plants
        missing = [i for i in needed if i not in loaded]
        if missing:
            raise ValueError(f"no UVLM plant supplied for speed indices {missing}")
        self._plants = [loaded[i] for i in self.speed_indices]
        reference = loaded[REFERENCE_SPEED_INDEX]
        base = self._plants[0]

        for other in loaded.values():
            same_sensors = (
                np.allclose(other.P_tip, base.P_tip)
                and np.allclose(other.T_tip, base.T_tip)
                and np.allclose(other.P_station, base.P_station)
                and np.allclose(other.T_station, base.T_station)
            )
            if not same_sensors:
                raise ValueError("UVLM plants disagree on the sensor maps")

        self.agent_names = tuple(s.name for s in config.wing.surfaces)
        self.n_agents = len(self.agent_names)
        if self.n_agents != base.n_agents:
            raise ValueError(
                f"wing has {self.n_agents} surfaces, the UVLM plant has {base.n_agents}"
            )
        self.n_modes = base.n_modes
        self.n_plant = base.n
        self.n_speeds = len(self.speed_indices)
        self.obs_dim = _LOCAL_OBS_SIZE

        # Observation and per-surface actuator scales: the AEGIS normalisation, as
        # used by the strip-theory environment (so trained policies see the same
        # channels and scaling on either plant).
        self.scales = NormalizationScales.derive(
            AeroelasticModel(config.wing, config.density), config.reference_tip_plunge
        )
        # Reward energy scale: first bending mode carrying the reference tip plunge.
        bending_tip = float(reference.P_tip[0])
        self.energy_scale = float(
            max(0.5 * reference.omega[0] ** 2
                * (config.reference_tip_plunge / bending_tip) ** 2, 1.0e-9)
        )

        self.qi = base.qi
        self.qdi = base.qdi
        self._P_tip = np.asarray(base.P_tip, dtype=float)
        self._T_tip = np.asarray(base.T_tip, dtype=float)
        ratio = np.abs(self._T_tip) / np.maximum(np.abs(self._P_tip), 1.0e-12)
        self._torsion = int(np.argmax(ratio))
        self._bending = 0

        self._speeds = np.asarray([p.speed for p in self._plants], dtype=float)
        self._ratios = self._speeds / self.flutter_speed
        self._time_scale = np.asarray([p.time_scale for p in self._plants], dtype=float)
        self._omega2 = np.stack([np.asarray(p.omega, dtype=float) ** 2 for p in self._plants])
        self._Phi = np.stack([p.Phi for p in self._plants])
        self._Gam = np.stack([p.Gam for p in self._plants])
        self._b = np.stack([credit_gains(p) for p in self._plants])

        # Actuator knobs act on the true actuator only, as in BatchedFlutterEnv.
        self._tau = np.asarray([s.actuator_tau for s in config.wing.surfaces]) * (
            config.actuator_tau_scale
        )
        self._travel = np.asarray([s.max_deflection for s in config.wing.surfaces])
        self._max_rate = np.asarray([s.max_rate for s in config.wing.surfaces]) * (
            config.actuator_rate_scale
        )

        self.control_dt = config.control_dt
        self.substeps = config.substeps
        self._h = config.control_dt / config.substeps
        self._max_steps = round(config.episode_duration / config.control_dt)

        self._task_fraction = 1.0
        self._jam_probability = config.jam_probability
        self.rng = np.random.default_rng(seed)
        self._allocate()
        self.reset()

    # -------------------------------------------------------------- allocation
    def _allocate(self) -> None:
        n, k = self.n_envs, self.n_agents
        self._X = np.zeros((n, self.n_plant))
        self._deflection = np.zeros((n, k))
        self._jam_mask = np.zeros((n, k), dtype=bool)
        self._jam_value = np.zeros((n, k))
        self._slot = np.zeros(n, dtype=int)
        self._airspeed = np.zeros(n)
        self._step_count = np.zeros(n, dtype=int)
        self._episode_return = np.zeros(n)
        self._active = np.ones(n, dtype=bool)
        self._finished = np.zeros(n, dtype=bool)
        self._previous_energy = np.zeros(n)

    def set_task_difficulty(self, fraction: float) -> None:
        """Restrict sampling to speeds up to ``low + fraction * (high - low)``.

        ``low`` and ``high`` are the smallest and largest speed ratio in
        ``speed_indices``. The lowest speed is always sampled. The failure rate is
        ramped as in :class:`BatchedFlutterEnv`. Evaluation is unaffected.
        """
        self._task_fraction = float(np.clip(fraction, 0.0, 1.0))
        self._jam_probability = self._task_fraction * self.config.jam_probability

    def _allowed_slots(self) -> np.ndarray:
        low, high = float(self._ratios.min()), float(self._ratios.max())
        threshold = low + self._task_fraction * (high - low)
        allowed = np.nonzero(self._ratios <= threshold + 1.0e-12)[0]
        if allowed.size == 0:
            allowed = np.array([int(np.argmin(self._ratios))])
        return allowed

    def _slot_for_speeds(self, speeds: np.ndarray) -> np.ndarray:
        nearest = np.argmin(np.abs(speeds[:, None] - self._speeds[None, :]), axis=1)
        relative = np.abs(speeds - self._speeds[nearest]) / self._speeds[nearest]
        if np.any(relative > SPEED_MATCH_TOLERANCE):
            raise ValueError(
                f"speeds {speeds[relative > SPEED_MATCH_TOLERANCE]} do not match any UVLM "
                f"plant speed {self._speeds.tolist()}"
            )
        return nearest

    # ------------------------------------------------------------------ reset
    def reset(self) -> np.ndarray:
        """Reset every environment and return observations ``(n_envs, n_agents, obs)``."""
        self._reset_subset(np.arange(self.n_envs))
        self._active[:] = True
        self._finished[:] = False
        return self._observations()

    def reset_to(
        self,
        speeds: np.ndarray,
        tip_plunge: np.ndarray,
        tip_twist: np.ndarray | None = None,
        jam_surface: np.ndarray | None = None,
        jam_angle: np.ndarray | None = None,
        gust_seed: int | None = None,
    ) -> np.ndarray:
        """Reset to explicit conditions, one per environment (evaluation).

        ``speeds`` are physical airspeeds (m/s) and must match a plant speed. There
        is no turbulence in this plant, so ``gust_seed`` only reseeds the sensor-noise
        generator. ``jam_surface`` holds an agent index per environment, or -1.
        """
        speeds = np.asarray(speeds, dtype=float)
        if speeds.shape != (self.n_envs,):
            raise ValueError(f"expected {self.n_envs} speeds, got {speeds.shape}")
        plunge = np.asarray(tip_plunge, dtype=float)
        if plunge.shape != (self.n_envs,):
            raise ValueError(f"expected {self.n_envs} tip plunges, got {plunge.shape}")
        indices = np.arange(self.n_envs)

        slots = self._slot_for_speeds(speeds)
        self._slot[:] = slots
        self._airspeed[:] = self._speeds[slots]
        twist = None if tip_twist is None else np.asarray(tip_twist, dtype=float)
        X = np.zeros((self.n_envs, self.n_plant))
        self._set_initial(X, slots, plunge, twist)
        self._X[:] = X

        self._jam_mask[:] = False
        self._jam_value[:] = 0.0
        if jam_surface is not None:
            surfaces = np.asarray(jam_surface, dtype=int)
            angles = (
                np.asarray(jam_angle, dtype=float) if jam_angle is not None
                else np.zeros(self.n_envs)
            )
            valid = surfaces >= 0
            rows = indices[valid]
            columns = surfaces[valid]
            held = np.clip(angles[valid], -self._travel[columns], self._travel[columns])
            self._jam_mask[rows, columns] = True
            self._jam_value[rows, columns] = held

        self._deflection[:] = np.where(self._jam_mask, self._jam_value, 0.0)
        self._step_count[:] = 0
        self._episode_return[:] = 0.0
        self._active[:] = True
        self._finished[:] = False
        self._previous_energy[:] = self._modal_energy()
        if gust_seed is not None:
            self.rng = np.random.default_rng(gust_seed)
        return self._observations()

    def _set_initial(
        self, X: np.ndarray, slots: np.ndarray, plunge: np.ndarray, twist: np.ndarray | None
    ) -> None:
        """Write the AEGIS-style pluck into rows of ``X`` (one plant per speed group)."""
        for s, plant in enumerate(self._plants):
            rows = slots == s
            if not rows.any():
                continue
            X[rows] = plant.initial_state(plunge[rows])
            if twist is not None:
                X[rows, self.qi[self._torsion]] = twist[rows] / self._T_tip[self._torsion]

    def _reset_subset(self, indices: np.ndarray) -> None:
        if indices.size == 0:
            return
        count = indices.size
        slots = self.rng.choice(self._allowed_slots(), size=count)
        self._slot[indices] = slots
        self._airspeed[indices] = self._speeds[slots]

        plunge = self.rng.uniform(*self.config.tip_plunge_range, size=count)
        plunge = plunge * self.rng.choice([-1.0, 1.0], size=count)
        twist = self.rng.uniform(*self.config.tip_twist_range, size=count)
        X = np.zeros((count, self.n_plant))
        self._set_initial(X, slots, plunge, twist)
        self._X[indices] = X

        self._jam_mask[indices] = False
        self._jam_value[indices] = 0.0
        if self._jam_probability > 0.0:
            jammed = self.rng.random(count) < self._jam_probability
            victims = self.rng.integers(0, self.n_agents, size=count)
            angles = self.rng.uniform(*self.config.jam_angle_range, size=count)
            rows = indices[jammed]
            columns = victims[jammed]
            held = np.clip(angles[jammed], -self._travel[columns], self._travel[columns])
            self._jam_mask[rows, columns] = True
            self._jam_value[rows, columns] = held

        self._deflection[indices] = np.where(
            self._jam_mask[indices], self._jam_value[indices], 0.0
        )
        self._step_count[indices] = 0
        self._episode_return[indices] = 0.0
        self._previous_energy[indices] = self._modal_energy()[indices]

    # ------------------------------------------------------------------- step
    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """Advance one control interval; ``actions`` is ``(n_envs, n_agents)`` in [-1, 1]."""
        actions = np.asarray(actions, dtype=float).reshape(self.n_envs, self.n_agents)
        command = np.clip(actions, -1.0, 1.0) * self._travel
        previous = self._deflection.copy()
        frozen_plant = self._X.copy()
        frozen_deflection = self._deflection.copy()
        frozen_steps = self._step_count.copy()

        self._integrate(command)
        self._step_count += 1
        rewards = self._rewards(previous)
        diverged = self._diverged()
        truncated = self._step_count >= self._max_steps
        dones = diverged | truncated
        self._episode_return += rewards.mean(axis=1)

        info = {
            "diverged": diverged.copy(),
            "truncated": truncated.copy(),
            "speed_ratio": self._airspeed / self.flutter_speed,
            "energy": self._modal_energy(),
            "episode_return": self._episode_return.copy(),
            "jammed_any": self._jam_mask.any(axis=1),
            "finished": self._finished.copy(),
        }
        if self.auto_reset:
            if np.any(dones):
                self._reset_subset(np.nonzero(dones)[0])
        else:
            # Freeze finished episodes so their final state and verdict persist.
            self._finished |= dones
            self._active = ~self._finished
            self._X = np.where(self._active[:, None], self._X, frozen_plant)
            self._deflection = np.where(
                self._active[:, None], self._deflection, frozen_deflection
            )
            self._step_count = np.where(self._active, self._step_count, frozen_steps)
        return self._observations(), rewards, dones, info

    def _actuator_rate(self, deflection: np.ndarray, command: np.ndarray) -> np.ndarray:
        target = np.clip(command, -self._travel, self._travel)
        rate = np.clip((target - deflection) / self._tau, -self._max_rate, self._max_rate)
        at_upper = (deflection >= self._travel) & (rate > 0.0)
        at_lower = (deflection <= -self._travel) & (rate < 0.0)
        return np.where(at_upper | at_lower | self._jam_mask, 0.0, rate)

    def _integrate(self, command: np.ndarray) -> None:
        """RK4 actuator inside each control interval, ZOH plant, as ``UVLMPlant.step``."""
        h = self._h
        for _ in range(self.substeps):
            d0 = self._deflection
            k1 = self._actuator_rate(d0, command)
            k2 = self._actuator_rate(d0 + 0.5 * h * k1, command)
            k3 = self._actuator_rate(d0 + 0.5 * h * k2, command)
            k4 = self._actuator_rate(d0 + h * k3, command)
            d1 = d0 + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            u = np.hstack([0.5 * (d0 + d1), (d1 - d0) / h])
            for s in range(self.n_speeds):
                rows = self._slot == s
                if rows.any():
                    self._X[rows] = self._X[rows] @ self._Phi[s].T + u[rows] @ self._Gam[s].T
            self._deflection = d1

    # ------------------------------------------------------------ observations
    def _modal_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Modal displacement and physical modal rate, each ``(n_envs, n_modes)``."""
        q = self._X[:, self.qi]
        qd = self._X[:, self.qdi] * self._time_scale[self._slot][:, None]
        return q, qd

    def _modal_energy(self) -> np.ndarray:
        q, qd = self._modal_state()
        return 0.5 * np.sum(qd**2, axis=1) + 0.5 * np.sum(
            self._omega2[self._slot] * q**2, axis=1
        )

    def _observations(self) -> np.ndarray:
        feature = self._airspeed / self.flutter_speed - 1.0
        sc = self.scales
        local = np.empty((self.n_envs, self.n_agents, _LOCAL_OBS_SIZE), dtype=np.float64)
        for s, plant in enumerate(self._plants):
            rows = self._slot == s
            if not rows.any():
                continue
            local[rows] = plant.observation(
                self._X[rows], self._deflection[rows], feature[rows],
                sc.acceleration, sc.velocity, sc.twist, sc.twist_rate,
            )
        if self.config.sensor_noise_std > 0.0:
            noise = self.rng.normal(
                0.0, self.config.sensor_noise_std, size=(self.n_envs, self.n_agents, 5)
            )
            local[..., :5] += noise
        return local.astype(np.float32)

    def modal_phasor_target(self) -> np.ndarray:
        """Normalised state of mode 0 (bending) and the torsion mode, shape (n_envs, 4).

        Amplitudes are the tip plunge and tip twist each mode carries, so they use
        the same units and scales as the observation channels. Squashed with tanh.
        """
        q, qd = self._modal_state()
        t = self._torsion
        bending = (q[:, self._bending] * self._P_tip[self._bending]
                   / self.config.reference_tip_plunge)
        bending_rate = qd[:, self._bending] * self._P_tip[self._bending] / max(
            self.scales.velocity, 1.0e-9
        )
        torsion = q[:, t] * self._T_tip[t] / max(self.scales.twist, 1.0e-9)
        torsion_rate = qd[:, t] * self._T_tip[t] / max(self.scales.twist_rate, 1.0e-9)
        return np.tanh(np.stack([bending, bending_rate, torsion, torsion_rate], axis=-1))

    # ---------------------------------------------------------------- rewards
    def control_power(self) -> np.ndarray:
        """Per-surface instantaneous control power ``qdot . b_k * delta_k``, shape (n, k)."""
        _, qd = self._modal_state()
        gains = self._b[self._slot]  # (n, n_modes, n_surfaces)
        return np.einsum("ni,nik->nk", qd, gains) * self._deflection

    def _rewards(self, previous: np.ndarray) -> np.ndarray:
        cfg = self.config
        energy = self._modal_energy()
        floor = cfg.energy_floor_fraction * self.energy_scale
        bounded = energy + floor
        shared = -(energy / self.energy_scale)[:, None]
        physics = -self.control_power() / bounded[:, None]

        potential_now = -np.log(bounded / self.energy_scale)
        potential_before = -np.log((self._previous_energy + floor) / self.energy_scale)
        shaping = (
            (cfg.shaping_gamma * potential_now - potential_before)[:, None] / self.control_dt
        )
        self._previous_energy = energy

        effort = (self._deflection / self._travel) ** 2
        rate_ratio = np.abs(self._deflection - previous) / (self._max_rate * self.control_dt)
        travel = rate_ratio**2
        penalty = cfg.effort_penalty * effort + cfg.rate_penalty * travel

        mode = cfg.reward_mode
        if mode == "shared":
            base = np.broadcast_to(shared, physics.shape).copy()
        elif mode == "shaped":
            base = np.broadcast_to(cfg.shaping_weight * shaping, physics.shape).copy()
        elif mode == "physics":
            base = physics
        else:
            base = physics + cfg.shaping_weight * shaping

        total = base - penalty
        total[self._diverged()] -= cfg.divergence_penalty
        return total

    def _diverged(self) -> np.ndarray:
        tip = self.tip_plunge()
        return ~np.isfinite(tip) | (np.abs(tip) > self.config.divergence_limit)

    def tip_plunge(self) -> np.ndarray:
        """Tip plunge per environment, positive down."""
        q, _ = self._modal_state()
        return q @ self._P_tip

    # ----------------------------------------------------------------- extras
    @property
    def airspeed(self) -> np.ndarray:
        return self._airspeed

    @property
    def deflection(self) -> np.ndarray:
        return self._deflection

    @property
    def speed_index(self) -> np.ndarray:
        """UVLM speed index of each environment."""
        return np.asarray(self.speed_indices)[self._slot]

    @property
    def plant_state(self) -> np.ndarray:
        """``[q, qdot]`` per environment, shape (n_envs, 2 * n_modes)."""
        q, qd = self._modal_state()
        return np.concatenate([q, qd], axis=1)

    def base_action(self, observation: np.ndarray) -> np.ndarray:
        """No base controller on this plant: zeros."""
        del observation
        return np.zeros((self.n_envs, self.n_agents))
