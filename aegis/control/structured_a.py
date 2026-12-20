"""Design A: the fixed structured robust decentralised controller, usable as a base law.

Each surface k runs one observer on its own two accelerometers and feeds back only its
own command, with no communication. The controller matrices are frozen at one design
speed, so the law is linear and time-invariant and never reads airspeed.

The builders live here so the environment (``EnvConfig.base_controller="structured_a"``)
and the analysis scripts construct the same controller from one definition.
``scripts/structured_classical.py`` re-exports these names, so its callers are unchanged.
The parameters are the committed ``design_a`` block of
``paper/revision/structured_classical.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

from aegis.control.batched_baselines import (
    BatchedDecentralizedLQG,
    _cost_matrices,
    _discrete_plant,
    _measurement_model,
)
from aegis.physics.aeroelastic import AeroelasticModel

N_AGENTS = 3
REPO = Path(__file__).resolve().parents[2]
STRUCTURED_RESULTS = REPO / "paper" / "revision" / "structured_classical.json"


def decode(theta: np.ndarray) -> dict:
    theta = np.asarray(theta, dtype=float)
    return {
        "effort_weight": float(10.0 ** theta[0]),
        "rate_weight": float(10.0 ** theta[1]),
        "process_noise": float(10.0 ** theta[2]),
        "measurement_noise": float(10.0 ** theta[3]),
        "gain_scale": [float(10.0 ** value) for value in theta[4:7]],
        "observer_scale": [float(10.0 ** value) for value in theta[7:10]],
    }


class PlantCache:
    """Exact discrete plant and local accelerometer rows, keyed by speed ratio."""

    def __init__(self, model: AeroelasticModel, control_dt: float):
        self.model = model
        self.dt = control_dt
        self.uf = model.flutter_point().airspeed
        self._store: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def at(self, ratio: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = round(float(ratio), 6)
        if key not in self._store:
            airspeed = key * self.uf
            transition, input_matrix = _discrete_plant(self.model, airspeed, self.dt)
            measurement = _measurement_model(self.model, airspeed)
            self._store[key] = (transition, input_matrix, measurement)
        return self._store[key]


def design_agent_rows(
    model: AeroelasticModel, cache: PlantCache, ratio: float, theta: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Gain rows (n, d) and observer gains (n, d, 2) at one design speed.

    Mirrors ``_synthesize_agent`` and ``_discrete_observer_gain`` with the per-agent
    scale factors applied. Shared Riccati weights, one agent at a time.
    """
    params = decode(theta)
    transition, input_matrix, measurement = cache.at(ratio)
    dimension = transition.shape[0]
    state_cost, input_cost = _cost_matrices(
        model, params["effort_weight"], params["rate_weight"]
    )
    gain_rows = np.zeros((N_AGENTS, dimension))
    observers = np.zeros((N_AGENTS, dimension, 2))
    for agent in range(N_AGENTS):
        reduced = np.zeros_like(input_matrix)
        reduced[:, agent] = input_matrix[:, agent]
        riccati = solve_discrete_are(transition, reduced, state_cost, input_cost)
        gain = np.linalg.solve(
            input_cost + reduced.T @ riccati @ reduced, reduced.T @ riccati @ transition
        )
        gain_rows[agent] = gain[agent, :] * params["gain_scale"][agent]

        rows = [2 * agent, 2 * agent + 1]
        local = measurement[rows, :]
        noise_w = params["process_noise"] * np.eye(dimension)
        row_scale = np.linalg.norm(local, axis=1) ** 2
        noise_v = params["measurement_noise"] * np.diag(row_scale)
        covariance = solve_discrete_are(transition.T, local.T, noise_w, noise_v)
        innovation = local @ covariance @ local.T + noise_v
        observer = transition @ covariance @ local.T @ np.linalg.inv(innovation)
        observers[agent] = observer * params["observer_scale"][agent]
    return gain_rows, observers


class StructuredDecentralisedController(BatchedDecentralizedLQG):
    """Decentralised observer-based controller with frozen design matrices per grid point.

    Same runtime as :class:`BatchedDecentralizedLQG` (per-surface observer on its own two
    accelerometers, own command only, blending over airspeed). With a single design speed
    the blend returns that speed's matrices unchanged, so the controller is time-invariant.
    """

    name = "structured_decentralised"

    def __init__(
        self,
        model: AeroelasticModel,
        airspeeds: np.ndarray,
        gain_rows: np.ndarray,
        observer_gains: np.ndarray,
        transitions: np.ndarray,
        measurements: np.ndarray,
        input_matrices: np.ndarray,
    ):
        # gain_rows (g, n, d), observer_gains (g, n, d, 2), transitions (g, d, d),
        # measurements (g, n_sensors, d), input_matrices (g, d, n)
        self.model = model
        self.n_surfaces = model.wing.n_surfaces
        self.dimension = model.n_states + self.n_surfaces
        self.speeds = np.asarray(airspeeds, dtype=float)
        self._travel = np.asarray([s.max_deflection for s in model.wing.surfaces])
        n_grid = self.speeds.size
        self.gains, self.observer_gains = [], []
        self.transitions, self.inputs, self.measurements = [], [], []
        for agent in range(self.n_surfaces):
            gain = np.zeros((n_grid, self.n_surfaces, self.dimension))
            gain[:, agent, :] = gain_rows[:, agent, :]
            reduced = np.zeros_like(input_matrices)
            reduced[:, :, agent] = input_matrices[:, :, agent]
            self.gains.append(gain)
            self.observer_gains.append(observer_gains[:, agent])
            self.transitions.append(transitions)
            self.inputs.append(reduced)
            self.measurements.append(measurements[:, 2 * agent : 2 * agent + 2, :])
        self._estimates: list[np.ndarray] | None = None

    def reset(self, n_envs: int) -> None:
        self._estimates = [np.zeros((n_envs, self.dimension)) for _ in range(self.n_surfaces)]

    def gains_rows_for_penalty(self) -> np.ndarray:
        """Own gain row of each agent at the first grid point, shape (n, d)."""
        return np.stack([self.gains[agent][0, agent, :] for agent in range(self.n_surfaces)])


def build_fixed_controller(
    model: AeroelasticModel, cache: PlantCache, design_ratio: float, theta: np.ndarray
) -> StructuredDecentralisedController:
    gain_rows, observers = design_agent_rows(model, cache, design_ratio, theta)
    transition, input_matrix, measurement = cache.at(design_ratio)
    return StructuredDecentralisedController(
        model,
        airspeeds=np.array([design_ratio * cache.uf]),
        gain_rows=gain_rows[None],
        observer_gains=observers[None],
        transitions=transition[None],
        measurements=measurement[None],
        input_matrices=input_matrix[None],
    )


def load_design_a(path: Path = STRUCTURED_RESULTS) -> tuple[float, np.ndarray, float]:
    """Design A's (design speed ratio, parameter vector, control_dt) from the committed JSON."""
    stored = json.loads(Path(path).read_text(encoding="utf-8"))
    design_a = stored["design_a"]
    ratio = float(design_a["search"]["chosen_design_ratio"])
    theta = np.asarray(design_a["best_theta"], dtype=float)
    return ratio, theta, float(stored["control_dt"])


def design_a_controller(model: AeroelasticModel, control_dt: float) -> StructuredDecentralisedController:
    """Design A exactly as ``scripts/structured_classical.py`` builds it."""
    if model.wing.n_surfaces != N_AGENTS:
        raise ValueError(
            f"design A is defined for {N_AGENTS} surfaces, the wing has {model.wing.n_surfaces}"
        )
    ratio, theta, stored_dt = load_design_a()
    if abs(stored_dt - control_dt) > 1e-12:
        raise ValueError("structured_classical.json was built with a different control_dt")
    cache = PlantCache(model, control_dt)
    return build_fixed_controller(model, cache, ratio, theta)
