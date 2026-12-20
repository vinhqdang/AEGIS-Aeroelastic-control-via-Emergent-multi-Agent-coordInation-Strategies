"""Structured robust decentralised controller, scheduled variant, and classical references.

A reviewer noted that the classical design space is larger than the LQG weight sweep
that was tried. This script searches a fixed-structure decentralised design directly
for robustness over the whole speed range, and reports it next to the existing
classical rungs on the same grid and conventions as ``scripts/objective_matched_dlqg.py``.

Structure (per surface k, identical to one agent of ``BatchedDecentralizedLQG``):
  * a state-feedback gain row ``K_k`` acting on the agent's own observer estimate, and
  * a Kalman-type observer gain ``L_k`` fed only by that surface's two accelerometers,
  * the agent commands only its own surface; there is no communication.

Design A (``structured_robust``) uses ONE constant parameter set at all airspeeds. The
controller matrices are frozen at a design speed, so the controller is linear and
time-invariant and never reads airspeed. The free parameters are ten log10 values:

  * shared LQR weights: effort, rate                       (2)
  * shared Kalman weights: process noise, measurement noise (2)
  * per-agent multiplicative scale on the gain row          (3)
  * per-agent multiplicative scale on the observer gain     (3)

The LQR and Kalman solutions come from the same Riccati equations as the decentralised
LQG, so the search space is a low-dimensional parameterisation of K_k and L_k. Document
choice: a direct search over the 531 raw entries of K_k and L_k is not tractable with
finite-difference gradients, and the scale factors allow the authority of each surface
to be set independently of the LQR weighting.

Objective (lower is better): a log-sum-exp surrogate of the worst-case discrete-time
spectral abscissa ``sigma_k = ln(max|eig|) / control_dt`` of the exact linear closed loop
over ``U/U_f`` in {1.00, 1.05, ..., 1.55}, plus a soft penalty that bounds each agent's
normalised gain norm by the largest value of the objective-matched decentralised LQG.
The penalty is there so that the design cannot buy stability with saturating gains.

Design B (``structured_scheduled``) repeats the same search at each of the nine
``_GRID_POINTS`` design speeds, using a local speed band, and blends the nine parameter
sets with the same interpolation as ``BatchedDecentralizedLQG``.

Centralised H-infinity reference (``hinf_central``): a continuous-time output-feedback
H-infinity controller (python-control ``hinfsyn``, slycot backend) on all six
accelerometers, designed at each grid speed and discretised with a zero-order hold.
The discrete controllers run in parallel and their outputs are blended with the same
linear weights as the scheduled rungs. Blending the state-space matrices of dynamic
controllers would require a common state basis, which the synthesis does not provide.

Authority: the JSON stores ``authority_margin_eval = 1 - beta*`` (the largest tolerated
fractional reduction of the control influence ``B``). The table reports ``beta*`` itself,
the smallest surviving authority scale, which is the convention of tab_stability.tex and
of the paper (lower is more tolerant; 1 means unstable at nominal authority).

Usage::

    python scripts/structured_classical.py --stage design
    python scripts/structured_classical.py --stage hinf
    python scripts/structured_classical.py --stage report
    python scripts/structured_classical.py --stage table   # table only, from the JSON

The intermediate design and H-infinity files are kept in ``results/structured_classical_work``
(``design.json.gz``, ``hinf.json``, ``hinf_controllers.npz``), so ``--stage report`` can be
rerun without the design search.
"""

from __future__ import annotations

import os

# Keep CPU use modest: two threads in total across the machine. These must be set
# before numpy is imported.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.linalg import eig, eigvals  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from aegis.control.batched_baselines import (  # noqa: E402
    _GRID_POINTS,
    BatchedDecentralizedLQG,
    BatchedLQG,
    _augmented_plant,
    _cost_matrices,
    _measurement_model,
)
from aegis.control.structured_a import (  # noqa: E402
    N_AGENTS,
    PlantCache,
    StructuredDecentralisedController,
    build_fixed_controller,
    decode,
    design_agent_rows,
)
from aegis.envs.batched import BatchedFlutterEnv  # noqa: E402
from aegis.envs.flutter_marl import EnvConfig  # noqa: E402
from aegis.learning.evaluate import (  # noqa: E402
    EvalCondition,
    evaluate,
    standard_conditions,
)
from aegis.physics.aeroelastic import AeroelasticModel  # noqa: E402
from aegis.physics.wing import GOLAND_WING  # noqa: E402

torch.set_num_threads(1)

REPO = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO / "paper" / "results.json"
OBJECTIVE_JSON = REPO / "paper" / "revision" / "objective_matched_dlqg.json"
OUTDIR = REPO / "paper" / "revision"
SCRATCH = REPO / "results" / "structured_classical_work"

# Same environment settings as scripts/results.py and scripts/objective_matched_dlqg.py.
SPEED_RATIO_RANGE = (1.0, 1.5)
EPISODE_DURATION = 2.0
GRID_EPISODES = 48
AMPLITUDE_EPISODES = 16
AMPLITUDES = (0.05, 0.02, 0.005, 0.001, 0.0001)
VALIDATION_AMPLITUDE = 1.0e-4
VALIDATION_RATIOS = (1.05, 1.25, 1.45)

OBJECTIVE_RATIOS = tuple(round(1.0 + 0.05 * k, 2) for k in range(12))  # 1.00 .. 1.55
EVAL_RATIOS = (1.05, 1.25, 1.45)
DESIGN_RATIOS = (1.00, 1.25, 1.50)
BAND_OFFSETS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])  # in units of the grid spacing

LSE_BETA = 20.0           # 1/s; log-sum-exp sharpness over speeds (overestimate <= ln(12)/20)
GAIN_PENALTY = 10.0       # weight on the squared log gain-norm excess over the dLQG cap
INVALID_VALUE = 1.0e3     # returned when synthesis fails or the loop is not finite
STABLE_RHO = 1.0 - 1.0e-6  # same threshold as decentralized_closed_loop_stable
AUTHORITY_TOLERANCE = 1.0e-3

PARAM_NAMES = (
    "log10_effort_weight",
    "log10_rate_weight",
    "log10_process_noise",
    "log10_measurement_noise",
    "log10_gain_scale_0",
    "log10_gain_scale_1",
    "log10_gain_scale_2",
    "log10_observer_scale_0",
    "log10_observer_scale_1",
    "log10_observer_scale_2",
)
PARAM_BOUNDS = (
    (2.0, 7.0), (-1.0, 4.0), (-7.0, -1.0), (-8.0, -4.0),
    (-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0),
    (-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0),
)
RANDOM_STARTS = 2
RANDOM_START_SCALE = 0.5  # decades, standard deviation of the seeded perturbation


# ----------------------------------------------------------------- parameters


def objective_matched_start() -> np.ndarray:
    """Initial point: the objective-matched dLQG weights, unit gain and observer scales."""
    tuned = json.loads(OBJECTIVE_JSON.read_text(encoding="utf-8"))["best"]["params"]
    vector = [
        np.log10(tuned["effort_weight"]),
        np.log10(tuned["rate_weight"]),
        np.log10(tuned["process_noise"]),
        np.log10(tuned["measurement_noise"]),
    ]
    return np.array(vector + [0.0] * (2 * N_AGENTS), dtype=float)


def clip_parameters(theta: np.ndarray) -> np.ndarray:
    lows = np.array([low for low, _ in PARAM_BOUNDS])
    highs = np.array([high for _, high in PARAM_BOUNDS])
    return np.clip(theta, lows, highs)


def seeded_starts(anchor: np.ndarray, count: int) -> list[tuple[str, np.ndarray]]:
    starts = [("objective_matched_start", clip_parameters(anchor))]
    for seed in range(count):
        rng = np.random.default_rng(seed)
        draw = anchor + rng.normal(0.0, RANDOM_START_SCALE, size=anchor.size)
        starts.append((f"random_seed_{seed}", clip_parameters(draw)))
    return starts


# -------------------------------------------------------------- plant + design


# -------------------------------------------------------------- linear loops


def _blend_at(controller: BatchedDecentralizedLQG, airspeed: float, stack: np.ndarray) -> np.ndarray:
    return controller._blend(np.array([airspeed]), stack)[0]


def decentralised_loop(
    model: AeroelasticModel,
    controller: BatchedDecentralizedLQG,
    ratio: float,
    cache: PlantCache,
    beta: float = 1.0,
    observer_full_input: bool = False,
) -> np.ndarray:
    """Exact linear closed loop of an implemented decentralised controller at one speed.

    State ``[x; xhat_0; ...; xhat_{n-1}]``. The plant receives the true input matrix
    scaled by ``beta`` (authority loss); each observer receives only its own reduced
    input column, which is what the implemented controller does. The controller
    matrices are blended over airspeed exactly as at run time.
    """
    transition, input_matrix, measurement = cache.at(ratio)
    airspeed = ratio * cache.uf
    dimension = transition.shape[0]
    n_surfaces = controller.n_surfaces
    size = (1 + n_surfaces) * dimension
    closed = np.zeros((size, size))
    closed[:dimension, :dimension] = transition

    def block(index: int) -> slice:
        return slice(dimension * (1 + index), dimension * (2 + index))

    own_rows = []
    for agent in range(n_surfaces):
        gain = _blend_at(controller, airspeed, controller.gains[agent])
        own_rows.append(-gain[agent])
        closed[:dimension, block(agent)] += beta * np.outer(input_matrix[:, agent], own_rows[agent])

    for agent in range(n_surfaces):
        transition_c = _blend_at(controller, airspeed, controller.transitions[agent])
        input_c = _blend_at(controller, airspeed, controller.inputs[agent])
        measurement_c = _blend_at(controller, airspeed, controller.measurements[agent])
        observer = _blend_at(controller, airspeed, controller.observer_gains[agent])
        rows = [2 * agent, 2 * agent + 1]
        row0 = dimension * (1 + agent)
        closed[row0 : row0 + dimension, :dimension] += observer @ measurement[rows, :]
        closed[row0 : row0 + dimension, row0 : row0 + dimension] += (
            transition_c - observer @ measurement_c
        )
        if observer_full_input:
            # Reference model of aegis.analysis.decentralized_robustness: every observer is
            # driven by the full input matrix and all commands. Used only by the tests.
            for other in range(n_surfaces):
                closed[row0 : row0 + dimension, block(other)] += np.outer(
                    input_matrix[:, other], own_rows[other]
                )
        else:
            closed[row0 : row0 + dimension, block(agent)] += np.outer(
                input_c[:, agent], own_rows[agent]
            )
    return closed


def centralised_loop(
    model: AeroelasticModel,
    controller: BatchedLQG,
    ratio: float,
    cache: PlantCache,
    beta: float = 1.0,
) -> np.ndarray:
    """Exact linear closed loop of the implemented centralised LQG at one speed."""
    transition, input_matrix, measurement = cache.at(ratio)
    airspeed = ratio * cache.uf
    dimension = transition.shape[0]
    gain = _blend_at(controller, airspeed, controller.gains)
    transition_c = _blend_at(controller, airspeed, controller.transitions)
    input_c = _blend_at(controller, airspeed, controller.inputs)
    measurement_c = _blend_at(controller, airspeed, controller.measurements)
    observer = _blend_at(controller, airspeed, controller.observer_gains)
    closed = np.zeros((2 * dimension, 2 * dimension))
    closed[:dimension, :dimension] = transition
    closed[:dimension, dimension:] = -beta * input_matrix @ gain
    closed[dimension:, :dimension] = observer @ measurement
    closed[dimension:, dimension:] = transition_c - input_c @ gain - observer @ measurement_c
    return closed


def spectral_abscissa(closed: np.ndarray, dt: float) -> float:
    """``ln(max|eig|) / dt`` in 1/s; NaN if the matrix is not finite."""
    if not np.all(np.isfinite(closed)):
        return float("nan")
    rho = float(np.max(np.abs(eigvals(closed, check_finite=False))))
    return float(np.log(max(rho, 1.0e-300)) / dt)


def authority_margin(loop, dt: float) -> float:
    """Largest fractional loss of control influence the loop tolerates (``1 - beta*``).

    Same bisection as :func:`aegis.analysis.decentralized_robustness.control_authority_margin`
    (direction "loss", tolerance 1e-3). Returns 0.0 if the nominal loop is unstable.
    """

    def stable(beta: float) -> bool:
        rho = float(np.max(np.abs(eigvals(loop(beta), check_finite=False))))
        return bool(np.isfinite(rho) and rho < STABLE_RHO)

    if not stable(1.0):
        return 0.0
    low, high = 0.0, 1.0
    while high - low > AUTHORITY_TOLERANCE:
        mid = 0.5 * (low + high)
        if stable(mid):
            high = mid
        else:
            low = mid
    return 1.0 - high


def log_sum_exp(values: np.ndarray, beta: float = LSE_BETA) -> float:
    values = np.asarray(values, dtype=float)
    top = values.max()
    return float(top + np.log(np.sum(np.exp(beta * (values - top)))) / beta)


def gain_norm_caps(model: AeroelasticModel, control_dt: float) -> list[float]:
    """Largest normalised gain norm of each agent in the objective-matched dLQG over its grid.

    The normalised norm is ``||K_k[k]|| / travel_k``, the size of the own-surface command
    per unit of estimated state, in units of deflection travel.
    """
    tuned = json.loads(OBJECTIVE_JSON.read_text(encoding="utf-8"))["best"]["params"]
    speed_range = (SPEED_RATIO_RANGE[0] * model.flutter_point().airspeed,
                   SPEED_RATIO_RANGE[1] * model.flutter_point().airspeed)
    reference = BatchedDecentralizedLQG(model, speed_range, control_dt, **tuned)
    travel = np.asarray([s.max_deflection for s in model.wing.surfaces])
    caps = []
    for agent in range(N_AGENTS):
        norms = np.linalg.norm(reference.gains[agent][:, agent, :], axis=-1) / travel[agent]
        caps.append(float(norms.max()))
    return caps


def gain_penalty(gain_rows: np.ndarray, model: AeroelasticModel, caps: list[float]) -> float:
    travel = np.asarray([s.max_deflection for s in model.wing.surfaces])
    total = 0.0
    for agent in range(N_AGENTS):
        norm = np.linalg.norm(gain_rows[agent]) / travel[agent]
        excess = np.log(max(norm, 1.0e-300) / caps[agent])
        total += max(0.0, excess) ** 2
    return GAIN_PENALTY * total


# -------------------------------------------------------------- optimisation


class FixedDesignProblem:
    """Objective for Design A (one design speed) and for each Design B grid point."""

    def __init__(self, model, cache, control_dt, caps, design_ratio, eval_ratios):
        self.model = model
        self.cache = cache
        self.dt = control_dt
        self.caps = caps
        self.design_ratio = design_ratio
        self.eval_ratios = tuple(eval_ratios)
        self.history: list[dict] = []

    def __call__(self, theta: np.ndarray) -> float:
        theta = clip_parameters(theta)
        began = time.time()
        try:
            controller = build_fixed_controller(self.model, self.cache, self.design_ratio, theta)
            sigmas = np.array([
                spectral_abscissa(
                    decentralised_loop(self.model, controller, ratio, self.cache), self.dt
                )
                for ratio in self.eval_ratios
            ])
            if not np.all(np.isfinite(sigmas)):
                raise FloatingPointError("non-finite closed-loop spectrum")
            penalty = gain_penalty(controller.gains_rows_for_penalty(), self.model, self.caps)
            value = log_sum_exp(sigmas) + penalty
            status, error = "ok", None
        except (np.linalg.LinAlgError, FloatingPointError, ValueError) as failure:
            sigmas, penalty, value = None, None, INVALID_VALUE
            status, error = "failed", f"{type(failure).__name__}: {failure}"
        self.history.append({
            "evaluation": len(self.history),
            "status": status,
            "error": error,
            "objective": float(value),
            "worst_sigma": None if sigmas is None else float(np.max(sigmas)),
            "smooth_worst_sigma": None if sigmas is None else log_sum_exp(sigmas),
            "gain_penalty": None if penalty is None else float(penalty),
            "theta": [float(v) for v in theta],
            "seconds": time.time() - began,
        })
        return float(value)


def run_local_search(problem: FixedDesignProblem, start: np.ndarray, label: str) -> dict:
    """L-BFGS-B with finite differences, then bounded Nelder-Mead polish."""
    bounds = list(PARAM_BOUNDS)
    first = minimize(
        problem, start, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 60, "eps": 1.0e-4, "ftol": 1.0e-9, "gtol": 1.0e-6},
    )
    second = minimize(
        problem, first.x, method="Nelder-Mead", bounds=bounds,
        options={"maxfev": 150, "xatol": 1.0e-4, "fatol": 1.0e-7, "adaptive": True},
    )
    best = second if second.fun <= first.fun else first
    return {
        "start": label,
        "lbfgsb": {"fun": float(first.fun), "nfev": int(first.nfev), "message": str(first.message)},
        "nelder_mead": {"fun": float(second.fun), "nfev": int(second.nfev), "message": str(second.message)},
        "theta": [float(v) for v in clip_parameters(best.x)],
        "objective": float(best.fun),
    }


def search_fixed(model, cache, control_dt, caps, design_ratio: float) -> dict:
    problem = FixedDesignProblem(model, cache, control_dt, caps, design_ratio, OBJECTIVE_RATIOS)
    runs = []
    best = None
    for label, start in seeded_starts(objective_matched_start(), RANDOM_STARTS):
        run = run_local_search(problem, start, label)
        runs.append(run)
        if best is None or run["objective"] < best["objective"]:
            best = run
    return {
        "design_ratio": design_ratio,
        "best": best,
        "starts": runs,
        "evaluations": len(problem.history),
        "failed_evaluations": sum(1 for h in problem.history if h["status"] != "ok"),
        "history": problem.history,
    }


def search_scheduled(model, cache, control_dt, caps, init_theta: np.ndarray) -> dict:
    """Design B: one parameter set per design grid point, worst case over a local band."""
    grid = np.linspace(SPEED_RATIO_RANGE[0], SPEED_RATIO_RANGE[1], _GRID_POINTS)
    spacing = grid[1] - grid[0]
    points = []
    for index, ratio in enumerate(grid):
        band = tuple(float(np.clip(round(ratio + spacing * offset, 6), 1.0, 1.55))
                     for offset in BAND_OFFSETS)
        band = tuple(sorted(set(band)))
        problem = FixedDesignProblem(model, cache, control_dt, caps, float(ratio), band)
        run = run_local_search(problem, clip_parameters(init_theta), "structured_fixed_best")
        points.append({
            "grid_index": index,
            "design_ratio": float(ratio),
            "band_ratios": list(band),
            "run": run,
            "evaluations": len(problem.history),
            "failed_evaluations": sum(1 for h in problem.history if h["status"] != "ok"),
            "history": problem.history,
        })
        print(f"  B grid {index} U={ratio:.4f}Uf: band objective {run['objective']:+.4f} "
              f"({len(problem.history)} evaluations)", flush=True)
    return {"grid_ratios": [float(g) for g in grid], "points": points}


def scheduled_controller(model, cache, grid: np.ndarray, thetas: list[np.ndarray]) -> StructuredDecentralisedController:
    gains, observers, transitions, inputs, measurements = [], [], [], [], []
    for ratio, theta in zip(grid, thetas):
        gain_rows, obs = design_agent_rows(model, cache, float(ratio), theta)
        gains.append(gain_rows)
        observers.append(obs)
        transition, input_matrix, measurement = cache.at(float(ratio))
        transitions.append(transition)
        inputs.append(input_matrix)
        measurements.append(measurement)
    return StructuredDecentralisedController(
        model,
        airspeeds=grid * cache.uf,
        gain_rows=np.stack(gains),
        observer_gains=np.stack(observers),
        transitions=np.stack(transitions),
        measurements=np.stack(measurements),
        input_matrices=np.stack(inputs),
    )


# ------------------------------------------------------- centralised H-infinity

HINF_EFFORT = 2.0e4        # same cost weights as the centralised LQG
HINF_RATE = 1.0e2
HINF_NOISE_WEIGHT = 1.0e-2  # sensor-noise weight on unit-scaled accelerometer channels
HINF_SCALE_RATIO = 1.25     # per-channel input scale taken from the rows at this speed


def sensor_scale(cache: PlantCache) -> np.ndarray:
    """Fixed per-channel scale (speed-independent): row norms at HINF_SCALE_RATIO."""
    _, _, measurement = cache.at(HINF_SCALE_RATIO)
    return np.linalg.norm(measurement, axis=1)


def hinf_generalised_plant(model, cache: PlantCache, ratio: float, scale: np.ndarray):
    """Continuous generalised plant P for ``hinfsyn`` at one speed.

    Inputs  : w = [gust, sensor noise (6)], u = [deflection commands (3)]
    Outputs : z = [energy-weighted modal states; effort-weighted commands], y = six
              accelerometers normalised by ``scale``.
    The energy weighting is the LQG state cost (modal stiffness and mass, actuator rate
    weight) and the effort weighting is the LQG input cost, so the H-infinity design
    optimises the same physical quantities as the centralised LQG.
    """
    airspeed = ratio * cache.uf
    state, control = _augmented_plant(model, airspeed)
    n_plant = model.n_states
    dimension = state.shape[0]
    gust = np.zeros((dimension, 1))
    gust[:n_plant, 0] = model.state_space(airspeed).gust_matrix[:, 0]

    measurement = _measurement_model(model, airspeed) / scale[:, None]
    state_cost, input_cost = _cost_matrices(model, HINF_EFFORT, HINF_RATE)
    eigenvalues, vectors = np.linalg.eigh(state_cost)
    keep = eigenvalues > 1.0e-12 * eigenvalues.max()
    energy_root = (vectors[:, keep] * np.sqrt(eigenvalues[keep])).T
    effort_root = np.diag(np.sqrt(np.diag(input_cost)))

    n_out_z = energy_root.shape[0] + effort_root.shape[0]
    n_sensor = measurement.shape[0]
    n_surfaces = control.shape[1]
    b_full = np.hstack([gust, np.zeros((dimension, n_sensor)), control])
    c_full = np.vstack([energy_root, np.zeros((n_surfaces, dimension)), measurement])
    d_full = np.zeros((n_out_z + n_sensor, 1 + n_sensor + n_surfaces))
    d_full[n_out_z - n_surfaces : n_out_z, 1 + n_sensor :] = effort_root
    d_full[n_out_z:, 1 : 1 + n_sensor] = HINF_NOISE_WEIGHT * np.eye(n_sensor)
    return state, b_full, c_full, d_full, n_sensor, n_surfaces


def design_hinf_at(model, cache: PlantCache, ratio: float, scale: np.ndarray, dt: float) -> dict:
    """Output-feedback H-infinity controller at one speed, discretised by zero-order hold."""
    import control as ct

    state, b_full, c_full, d_full, n_sensor, n_surfaces = hinf_generalised_plant(
        model, cache, ratio, scale
    )
    plant = ct.StateSpace(state, b_full, c_full, d_full)
    began = time.time()
    controller, closed, gamma, rcond = ct.hinfsyn(plant, n_sensor, n_surfaces)
    continuous_poles = np.linalg.eigvals(closed.A)
    discrete = ct.c2d(controller, dt, method="zoh")
    return {
        "ratio": float(ratio),
        "gamma": float(gamma),
        "controller_order": int(controller.nstates),
        "closed_loop_max_real_part": float(np.max(continuous_poles.real)),
        "rcond": [float(v) for v in np.atleast_1d(rcond)],
        "seconds": time.time() - began,
        "A": np.asarray(discrete.A), "B": np.asarray(discrete.B),
        "C": np.asarray(discrete.C), "D": np.asarray(discrete.D),
    }


class ScheduledHinfController:
    """Parallel discrete H-infinity controllers blended on output by airspeed.

    Every controller is fed the same six accelerometer channels (scaled by the fixed
    ``scale``) and keeps its own state. The commanded deflection is the blend of the
    controller outputs with the same linear weights the LQG uses for its matrices.
    """

    name = "hinf_central"

    def __init__(self, model, airspeeds, a_stack, b_stack, c_stack, d_stack, scale):
        self.model = model
        self.n_surfaces = model.wing.n_surfaces
        self.speeds = np.asarray(airspeeds, dtype=float)
        self.a_stack, self.b_stack = np.asarray(a_stack), np.asarray(b_stack)
        self.c_stack, self.d_stack = np.asarray(c_stack), np.asarray(d_stack)
        self.scale = np.asarray(scale, dtype=float)
        self._travel = np.asarray([s.max_deflection for s in model.wing.surfaces])
        self._state: np.ndarray | None = None

    def reset(self, n_envs: int) -> None:
        self._state = np.zeros((n_envs, self.speeds.size, self.a_stack.shape[-1]))

    def weights(self, airspeed: np.ndarray) -> np.ndarray:
        grid = np.arange(self.speeds.size)
        position = np.interp(airspeed, self.speeds, grid)
        lower = np.clip(np.floor(position).astype(int), 0, self.speeds.size - 1)
        upper = np.clip(lower + 1, 0, self.speeds.size - 1)
        frac = position - lower
        weights = np.zeros((airspeed.size, self.speeds.size))
        rows = np.arange(airspeed.size)
        weights[rows, lower] += 1.0 - frac
        weights[rows, upper] += frac
        return weights

    def __call__(self, env, observation: np.ndarray) -> np.ndarray:
        if self._state is None or self._state.shape[0] != env.n_envs:
            self.reset(env.n_envs)
        assert self._state is not None
        scale = env.scales.acceleration
        n_stations = observation.shape[1]
        measured = np.empty((env.n_envs, 2 * n_stations))
        measured[:, 0::2] = observation[..., 0] * scale
        measured[:, 1::2] = observation[..., 1] * scale
        y = measured / self.scale

        weights = self.weights(np.asarray(env.airspeed, dtype=float))
        outputs = np.einsum("gok,ngk->ngo", self.c_stack, self._state) + np.einsum(
            "gop,np->ngo", self.d_stack, y
        )
        command = np.einsum("ng,ngo->no", weights, outputs)
        self._state = np.einsum("gkj,ngj->ngk", self.a_stack, self._state) + np.einsum(
            "gkp,np->ngk", self.b_stack, y
        )
        self._state = np.clip(np.nan_to_num(self._state), -1e8, 1e8)
        command = np.clip(command, -self._travel, self._travel)
        return np.clip(command / self._travel, -1.0, 1.0)


def hinf_loop(model, controller: ScheduledHinfController, ratio: float, cache: PlantCache,
              scale: np.ndarray, beta: float = 1.0) -> np.ndarray:
    """Exact discrete linear closed loop of the scheduled H-infinity bank at one speed."""
    transition, input_matrix, measurement = cache.at(ratio)
    airspeed = ratio * cache.uf
    dimension = transition.shape[0]
    n_grid, nk = controller.a_stack.shape[0], controller.a_stack.shape[-1]
    weights = controller.weights(np.array([airspeed]))[0]
    sensor = measurement / scale[:, None]

    size = dimension + n_grid * nk
    closed = np.zeros((size, size))
    closed[:dimension, :dimension] = transition
    output_direct = np.einsum("g,gop->op", weights, controller.d_stack)
    closed[:dimension, :dimension] += beta * input_matrix @ output_direct @ sensor
    for index in range(n_grid):
        block = slice(dimension + index * nk, dimension + (index + 1) * nk)
        output_state = weights[index] * controller.c_stack[index]
        closed[:dimension, block] += beta * input_matrix @ output_state
        closed[block, :dimension] = controller.b_stack[index] @ sensor
        closed[block, block] = controller.a_stack[index]
    return closed


# ------------------------------------------------------------------- stages


def stage_design(model: AeroelasticModel, control_dt: float, scratch: Path) -> None:
    began = time.time()
    cache = PlantCache(model, control_dt)
    caps = gain_norm_caps(model, control_dt)
    print(f"gain-norm caps from objective-matched dLQG: {[round(c, 5) for c in caps]}", flush=True)

    print("== Design A: fixed structured controller, design speed search ==", flush=True)
    per_design = []
    for ratio in DESIGN_RATIOS:
        result = search_fixed(model, cache, control_dt, caps, ratio)
        per_design.append(result)
        print(f"  design speed {ratio:.2f}Uf: best objective {result['best']['objective']:+.4f} "
              f"({result['evaluations']} evaluations, {result['failed_evaluations']} failed)",
              flush=True)
    chosen = min(per_design, key=lambda r: r["best"]["objective"])
    theta_a = np.array(chosen["best"]["theta"])
    print(f"  chosen design speed {chosen['design_ratio']:.2f}Uf", flush=True)

    print("== Design B: per-grid-point structured controller ==", flush=True)
    scheduled = search_scheduled(model, cache, control_dt, caps, theta_a)

    payload = {
        "control_dt": control_dt,
        "flutter_speed": cache.uf,
        "caps": caps,
        "design_a": {"per_design_speed": per_design, "chosen_design_ratio": chosen["design_ratio"],
                     "theta": [float(v) for v in theta_a]},
        "design_b": scheduled,
        "runtime_seconds": time.time() - began,
    }
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "design.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {scratch / 'design.json'} in {payload['runtime_seconds']:.1f}s", flush=True)


def stage_hinf(model: AeroelasticModel, control_dt: float, scratch: Path) -> None:
    began = time.time()
    cache = PlantCache(model, control_dt)
    scale = sensor_scale(cache)
    grid = np.linspace(SPEED_RATIO_RANGE[0], SPEED_RATIO_RANGE[1], _GRID_POINTS)
    designs = []
    for ratio in grid:
        design = design_hinf_at(model, cache, float(ratio), scale, control_dt)
        designs.append(design)
        print(f"  H-inf U={ratio:.4f}Uf: gamma {design['gamma']:.3f}, order "
              f"{design['controller_order']}, max Re(CL pole) "
              f"{design['closed_loop_max_real_part']:.3f} ({design['seconds']:.1f}s)", flush=True)
    scratch.mkdir(parents=True, exist_ok=True)
    np.savez(
        scratch / "hinf_controllers.npz",
        grid=grid, scale=scale,
        A=np.stack([d["A"] for d in designs]), B=np.stack([d["B"] for d in designs]),
        C=np.stack([d["C"] for d in designs]), D=np.stack([d["D"] for d in designs]),
    )
    meta = {
        "grid_ratios": [float(g) for g in grid],
        "scale": [float(v) for v in scale],
        "scale_ratio": HINF_SCALE_RATIO,
        "effort_weight": HINF_EFFORT, "rate_weight": HINF_RATE,
        "noise_weight": HINF_NOISE_WEIGHT,
        "designs": [{k: v for k, v in d.items() if k not in ("A", "B", "C", "D")} for d in designs],
        "runtime_seconds": time.time() - began,
    }
    (scratch / "hinf.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {scratch / 'hinf.json'} in {meta['runtime_seconds']:.1f}s", flush=True)



def _load_hinf_controller(model, scratch: Path):
    meta_path = scratch / "hinf.json"
    if not meta_path.exists():
        return None, None
    stored = np.load(scratch / "hinf_controllers.npz")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    grid_airspeeds = np.asarray(meta["grid_ratios"]) * model_flutter_speed(model)
    controller = ScheduledHinfController(
        model, airspeeds=grid_airspeeds,
        a_stack=stored["A"], b_stack=stored["B"], c_stack=stored["C"], d_stack=stored["D"],
        scale=stored["scale"],
    )
    return controller, meta


def model_flutter_speed(model: AeroelasticModel) -> float:
    return float(model.flutter_point().airspeed)


def late_window_rate(controller, config: EnvConfig, ratio: float, amplitude: float,
                     n_episodes: int, window: tuple[float, float] = (1.0, 2.0),
                     seed: int = 12345) -> float:
    """Measured energy decay rate (1/s) from a small pluck, fitted over a late window only.

    Same environment, pluck signs and metric as :func:`aegis.learning.evaluate.evaluate`
    (``0.5 * d log E / dt``), but the slope is fitted over ``window`` seconds so that the
    early transient of the non-dominant modes does not bias the dominant-mode rate.
    """
    env = BatchedFlutterEnv(config, n_envs=n_episodes, seed=seed, auto_reset=False)
    speeds = np.full(n_episodes, env.flutter_speed * ratio)
    signs = np.where(np.arange(n_episodes) % 2 == 0, 1.0, -1.0)
    observation = env.reset_to(
        speeds, signs * amplitude, jam_surface=np.full(n_episodes, -1),
        jam_angle=np.zeros(n_episodes), gust_seed=seed,
    )
    controller.reset(n_episodes)
    n_steps = round(config.episode_duration / config.control_dt)
    energies = np.zeros((n_steps, n_episodes))
    for step in range(n_steps):
        action = controller(env, observation)
        observation, _, _, info = env.step(action)
        energies[step] = info["energy"]
    time = np.arange(n_steps) * config.control_dt
    in_window = (time >= window[0]) & (time <= window[1])
    rates = []
    for episode in range(n_episodes):
        valid = in_window & (energies[:, episode] > 0.0) & np.isfinite(energies[:, episode])
        if valid.sum() < 5:
            continue
        slope = np.polyfit(time[valid], np.log(energies[valid, episode]), 1)[0]
        rates.append(0.5 * slope)
    return float(np.mean(rates)) if rates else float("nan")


def _compact_history(history: list[dict]) -> list[dict]:
    """Keep every evaluation, with only the fields needed to audit the search."""
    return [
        {
            "evaluation": h["evaluation"],
            "status": h["status"],
            "objective": h["objective"],
            "worst_sigma": h["worst_sigma"],
            "theta": [round(v, 6) for v in h["theta"]],
        }
        for h in history
    ]


def _finite(value: float) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def _relative(measured: float, reference: float) -> float | None:
    if not np.isfinite(measured) or reference == 0.0:
        return None
    return float(abs(measured - reference) / abs(reference))


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(f"not serialisable: {type(value)}")


def write_table(path: Path, controllers: dict, entries: dict, linear: dict) -> None:
    order = ["dlqg_local", "dlqg_objective", "structured_robust", "structured_scheduled",
             "hinf_central", "lqg_central"]
    lines = [
        "% Classical design-space check. Rows use the standard-grid conventions of the",
        "% objective-matched table. sigma and the authority boundary come from the exact linear",
        "% closed loop of each implemented controller; beta* is the smallest fraction of the",
        "% nominal control influence for which the loop stays stable (same convention as",
        "% tab_stability.tex: lower is more tolerant, 1.000 = unstable at nominal authority).",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Controller & Healthy decay [1/s] & Held/6 & $\sigma$ at $1.05\,U_f$ & "
        r"$\sigma$ at $1.25\,U_f$ & $\sigma$ at $1.45\,U_f$ & Worst $\sigma$ (1.00--1.55) & "
        r"$\beta^*$ at $1.05/1.25/1.45\,U_f$ \\",
        r"\midrule",
    ]
    for key in order:
        if key not in controllers:
            continue
        summary = entries[key]["summary"]
        healthy = "--" if summary["healthy_mean"] is None else f"{summary['healthy_mean']:.2f}"
        held = f"{summary['stabilised']}/{summary['feasible_cells']}"
        sig = linear[key]["sigma_eval"]
        margins = linear[key]["authority_margin_eval"]
        beta = "/".join(f"{1.0 - margins[r]:.2f}" for r in ("1.05", "1.25", "1.45"))
        lines.append(
            f"{controllers[key]['label']} & {healthy} & {held} & {sig['1.05']:+.2f} & "
            f"{sig['1.25']:+.2f} & {sig['1.45']:+.2f} & {linear[key]['worst_sigma_1p00_to_1p55']:+.2f} & "
            f"{beta} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def stage_report(model: AeroelasticModel, config: EnvConfig, scratch: Path) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    from objective_matched_dlqg import grid_rows, grid_summary  # noqa: E402
    from aegis.analysis.decentralized_robustness import (  # noqa: E402
        _synthesize_agent,
        decentralized_closed_loop_matrix,
    )

    began = time.time()
    dt = config.control_dt
    design_path = scratch / "design.json"
    if design_path.exists():
        design = json.loads(design_path.read_text(encoding="utf-8"))
    else:  # the released copy is gzipped
        import gzip
        with gzip.open(scratch / "design.json.gz", "rt", encoding="utf-8") as handle:
            design = json.load(handle)
    for entry in design["design_a"]["per_design_speed"]:
        entry["history"] = _compact_history(entry["history"])
    for point in design["design_b"]["points"]:
        point["history"] = _compact_history(point["history"])
    cache = PlantCache(model, dt)
    uf = cache.uf
    speed_range = (SPEED_RATIO_RANGE[0] * uf, SPEED_RATIO_RANGE[1] * uf)
    stored = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    objective_stored = json.loads(OBJECTIVE_JSON.read_text(encoding="utf-8"))
    conditions = standard_conditions()
    stored_conditions = stored["conditions"]
    feasible = [bool(meta["feasible"]) for meta in stored_conditions]
    tuned = objective_stored["best"]["params"]

    chosen_ratio = design["design_a"]["chosen_design_ratio"]
    theta_a = np.array(design["design_a"]["theta"])
    grid = np.asarray(design["design_b"]["grid_ratios"])
    theta_b = [np.array(point["run"]["theta"]) for point in design["design_b"]["points"]]

    controllers: dict[str, dict] = {}

    def add(key, label, family, controller, loop):
        controllers[key] = {"label": label, "family": family, "controller": controller, "loop": loop}

    dlqg_default = BatchedDecentralizedLQG(model, speed_range, dt)
    dlqg_objective = BatchedDecentralizedLQG(model, speed_range, dt, **tuned)
    structured_a = build_fixed_controller(model, cache, chosen_ratio, theta_a)
    structured_b = scheduled_controller(model, cache, grid, theta_b)
    central_lqg = BatchedLQG(model, speed_range, dt)
    add("dlqg_local", "LQG, fully decentralised (default)", "decentralised", dlqg_default,
        lambda r, b: decentralised_loop(model, dlqg_default, r, cache, b))
    add("dlqg_objective", "LQG, decentralised, objective-matched", "decentralised", dlqg_objective,
        lambda r, b: decentralised_loop(model, dlqg_objective, r, cache, b))
    add("structured_robust", "Structured robust decentralised, fixed (A)", "decentralised", structured_a,
        lambda r, b: decentralised_loop(model, structured_a, r, cache, b))
    add("structured_scheduled", "Structured robust decentralised, scheduled (B)", "decentralised", structured_b,
        lambda r, b: decentralised_loop(model, structured_b, r, cache, b))
    add("lqg_central", "LQG, centralised (scheduled)", "centralised", central_lqg,
        lambda r, b: centralised_loop(model, central_lqg, r, cache, b))

    hinf_controller, hinf_meta = _load_hinf_controller(model, scratch)
    if hinf_controller is not None:
        hinf_scale = np.asarray(hinf_meta["scale"])
        add("hinf_central", "Centralised H-infinity (scheduled)", "centralised", hinf_controller,
            lambda r, b: hinf_loop(model, hinf_controller, r, cache, hinf_scale, b))

    print("== grid evaluation (standard 9 cells, 48 episodes) ==", flush=True)
    entries = {}
    for key, item in controllers.items():
        rows = grid_rows(item["controller"], config, conditions)
        entries[key] = {"rows": rows, "summary": grid_summary(rows, conditions, feasible)}
        print(f"  {key:20s} healthy mean {entries[key]['summary']['healthy_mean']} "
              f"stabilised {entries[key]['summary']['stabilised']}/"
              f"{entries[key]['summary']['feasible_cells']}", flush=True)

    print("== reproduction cross-checks ==", flush=True)
    stored_local = next(c for c in stored["controllers"] if c["key"] == "dlqg_local")
    local_diff = [abs(r["suppression_rate"] - stored_local["suppression"][i])
                  for i, r in enumerate(entries["dlqg_local"]["rows"])
                  if r["suppression_rate"] is not None and stored_local["suppression"][i] is not None]
    stored_objective_rows = objective_stored["grid"]["controllers"]["dlqg_objective"]["rows"]
    objective_diff = [abs(r["suppression_rate"] - stored_objective_rows[i]["suppression_rate"])
                      for i, r in enumerate(entries["dlqg_objective"]["rows"])
                      if r["suppression_rate"] is not None
                      and stored_objective_rows[i]["suppression_rate"] is not None]
    reproduction = {
        "dlqg_local_max_abs_suppression_difference_vs_results_json": max(local_diff),
        "dlqg_objective_max_abs_suppression_difference_vs_objective_json": max(objective_diff),
    }
    print(f"  dlqg_local vs results.json: max |diff| {max(local_diff):.3e}", flush=True)
    print(f"  dlqg_objective vs objective_matched_dlqg.json: max |diff| {max(objective_diff):.3e}",
          flush=True)

    print("== linear closed loops (exact implemented controllers) ==", flush=True)
    linear = {}
    for key, item in controllers.items():
        sigma_all = {f"{r:.2f}": spectral_abscissa(item["loop"](r, 1.0), dt) for r in OBJECTIVE_RATIOS}
        margins = {f"{r:.2f}": authority_margin(lambda b, r=r: item["loop"](r, b), dt)
                   for r in EVAL_RATIOS}
        plant_share = {}
        for r in EVAL_RATIOS:
            values, vectors = eig(item["loop"](r, 1.0))
            dominant = int(np.argmax(np.log(np.abs(values)) / dt))
            vector = vectors[:, dominant]
            plant_share[f"{r:.2f}"] = float(
                np.linalg.norm(vector[: model.n_states + model.wing.n_surfaces])
                / np.linalg.norm(vector)
            )
        linear[key] = {
            "sigma_by_ratio": sigma_all,
            "sigma_eval": {f"{r:.2f}": sigma_all[f"{r:.2f}"] for r in EVAL_RATIOS},
            "worst_sigma_1p00_to_1p55": float(max(sigma_all.values())),
            "authority_margin_eval": margins,
            "dominant_mode_plant_share_eval": plant_share,
        }
        print(f"  {key:20s} sigma {[round(sigma_all[f'{r:.2f}'], 3) for r in EVAL_RATIOS]} "
              f"worst {linear[key]['worst_sigma_1p00_to_1p55']:+.3f} "
              f"margin {[round(margins[f'{r:.2f}'], 3) for r in EVAL_RATIOS]}", flush=True)

    existing = {}
    for ratio in EVAL_RATIOS:
        speed = ratio * uf
        designs = [_synthesize_agent(model, a, speed, dt, 2.0e4, 1.0e2, 1.0e-4, 1.0e-6)
                   for a in range(model.wing.n_surfaces)]
        existing[f"{ratio:.2f}"] = spectral_abscissa(
            decentralized_closed_loop_matrix(model, designs, speed, dt), dt)
    linear["dlqg_local"]["sigma_existing_per_speed_design_model"] = existing

    print("== amplitude check at 1.45 Uf (evaluate convention, 16 episodes) ==", flush=True)
    amplitude = {}
    for key, item in controllers.items():
        rows = []
        for value in AMPLITUDES:
            result = evaluate(item["controller"], config, [EvalCondition(1.45)],
                              n_episodes=AMPLITUDE_EPISODES, initial_tip_plunge=value)[0]
            rows.append({"initial_tip_plunge_m": value,
                         "decay_rate": _finite(result.suppression_rate),
                         "divergence_rate": float(result.divergence_rate)})
        amplitude[key] = rows
        print(f"  {key:20s} " + " ".join(f"{r['decay_rate']:+.3f}" for r in rows), flush=True)

    print("== small-amplitude validation (1e-4 m pluck, linear vs nonlinear) ==", flush=True)
    validation = {}
    for key, item in controllers.items():
        per_ratio = {}
        for ratio in VALIDATION_RATIOS:
            linear_sigma = spectral_abscissa(item["loop"](ratio, 1.0), dt)
            measured_full = evaluate(item["controller"], config, [EvalCondition(ratio)],
                                     n_episodes=AMPLITUDE_EPISODES,
                                     initial_tip_plunge=VALIDATION_AMPLITUDE)[0].suppression_rate
            measured_late = late_window_rate(item["controller"], config, ratio,
                                             VALIDATION_AMPLITUDE, AMPLITUDE_EPISODES)
            per_ratio[f"{ratio:.2f}"] = {
                "linear_sigma": linear_sigma,
                "nonlinear_full_window": _finite(measured_full),
                "nonlinear_late_window_1_to_2s": _finite(measured_late),
                "relative_difference_full_window": _relative(measured_full, linear_sigma),
                "relative_difference_late_window": _relative(measured_late, linear_sigma),
            }
            print(f"  {key:20s} U={ratio:.2f}: linear {linear_sigma:+.3f}  "
                  f"full {measured_full:+.3f}  late {measured_late:+.3f}", flush=True)
        validation[key] = per_ratio

    payload = {
        "description": (
            "Structured robust decentralised controller (A: one fixed parameter set; "
            "B: per-grid-point parameter sets, blended), with centralised H-infinity and "
            "LQG references, evaluated on the standard grid and with exact linear closed "
            "loops of the implemented controllers."
        ),
        "flutter_speed": uf,
        "control_dt": dt,
        "conventions": {
            "sigma": "ln(max|eig|)/control_dt of the exact discrete linear closed loop, 1/s",
            "authority_margin": "1 - beta*, beta* = smallest control-influence scale that keeps the loop stable (higher is more tolerant)",
            "healthy_decay": "suppression_rate on healthy conditions, negative is decay",
        },
        "design_a": {
            "structure": "per-surface observer on own two accelerometers, own-command feedback, no communication; one constant parameter set",
            "parameterisation": list(PARAM_NAMES),
            "bounds_log10": [list(b) for b in PARAM_BOUNDS],
            "objective": {
                "description": f"log-sum-exp (beta={LSE_BETA}) over U/Uf in {list(OBJECTIVE_RATIOS)} of sigma, plus gain-norm penalty",
                "gain_penalty_weight": GAIN_PENALTY,
                "gain_norm_caps": design["caps"],
                "invalid_value": INVALID_VALUE,
            },
            "search": {
                "design_speed_ratios": list(DESIGN_RATIOS),
                "chosen_design_ratio": chosen_ratio,
                "starts": f"objective-matched dLQG weights and unit scales, plus {RANDOM_STARTS} seeded perturbations (default_rng(0..{RANDOM_STARTS - 1}), sd {RANDOM_START_SCALE} decades)",
                "local_search": "L-BFGS-B (eps 1e-4, maxiter 60) then bounded Nelder-Mead (maxfev 150)",
            },
            "per_design_speed": design["design_a"]["per_design_speed"],
            "best_theta": theta_a.tolist(),
            "best_decoded": decode(theta_a),
        },
        "design_b": {
            "structure": "same as A, per grid point, local band objective, same blending as BatchedDecentralizedLQG",
            "band_offsets_grid_spacings": BAND_OFFSETS.tolist(),
            "grid_ratios": design["design_b"]["grid_ratios"],
            "points": design["design_b"]["points"],
        },
        "hinf": None if hinf_meta is None else {
            "design": "continuous hinfsyn (slycot sb10ad, gamma-optimal), discretised zero-order hold at control_dt; parallel bank blended on output",
            "effort_weight": HINF_EFFORT, "rate_weight": HINF_RATE,
            "noise_weight": HINF_NOISE_WEIGHT, "scale_ratio": HINF_SCALE_RATIO,
            "designs": hinf_meta["designs"],
        },
        "controllers": {
            key: {
                "label": item["label"],
                "family": item["family"],
                "grid": entries[key],
                "linear": linear[key],
                "amplitude_1p45": amplitude[key],
                "validation_1e4": validation[key],
            }
            for key, item in controllers.items()
        },
        "evaluation_grid": {
            "episodes": GRID_EPISODES,
            "conditions": [c.describe() for c in conditions],
            "feasible": feasible,
        },
        "reproduction_check": reproduction,
        "runtime_seconds": {"design": design["runtime_seconds"], "report": time.time() - began},
    }
    if hinf_meta is None:
        payload["hinf_skipped_reason"] = "hinf.json not found in scratch directory"
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "structured_classical.json").write_text(
        json.dumps(payload, default=_json_default), encoding="utf-8")
    write_table(OUTDIR / "tab_structured_classical.tex", controllers, entries, linear)
    print(f"wrote {OUTDIR / 'structured_classical.json'}")
    print(f"wrote {OUTDIR / 'tab_structured_classical.tex'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("design", "hinf", "report", "table", "all"), default="all")
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    return parser.parse_args()


def stage_table() -> None:
    """Rewrite tab_structured_classical.tex from the saved structured_classical.json."""
    payload = json.loads((OUTDIR / "structured_classical.json").read_text(encoding="utf-8"))
    controllers = payload["controllers"]
    entries = {key: item["grid"] for key, item in controllers.items()}
    linear = {key: item["linear"] for key, item in controllers.items()}
    write_table(OUTDIR / "tab_structured_classical.tex", controllers, entries, linear)
    print(f"wrote {OUTDIR / 'tab_structured_classical.tex'}")


def main() -> None:
    args = _parse_args()
    if args.stage == "table":
        stage_table()
        return
    config = EnvConfig(episode_duration=EPISODE_DURATION, speed_ratio_range=SPEED_RATIO_RANGE)
    model = AeroelasticModel(GOLAND_WING)
    if args.stage in ("design", "all"):
        stage_design(model, config.control_dt, args.scratch)
    if args.stage in ("hinf", "all"):
        stage_hinf(model, config.control_dt, args.scratch)
    if args.stage in ("report", "all"):
        stage_report(model, config, args.scratch)


if __name__ == "__main__":
    main()
