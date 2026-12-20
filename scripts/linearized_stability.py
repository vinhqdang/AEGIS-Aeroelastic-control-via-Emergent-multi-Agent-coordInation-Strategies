"""Local (small-signal) closed-loop stability of trained feedforward MARL controllers.

The revision asks for closed-loop stability evidence for the learned multi-agent
controllers, not only for their evaluated suppression rates. This script answers
the local question directly:

1. The closed loop is the *actual* discrete-time step map of
   :class:`~aegis.envs.batched.BatchedFlutterEnv` with the policy in the loop.
   The state is ``z = (plant, deflection)`` of dimension ``d = n_plant + n_agents``.
   RK4 substeps, actuator lag, rate and travel limits and the float32 observation
   construction are therefore exactly those used in training and evaluation.
2. The Jacobian ``J`` of that map is formed by central differences, using one
   batched environment step over ``2d + 1`` perturbed copies of the state.
   The step ``h`` is chosen by a ladder check: ``h`` and ``10 h`` must give the
   same Jacobian to within 1e-3 relative. The default ``1e-6`` is often too small
   here, because the policy observation is float32.
3. The policy command at the origin is generally non-zero, so the origin is not an
   equilibrium. The equilibrium ``z*`` (fixed point of the step map) is found by
   Newton iteration on ``F(z) - z`` with the finite-difference Jacobian. Both
   ``rho(J(0))`` and ``rho(J(z*))`` are reported. The headline numbers use ``z*``.
   At ``z = 0`` the actuator rate limit is typically active, so the Jacobian there
   does not describe the closed loop near an equilibrium.
4. ``sigma = ln(rho) / control_dt`` is the dominant growth rate in 1/s. For the
   structural energy ``E``, ``sigma`` equals ``0.5 d(log E)/dt`` of the dominant
   mode, which is the same statistic as the evaluated suppression rate.
5. Gain margin: the policy command is multiplied by ``alpha`` and the stability
   interval containing ``alpha = 1`` is located by a 401-point scan on [0, 20]
   followed by bisection. Authority margin: the TRUE plant control influence is
   multiplied by ``beta`` and the boundary closest to 1 is located, using the same
   definition as :func:`aegis.analysis.decentralized_robustness.control_authority_margin`
   (direction ``"loss"``, tolerance 1e-3).
6. The decentralised LQG baseline is evaluated with the existing functions in
   :mod:`aegis.analysis.decentralized_robustness`, designed at each evaluation
   speed as in ``scripts/robust_baseline_check.py``. Its gain margin is computed
   by scaling the gain rows, which is exact for the linear closed loop.

Validation is reported in the output: the Jacobian linearity check, the
correlation between ``sigma`` and the evaluated healthy decay rates stored in the
run JSON, and a nonlinear simulation from a 1e-4 m modal perturbation of the
equilibrium for two policies, which should reproduce ``sigma``.

Usage::

    python scripts/linearized_stability.py --root <runs root> \
        --groups credit_s005,arch_s005 --out paper/revision/stability.json

The LaTeX table is written next to the JSON as ``tab_stability.tex``.
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_agents import CENTRAL_STATE_DIM  # noqa: E402

from aegis.analysis.decentralized_robustness import (  # noqa: E402
    _synthesize_agent,
    control_authority_margin,
    decentralized_closed_loop_matrix,
)
from aegis.envs.batched import BatchedFlutterEnv  # noqa: E402
from aegis.envs.flutter_marl import EnvConfig  # noqa: E402
from aegis.learning.evaluate import LearnedController  # noqa: E402
from aegis.learning.networks import MultiAgentPolicy, PolicySpec  # noqa: E402
from aegis.physics.aeroelastic import AeroelasticModel  # noqa: E402
from aegis.physics.wing import GOLAND_WING, goland_with_surfaces  # noqa: E402

torch.set_num_threads(1)

CONTROL_DT = EnvConfig().control_dt
EPISODE_DURATION = 4.0  # long enough that no linearisation or validation run truncates
#: Same stability threshold as ``decentralized_closed_loop_stable``.
STABLE_RHO = 1.0 - 1.0e-6
HEALTHY_SPEEDS = (1.05, 1.25, 1.45)
SPEED_GRID = tuple(round(1.0 + 0.05 * index, 2) for index in range(13))  # 1.00 .. 1.60
STEP_LADDER = (1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3)
LINEARITY_TOLERANCE = 1.0e-3
FIXED_POINT_TOLERANCE = 1.0e-7  # absolute, in state units (m, m/s, rad)
FIXED_POINT_ITERATIONS = 40
GAIN_GRID_POINTS = 401
GAIN_MAX = 20.0
GAIN_TOLERANCE = 1.0e-3
AUTHORITY_SCAN = np.linspace(1.0, 0.0, 51)
AUTHORITY_TOLERANCE = 1.0e-3
# Decentralised LQG design, as in scripts/robust_baseline_check.py.
LQG_EFFORT, LQG_RATE, LQG_PROCESS, LQG_MEASUREMENT = 2.0e4, 1.0e2, 1.0e-4, 1.0e-6
#: Observer structure of the LQG rows: "own" is the implemented BatchedDecentralizedLQG (each
#: observer driven by its own command only); "full" is the earlier all-commands model.
LQG_OBSERVER_INPUT = "own"
NONLINEAR_PERTURBATION = 1.0e-4  # m, modal tip plunge added to the equilibrium
NONLINEAR_DURATION = 2.0  # s

# ----------------------------------------------------------------- primitives


def spectral_radius(matrix: np.ndarray) -> float:
    if not np.all(np.isfinite(matrix)):
        return float("nan")
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def growth_rate(rho: float) -> float:
    """Continuous-time growth rate in 1/s, ``ln(rho) / control_dt``."""
    if not np.isfinite(rho):
        return float("nan")
    return float(np.log(max(rho, 1.0e-300)) / CONTROL_DT)


def margin_interval(evaluate, points: int = GAIN_GRID_POINTS, alpha_max: float = GAIN_MAX,
                    tolerance: float = GAIN_TOLERANCE) -> dict:
    """Stability interval in a scalar gain ``alpha`` containing ``alpha = 1``.

    ``evaluate(alpha, warm)`` returns ``(stable, warm_start_or_None)``. The grid is
    scanned upward from 0 so that equilibria can be warm-started from their
    neighbours, then both boundaries next to 1 are refined by bisection.
    """
    grid = np.linspace(0.0, alpha_max, points)
    unit = int(round(1.0 / (grid[1] - grid[0])))
    flags: list[bool] = []
    warms: list = []
    warm = None
    for alpha in grid:
        stable, state = evaluate(float(alpha), warm)
        flags.append(bool(stable))
        warms.append(state)
        if state is not None:
            warm = state
    if not flags[unit]:
        return {"lo": None, "hi": None, "contains_one": False, "saturated": False}

    low = unit
    while low > 0 and flags[low - 1]:
        low -= 1
    if low == 0:
        lo = 0.0
    else:
        lo = _bisect(evaluate, grid[low - 1], grid[low], warms[low], tolerance)

    high = unit
    while high < points - 1 and flags[high + 1]:
        high += 1
    saturated = high == points - 1
    if saturated:
        hi = alpha_max
    else:
        hi = _bisect(evaluate, grid[high + 1], grid[high], warms[high], tolerance)
    return {"lo": float(lo), "hi": float(hi), "contains_one": True, "saturated": saturated}


def _bisect(evaluate, unstable: float, stable: float, warm, tolerance: float) -> float:
    """Refine a stability boundary between an unstable and a stable value."""
    while abs(stable - unstable) > tolerance:
        mid = 0.5 * (stable + unstable)
        ok, state = evaluate(mid, warm)
        if ok:
            stable = mid
            if state is not None:
                warm = state
        else:
            unstable = mid
    return stable


def authority_boundary(evaluate, tolerance: float = AUTHORITY_TOLERANCE) -> float:
    """Control-authority loss factor at which the closed loop first goes unstable.

    Same convention as :func:`control_authority_margin` with ``direction="loss"``:
    1.0 if the nominal loop is already unstable, otherwise the stable boundary
    found on the way down from 1.0 (within ``tolerance``). Returns 0.0 if the loop
    stays stable down to zero authority.
    """
    ok, warm = evaluate(1.0, None)
    if not ok:
        return 1.0
    stable_beta = 1.0
    unstable_beta = 0.0
    found_boundary = False
    for beta in AUTHORITY_SCAN[1:]:
        ok, state = evaluate(float(beta), warm)
        if not ok:
            unstable_beta = float(beta)
            found_boundary = True
            break
        stable_beta, warm = float(beta), state
    if not found_boundary:
        return 0.0
    while stable_beta - unstable_beta > tolerance:
        mid = 0.5 * (stable_beta + unstable_beta)
        ok, state = evaluate(mid, warm)
        if ok:
            stable_beta, warm = mid, state
        else:
            unstable_beta = mid
    return float(stable_beta)


# ------------------------------------------------------- learned controllers


class LoopAnalysis:
    """Discrete closed-loop map of one policy in the real environment, and its linearisation."""

    def __init__(self, config: EnvConfig, policy: MultiAgentPolicy, device: torch.device):
        probe = BatchedFlutterEnv(config, n_envs=1, seed=0, auto_reset=False)
        self.n_plant = probe.n_plant
        self.n_modes = probe.n_modes
        self.n_agents = probe.n_agents
        self.d = self.n_plant + self.n_agents
        self.n = 2 * self.d + 1  # nominal row, then +h and -h for each coordinate
        self.env = BatchedFlutterEnv(config, n_envs=self.n, seed=0, auto_reset=False)
        self.controller = LearnedController(policy, device, deterministic=True)
        self.flutter = self.env.flutter_speed
        self.alpha = 1.0
        self.zero = np.zeros(self.d)
        self.unresolved = 0

    # ---------------------------------------------------------------- system
    def set_condition(self, speed_ratio: float, beta: float = 1.0) -> None:
        """Reset to the airspeed with no jams and no turbulence, scaling the TRUE control influence by beta."""
        speeds = np.full(self.n, self.flutter * speed_ratio)
        self.env.reset_to(speeds, np.zeros(self.n), np.zeros(self.n))
        self.env._control_matrix[:] = self.env._control_matrix * beta

    def apply(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One environment step from each row of ``states``; returns next states and actions."""
        env = self.env
        env._plant[:] = states[:, : self.n_plant]
        env._deflection[:] = states[:, self.n_plant :]
        env._step_count[:] = 0  # keeps truncation out of the linearisation
        observation = env._observations()
        # Feedforward policies carry no state, so resetting the controller is exact.
        self.controller.reset(self.n)
        action = np.asarray(self.alpha * self.controller(env, observation), dtype=float)
        _, _, dones, _ = env.step(action)
        nxt = np.concatenate([env._plant, env._deflection], axis=1)
        # A diverged iterate (large gain, Newton overshoot) is not a valid linear
        # sample. NaN propagates to the Jacobian, which the callers treat as
        # unresolved and therefore not locally stable.
        nxt[np.asarray(dones, dtype=bool)] = np.nan
        return nxt, action

    def jacobian(self, z: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Central-difference Jacobian of the step map at ``z``.

        Returns ``(J, F(z), action(z))``. ``J[:, j]`` is ``(F(z + h e_j) - F(z - h e_j)) / 2h``.
        """
        index = np.arange(self.d)
        stacked = np.tile(z, (self.n, 1))
        stacked[2 * index + 1, index] += h
        stacked[2 * index + 2, index] -= h
        nxt, action = self.apply(stacked)
        jac = ((nxt[1::2] - nxt[2::2]) / (2.0 * h)).T
        return jac, nxt[0], action[0]

    def diagnostics(self, z: np.ndarray, action: np.ndarray) -> dict:
        """Flags for clipping and rate limits, which would make the linearisation piecewise."""
        env = self.env
        deflection = z[self.n_plant :]
        command = np.clip(action, -1.0, 1.0) * env._travel
        target = np.clip(command, -env._travel, env._travel)
        raw_rate = (target - deflection) / env._tau
        return {
            "command_clipped": bool(np.any(np.abs(action) >= 0.999)),
            "rate_limited": bool(np.any(np.abs(raw_rate) >= 0.999 * env._max_rate)),
            "near_travel": bool(np.any(np.abs(deflection) >= 0.99 * env._travel)),
        }

    def linearity_gap(self, z: np.ndarray, h: float) -> float:
        """Relative difference between the Jacobians at ``h`` and ``10 h``."""
        small = self.jacobian(z, h)[0]
        large = self.jacobian(z, 10.0 * h)[0]
        return float(np.linalg.norm(small - large) / np.linalg.norm(large))

    def choose_step(self, z: np.ndarray) -> tuple[float, dict]:
        """Smallest ladder step whose Jacobian is stable to 1e-3 under a tenfold change."""
        report: dict[str, float] = {}
        for h in STEP_LADDER:
            report[f"{h:g}"] = self.linearity_gap(z, h)
            if report[f"{h:g}"] < LINEARITY_TOLERANCE:
                return h, report
        best = min(report, key=report.get)
        return float(best), report

    def fixed_point(self, start: np.ndarray, h: float) -> dict:
        """Newton iteration on ``F(z) - z = 0`` with the finite-difference Jacobian."""
        eye = np.eye(self.d)
        z = np.array(start, dtype=float)
        iteration = 0
        residual = float("inf")
        for iteration in range(FIXED_POINT_ITERATIONS + 1):
            jac, image, action = self.jacobian(z, h)
            delta = image - z
            residual = float(np.max(np.abs(delta)))
            if not np.isfinite(residual) or residual < FIXED_POINT_TOLERANCE:
                break
            if iteration == FIXED_POINT_ITERATIONS:
                break
            try:
                step = np.linalg.lstsq(jac - eye, -delta, rcond=None)[0]
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)):
                break
            z = z + step
        converged = bool(np.isfinite(residual) and residual < FIXED_POINT_TOLERANCE)
        return {
            "z": z,
            "jacobian": jac,
            "action": action,
            "residual": residual,
            "converged": converged,
            "iterations": iteration,
            "diagnostics": self.diagnostics(z, action),
        }

    def analyse(self, start: np.ndarray, h: float) -> tuple[dict, float, bool]:
        """Fixed point, spectral radius and local stability at the current alpha and beta."""
        fp = self.fixed_point(start, h)
        rho = spectral_radius(fp["jacobian"])
        stable = bool(fp["converged"] and np.isfinite(rho) and rho < STABLE_RHO)
        if not fp["converged"]:
            self.unresolved += 1
        return fp, rho, stable

    # ------------------------------------------------------------ per speed
    def analyse_speed(self, speed_ratio: float, full: bool) -> tuple[dict, dict]:
        """Linear stability at one speed. Returns ``(summary, fixed_point)``."""
        self.alpha = 1.0
        self.set_condition(speed_ratio)
        h, ladder = self.choose_step(self.zero)
        jac0, _, action0 = self.jacobian(self.zero, h)
        rho0 = spectral_radius(jac0)
        fp, rho, stable = self.analyse(self.zero, h)
        result = {
            "step": h,
            "linearity_ladder_at_zero": ladder,
            "rho_at_zero": rho0,
            "sigma_at_zero": growth_rate(rho0),
            "action_max_at_zero": float(np.max(np.abs(action0))),
            "rho": rho,
            "sigma": growth_rate(rho),
            "stable": stable,
            "fixed_point_converged": fp["converged"],
            "fixed_point_residual": fp["residual"],
            "fixed_point_iterations": fp["iterations"],
            "fixed_point_offset": float(np.linalg.norm(fp["z"])),
            "fixed_point_action_max": float(np.max(np.abs(fp["action"]))),
            "fixed_point_diagnostics": fp["diagnostics"],
            "linearity_gap_at_fixed_point": self.linearity_gap(fp["z"], h),
        }
        if full:
            self._margins(speed_ratio, h, fp["z"], result)
            self.set_condition(speed_ratio)
            self.alpha = 1.0
        return result, fp

    def _margins(self, speed_ratio: float, h: float, z_star: np.ndarray, result: dict) -> None:
        self.alpha = 0.0
        self.set_condition(speed_ratio)
        open_loop = self.jacobian(self.zero, h)[0]
        result["open_loop_rho"] = spectral_radius(open_loop)
        result["open_loop_sigma"] = growth_rate(result["open_loop_rho"])

        self.alpha = 1.0
        self.set_condition(speed_ratio)
        self.unresolved = 0

        def gain_eval(alpha: float, warm):
            self.alpha = alpha
            fp, _, stable = self.analyse(self.zero if warm is None else warm, h)
            return stable, (fp["z"] if fp["converged"] else None)

        result["gain_margin"] = margin_interval(gain_eval)
        result["gain_margin_unresolved"] = self.unresolved
        self.alpha = 1.0

        self.unresolved = 0

        def authority_eval(beta: float, warm):
            self.set_condition(speed_ratio, beta)
            fp, _, stable = self.analyse(z_star if warm is None else warm, h)
            return stable, (fp["z"] if fp["converged"] else None)

        result["authority_margin"] = authority_boundary(authority_eval)
        result["authority_margin_unresolved"] = self.unresolved


# ------------------------------------------------------------------ baseline


def lqg_speed(model: AeroelasticModel, speed_ratio: float, full: bool,
              observer_input: str = LQG_OBSERVER_INPUT, effort: float = LQG_EFFORT,
              ltr_rho: float = 0.0, process: float = LQG_PROCESS) -> dict:
    """Decentralised LQG closed loop at one speed, designed there (as in robust_baseline_check).

    ``observer_input="own"`` models the implemented controller (each observer driven by its own
    command only); ``"full"`` reproduces the earlier model in which every observer was driven
    by all commands through the true input matrix.
    """
    speed = speed_ratio * model.flutter_point().airspeed
    designs = [
        _synthesize_agent(model, agent, speed, CONTROL_DT, effort, LQG_RATE,
                          process, LQG_MEASUREMENT, ltr_rho=ltr_rho)
        for agent in range(model.wing.n_surfaces)
    ]
    rho = spectral_radius(decentralized_closed_loop_matrix(
        model, designs, speed, CONTROL_DT, observer_input=observer_input))
    result = {
        "rho": rho,
        "sigma": growth_rate(rho),
        "stable": bool(rho < STABLE_RHO),
    }
    if full:
        def gain_eval(alpha: float, _warm):
            scaled = [replace(design, gain_row=alpha * design.gain_row) for design in designs]
            value = spectral_radius(decentralized_closed_loop_matrix(
                model, scaled, speed, CONTROL_DT, observer_input=observer_input))
            return bool(value < STABLE_RHO), None

        result["gain_margin"] = margin_interval(gain_eval)
        result["authority_margin"] = float(control_authority_margin(
            model, designs, speed, CONTROL_DT, direction="loss", observer_input=observer_input))
    return result


# ---------------------------------------------------------------- validation


def nonlinear_decay(config: EnvConfig, policy: MultiAgentPolicy, device: torch.device,
                    speed_ratio: float, z_star: np.ndarray, jacobian: np.ndarray) -> dict:
    """Simulate the nonlinear environment from the equilibrium plus a 1e-4 m modal plunge.

    The structural energy is measured relative to the equilibrium, so the static
    offset of the equilibrium does not contaminate the decay fit.
    """
    env = BatchedFlutterEnv(config, n_envs=1, seed=0, auto_reset=False)
    env.reset_to(np.array([env.flutter_speed * speed_ratio]), np.zeros(1), np.zeros(1))
    n_plant = env.n_plant
    nm = env.n_modes
    start = z_star.copy()
    start[0] += NONLINEAR_PERTURBATION
    env._plant[0] = start[:n_plant]
    env._deflection[0] = start[n_plant:]
    equilibrium = z_star[:n_plant]

    controller = LearnedController(policy, device, deterministic=True)
    controller.reset(1)
    observation = env._observations()
    steps = round(NONLINEAR_DURATION / config.control_dt)
    mass, stiffness = env.model.mass, env.model.stiffness
    times, energies = [], []
    for step in range(steps):
        q = env._plant[0, :nm] - equilibrium[:nm]
        r = env._plant[0, nm : 2 * nm] - equilibrium[nm : 2 * nm]
        energies.append(0.5 * r @ mass @ r + 0.5 * q @ stiffness @ q)
        times.append(step * config.control_dt)
        action = controller(env, observation)
        observation, _, dones, _ = env.step(action)
        if np.any(dones):
            return {"sigma_nonlinear": float("nan"), "diverged": True}
    time_axis = np.asarray(times)
    energy = np.asarray(energies)
    # The policy observation is float32, so the closed loop settles on a dead band
    # about 1e-6 of the initial amplitude from the equilibrium. Energy below that
    # floor is quantisation, not dynamics, and is excluded from the fit. The fit
    # window runs from the first time the energy falls below 1e-2 of its start
    # until it reaches 1e-6 of its start (or the end of the run).
    ratio = energy / energy[0]
    below = np.nonzero(ratio < 1.0e-2)[0]
    if below.size == 0:
        return {"sigma_nonlinear": float("nan"), "diverged": False,
                "reason": "energy never fell below 1e-2 of its start"}
    window = np.zeros(ratio.shape, dtype=bool)
    window[below[0] :] = True
    window &= ratio > 1.0e-6
    if window.sum() < 5:
        return {"sigma_nonlinear": float("nan"), "diverged": False,
                "reason": "fit window too short"}
    slope = np.polyfit(time_axis[window], np.log(energy[window]), 1)[0]
    linear_slope = _linear_energy_slope(
        jacobian, start - z_star, steps, nm, mass, stiffness, window
    )
    return {
        "sigma_nonlinear": float(0.5 * slope),
        "sigma_linear_energy_fit": linear_slope,
        "diverged": False,
        "fit_window_s": [float(time_axis[window][0]), float(time_axis[window][-1])],
        "energy_floor_relative": float(ratio.min()),
    }


def _linear_energy_slope(jacobian: np.ndarray, perturbation: np.ndarray, steps: int,
                         nm: int, mass: np.ndarray, stiffness: np.ndarray,
                         window: np.ndarray) -> float:
    """Energy-decay slope (1/s) of the exact linear map, over the same window.

    Uses the fixed-point Jacobian, so it contains no float32 quantisation. Agreement
    with ``sigma`` checks that the modal energy decays at the dominant eigenvalue.
    """
    if window.sum() < 5:
        return float("nan")
    state = perturbation.copy()
    energies = np.zeros(steps)
    for step in range(steps):
        q = state[:nm]
        r = state[nm : 2 * nm]
        energies[step] = 0.5 * r @ mass @ r + 0.5 * q @ stiffness @ q
        state = jacobian @ state
    times = np.arange(steps) * CONTROL_DT
    return float(0.5 * np.polyfit(times[window], np.log(energies[window]), 1)[0])


# ------------------------------------------------------------------- loading


def load_policy(json_path: Path, pt_path: Path, device: torch.device):
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    variant = payload["variant"]
    surfaces = re.search(r"_n(\d+)_s\d+$", json_path.stem)
    wing = goland_with_surfaces(int(surfaces.group(1))) if surfaces else GOLAND_WING
    scale = float(payload.get("control_authority_scale") or 1.0)
    config = EnvConfig(
        wing=wing,
        reward_mode=variant["reward_mode"],
        comm_mode=variant["comm_mode"],
        base_controller=variant.get("base_controller", "none"),
        residual_authority=variant.get("residual_authority", 1.0),
        speed_ratio_range=(1.0, 1.5),
        episode_duration=EPISODE_DURATION,
        control_authority_scale=scale,
    )
    probe = BatchedFlutterEnv(config, n_envs=1, seed=0, auto_reset=False)
    spec = PolicySpec(
        obs_dim=probe.obs_dim,
        n_agents=probe.n_agents,
        use_phasor_consensus=False,
        use_phase_locked_head=False,
        consensus_rounds=variant.get("consensus_rounds", 2),
        use_health_channel=bool(variant.get("use_health_channel", False)),
        central_state_dim=CENTRAL_STATE_DIM if variant.get("central_critic") else None,
    )
    policy = MultiAgentPolicy(spec).to(device)
    policy.load_state_dict(torch.load(pt_path, map_location=device))
    policy.eval()
    return payload, config, policy, scale


def skip_reason(variant: dict) -> str | None:
    reasons = []
    if variant.get("use_phasor_consensus"):
        reasons.append("recurrent phasor encoder")
    if variant.get("use_phase_locked_head"):
        reasons.append("phase-locked head")
    if variant.get("base_controller", "none") != "none":
        reasons.append(f"residual on {variant['base_controller']}")
    return ", ".join(reasons) or None


def evaluated_healthy_rates(payload: dict) -> dict[str, float]:
    rates = {}
    for row in payload.get("results", []):
        condition = row["condition"]
        if condition["jam_surface"] < 0:
            rates[f"{condition['speed_ratio']:.2f}"] = float(row["suppression_rate"])
    return rates


# ---------------------------------------------------------------- reporting


def _is_healthy(speed: float) -> bool:
    return any(abs(speed - healthy) < 1.0e-9 for healthy in HEALTHY_SPEEDS)


def _fmt_interval(entry: dict | None) -> str:
    if entry is None:
        return "--"
    if not entry.get("contains_one"):
        return "unstable at 1"
    hi = ">=20" if entry["saturated"] else f"{entry['hi']:.2f}"
    return f"[{entry['lo']:.2f}, {hi}]"


def write_table(path: Path, rows: list[dict], lqg_rows: list[dict]) -> None:
    lines = [
        "% Requires \\usepackage{booktabs}. Generated by scripts/linearized_stability.py.",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Group & Controller & $U/U_f$ & Locally stable & $\\sigma$ (median, 1/s) "
        "& Gain margin (median) & Authority margin (median) \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{_escape(row['group'])} & {_escape(row['variant'])} & {row['speed']:.2f} & "
            f"{row['stable_count']}/{row['n']} & {_fmt_value(row['sigma'], '{:.2f}')} & "
            f"{row['gain_margin']} & {_fmt_value(row['authority'], '{:.3f}')} \\\\"
        )
    lines.append("\\midrule")
    for row in lqg_rows:
        lines.append(
            f"{_escape(row['group'])} & dLQG & {row['speed']:.2f} & "
            f"{row['stable_count']}/{row['n']} & {_fmt_value(row['sigma'], '{:.2f}')} & "
            f"{row['gain_margin']} & {_fmt_value(row['authority'], '{:.3f}')} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _escape(text: str) -> str:
    return text.replace("_", "\\_")


def _fmt_value(values, fmt: str) -> str:
    finite = [v for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return "--"
    return fmt.format(float(np.median(finite)))


def _median_gain_margin(entries: list[dict]) -> str:
    stable_entries = [e for e in entries if e is not None and e.get("contains_one")]
    unstable = len(entries) - len(stable_entries)
    if not stable_entries:
        return "unstable at 1"
    los = [e["lo"] for e in stable_entries]
    his = [e["hi"] if not e["saturated"] else np.inf for e in stable_entries]
    hi_median = float(np.median(his))
    hi = "$\\ge 20$" if not np.isfinite(hi_median) else f"{hi_median:.2f}"
    text = f"$[{float(np.median(los)):.2f}, {hi}]$"
    if unstable:
        text += f" ({unstable} unstable)"
    return text


# ------------------------------------------------------------------- driver


def main() -> None:
    args = _parse_args()
    device = torch.device("cpu")
    root = Path(args.root)
    out = Path(args.out)
    groups = [g for g in args.groups.split(",") if g]
    speeds = tuple(float(s) for s in args.speeds.split(",")) if args.speeds else SPEED_GRID
    if not all(_is_healthy(s) or s in SPEED_GRID for s in speeds):
        raise SystemExit("speeds must lie on the 1.00:0.05:1.60 grid")
    if args.limit:
        print(f"(limit: first {args.limit} policies per group)")

    model_cache: dict[float, AeroelasticModel] = {}
    lqg_cache: dict[tuple[float, float], dict] = {}
    policies, skipped = [], []
    evaluated_for_correlation: dict[str, dict] = {}
    nonlinear_results = []
    nonlinear_done = 0

    for group in groups:
        folder = root / group
        if not folder.is_dir():
            print(f"!! group folder missing: {folder}")
            continue
        count = 0
        for json_path in sorted(folder.glob("*.json")):
            pt_path = json_path.with_suffix(".pt")
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            if "variant" not in payload:
                continue
            variant = payload["variant"]
            name = variant["name"]
            key = f"{group}/{json_path.stem}"
            reason = skip_reason(variant)
            if reason:
                print(f"  skip {key}: {reason}")
                skipped.append({"key": key, "reason": reason})
                continue
            if not pt_path.exists():
                print(f"  skip {key}: no checkpoint yet")
                skipped.append({"key": key, "reason": "no checkpoint yet"})
                continue
            if args.limit and count >= args.limit:
                break
            count += 1

            started = time.perf_counter()
            payload, config, policy, scale = load_policy(json_path, pt_path, device)
            if scale not in model_cache:
                model_cache[scale] = AeroelasticModel(
                    GOLAND_WING, config.density, control_authority_scale=scale
                )
            model = model_cache[scale]
            loop = LoopAnalysis(config, policy, device)

            speed_results: dict[str, dict] = {}
            fixed_points: dict[float, dict] = {}
            for ratio in speeds:
                result, fixed = loop.analyse_speed(ratio, _is_healthy(ratio))
                speed_results[f"{ratio:.2f}"] = result
                fixed_points[ratio] = fixed
            evaluated = evaluated_healthy_rates(payload)
            elapsed = time.perf_counter() - started
            record = {
                "key": key,
                "group": group,
                "variant": name,
                "seed": payload.get("seed"),
                "control_authority_scale": scale,
                "runtime_seconds": elapsed,
                "evaluated_healthy_suppression_rate": evaluated,
                "speeds": speed_results,
            }
            policies.append(record)
            for ratio in speeds:
                label = f"{ratio:.2f}"
                if _is_healthy(ratio) and label in evaluated:
                    evaluated_for_correlation.setdefault(key, {})[label] = {
                        "sigma": speed_results[label]["sigma"],
                        "evaluated": evaluated[label],
                    }
            print(
                f"{key:40s} {elapsed:6.1f}s  "
                + "  ".join(
                    f"U{label}: sig={speed_results[label]['sigma']:+.3f}"
                    f" {'S' if speed_results[label]['stable'] else 'U'}"
                    for label in (f"{h:.2f}" for h in HEALTHY_SPEEDS)
                    if label in speed_results
                )
            )
            if nonlinear_done < args.nonlinear and any(
                _is_healthy(r) for r in speeds
            ):
                nonlinear_done += 1
                nonlinear_results.append(_validate_nonlinear(
                    key, config, policy, device, speeds, fixed_points, speed_results
                ))

    # Baseline grid for every distinct authority scale used above.
    lqg: dict[str, dict] = {}
    for scale in sorted(model_cache):
        lqg[f"{scale:g}"] = {}
        model = model_cache[scale]
        for ratio in speeds:
            key = (scale, ratio)
            if key in lqg_cache:
                entry = lqg_cache[key]
            else:
                entry = lqg_speed(model, ratio, full=_is_healthy(ratio))
                lqg_cache[key] = entry
            lqg[f"{scale:g}"][f"{ratio:.2f}"] = entry

    correlation = _correlation(evaluated_for_correlation)
    summary = {
        "method": {
            "state": "z = (plant, deflection), d = n_plant + n_agents",
            "step_ladder": list(STEP_LADDER),
            "linearity_tolerance": LINEARITY_TOLERANCE,
            "fixed_point_tolerance": FIXED_POINT_TOLERANCE,
            "gain_grid": [0.0, GAIN_MAX, GAIN_GRID_POINTS],
            "authority_scan": AUTHORITY_SCAN.tolist(),
            "stable_rho_threshold": STABLE_RHO,
            "control_dt": CONTROL_DT,
            "speeds": list(speeds),
            "healthy_speeds": list(HEALTHY_SPEEDS),
            "lqg_design": {"effort": LQG_EFFORT, "rate": LQG_RATE,
                           "process": LQG_PROCESS, "measurement": LQG_MEASUREMENT,
                           "observer_input": LQG_OBSERVER_INPUT},
        },
        "policies": policies,
        "skipped": skipped,
        "dLQG": lqg,
        "validation": {
            "sigma_vs_evaluated_healthy_decay": correlation,
            "nonlinear": nonlinear_results,
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(_strict_json(summary), indent=2, default=_json_default), encoding="utf-8"
    )
    print(f"\nwrote {out}")

    rows = _table_rows(policies, [f"{s:.2f}" for s in speeds if _is_healthy(s)])
    lqg_rows = _lqg_rows(lqg)
    tex = out.with_name("tab_stability.tex")
    write_table(tex, rows, lqg_rows)
    print(f"wrote {tex}")
    _print_summary(policies, lqg, correlation, nonlinear_results)


def _validate_nonlinear(key, config, policy, device, speeds, fixed_points, speed_results) -> dict:
    checks = []
    for ratio in speeds:
        if not _is_healthy(ratio):
            continue
        label = f"{ratio:.2f}"
        fixed = fixed_points[ratio]
        check = nonlinear_decay(config, policy, device, ratio, fixed["z"], fixed["jacobian"])
        check["speed"] = label
        check["sigma_linear"] = speed_results[label]["sigma"]
        check["difference"] = check["sigma_nonlinear"] - check["sigma_linear"]
        checks.append(check)
    return {"key": key, "checks": checks}


def _correlation(pairs: dict[str, dict]) -> dict:
    linear, evaluated = [], []
    for entries in pairs.values():
        for entry in entries.values():
            if np.isfinite(entry["sigma"]) and np.isfinite(entry["evaluated"]):
                linear.append(entry["sigma"])
                evaluated.append(entry["evaluated"])
    if len(linear) < 3:
        return {"n": len(linear), "pearson": None, "spearman": None}
    pearson = pearsonr(linear, evaluated)[0]
    spearman = spearmanr(linear, evaluated)[0]
    return {"n": len(linear), "pearson": float(pearson), "spearman": float(spearman)}


def _table_rows(policies: list[dict], healthy: list[str]) -> list[dict]:
    rows = []
    keys = sorted({(p["group"], p["variant"]) for p in policies})
    for group, variant in keys:
        members = [p for p in policies if p["group"] == group and p["variant"] == variant]
        for label in healthy:
            entries = [p["speeds"][label] for p in members if label in p["speeds"]]
            if not entries:
                continue
            rows.append({
                "group": group,
                "variant": variant,
                "speed": float(label),
                "stable_count": sum(bool(e["stable"]) for e in entries),
                "n": len(entries),
                "sigma": [e["sigma"] for e in entries],
                "gain_margin": _median_gain_margin([e.get("gain_margin") for e in entries]),
                "authority": [e.get("authority_margin") for e in entries],
            })
    return rows


def _lqg_rows(lqg: dict) -> list[dict]:
    rows = []
    for scale, speeds in lqg.items():
        for label, entry in speeds.items():
            if not _is_healthy(float(label)):
                continue
            rows.append({
                "group": f"LQG (scale {scale})",
                "speed": float(label),
                "stable_count": int(entry["stable"]),
                "n": 1,
                "sigma": [entry["sigma"]],
                "gain_margin": _median_gain_margin([entry.get("gain_margin")]),
                "authority": [entry.get("authority_margin")],
            })
    return rows


def _print_summary(policies, lqg, correlation, nonlinear_results) -> None:
    print("\nlocal stability at the fixed point (sigma in 1/s, negative = decaying)")
    header = f"{'policy':40s} {'U':>5s} {'rho0':>7s} {'rho*':>7s} {'sigma*':>8s} {'stable':>6s}" \
             f" {'GM':>16s} {'AM':>7s} {'h':>8s}"
    print(header)
    print("-" * len(header))
    for record in policies:
        for label, entry in record["speeds"].items():
            if "gain_margin" not in entry:
                continue
            gm = _fmt_interval(entry.get("gain_margin"))
            am = entry.get("authority_margin")
            print(f"{record['key']:40s} {label:>5s} {entry['rho_at_zero']:7.4f} {entry['rho']:7.4f}"
                  f" {entry['sigma']:+8.3f} {str(entry['stable']):>6s} {gm:>16s}"
                  f" {(f'{am:.3f}' if am is not None else '--'):>7s} {entry['step']:8.0e}")
    print("\ndLQG (same speeds)")
    for scale, speeds in lqg.items():
        for label, entry in speeds.items():
            gm = _fmt_interval(entry.get("gain_margin"))
            am = entry.get("authority_margin")
            print(f"  scale {scale:>4s} U{label}: rho={entry['rho']:.4f} sigma={entry['sigma']:+.3f}"
                  f" stable={entry['stable']} GM={gm} AM={(f'{am:.3f}' if am is not None else '--')}")
    print(f"\nsigma vs evaluated healthy decay: n={correlation['n']}"
          f" pearson={correlation['pearson']} spearman={correlation['spearman']}")
    for block in nonlinear_results:
        for check in block["checks"]:
            print(f"nonlinear {block['key']} U{check['speed']}: sigma_nl={check['sigma_nonlinear']:+.4f}"
                  f" sigma_linear_map_fit={check.get('sigma_linear_energy_fit', float('nan')):+.4f}"
                  f" sigma_eig={check['sigma_linear']:+.4f} diff={check['difference']:+.4f}")


def _strict_json(value):
    """Replace NaN and infinity with null so the output is strict JSON."""
    if isinstance(value, dict):
        return {key: _strict_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"not JSON serialisable: {type(value)}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="runs root containing one folder per group")
    parser.add_argument("--groups", required=True, help="comma-separated group folder names")
    parser.add_argument("--out", default="paper/revision/stability.json")
    parser.add_argument("--speeds", default="",
                        help="comma-separated speed ratios on the 1.00:0.05:1.60 grid (default: all)")
    parser.add_argument("--limit", type=int, default=0,
                        help="process at most this many policies per group (for testing)")
    parser.add_argument("--nonlinear", type=int, default=2,
                        help="number of policies for the nonlinear decay validation")
    return parser.parse_args()


if __name__ == "__main__":
    main()
