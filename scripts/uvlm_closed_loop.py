"""Closed-loop evaluation of the unchanged AEGIS controllers on the three-surface UVLM plant.

The plant is the linearised SHARPy UVLM aeroelastic model exported by
``sharpy/uvlm_export_plant.py`` (order-12 Krylov ROM, 4 antisymmetric structural modes,
three flap bands per half wing, 75 % chord hinge). Each AEGIS control surface is one
input; the matching right- and left-half-wing surfaces are combined (see ``--sign``).

Everything the controllers see is built the way AEGIS builds it: the same normalised
seven-channel local observation (forward/aft accelerometers at the surface's band
midpoint, plunge rate, twist, twist rate, own deflection, speed ratio), the same
normalisation scales, the same actuator model (first-order lag, rate limit, travel
limit, RK4 within each control interval), and the same control interval (0.005 s, five
substeps). Learned policies and the decentralised LQG run unchanged.

Sign conventions (AEGIS): plunge positive down, twist positive nose-up, deflection
positive trailing-edge down. UVLM lift is +z; plunge = -z. The nose-up twist is taken as
+(beam rotation about y), which is the sign for which a positive (trailing-edge-down)
flap pitches the section nose-down; this is checked in ``static_gains`` rather than
taken from the SHARPy rotation-vector convention, which was not verified independently.

Flap input: the retained SHARPy modes are antisymmetric about the root, and only the
combination (right-half surface + left-half surface), both with the same SHARPy
deflection, excites them (the difference gives zero modal response). A single
right-half flap, as in AEGIS's semispan model, therefore has half of that sum.

Energy for the decay metric is the UVLM structural modal energy
``0.5 qdot.qdot + 0.5 sum omega_i^2 q_i^2`` (modes are mass-normalised by SHARPy), with
omega from the beam-only state-space at the exported speed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from aegis.control.batched_baselines import BatchedDecentralizedLQG  # noqa: E402
from aegis.envs.batched import BatchedFlutterEnv  # noqa: E402
from aegis.envs.flutter_marl import EnvConfig  # noqa: E402
from aegis.learning.evaluate import LearnedController  # noqa: E402
from aegis.physics.aeroelastic import AeroelasticModel  # noqa: E402
from aegis.physics.wing import GOLAND_WING  # noqa: E402
import linearized_stability as LS  # noqa: E402

CONTROL_DT = 0.005
SUBSTEPS = 5
EPISODE_DURATION = 2.0
DIVERGENCE_LIMIT = 0.9
INITIAL_AMPLITUDES = (0.02, 0.04, 0.06)
AEGIS_FLUTTER_SPEED = 137.35
STABLE_RHO = 1.0 - 1.0e-6
# Same linearisation settings as scripts/linearized_stability.py (float32 observations).
STEP_LADDER = (1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3)
LINEARITY_TOLERANCE = 1.0e-3
FIXED_POINT_ITERATIONS = 40
FIXED_POINT_TOLERANCE = 1.0e-7
CHORD = GOLAND_WING.chord
FORWARD_OFFSET = 0.25 * CHORD  # same as aegis.sensors.SensorArray defaults
AFT_OFFSET = 0.30 * CHORD


# ------------------------------------------------------------------- UVLM plant


def _interp_modes(y: float, grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.asarray([np.interp(y, grid, values[:, m]) for m in range(values.shape[1])])


class UVLMPlant:
    """Discrete-exact (ZOH per substep) UVLM plant with the AEGIS actuators and sensors."""

    def __init__(self, npz_path: Path, meta_path: Path, speed_index: int, sign: float,
                 wing=GOLAND_WING, substeps: int = SUBSTEPS, control_dt: float = CONTROL_DT,
                 flap_rate: bool = True):
        data = np.load(npz_path)
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        i = int(speed_index)
        self.speed = float(meta["speeds"][i]["speed"])
        self.index = i
        self.flap_rate = True
        self.wing = wing
        self.n_modes = 4
        self.control_dt = control_dt
        self.substeps = substeps
        self.h = control_dt / substeps

        A_d = np.real_if_close(np.asarray(data[f"A_{i}"]), tol=1e6).real.astype(float)
        dt = float(data[f"dt_{i}"])
        self.dt_discrete = dt
        self.n = A_d.shape[0]
        self.qi = np.arange(*meta["state_index"]["q"])
        self.qdi = np.arange(*meta["state_index"]["q_dot"])
        # SHARPy's linear system runs in reduced time tau = t U / L: its discrete map has
        # q_{n+1} = q_n + d_tau * qdot_n (A[q, q_dot] = dt_tau = 0.125), so the q_dot states
        # are dq/dtau. Physical rates are dq/dt = (U / L) dq/dtau; ``time_scale`` converts
        # every rate and acceleration read from the state before it reaches a sensor or
        # the energy.
        self.time_scale = self.speed / float(meta["length"])

        # Continuous-time generator from the discrete map (principal matrix logarithm).
        A_c_complex = sla.logm(A_d)
        A_c = np.real_if_close(A_c_complex / dt, tol=1e6)
        self.log_imag_norm = float(np.linalg.norm(np.imag(A_c)))
        A_c = np.real(A_c)
        self.zoh_error = float(np.linalg.norm(sla.expm(A_c * dt) - A_d) / np.linalg.norm(A_d))

        # Six SHARPy flap inputs (right-half bands 0-2, left-half bands 3-5) plus rates.
        Bd_defl = np.real_if_close(np.asarray(data[f"Bdefl_{i}"]), tol=1e6).real.astype(float)
        Bd_rate = np.real_if_close(np.asarray(data[f"Bdot_{i}"]), tol=1e6).real.astype(float)
        # Flap-input conventions (verified against the full-order UVLM, a nonlinear static
        # UVLM run and the AEGIS flap model; see results of the 2026-12 audit):
        # (i) The retained SHARPy modes are the antisymmetric half of a clamped full wing,
        #     mass-normalised over BOTH halves. The AEGIS half-wing plant corresponds to
        #     deflecting the right and the left surface of a band together (same SHARPy
        #     sign), i.e. the SUM of the two columns. A right flap alone excites only half
        #     of that (the other half of its authority goes into the removed symmetric modes).
        # (ii) SHARPy applies the flap gain Kzeta_delta [m/rad] AFTER the UVLM non-dimensional
        #     scaling, so the physical deflection is delta = L * u_defl and the physical
        #     deflection rate is delta_dot = U * u_rate (L = reference semichord, U = speed).
        #     The inputs for a physical (delta, delta_dot) are therefore delta / L and
        #     delta_dot / U.
        length = float(meta["length"])
        Bd = np.hstack([
            (Bd_defl[:, :3] + sign * Bd_defl[:, 3:6]) / length,
            (Bd_rate[:, :3] + sign * Bd_rate[:, 3:6]) / self.speed,
        ])
        if not flap_rate:
            # Ablation: quasi-steady flap (no deflection-rate aerodynamics), as in AEGIS.
            Bd[:, 3:] = 0.0
        self.flap_rate = bool(flap_rate)
        # Exact continuous input matrix for a ZOH sample: B_d = A_c^-1 (A_d - I) B_c.
        self.Bc = sla.solve(A_d - np.eye(self.n), A_c @ Bd)
        self.Ac = A_c

        augmented = np.zeros((self.n + 6, self.n + 6))
        augmented[: self.n, : self.n] = A_c * self.h
        augmented[: self.n, self.n :] = self.Bc * self.h
        E = sla.expm(augmented)
        self.Phi = E[: self.n, : self.n]
        self.Gam = E[: self.n, self.n :]

        # Modal frequencies (rad/s) from the beam-only system at this speed. Modes are
        # mass-normalised, so the modal energy is 0.5 qd.qd + 0.5 q.diag(omega^2).q.
        self.omega = np.asarray(data[f"omega_{i}"], dtype=float)
        self.energy_M = np.eye(self.omega.size)
        self.energy_K = np.diag(self.omega**2)

        # Sensor maps: right half-wing nodes 1..16 (root node 0 is clamped and has zero motion).
        U_modes = np.asarray(data["modal_U"], dtype=float)
        xyz = np.asarray(data["node_xyz"], dtype=float)
        n_free_right = int(np.sum(xyz[1:, 1] > 0.0))
        grid = np.concatenate([[0.0], xyz[1 : 1 + n_free_right, 1]])
        uz = np.vstack([np.zeros((1, U_modes.shape[1])),
                        U_modes[[6 * (k) + 2 for k in range(n_free_right)]]])
        ry = np.vstack([np.zeros((1, U_modes.shape[1])),
                        U_modes[[6 * (k) + 4 for k in range(n_free_right)]]])
        self.grid = grid
        self.uz_grid, self.ry_grid = uz, ry

        semispan = wing.semispan
        self.P_station = []
        self.T_station = []
        self.station_frac = []
        for surface in wing.surfaces:
            y = 0.5 * (surface.y_start_frac + surface.y_end_frac) * semispan
            self.station_frac.append(0.5 * (surface.y_start_frac + surface.y_end_frac))
            self.P_station.append(-_interp_modes(y, grid, uz))   # plunge, positive down
            self.T_station.append(_interp_modes(y, grid, ry))    # twist, positive nose-up
        self.P_station = np.asarray(self.P_station)
        self.T_station = np.asarray(self.T_station)
        self.P_tip = -_interp_modes(semispan, grid, uz)
        self.T_tip = _interp_modes(semispan, grid, ry)

        self.travel = np.asarray([s.max_deflection for s in wing.surfaces])
        self.tau = np.asarray([s.actuator_tau for s in wing.surfaces])
        self.max_rate = np.asarray([s.max_rate for s in wing.surfaces])
        self.n_agents = len(wing.surfaces)

        # Open-loop mode check: eigenvalues of the continuous generator.
        self.eig_continuous = np.linalg.eigvals(A_c)

    # ---------------------------------------------------------------- dynamics
    def _rate(self, deflection: np.ndarray, command: np.ndarray) -> np.ndarray:
        target = np.clip(command, -self.travel, self.travel)
        rate = np.clip((target - deflection) / self.tau, -self.max_rate, self.max_rate)
        at_upper = (deflection >= self.travel) & (rate > 0.0)
        at_lower = (deflection <= -self.travel) & (rate < 0.0)
        return np.where(at_upper | at_lower, 0.0, rate)

    def step(self, X: np.ndarray, D: np.ndarray, action: np.ndarray):
        """One control interval. ``action`` in [-1, 1], shape (B, 3)."""
        command = np.clip(action, -1.0, 1.0) * self.travel
        h = self.h
        for _ in range(self.substeps):
            d0 = D
            k1 = self._rate(d0, command)
            k2 = self._rate(d0 + 0.5 * h * k1, command)
            k3 = self._rate(d0 + 0.5 * h * k2, command)
            k4 = self._rate(d0 + h * k3, command)
            d1 = d0 + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            u = np.hstack([0.5 * (d0 + d1), (d1 - d0) / h])
            X = X @ self.Phi.T + u @ self.Gam.T
            D = d1
        return X, D

    # ------------------------------------------------------------ observations
    def modal_views(self, X: np.ndarray, D: np.ndarray):
        q = X[:, self.qi]
        qd = X[:, self.qdi] * self.time_scale
        # Modal acceleration from the deflection-only input, as AEGIS's observation does.
        xdot = X @ self.Ac.T + D @ self.Bc[:, :3].T
        qdd = xdot[:, self.qdi] * self.time_scale
        return q, qd, qdd

    def observation(self, X: np.ndarray, D: np.ndarray, speed_feature: np.ndarray,
                    acc_scale: float, vel_scale: float, twist_scale: float,
                    twist_rate_scale: float) -> np.ndarray:
        """Per-agent local observation, shape (B, 3, 7), matching BatchedFlutterEnv (comm 'none')."""
        q, qd, qdd = self.modal_views(X, D)
        plunge = q @ self.P_station.T
        plunge_rate = qd @ self.P_station.T
        plunge_acc = qdd @ self.P_station.T
        twist = q @ self.T_station.T
        twist_rate = qd @ self.T_station.T
        twist_acc = qdd @ self.T_station.T
        forward = plunge_acc - FORWARD_OFFSET * twist_acc
        aft = plunge_acc + AFT_OFFSET * twist_acc
        speed = np.repeat(speed_feature[:, None], self.n_agents, axis=1)
        local = np.stack([
            forward / acc_scale,
            aft / acc_scale,
            plunge_rate / vel_scale,
            twist / twist_scale,
            twist_rate / twist_rate_scale,
            D / self.travel,
            speed,
        ], axis=-1)
        return local.astype(np.float32)

    def tip_plunge(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.qi] @ self.P_tip

    def modal_energy(self, X: np.ndarray) -> np.ndarray:
        q = X[:, self.qi]
        qd = X[:, self.qdi] * self.time_scale
        return 0.5 * np.einsum("ni,ij,nj->n", qd, self.energy_M, qd) + 0.5 * np.einsum(
            "ni,ij,nj->n", q, self.energy_K, q)

    def initial_state(self, amplitudes: np.ndarray) -> np.ndarray:
        """AEGIS reset: tip plunge carried by the first bending mode alone, zero aero states.

        AEGIS sets its first modal amplitude to the tip plunge (its bending mode is
        normalised to unit tip plunge). Here mode 1 (the first bending mode, 48 rad/s) is
        scaled so that its tip plunge equals the pluck; torsion and the other modes start
        at zero, as in the AEGIS environment.
        """
        X = np.zeros((amplitudes.size, self.n))
        X[:, self.qi[0]] = amplitudes / self.P_tip[0]
        return X


class PlantView:
    """What the controllers read from an environment: n_envs, airspeed, scales, deflection."""

    def __init__(self, plant: UVLMPlant, X, D, airspeed, scales, flutter_speed):
        self.n_envs = X.shape[0]
        self.n_agents = plant.n_agents
        self.airspeed = airspeed
        self.scales = scales
        self.flutter_speed = flutter_speed
        self.deflection = D
        q, qd, _ = plant.modal_views(X, D)
        self.plant_state = np.concatenate([q, qd], axis=1)
        self.n_modes = plant.n_modes
        self._travel = plant.travel


# ------------------------------------------------------------------ AEGIS side


@dataclass
class Setup:
    config: EnvConfig
    scales: object
    model: AeroelasticModel
    flutter_speed_aegis: float


def aegis_setup() -> Setup:
    config = EnvConfig()
    env = BatchedFlutterEnv(config, n_envs=1, seed=0, auto_reset=False)
    return Setup(config=config, scales=env.scales, model=env.model,
                 flutter_speed_aegis=float(env.flutter_speed))


def speed_feature(mode: str, speeds: np.ndarray, uvlm_flutter: float) -> np.ndarray:
    if mode == "own":
        return speeds / uvlm_flutter - 1.0
    if mode == "aegis":
        return speeds / AEGIS_FLUTTER_SPEED - 1.0
    raise ValueError(mode)


def run_episodes(plant: UVLMPlant, controller, setup: Setup, feature_mode: str,
                 uvlm_flutter: float, n_steps: int | None = None,
                 action_override=None) -> dict:
    """Simulate AEGIS-style episodes: 3 amplitudes x 2 signs, from the tip-plunge pluck."""
    amplitudes = np.asarray([a * s for a in INITIAL_AMPLITUDES for s in (1.0, -1.0)])
    B = amplitudes.size
    speeds = np.full(B, plant.speed)
    feature = speed_feature(feature_mode, speeds, uvlm_flutter)
    X = plant.initial_state(amplitudes)
    D = np.zeros((B, plant.n_agents))
    sc = setup.scales
    n_steps = n_steps or round(EPISODE_DURATION / CONTROL_DT)

    controller.reset(B) if controller is not None else None
    energies = np.zeros((n_steps, B))
    tips = np.zeros((n_steps, B))
    alive = np.ones((n_steps, B), dtype=bool)
    diverged = np.zeros(B, dtype=bool)
    actions_abs = np.zeros(B)
    view_scales = sc
    for step in range(n_steps):
        obs = plant.observation(X, D, feature, sc.acceleration, sc.velocity,
                                sc.twist, sc.twist_rate)
        if action_override is not None:
            action = np.zeros((B, plant.n_agents))
        else:
            view = PlantView(plant, X, D, speeds, view_scales, uvlm_flutter)
            action = controller(view, obs)
        action = np.asarray(action, dtype=float).reshape(B, plant.n_agents)
        actions_abs = np.maximum(actions_abs, np.abs(action).max(axis=1))
        X_next, D_next = plant.step(X, D, action)
        energies[step] = plant.modal_energy(X)
        tips[step] = plant.tip_plunge(X)
        bad = ~np.isfinite(plant.tip_plunge(X_next)) | (
            np.abs(plant.tip_plunge(X_next)) > DIVERGENCE_LIMIT)
        newly = bad & ~diverged
        diverged |= bad
        alive[step] = ~diverged | newly
        # Freeze diverged episodes so NaN cannot leak into the others.
        X = np.where(diverged[:, None], X, X_next)
        D = np.where(diverged[:, None], D, D_next)
    return {"energy": energies, "tip": tips, "alive": alive, "diverged": diverged,
            "max_action": actions_abs}


def decay_rates(energies: np.ndarray, alive: np.ndarray, diverged: np.ndarray) -> np.ndarray:
    n_steps, B = energies.shape
    time = np.arange(n_steps) * CONTROL_DT
    rates = np.full(B, np.nan)
    for e in range(B):
        valid = alive[:, e] & (energies[:, e] > 0.0) & np.isfinite(energies[:, e])
        if valid.sum() < 5:
            continue
        slope = np.polyfit(time[valid], np.log(energies[valid, e]), 1)[0]
        rates[e] = 0.5 * slope
    return rates


def summarise_run(run: dict) -> dict:
    rates = decay_rates(run["energy"], run["alive"], run["diverged"])
    # As in aegis.learning.evaluate: every episode contributes its pre-divergence window.
    finite = np.isfinite(rates)
    return {
        "decay": float(np.mean(rates[finite])) if finite.any() else float("nan"),
        "diverged_fraction": float(run["diverged"].mean()),
        "peak_tip": float(np.nanmax(np.abs(run["tip"]))),
    }


# ----------------------------------------------------------- linear analysis


def closed_loop_map(plant: UVLMPlant, setup: Setup, controller, feature_mode: str,
                    uvlm_flutter: float, z: np.ndarray, lqg: bool = False) -> np.ndarray:
    """One control step of the closed loop (stateless policy or LQG with its estimates)."""
    n = plant.n
    Z = np.atleast_2d(z)
    B = Z.shape[0]
    X = Z[:, :n]
    D = Z[:, n : n + plant.n_agents]
    speeds = np.full(B, plant.speed)
    feature = speed_feature(feature_mode, speeds, uvlm_flutter)
    sc = setup.scales
    obs = plant.observation(X, D, feature, sc.acceleration, sc.velocity,
                            sc.twist, sc.twist_rate)
    if lqg:
        controller.reset(B)
        estimates = Z[:, n + plant.n_agents :].reshape(B, plant.n_agents, -1)
        controller._estimates = [estimates[:, a, :].copy() for a in range(plant.n_agents)]
        view = PlantView(plant, X, D, speeds, sc, uvlm_flutter)
        action = controller(view, obs)
        new_est = np.stack(controller._estimates, axis=1).reshape(B, -1)
    else:
        if controller is None:
            action = np.zeros((B, plant.n_agents))
        else:
            controller.reset(B)
            view = PlantView(plant, X, D, speeds, sc, uvlm_flutter)
            action = controller(view, obs)
        new_est = None
    X1, D1 = plant.step(X, D, np.asarray(action, dtype=float).reshape(B, plant.n_agents))
    out = np.hstack([X1, D1] + ([new_est] if new_est is not None else []))
    return out


def jacobian_of(fun, z: np.ndarray, h: float) -> np.ndarray:
    """Central-difference Jacobian of a map evaluated on a stacked batch of states."""
    d = z.size
    stacked = np.tile(z, (2 * d + 1, 1))
    idx = np.arange(d)
    stacked[2 * idx + 1, idx] += h
    stacked[2 * idx + 2, idx] -= h
    images = fun(stacked)
    return ((images[1::2] - images[2::2]) / (2.0 * h)).T, images[0]


def fixed_point(fun, start: np.ndarray, h: float):
    z = np.array(start, dtype=float)
    d = z.size
    eye = np.eye(d)
    residual = float("inf")
    jac = None
    for iteration in range(FIXED_POINT_ITERATIONS + 1):
        jac, image = jacobian_of(lambda Z: fun(Z), z, h)
        delta = image - z
        residual = float(np.max(np.abs(delta)))
        if not np.isfinite(residual) or residual < FIXED_POINT_TOLERANCE:
            break
        if iteration == FIXED_POINT_ITERATIONS:
            break
        step = np.linalg.lstsq(jac - eye, -delta, rcond=None)[0]
        if not np.all(np.isfinite(step)):
            break
        z = z + step
    converged = bool(np.isfinite(residual) and residual < FIXED_POINT_TOLERANCE)
    return z, jac, residual, converged


def spectral_radius(matrix: np.ndarray) -> float:
    if not np.all(np.isfinite(matrix)):
        return float("nan")
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def growth_rate(rho: float) -> float:
    if not np.isfinite(rho):
        return float("nan")
    return float(np.log(max(rho, 1.0e-300)) / CONTROL_DT)


def linear_growth(plant, setup, controller, feature_mode, uvlm_flutter, lqg=False) -> dict:
    """Closed-loop small-signal growth rate at the fixed point of the step map.

    The fixed point is found by Newton iteration with a central-difference Jacobian.
    The difference step is the first rung of ``STEP_LADDER`` whose Jacobian is stable
    to ``LINEARITY_TOLERANCE`` under a tenfold change, as in linearized_stability.py.
    """
    n = plant.n
    d_base = n + plant.n_agents
    lqg = lqg or isinstance(controller, BatchedDecentralizedLQG)
    d = d_base + plant.n_agents * (setup.model.n_states + plant.n_agents) if lqg else d_base

    def fun(Z):
        return closed_loop_map(plant, setup, controller, feature_mode, uvlm_flutter, Z, lqg=lqg)

    z_star, jac, residual, converged = fixed_point(fun, np.zeros(d), STEP_LADDER[1])
    gaps = {}
    chosen = STEP_LADDER[-1]
    for h in STEP_LADDER:
        small, _ = jacobian_of(fun, z_star, h)
        large, _ = jacobian_of(fun, z_star, 10.0 * h)
        gap = float(np.linalg.norm(small - large) / max(np.linalg.norm(large), 1e-300))
        gaps[f"{h:g}"] = gap
        if gap < LINEARITY_TOLERANCE:
            chosen = h
            break
    jac, _ = jacobian_of(fun, z_star, chosen)
    rho = spectral_radius(jac)
    return {
        "rho": rho,
        "sigma": growth_rate(rho),
        "fixed_point_residual": residual,
        "fixed_point_converged": converged,
        "fixed_point_offset": float(np.linalg.norm(z_star[:d_base])),
        "step": chosen,
        "linearity_gaps": gaps,
        "state_dim": int(d),
    }


def static_gains(plant: UVLMPlant) -> dict:
    """Steady deflection response of the UVLM plant: plunge and twist at each station per unit flap."""
    I = np.eye(plant.n)
    # Steady state of x_{k+1} = A_d x_k + B_d u (discrete), with B_d = A_c^-1 (A_d - I) B_c.
    # Equivalent continuous statement: x* = -A_c^-1 B_c u.
    gains = np.linalg.solve(-plant.Ac, plant.Bc[:, :3])
    q_static = gains[plant.qi, :]
    out = {
        "modal_per_unit_defl": q_static.tolist(),
        "plunge_per_unit_defl": (plant.P_station @ q_static).tolist(),
        "twist_per_unit_defl": (plant.T_station @ q_static).tolist(),
        "tip_plunge_per_unit_defl": (plant.P_tip @ q_static).tolist(),
        "tip_twist_per_unit_defl": (plant.T_tip @ q_static).tolist(),
    }
    return out


# -------------------------------------------------------------- controllers


def load_lqg(setup: Setup, params: dict | None) -> BatchedDecentralizedLQG:
    from objective_matched_dlqg import SPEED_RATIO_RANGE  # noqa: E402

    speed_range = (AEGIS_FLUTTER_SPEED * SPEED_RATIO_RANGE[0],
                   AEGIS_FLUTTER_SPEED * SPEED_RATIO_RANGE[1])
    kwargs = params or {}
    return BatchedDecentralizedLQG(setup.model, speed_range, CONTROL_DT, **kwargs)


def sanity_open_loop(plant: UVLMPlant, setup: Setup, feature_mode: str, uvlm_flutter: float) -> dict:
    run = run_episodes(plant, None, setup, feature_mode, uvlm_flutter, action_override=True)
    rates = decay_rates(run["energy"], run["alive"], run["diverged"])
    lam = plant.eig_continuous
    osc = np.abs(lam.imag) > 1e-6
    slowest = float(np.max(lam.real[osc])) if osc.any() else float("nan")
    return {
        "measured_energy_decay_open_loop_median": float(np.nanmedian(rates)),
        "least_stable_oscillatory_real_part": slowest,
    }


if __name__ == "__main__":
    raise SystemExit("use scripts/run_uvlm_closed_loop.py")


def aegis_replica(setup: Setup, speed_ratio: float) -> UVLMPlant:
    """The AEGIS plant itself, wrapped in the same plant object and code path as the UVLM plant.

    Used to validate the closed-loop pipeline (observation, actuator, integration, LQG and
    policy adapters): on the replica the closed-loop growth rates must reproduce AEGIS's own.
    """
    model = setup.model
    wing = model.wing
    speed = speed_ratio * setup.flutter_speed_aegis
    ss = model.state_space(speed)
    n_modes = model.n_modes
    obj = object.__new__(UVLMPlant)
    obj.speed = float(speed)
    obj.index = -1
    obj.wing = wing
    obj.n_modes = n_modes
    obj.control_dt = CONTROL_DT
    obj.substeps = SUBSTEPS
    obj.h = CONTROL_DT / SUBSTEPS
    obj.n = ss.a_matrix.shape[0]
    obj.qi = np.arange(0, n_modes)
    obj.qdi = np.arange(n_modes, 2 * n_modes)
    obj.time_scale = 1.0  # AEGIS states are already in physical time
    obj.Ac = ss.a_matrix.copy()
    # Deflection input only (AEGIS has no flap-rate term); rate columns are zero.
    obj.Bc = np.hstack([ss.control_matrix, np.zeros_like(ss.control_matrix)])
    augmented = np.zeros((obj.n + 6, obj.n + 6))
    augmented[: obj.n, : obj.n] = obj.Ac * obj.h
    augmented[: obj.n, obj.n :] = obj.Bc * obj.h
    E = sla.expm(augmented)
    obj.Phi = E[: obj.n, : obj.n]
    obj.Gam = E[: obj.n, obj.n :]
    obj.zoh_error = 0.0
    obj.log_imag_norm = 0.0
    obj.eig_continuous = np.linalg.eigvals(obj.Ac)
    obj.omega = model.structural_frequencies[:n_modes]
    obj.energy_M = model.mass
    obj.energy_K = model.stiffness
    plunge_rows = []
    twist_rows = []
    for surface in wing.surfaces:
        y = 0.5 * (surface.y_start_frac + surface.y_end_frac)
        rp, rt = model.station_rows(y)
        plunge_rows.append(rp)
        twist_rows.append(rt)
    obj.P_station = np.asarray(plunge_rows)
    obj.T_station = np.asarray(twist_rows)
    rp_tip, rt_tip = model.tip_rows()
    obj.P_tip = rp_tip
    obj.T_tip = rt_tip
    obj.travel = np.asarray([s.max_deflection for s in wing.surfaces])
    obj.tau = np.asarray([s.actuator_tau for s in wing.surfaces])
    obj.max_rate = np.asarray([s.max_rate for s in wing.surfaces])
    obj.n_agents = len(wing.surfaces)
    obj.station_frac = [0.5 * (s.y_start_frac + s.y_end_frac) for s in wing.surfaces]
    return obj
