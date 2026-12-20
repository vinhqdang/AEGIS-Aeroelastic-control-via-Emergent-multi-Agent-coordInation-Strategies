"""Failure-mode and effects analysis of residual policies, with and without the monitor.

Faults (applied to agent / surface 2, the outboard tab, unless stated):

* F1 stuck at +max: the raw residual output is +1 (at the trained residual bound).
* F2 stuck at -max: the raw residual output is -1.
* F3 sign-inverted: the raw residual output is negated.
* F4 white noise at full authority: raw output ~ U(-1, 1) and the bound of this
  agent is raised to 1.0 (the full command range, not the trained 0.3).
* F5 accelerometer loss: both accelerometer channels of the agent read zero. The
  observation that feeds the policy AND the dLQG observer is corrupted.
* F6 surface jam at 14 deg (the largest angle of the standard evaluation grid).
* F7 identification error in the monitor only: the monitor's b_hat_k = b_k (1 + e_k),
  with e a correlated column error of scale s in {0.3, 0.6} (rho = 0.5, fresh draw
  per policy seed). The controller and plant are exact, so this fault is inert
  when the monitor is off.

Each cell: 256 episodes at one healthy speed (1.05, 1.25, 1.45 U_f). The initial
conditions are drawn from the training distribution (tip plunge U(0.03, 0.06) with
random sign, tip twist U(-0.01, 0.01)) with fixed seeds, so the same episodes are used
for the monitor-off and monitor-on runs. The standard evaluation initial condition is
reported separately as the healthy reference in runtime_assurance.json.

Metrics per cell: mean suppression rate (1/s; negative is better) over episodes that
did not diverge, its spread, and the percentage of diverged episodes.

Residual policies (n = 5) carry the dLQG base, so the loop uses ``ResidualLoop``. The
blended-credit policies (n = 10, no base) run through the environment directly; the
monitor is not applicable there, and only F5 and F6 are reported for them.

Usage::

    python scripts/fmea.py --group residual --out paper/revision/fmea.json
    python scripts/fmea.py --group blended  --out paper/revision/fmea_blended.json
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from linearized_stability import load_policy  # noqa: E402

from aegis.analysis.residual_loop import ResidualLoop  # noqa: E402
from aegis.analysis.runtime_assurance import (  # noqa: E402
    MonitorConfig,
    ResidualPowerMonitor,
    run_episodes,
    summarise_cell,
)
from aegis.envs.batched import BatchedFlutterEnv  # noqa: E402
from aegis.learning.evaluate import LearnedController  # noqa: E402

torch.set_num_threads(1)
HEALTHY_SPEEDS = (1.05, 1.25, 1.45)
EPISODE_DURATION = 2.0
EPISODES = 256
FAULT_AGENT = 2
JAM_ANGLE_DEG = 14.0
MONITOR_ERRORS = (0.3, 0.6)
RESULT_ROOT = REPO / "results/revision_runs"
WEIGHT_ROOT = REPO / "results" / "revision_checkpoints"
RESIDUAL_GROUP = "sweep_residual_s005"
BLENDED_GROUP = "credit_s005"
RESIDUAL_SEEDS = (0, 1, 2, 3, 4)
BLENDED_SEEDS = tuple(range(10))
TRAIN_SPEED_RANGE = (1.0, 1.5)
TRAIN_PLUNGE = (0.03, 0.06)
TRAIN_TWIST = (-0.01, 0.01)


def column_error(rng: np.random.Generator, scale: float, rho: float = 0.5, size: int = 3) -> np.ndarray:
    """Correlated per-surface error e = s L z, with corr(z_k, z_l) = rho^|k-l|."""
    idx = np.arange(size)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(cov)
    return scale * chol @ rng.standard_normal(size)


def initial_conditions(rng: np.random.Generator, count: int):
    plunge = rng.uniform(*TRAIN_PLUNGE, size=count) * rng.choice([-1.0, 1.0], size=count)
    twist = rng.uniform(*TRAIN_TWIST, size=count)
    return plunge, twist


def residual_faults(name: str, rng: np.random.Generator, n_agents: int, trained_authority: np.ndarray):
    """Return (raw_transform, authority, sensor_fault, jam_surface, jam_angle) for a fault."""
    agent = FAULT_AGENT
    if name == "F1_stuck_plus":
        def transform(raw):
            raw = raw.copy()
            raw[:, agent] = 1.0
            return raw
        return transform, None, None, None, None
    if name == "F2_stuck_minus":
        def transform(raw):
            raw = raw.copy()
            raw[:, agent] = -1.0
            return raw
        return transform, None, None, None, None
    if name == "F3_sign_inverted":
        def transform(raw):
            raw = raw.copy()
            raw[:, agent] = -raw[:, agent]
            return raw
        return transform, None, None, None, None
    if name == "F4_white_noise_full_authority":
        def transform(raw):
            raw = raw.copy()
            raw[:, agent] = rng.uniform(-1.0, 1.0, size=raw.shape[0])
            return raw
        authority = trained_authority.copy()
        authority[agent] = 1.0
        return transform, authority, None, None, None
    if name == "F5_accelerometer_loss":
        return None, None, (agent, (0, 1)), None, None
    if name == "F6_surface_jam":
        return None, None, None, np.full(1, 0), None  # placeholder replaced by caller
    if name == "healthy" or name.startswith("F7"):
        return None, None, None, None, None
    raise ValueError(name)


FAULTS = ("healthy", "F1_stuck_plus", "F2_stuck_minus", "F3_sign_inverted",
          "F4_white_noise_full_authority", "F5_accelerometer_loss", "F6_surface_jam",
          "F7_identification_error_s0.3", "F7_identification_error_s0.6")


def monitor_from_parameters(parameters: dict, source: str, gamma: bool) -> MonitorConfig:
    return MonitorConfig(
        window_s=parameters["window_s"],
        threshold=parameters["threshold_normalised_power"],
        attenuation=parameters["attenuation"],
        qdot_source=source,
        envelope_factor=parameters["envelope_factor"] if gamma else None,
    )


def run_residual_cell(config, policy, speed: float, fault: str, monitor_cfg, seed: int, steps: int, error_seed: int):
    rng = np.random.default_rng(seed)
    loop = ResidualLoop(config, policy, torch.device("cpu"), n_rows=EPISODES, seed=0)
    speeds = np.full(EPISODES, speed)
    plunge, twist = initial_conditions(rng, EPISODES)
    trained = loop.authority.copy()
    transform, authority, sensor, _, _ = residual_faults(fault, np.random.default_rng(seed + 1), loop.n_agents, trained)
    jam_surface = None
    jam_angle = None
    if fault == "F6_surface_jam":
        jam_surface = np.full(EPISODES, FAULT_AGENT)
        jam_angle = np.full(EPISODES, np.deg2rad(JAM_ANGLE_DEG))
    loop.sensor_fault = sensor
    loop.set_authority(authority if authority is not None else trained)

    loop.condition(speeds, plunge, twist, jam_surface=jam_surface, jam_angle=jam_angle)
    bhat = loop.env._force_matrix.copy()
    monitor = None
    if monitor_cfg is not None:
        if fault.startswith("F7"):
            scale = float(fault.split("s")[-1])
            e = column_error(np.random.default_rng(error_seed), scale)
            bhat = bhat * (1.0 + e)[None, None, :]
        monitor = ResidualPowerMonitor(EPISODES, loop.n_agents, monitor_cfg, config.control_dt)
    result = run_episodes(
        loop, speeds, plunge, twist, steps,
        jam_surface=jam_surface, jam_angle=jam_angle,
        monitor=monitor, monitor_bhat=bhat if monitor is not None else None,
        raw_transform=transform, authority=authority,
    )
    loop.sensor_fault = None
    return summarise_cell(result)


def run_blended_cell(config, policy, speed: float, fault: str, seed: int, steps: int):
    """Blended-credit policy (no base): environment directly, monitor not applicable."""
    rng = np.random.default_rng(seed)
    env = BatchedFlutterEnv(config, n_envs=EPISODES, seed=0, auto_reset=False)
    speeds = np.full(EPISODES, env.flutter_speed * speed)
    plunge, twist = initial_conditions(rng, EPISODES)
    jam_surface = np.full(EPISODES, -1)
    jam_angle = np.zeros(EPISODES)
    if fault == "F6_surface_jam":
        jam_surface = np.full(EPISODES, FAULT_AGENT)
        jam_angle = np.full(EPISODES, np.deg2rad(JAM_ANGLE_DEG))
    observation = env.reset_to(speeds, plunge, tip_twist=twist, jam_surface=jam_surface, jam_angle=jam_angle)
    controller = LearnedController(policy, torch.device("cpu"), deterministic=True)
    controller.reset(EPISODES)
    energies = np.zeros((steps, EPISODES))
    alive = np.ones((steps, EPISODES), dtype=bool)
    diverged = np.zeros(EPISODES, dtype=bool)
    tips = np.zeros((steps, EPISODES))
    tip_row = env.model.tip_rows()[0]
    for step in range(steps):
        obs = observation.copy()
        if fault == "F5_accelerometer_loss":
            obs[:, FAULT_AGENT, 0:2] = 0.0
        action = controller(env, obs)
        energies[step] = env._structural_energy()
        tips[step] = env.plant_state[:, : env.n_modes] @ tip_row
        alive[step] = ~diverged
        observation, _, dones, info = env.step(action)
        diverged |= info["diverged"]
    from aegis.analysis.runtime_assurance import episode_rates

    rates, finite = episode_rates(energies, alive & (energies > 0), config.control_dt)
    return summarise_cell({
        "rates": rates, "rate_finite": finite, "diverged": diverged,
        "gate_active_fraction": 0.0, "alarm_episode_fraction": 0.0,
        "peak_tip": float(np.max(np.abs(tips))),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", choices=("residual", "blended"), required=True)
    parser.add_argument("--parameters", type=Path, default=REPO / "paper/revision/runtime_assurance.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="")
    args = parser.parse_args()

    start = time.time()
    device = torch.device("cpu")
    parameters = json.loads(args.parameters.read_text(encoding="utf-8"))["parameters"]
    steps = round(EPISODE_DURATION / 0.005)
    cells = []
    if args.group == "residual":
        seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(RESIDUAL_SEEDS)
        for seed in seeds:
            name = f"residual_only_s{seed}"
            _, config, policy, _ = load_policy(
                RESULT_ROOT / RESIDUAL_GROUP / f"{name}.json", WEIGHT_ROOT / RESIDUAL_GROUP / f"{name}.pt", device)
            config = replace(config, episode_duration=EPISODE_DURATION)
            local = monitor_from_parameters(parameters, "observer", gamma=False)
            ideal = monitor_from_parameters(parameters, "plant", gamma=False)
            for speed in HEALTHY_SPEEDS:
                for fault in FAULTS:
                    for mode, monitor_cfg in (("off", None), ("on", local)):
                        if fault.startswith("F7") and mode == "off":
                            continue  # identical to healthy when the monitor is off
                        cell_seed = 1000 * seed + int(speed * 100)
                        summary = run_residual_cell(config, policy, speed, fault, monitor_cfg,
                                                    seed=cell_seed, steps=steps, error_seed=7000 + seed)
                        cells.append({"policy": name, "speed": speed, "fault": fault, "monitor": mode,
                                      "monitor_qdot": "observer" if monitor_cfg else None, **summary})
                # Idealised monitor (true modal rate) for the same healthy and fault cases.
                for fault in ("healthy", "F1_stuck_plus", "F2_stuck_minus", "F3_sign_inverted"):
                    summary = run_residual_cell(config, policy, speed, fault, ideal,
                                                seed=1000 * seed + int(speed * 100), steps=steps, error_seed=7000 + seed)
                    cells.append({"policy": name, "speed": speed, "fault": fault, "monitor": "on",
                                  "monitor_qdot": "plant", **summary})
            print(f"{name} done [{time.time() - start:.0f}s]", flush=True)
    else:
        seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(BLENDED_SEEDS)
        for seed in seeds:
            name = f"ippo_blended_s{seed}"
            _, config, policy, _ = load_policy(
                RESULT_ROOT / BLENDED_GROUP / f"{name}.json", WEIGHT_ROOT / BLENDED_GROUP / f"{name}.pt", device)
            config = replace(config, episode_duration=EPISODE_DURATION)
            for speed in HEALTHY_SPEEDS:
                for fault in ("healthy", "F5_accelerometer_loss", "F6_surface_jam"):
                    summary = run_blended_cell(config, policy, speed, fault, seed=1000 * seed + int(speed * 100), steps=steps)
                    cells.append({"policy": name, "speed": speed, "fault": fault, "monitor": "n/a", **summary})
            print(f"{name} done [{time.time() - start:.0f}s]", flush=True)

    payload = {
        "description": "FMEA of residual and blended-credit policies; scripts/fmea.py",
        "group": args.group,
        "episodes_per_cell": EPISODES,
        "episode_duration_s": EPISODE_DURATION,
        "monitor_parameters": parameters,
        "fault_agent": FAULT_AGENT,
        "jam_angle_deg": JAM_ANGLE_DEG,
        "cells": cells,
        "runtime_s": time.time() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    print(f"wrote {args.out} [{time.time() - start:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
