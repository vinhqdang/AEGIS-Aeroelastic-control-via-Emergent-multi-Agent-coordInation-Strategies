"""Calibration and nominal cost of the energy-passivity run-time monitor.

The monitor (aegis/analysis/runtime_assurance.py) attenuates a residual when it
injects energy persistently. Its parameters are chosen on HEALTHY episodes drawn
from the TRAINING distribution (speed ratio U(1.00, 1.50), tip plunge
U(0.03, 0.06) with random sign, tip twist U(-0.01, 0.01), no jams), using seeds
disjoint from the evaluation seeds. Nothing is tuned on the evaluation cells.

* Threshold ``theta``: the 99.9th percentile of the smoothed normalised residual
  power over all alive calibration steps and agents (floored at 0).
* Attenuation ``g = 0.5``: fixed a priori (not tuned); its stability consequence is
  checked against the residual gain margins in residual_margins.json.
* Window ``T_w = 0.1 s``: about one flutter period (0.09 s), so the smoothing
  removes the oscillating part of the power.
* Global envelope (optional, not decentralised): the factor gamma is the 99.9th
  percentile of the energy ratio E(t)/E(t - T_w) over the calibration episodes,
  floored at 1.

Reported: calibration statistics, false-alarm rate on a DISJOINT healthy set, the
nominal cost (healthy decay on the standard evaluation conditions, with the monitor
off and on in its decentralised and idealised forms), and a check that the monitor-
off simulator reproduces the stored evaluation numbers.

Usage::

    python scripts/runtime_assurance.py --out paper/revision/runtime_assurance.json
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

torch.set_num_threads(1)
SEEDS = (0, 1, 2, 3, 4)
EPISODE_DURATION = 2.0
HEALTHY_SPEEDS = (1.05, 1.25, 1.45)
TRAIN_SPEED_RANGE = (1.0, 1.5)
TRAIN_PLUNGE = (0.03, 0.06)
TRAIN_TWIST = (-0.01, 0.01)
CALIBRATION_EPISODES = 256
VALIDATION_EPISODES = 256
EVAL_EPISODES = 64  # as in aegis.learning.evaluate defaults
WINDOW_S = 0.10
ATTENUATION = 0.5
QUANTILE = 99.9
RESULT_ROOT = REPO / "results/revision_runs"
WEIGHT_ROOT = REPO / "results" / "revision_checkpoints"
GROUP = "sweep_residual_s005"


def load(seed: int):
    name = f"residual_only_s{seed}"
    payload, config, policy, _ = load_policy(
        RESULT_ROOT / GROUP / f"{name}.json", WEIGHT_ROOT / GROUP / f"{name}.pt", torch.device("cpu")
    )
    config = replace(config, episode_duration=EPISODE_DURATION)
    return name, payload, config, policy


def training_conditions(rng: np.random.Generator, count: int):
    speeds = rng.uniform(*TRAIN_SPEED_RANGE, size=count)
    plunge = rng.uniform(*TRAIN_PLUNGE, size=count) * rng.choice([-1.0, 1.0], size=count)
    twist = rng.uniform(*TRAIN_TWIST, size=count)
    return speeds, plunge, twist


def healthy_monitor_pass(loop, speeds, plunge, twist, steps, monitor, bhat):
    return run_episodes(loop, speeds, plunge, twist, steps, monitor=monitor,
                        monitor_bhat=bhat, return_power=True)


def calibrate(configs_and_policies, seed_base: int) -> dict:
    """Pool healthy training-distribution episodes over the five policies."""
    powers, energy_ratios = [], []
    steps = round(EPISODE_DURATION / 0.005)
    for index, (config, policy) in enumerate(configs_and_policies):
        rng = np.random.default_rng(seed_base + index)
        loop = ResidualLoop(config, policy, torch.device("cpu"), n_rows=CALIBRATION_EPISODES, seed=0)
        speeds, plunge, twist = training_conditions(rng, CALIBRATION_EPISODES)
        probe = ResidualPowerMonitor(CALIBRATION_EPISODES, loop.n_agents,
                                     MonitorConfig(window_s=WINDOW_S, threshold=np.inf), config.control_dt)
        loop.condition(speeds, plunge, twist)  # fixes b_k(U) of the episodes
        bhat = loop.env._force_matrix.copy()
        result = run_episodes(loop, speeds, plunge, twist, steps, monitor=probe,
                              monitor_bhat=bhat, return_power=True)
        alive = result["alive"]
        smoothed = result["smoothed_power"]  # (steps, rows, agents)
        mask = np.broadcast_to(alive[:, :, None], smoothed.shape)
        powers.append(smoothed[mask])
        energies = result["energies"]
        window = probe.window
        for episode in range(CALIBRATION_EPISODES):
            e = energies[:, episode]
            ok = alive[:, episode] & (e > 0)
            for t in range(window, steps):
                if ok[t] and ok[t - window] and e[t - window] > 0:
                    energy_ratios.append(e[t] / e[t - window])
    values = np.concatenate(powers)
    theta = max(0.0, float(np.percentile(values, QUANTILE)))
    gamma = max(1.0, float(np.percentile(np.asarray(energy_ratios), QUANTILE))) if energy_ratios else 1.0
    return {
        "threshold_normalised_power": theta,
        "envelope_factor": gamma,
        "power_quantiles": {f"p{q}": float(np.percentile(values, q)) for q in (50, 90, 99, 99.9)},
        "power_max": float(values.max()),
        "samples": int(values.size),
        "energy_ratio_samples": len(energy_ratios),
    }


def evaluate_healthy(config, policy, monitor_cfg: MonitorConfig | None, bhat_source: str = "exact"):
    """Standard evaluation conditions (as aegis.learning.evaluate) with optional monitor."""
    out = {}
    for speed in HEALTHY_SPEEDS:
        loop = ResidualLoop(config, policy, torch.device("cpu"), n_rows=EVAL_EPISODES, seed=0)
        signs = np.where(np.arange(EVAL_EPISODES) % 2 == 0, 1.0, -1.0)
        plunge = signs * 0.05
        speeds = np.full(EVAL_EPISODES, speed)
        loop.condition(speeds, plunge)
        monitor = None
        bhat = None
        if monitor_cfg is not None:
            monitor = ResidualPowerMonitor(EVAL_EPISODES, loop.n_agents, monitor_cfg, config.control_dt)
            bhat = loop.env._force_matrix.copy()
        result = run_episodes(loop, speeds, plunge, None, round(EPISODE_DURATION / config.control_dt),
                              monitor=monitor, monitor_bhat=bhat)
        out[f"{speed:.2f}"] = summarise_cell(result)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "paper/revision/runtime_assurance.json")
    args = parser.parse_args()
    start = time.time()

    loaded = [load(seed) for seed in SEEDS]
    configs_and_policies = [(config, policy) for _, _, config, policy in loaded]
    names = [name for name, _, _, _ in loaded]

    calibration = calibrate(configs_and_policies, seed_base=20240)
    theta, gamma = calibration["threshold_normalised_power"], calibration["envelope_factor"]
    print(f"calibration: theta={theta:.4g} gamma={gamma:.4g} [{time.time() - start:.0f}s]", flush=True)

    local = MonitorConfig(window_s=WINDOW_S, threshold=theta, attenuation=ATTENUATION, qdot_source="observer")
    ideal = MonitorConfig(window_s=WINDOW_S, threshold=theta, attenuation=ATTENUATION, qdot_source="plant")
    envelope = MonitorConfig(window_s=WINDOW_S, threshold=theta, attenuation=ATTENUATION,
                             qdot_source="observer", envelope_factor=gamma)

    # False alarms on a DISJOINT set of healthy training-distribution episodes.
    false_alarm = {"local": [], "ideal": [], "local_plus_envelope": []}
    for index, (config, policy) in enumerate(configs_and_policies):
        rng = np.random.default_rng(40480 + index)
        loop = ResidualLoop(config, policy, torch.device("cpu"), n_rows=VALIDATION_EPISODES, seed=0)
        speeds, plunge, twist = training_conditions(rng, VALIDATION_EPISODES)
        loop.condition(speeds, plunge, twist)
        bhat = loop.env._force_matrix.copy()
        steps = round(EPISODE_DURATION / config.control_dt)
        for label, cfg in (("local", local), ("ideal", ideal), ("local_plus_envelope", envelope)):
            monitor = ResidualPowerMonitor(VALIDATION_EPISODES, loop.n_agents, cfg, config.control_dt)
            result = run_episodes(loop, speeds, plunge, twist, steps, monitor=monitor, monitor_bhat=bhat)
            false_alarm[label].append(result["alarm_episode_fraction"])
    false_alarm_summary = {k: float(np.mean(v)) for k, v in false_alarm.items()}
    print(f"false alarm episode fraction (healthy, disjoint): {false_alarm_summary} [{time.time() - start:.0f}s]",
          flush=True)

    # Nominal cost on the standard evaluation conditions.
    nominal = {}
    validation = {}
    for name, payload, config, policy in loaded:
        stored = {f"{r['condition']['speed_ratio']:.2f}": r["suppression_rate"]
                  for r in payload["results"] if r["condition"]["jam_surface"] < 0}
        off = evaluate_healthy(config, policy, None)
        on_local = evaluate_healthy(config, policy, local)
        on_ideal = evaluate_healthy(config, policy, ideal)
        on_env = evaluate_healthy(config, policy, envelope)
        validation[name] = {speed: {"stored": stored[speed], "replicated_off": off[speed]["suppression_rate_mean"],
                                    "difference": off[speed]["suppression_rate_mean"] - stored[speed]}
                            for speed in off}
        nominal[name] = {
            "off": off, "local": on_local, "ideal": on_ideal, "local_plus_envelope": on_env,
        }
        print(f"{name}: off={[round(off[s]['suppression_rate_mean'], 4) for s in off]} "
              f"local={[round(on_local[s]['suppression_rate_mean'], 4) for s in on_local]} "
              f"[{time.time() - start:.0f}s]", flush=True)

    def mean_over_policies(variant: str, speed: str, key: str) -> float:
        return float(np.mean([nominal[n][variant][speed][key] for n in names]))

    cost = {}
    for variant in ("local", "ideal", "local_plus_envelope"):
        cost[variant] = {
            speed: {
                "mean_rate_off": mean_over_policies("off", speed, "suppression_rate_mean"),
                "mean_rate_on": mean_over_policies(variant, speed, "suppression_rate_mean"),
                "delta_rate": mean_over_policies(variant, speed, "suppression_rate_mean")
                - mean_over_policies("off", speed, "suppression_rate_mean"),
                "gate_active_fraction": mean_over_policies(variant, speed, "gate_active_fraction"),
            }
            for speed in ("1.05", "1.25", "1.45")
        }

    payload_out = {
        "description": "Energy-passivity monitor: calibration, false alarms, nominal cost; scripts/runtime_assurance.py",
        "parameters": {
            "window_s": WINDOW_S,
            "window_steps": int(round(WINDOW_S / 0.005)),
            "attenuation": ATTENUATION,
            "threshold_normalised_power": theta,
            "envelope_factor": gamma,
            "quantile_percent": QUANTILE,
            "calibration": {"episodes_per_policy": CALIBRATION_EPISODES, "policies": len(SEEDS),
                            "speed_range": list(TRAIN_SPEED_RANGE), "seed_base": 20240,
                            "details": calibration},
            "validation_episodes_per_policy": VALIDATION_EPISODES,
            "evaluation_episodes_per_cell": EVAL_EPISODES,
        },
        "false_alarm_episode_fraction": false_alarm_summary,
        "nominal_cost": cost,
        "monitor_off_reproduces_stored_results": validation,
        "per_policy": nominal,
        "runtime_s": time.time() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload_out, indent=1, default=float), encoding="utf-8")
    print(f"wrote {args.out} in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
