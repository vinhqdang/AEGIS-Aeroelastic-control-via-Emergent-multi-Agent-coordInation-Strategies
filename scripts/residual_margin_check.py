"""Validation of the augmented residual-loop linearisation against nonlinear simulation.

For one trained residual policy at two healthy speeds this script reports three
energy-decay rates (1/s, in the same units as sigma, i.e. 0.5 d log E / dt):

* ``sigma_spectral``: ln(rho) / dt of the augmented Jacobian (the asymptotic rate of
  the slowest mode, which is what residual_margins.json reports as sigma);
* ``linear_asymptotic``: slope of the modal energy of the linear map iterated for a
  long horizon (60 s, no float32 observation floor), i.e. the asymptote of the
  linearisation itself;
* ``nonlinear_window``: the nonlinear closed loop, started at the equilibrium plus a
  1e-4 m modal plunge, fitted over the 2 s window for three energy floors, together
  with the linear map over the same windows.

The float32 observation of the policy sets a floor on the decay that can be fitted
(about 1e-6 of the initial energy), so the nonlinear fits are shown for several
floors; the asymptotic comparison does not have that floor.

Usage::

    python scripts/residual_margin_check.py --out paper/revision/residual_margin_check.json
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from linearized_stability import load_policy  # noqa: E402
from residual_margins import (  # noqa: E402
    EPISODE_DURATION,
    NONLINEAR_PERTURBATION,
    ResidualStability,
)

from aegis.analysis.residual_loop import ResidualLoop  # noqa: E402

torch.set_num_threads(1)
NONLINEAR_STEPS = 400  # 2 s
ASYMPTOTIC_STEPS = 12000  # 60 s
FLOORS = (1.0e-2, 1.0e-4, 1.0e-6)
RESULT_ROOT = REPO / "results/revision_runs"
WEIGHT_ROOT = REPO / "results" / "revision_checkpoints"


def energy_window_slope(energy: np.ndarray, time: np.ndarray, floor: float) -> float:
    ratio = energy / energy[0]
    below = np.nonzero(ratio < 1.0e-2)[0]
    window = np.zeros(ratio.shape, dtype=bool)
    window[below[0]:] = True
    window &= ratio > floor
    return float(0.5 * np.polyfit(time[window], np.log(energy[window]), 1)[0])


def case(seed: int, speed: float) -> dict:
    name = f"residual_only_s{seed}"
    _, config, policy, _ = load_policy(
        RESULT_ROOT / "sweep_residual_s005" / f"{name}.json",
        WEIGHT_ROOT / "sweep_residual_s005" / f"{name}.pt",
        torch.device("cpu"),
    )
    config = replace(config, episode_duration=EPISODE_DURATION)
    stab = ResidualStability(config, policy, torch.device("cpu"), speed)
    x0 = stab.set_condition(beta=1.0)
    h, _ = stab.choose_step(x0, 1.0)
    fp, rho, _ = stab.analyse(x0, h, 1.0)
    z_star, jac = fp["z"], fp["jacobian"]
    dt = float(config.control_dt)
    sigma_spectral = float(np.log(rho) / dt)

    loop_mass = stab.loop.env.model.mass
    stiffness = stab.loop.env.model.stiffness
    nm, npl = stab.loop.n_modes, stab.loop.n_plant

    def modal_energy(state: np.ndarray) -> float:
        q = state[:nm]
        r = state[nm : 2 * nm]
        return float(0.5 * r @ loop_mass @ r + 0.5 * q @ stiffness @ q)

    # Asymptotic linear energy slope (no floor): iterate the linear map.
    perturbation = np.zeros_like(z_star)
    perturbation[0] = NONLINEAR_PERTURBATION
    linear_energy = np.zeros(ASYMPTOTIC_STEPS)
    state = perturbation.copy()
    for step in range(ASYMPTOTIC_STEPS):
        linear_energy[step] = modal_energy(state)
        state = jac @ state
    time_long = np.arange(ASYMPTOTIC_STEPS) * dt
    tail = slice(ASYMPTOTIC_STEPS // 2, ASYMPTOTIC_STEPS)
    tail_mask = np.zeros(ASYMPTOTIC_STEPS, dtype=bool)
    tail_mask[tail] = linear_energy[tail] > 0
    linear_asymptotic = float(0.5 * np.polyfit(time_long[tail_mask], np.log(linear_energy[tail_mask]), 1)[0])

    # Nonlinear 2 s run from the equilibrium plus the perturbation.
    loop = ResidualLoop(config, policy, torch.device("cpu"), n_rows=1, seed=0)
    loop.condition(np.array([speed]), np.zeros(1))
    start = z_star + perturbation
    x = start[None, :].copy()
    equilibrium = z_star[:npl]
    nonlinear_energy = np.zeros(NONLINEAR_STEPS)
    for step in range(NONLINEAR_STEPS):
        plant = x[0, :npl] - equilibrium
        nonlinear_energy[step] = modal_energy(plant)
        nxt, diag = loop.advance(x)
        if diag["diverged"][0] or not np.all(np.isfinite(nxt)):
            raise RuntimeError("nonlinear run diverged in the validation case")
        x = nxt
    linear_2s = np.zeros(NONLINEAR_STEPS)
    state = start - z_star
    for step in range(NONLINEAR_STEPS):
        linear_2s[step] = modal_energy(state)
        state = jac @ state
    time_2s = np.arange(NONLINEAR_STEPS) * dt
    windows = {}
    for floor in FLOORS:
        nonlinear_rate = energy_window_slope(nonlinear_energy, time_2s, floor)
        linear_rate = energy_window_slope(linear_2s, time_2s, floor)
        windows[f"{floor:g}"] = {
            "nonlinear": nonlinear_rate,
            "linear_map": linear_rate,
            "relative_difference_percent": float(100.0 * (nonlinear_rate - linear_rate) / abs(linear_rate)),
        }
    return {
        "policy": name,
        "speed_ratio": speed,
        "sigma_spectral": sigma_spectral,
        "linear_asymptotic": linear_asymptotic,
        "spectral_vs_asymptotic_percent": float(100.0 * (linear_asymptotic - sigma_spectral) / abs(sigma_spectral)),
        "two_second_windows": windows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "paper/revision/residual_margin_check.json")
    args = parser.parse_args()
    results = [case(0, 1.25), case(0, 1.45)]
    for row in results:
        print(json.dumps(row, indent=1))
    args.out.write_text(json.dumps({"cases": results}, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
