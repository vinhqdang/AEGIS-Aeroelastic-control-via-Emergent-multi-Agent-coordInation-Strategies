"""Decentralised-LQG linear analysis with the implemented observer structure.

``decentralized_closed_loop_matrix`` used to drive every per-surface observer with the full
input matrix and all surfaces' commands (``observer_input="full"``). The implemented
``BatchedDecentralizedLQG`` drives observer ``i`` with surface ``i``'s own command only, through
the design input column. This script recomputes, side by side (old = full, new = own):

  * point-design dLQG at 1.05 / 1.25 / 1.45 U_f: sigma, gain-margin interval, authority margin;
  * the loop-transfer-recovery sweep (Kalman process-noise boost rho) at 1.45 U_f;
  * the effort-weight sweep (50x = 1e6) at 1.45 U_f, observer-based, with the perfect-state-
    feedback value that the earlier "0.158 -> 0.179" statement actually quoted;
  * a validation of both linear models against the nonlinear environment at 1e-4 m.

Authority margin here is the paper's number: the smallest surviving scale beta* of the true
control influence (smaller = more tolerant; 1.000 = already unstable).

Outputs: paper/revision/lqg_implemented_structure.json and tab_stability_lqg_rows.tex.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from linearized_stability import (  # noqa: E402
    CONTROL_DT,
    HEALTHY_SPEEDS,
    LQG_EFFORT,
    _fmt_value,
    _median_gain_margin,
    lqg_speed,
)
from robust_baseline_check import _state_feedback_margin  # noqa: E402

from aegis.control.batched_baselines import BatchedDecentralizedLQG  # noqa: E402
from aegis.envs.batched import BatchedFlutterEnv  # noqa: E402
from aegis.envs.flutter_marl import EnvConfig  # noqa: E402
from aegis.physics.aeroelastic import AeroelasticModel  # noqa: E402
from aegis.physics.wing import GOLAND_WING  # noqa: E402

torch.set_num_threads(1)
OUT = REPO / "paper" / "revision"
LTR_RHOS = (0.0, 1.0, 10.0, 1.0e2, 1.0e3, 1.0e4)
EFFORTS = (2.0e4, 1.0e5, 1.0e6, 1.0e7)
VALIDATION_SPEEDS = (1.05, 1.25, 1.45)
AMPLITUDE = 1.0e-4


def nonlinear_sigma(model: AeroelasticModel, ratio: float, config: EnvConfig) -> dict:
    """Energy decay rate of the implemented dLQG (designed at this speed) from a 1e-4 m pluck."""
    speed = ratio * model.flutter_point().airspeed
    controller = BatchedDecentralizedLQG(model, (speed, speed), config.control_dt)
    env = BatchedFlutterEnv(config, n_envs=1, seed=0, auto_reset=False)
    env.reset_to(np.array([speed]), np.zeros(1), np.zeros(1))  # (speeds, tip_plunge, tip_twist)
    env._plant[0] = 0.0
    env._deflection[0] = 0.0
    env._plant[0, 0] = AMPLITUDE  # modal tip plunge, as in scripts/linearized_stability.py
    obs = env._observations()
    controller.reset(1)
    nm = env.n_modes
    mass, stiffness = env.model.mass, env.model.stiffness
    energies = []
    steps = round(config.episode_duration / config.control_dt)
    for _ in range(steps):
        q, r = env._plant[0, :nm], env._plant[0, nm : 2 * nm]
        energies.append(0.5 * r @ mass @ r + 0.5 * q @ stiffness @ q)
        obs, _, dones, _ = env.step(controller(env, obs))
    energy = np.asarray(energies)
    time = np.arange(steps) * config.control_dt
    # Fit the late energy slope between 0.5 s and the end (decay: until energy hits 1e-6 of its
    # start; growth: the whole window). Compared with 2*sigma of the linear loop.
    ratio_e = energy / energy[0]
    window = time >= 1.0
    window &= ratio_e > 1.0e-6
    if window.sum() < 5:
        return {"sigma_nonlinear": None, "note": "fit window too short"}
    slope = np.polyfit(time[window], np.log(energy[window]), 1)[0]
    return {"sigma_nonlinear": float(0.5 * slope),
            "fit_window_s": [float(time[window][0]), float(time[window][-1])],
            "final_energy_ratio": float(ratio_e[-1])}


def main() -> None:
    model = AeroelasticModel(GOLAND_WING)
    config = EnvConfig(episode_duration=2.0)
    result: dict = {
        "description": ("Decentralised LQG linear analysis, old model (every observer driven by the "
                        "true input matrix and all commands) vs new model (implemented structure: "
                        "each observer driven by its own command through the design input column). "
                        "Authority margin = smallest surviving control-influence scale beta* "
                        "(the paper's number; smaller = more tolerant, 1.000 = unstable)."),
        "control_dt": CONTROL_DT,
    }

    point = {}
    for ratio in HEALTHY_SPEEDS:
        old = lqg_speed(model, ratio, True, observer_input="full")
        new = lqg_speed(model, ratio, True, observer_input="own")
        point[f"{ratio:.2f}"] = {"old": old, "new": new}
        print(f"point {ratio:.2f}: sigma {old['sigma']:+.3f} -> {new['sigma']:+.3f}; "
              f"stable {old['stable']} -> {new['stable']}; "
              f"GM {old['gain_margin']} -> {new['gain_margin']}; "
              f"AM {old['authority_margin']:.4f} -> {new['authority_margin']:.4f}", flush=True)
    result["point_design"] = point

    ltr = []
    for rho in LTR_RHOS:
        row = {"ltr_rho": rho}
        for tag, mode in (("old", "full"), ("new", "own")):
            e = lqg_speed(model, 1.45, True, observer_input=mode, ltr_rho=rho)
            row[tag] = {"sigma": e["sigma"], "authority_margin": e["authority_margin"]}
        ltr.append(row)
        print(f"LTR rho={rho:8.1e}: AM {row['old']['authority_margin']:.4f} -> "
              f"{row['new']['authority_margin']:.4f}", flush=True)
    result["ltr_sweep_1p45"] = ltr

    speed = 1.45 * model.flutter_point().airspeed
    effort = []
    for weight in EFFORTS:
        row = {"effort_weight": weight}
        for tag, mode in (("old", "full"), ("new", "own")):
            e = lqg_speed(model, 1.45, True, observer_input=mode, effort=weight)
            row[tag] = {"sigma": e["sigma"], "authority_margin": e["authority_margin"]}
        sf_margin, sf_rho = _state_feedback_margin(model, speed, weight, 1.0e2)
        row["state_feedback_no_observer"] = {"authority_margin": sf_margin, "nominal_rho": sf_rho}
        effort.append(row)
        print(f"effort {weight:8.1e}: AM {row['old']['authority_margin']:.4f} -> "
              f"{row['new']['authority_margin']:.4f}  (state feedback {sf_margin:.4f})", flush=True)
    result["effort_sweep_1p45"] = effort
    result["note_state_feedback"] = ("The earlier statement '0.158 -> 0.179 with a 50x effort weight' "
                                     "quoted scripts/robust_baseline_check.py step 2, which is the "
                                     "perfect-state-feedback margin (no observer), not the observer loop.")

    validation = {}
    for ratio in VALIDATION_SPEEDS:
        nl = nonlinear_sigma(model, ratio, config)
        key = f"{ratio:.2f}"
        nl["sigma_linear_old_full_input"] = point[key]["old"]["sigma"]
        nl["sigma_linear_new_own_input"] = point[key]["new"]["sigma"]
        validation[key] = nl
        print(f"validation {key}: nonlinear {nl} old {nl['sigma_linear_old_full_input']:.3f} "
              f"new {nl['sigma_linear_new_own_input']:.3f}", flush=True)
    result["validation_1e-4m"] = validation

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lqg_implemented_structure.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        "% LQG rows of tab_stability.tex with the implemented observer structure (own command only).",
        "% Generated by scripts/lqg_implemented_structure.py; same columns as tab_stability.tex.",
    ]
    for ratio in HEALTHY_SPEEDS:
        e = point[f"{ratio:.2f}"]["new"]
        lines.append(
            f"LQG (scale 1) & dLQG & {ratio:.2f} & {int(e['stable'])}/1 & "
            f"{_fmt_value([e['sigma']], '{:.2f}')} & {_median_gain_margin([e['gain_margin']])} & "
            f"{_fmt_value([e['authority_margin']], '{:.3f}')} \\\\"
        )
    (OUT / "tab_stability_lqg_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote lqg_implemented_structure.json, tab_stability_lqg_rows.tex")
    splice_stability_table(OUT / "tab_stability.tex", lines[2:])


def splice_stability_table(path: Path, new_rows: list[str]) -> None:
    """Replace the LQG rows of tab_stability.tex (written by linearized_stability.py before
    its observer model was corrected) with the rows for the implemented observer."""
    if not path.exists():
        return
    kept = [line for line in path.read_text(encoding="utf-8").splitlines()
            if not line.startswith("LQG (scale 1) & dLQG")]
    at = kept.index(r"\bottomrule")
    path.write_text("\n".join(kept[:at] + new_rows + kept[at:]) + "\n", encoding="utf-8")
    print(f"updated the LQG rows of {path}")


if __name__ == "__main__":
    main()
