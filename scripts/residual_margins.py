"""Small-signal stability margins of residual policies on the dLQG base.

The existing ``scripts/linearized_stability.py`` skips residual policies, and its
closed loop is a function of ``(plant, deflection)`` only. The dLQG base is
stateful (one observer per surface), so that map is not the closed loop of a
residual policy. This script linearises the *augmented* closed loop of
:class:`aegis.analysis.residual_loop.ResidualLoop`, whose state is

    x = (plant, deflection, observer estimate of every surface),

of dimension 56 + 3 + 3 * 59 = 236 for the Goland wing.

For each residual policy and each healthy speed U/U_f in {1.05, 1.25, 1.45}:

* ``sigma``: dominant growth rate ``ln(rho) / control_dt`` of the Jacobian at the
  fixed point (equilibrium) of the augmented map, alpha = 1 (trained residual).
  Spectral radius over the full augmented state, so observer modes are included.
* ``sigma_base``: the same with the residual switched off (alpha = 0), i.e. the
  decentralised dLQG base alone at that speed (gain-scheduled, as in training).
* ``gain_margin``: the interval of alpha, the scale of the residual output,
  containing alpha = 1 in which the fixed point is locally stable. A 201-point
  scan on [0, 20] (grid step 0.1) followed by bisection to 1e-3. ``lo = 0`` means
  base-alone stability is inside the interval.
* ``authority``: sigma with the per-agent residual bound scaled by
  f in {0.25, 0.5, 1, 2} (``residual_authority`` = 0.3 * f). Computed directly
  through the authority path of the map. Scaling the bound is algebraically the
  same as scaling alpha (the clip acts on the raw policy output before the bound),
  so the table also checks the authority path against the alpha path.
* ``authority_margin``: largest loss factor of the TRUE control influence (plant
  authority beta) at which the loop stays stable, as in the existing analysis.
* Nonlinear validation: for two cases, the nonlinear closed loop started from the
  equilibrium plus a 1e-4 m modal plunge is simulated for 2 s and the energy-decay
  rate is compared with the linear prediction and with ``sigma``.

Usage::

    python scripts/residual_margins.py --group sweep_residual_s005 \
        --out paper/revision/residual_margins.json --table paper/revision/tab_residual_margins.tex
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

from linearized_stability import (  # noqa: E402
    STABLE_RHO,
    authority_boundary,
    growth_rate,
    load_policy,
    margin_interval,
    spectral_radius,
)

from aegis.analysis.residual_loop import ResidualLoop  # noqa: E402

torch.set_num_threads(1)
HEALTHY_SPEEDS = (1.05, 1.25, 1.45)
AUTHORITY_FACTORS = (0.25, 0.5, 1.0, 2.0)
GRID_POINTS = 201
ALPHA_MAX = 20.0
LINEARITY_TOLERANCE = 1.0e-3
STEP_LADDER = (1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3)
FIXED_POINT_TOLERANCE = 1.0e-7
FIXED_POINT_ITERATIONS = 40
EPISODE_DURATION = 2.0  # same evaluation duration as the stored run results
NONLINEAR_PERTURBATION = 1.0e-4  # m, modal tip plunge
NONLINEAR_DURATION = 2.0  # s
NONLINEAR_SEED = 0
NONLINEAR_SPEEDS = (1.25, 1.45)


class ResidualStability:
    """Linearisation and margins of the augmented residual loop at one speed."""

    def __init__(self, config, policy, device, speed_ratio: float):
        self.config = config
        self.speed_ratio = speed_ratio
        self.loop = ResidualLoop(config, policy, device, n_rows=1, seed=0)
        self.dim = self.loop.dim
        self.rows = 2 * self.dim + 1
        self.loop = ResidualLoop(config, policy, device, n_rows=self.rows, seed=0)
        self.alpha = 1.0
        self.beta = 1.0
        self.authority = np.full(self.loop.n_agents, float(config.residual_authority))
        self.unresolved = 0
        self.zero = np.zeros(self.dim)
        self.nominal_authority = float(config.residual_authority)
        self.set_condition(beta=1.0)

    # ---------------------------------------------------------- condition
    def set_condition(self, beta: float = 1.0) -> np.ndarray:
        self.beta = beta
        self.loop.set_authority(self.authority)
        states = self.loop.condition(
            np.full(self.rows, self.speed_ratio),
            np.zeros(self.rows),
            beta=beta,
        )
        return states[0]  # every row starts from the same state

    def map(self, states: np.ndarray, alpha: float) -> np.ndarray:
        nxt, diag = self.loop.advance(states, alpha=alpha)
        nxt[np.asarray(diag["diverged"], dtype=bool)] = np.nan
        return nxt

    def jacobian(self, z: np.ndarray, h: float, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        index = np.arange(self.dim)
        stacked = np.tile(z, (self.rows, 1))
        stacked[2 * index + 1, index] += h
        stacked[2 * index + 2, index] -= h
        nxt = self.map(stacked, alpha)
        jac = ((nxt[1::2] - nxt[2::2]) / (2.0 * h)).T
        return jac, nxt[0]

    def linearity_gap(self, z: np.ndarray, h: float, alpha: float) -> float:
        small = self.jacobian(z, h, alpha)[0]
        large = self.jacobian(z, 10.0 * h, alpha)[0]
        return float(np.linalg.norm(small - large) / np.linalg.norm(large))

    def choose_step(self, z: np.ndarray, alpha: float) -> tuple[float, dict]:
        report = {}
        for h in STEP_LADDER:
            report[f"{h:g}"] = self.linearity_gap(z, h, alpha)
            if report[f"{h:g}"] < LINEARITY_TOLERANCE:
                return h, report
        best = min(report, key=report.get)
        return float(best), report

    def fixed_point(self, start: np.ndarray, h: float, alpha: float) -> dict:
        eye = np.eye(self.dim)
        z = np.array(start, dtype=float)
        residual = float("inf")
        iteration = 0
        jac = None
        for iteration in range(FIXED_POINT_ITERATIONS + 1):
            jac, image = self.jacobian(z, h, alpha)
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
        return {"z": z, "jacobian": jac, "residual": residual, "converged": converged,
                "iterations": iteration}

    def analyse(self, start: np.ndarray, h: float, alpha: float) -> tuple[dict, float, bool]:
        fp = self.fixed_point(start, h, alpha)
        rho = spectral_radius(fp["jacobian"]) if fp["jacobian"] is not None else float("nan")
        stable = bool(fp["converged"] and np.isfinite(rho) and rho < STABLE_RHO)
        if not fp["converged"]:
            self.unresolved += 1
        return fp, rho, stable


def analyse_policy_speed(config, policy, device, speed_ratio: float, full: bool) -> tuple[dict, ResidualStability]:
    stab = ResidualStability(config, policy, device, speed_ratio)
    start = stab.zero
    # The equilibrium and step at the trained residual (alpha = 1).
    x0 = stab.set_condition(beta=1.0)
    h, ladder = stab.choose_step(x0, 1.0)
    fp, rho, stable = stab.analyse(x0, h, 1.0)
    z_star = fp["z"]
    result = {
        "step": h,
        "linearity_ladder": ladder,
        "rho": rho,
        "sigma": growth_rate(rho),
        "stable": stable,
        "fixed_point_converged": fp["converged"],
        "fixed_point_residual": fp["residual"],
        "fixed_point_offset": float(np.linalg.norm(z_star)),
    }
    # Base alone (alpha = 0): the equilibrium is the origin of the linear base law.
    base_fp, base_rho, base_stable = stab.analyse(x0, h, 0.0)
    result["sigma_base_alpha0"] = growth_rate(base_rho)
    result["base_alpha0_stable"] = base_stable
    result["base_alpha0_fixed_point_converged"] = base_fp["converged"]
    if not full:
        return result, stab

    def gain_eval(alpha: float, warm):
        fp_a, _, ok = stab.analyse(z_star if warm is None else warm, h, alpha)
        return ok, (fp_a["z"] if fp_a["converged"] else None)

    stab.unresolved = 0
    result["gain_margin"] = margin_interval(gain_eval, points=GRID_POINTS, alpha_max=ALPHA_MAX)
    result["gain_margin_unresolved"] = stab.unresolved

    # Authority path: the per-agent bound scaled by f (residual_authority = 0.3 f).
    authority_rows = {}
    for factor in AUTHORITY_FACTORS:
        # The bound is applied inside the map; set_condition is not called here
        # because it would reset the bound to its nominal value.
        stab.loop.set_authority(stab.authority * factor)
        fp_f, rho_f, ok_f = stab.analyse(z_star, h, 1.0)
        authority_rows[f"{factor:g}"] = {
            "residual_authority": float(config.residual_authority * factor),
            "sigma": growth_rate(rho_f),
            "stable": ok_f,
        }
    stab.loop.set_authority(stab.authority)
    result["authority_scan"] = authority_rows

    def authority_eval(beta: float, warm):
        stab.set_condition(beta=beta)
        fp_b, _, ok = stab.analyse(z_star if warm is None else warm, h, 1.0)
        return ok, (fp_b["z"] if fp_b["converged"] else None)

    stab.unresolved = 0
    result["authority_margin"] = authority_boundary(authority_eval)
    result["authority_margin_unresolved"] = stab.unresolved
    stab.set_condition(beta=1.0)
    return result, stab


def nonlinear_check(config, policy, device, speed_ratio: float, stab: ResidualStability,
                    z_star: np.ndarray, jacobian: np.ndarray) -> dict:
    """Nonlinear decay from equilibrium plus a modal plunge, against the linear prediction."""
    loop = ResidualLoop(config, policy, device, n_rows=1, seed=0)
    x_base = loop.condition(np.array([speed_ratio]), np.zeros(1))
    start = z_star.copy()
    start[0] += NONLINEAR_PERTURBATION
    x = start[None, :].copy()
    n_p, nm = loop.n_plant, loop.n_modes
    equilibrium = z_star[:n_p]
    mass, stiffness = loop.env.model.mass, loop.env.model.stiffness
    steps = round(NONLINEAR_DURATION / config.control_dt)
    energies = []
    times = []
    for step in range(steps):
        plant = x[0, :n_p]
        q = plant[:nm] - equilibrium[:nm]
        r = plant[nm : 2 * nm] - equilibrium[nm : 2 * nm]
        energies.append(0.5 * r @ mass @ r + 0.5 * q @ stiffness @ q)
        times.append(step * config.control_dt)
        nxt, diag = loop.advance(x)
        if diag["diverged"][0] or not np.all(np.isfinite(nxt)):
            return {"sigma_nonlinear": float("nan"), "diverged": True}
        x = nxt
    energy = np.asarray(energies)
    time_axis = np.asarray(times)
    ratio = energy / energy[0]
    below = np.nonzero(ratio < 1.0e-2)[0]
    if below.size == 0:
        return {"sigma_nonlinear": float("nan"), "diverged": False, "reason": "no decay to 1e-2"}
    window = np.zeros(ratio.shape, dtype=bool)
    window[below[0]:] = True
    window &= ratio > 1.0e-6
    if window.sum() < 5:
        return {"sigma_nonlinear": float("nan"), "diverged": False, "reason": "window too short"}
    slope = np.polyfit(time_axis[window], np.log(energy[window]), 1)[0]
    # Linear prediction of the same energy over the same window, from the Jacobian.
    state = start - z_star
    linear = np.zeros(steps)
    for step in range(steps):
        linear[step] = 0.5 * state[nm : 2 * nm] @ mass @ state[nm : 2 * nm] + 0.5 * state[:nm] @ stiffness @ state[:nm]
        state = jacobian @ state
    linear_slope = np.polyfit(time_axis[window], np.log(linear[window]), 1)[0]
    return {
        "sigma_nonlinear": float(0.5 * slope),
        "sigma_linear_energy_fit": float(0.5 * linear_slope),
        "fit_window_s": [float(time_axis[window][0]), float(time_axis[window][-1])],
    }


def fmt(value, digits=2):
    if value is None:
        return "--"
    if isinstance(value, float) and not np.isfinite(value):
        return "--"
    return f"{value:.{digits}f}"


def interval_text(entry: dict | None) -> str:
    if entry is None:
        return "--"
    if not entry.get("contains_one"):
        return "unstable at 1"
    hi = ">=20" if entry["saturated"] else f"{entry['hi']:.2f}"
    return f"[{entry['lo']:.2f}, {hi}]"


def write_table(payload: dict, path: Path) -> None:
    lines = [
        "% Generated by scripts/residual_margins.py. Do not edit by hand.",
        "% Medians over the residual policies (n = 5). $\\sigma$: growth rate (1/s) of the",
        "% augmented loop with the trained residual; $\\sigma_0$: base alone (residual off).",
        "% Gain margin: interval of residual scale $\\alpha$ containing 1 (median lo, hi).",
        "% $\\sigma$ at authority factor $f$ (residual bound $0.3f$), median.",
        "\\begin{tabular}{rrrrrrrrrr}",
        "\\toprule",
        "$U/U_f$ & $\\sigma$ & $\\sigma_0$ & Stable (of 5) & Base stable (of 5) & "
        "$\\alpha$-margin lo & $\\alpha$-margin hi & $\\sigma$, $f{=}0.25$ & "
        "$\\sigma$, $f{=}0.5$ & $\\sigma$, $f{=}2$ \\\\",
        "\\midrule",
    ]
    for speed in HEALTHY_SPEEDS:
        rows = [entry["speeds"][f"{speed:.2f}"] for entry in payload["policies"]]
        med = lambda key: float(np.median([r[key] for r in rows]))  # noqa: E731
        stable = sum(bool(r["stable"]) for r in rows)
        base_stable = sum(bool(r["base_alpha0_stable"]) for r in rows)
        lo = [r["gain_margin"]["lo"] for r in rows if r["gain_margin"].get("contains_one")]
        hi = [min(r["gain_margin"]["hi"], 20.0) for r in rows if r["gain_margin"].get("contains_one")]
        auth = lambda f: float(np.median([r["authority_scan"][f]["sigma"] for r in rows]))  # noqa: E731
        lines.append(
            f"{speed:.2f} & {fmt(med('sigma'))} & {fmt(med('sigma_base_alpha0'))} & "
            f"{stable}/{len(rows)} & {base_stable}/{len(rows)} & "
            f"{fmt(float(np.median(lo)) if lo else None)} & {fmt(float(np.median(hi)) if hi else None)} & "
            f"{fmt(auth('0.25'))} & {fmt(auth('0.5'))} & {fmt(auth('2'))} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", default="sweep_residual_s005")
    parser.add_argument("--results-root", type=Path, default=REPO / "results/revision_runs")
    parser.add_argument("--weights-root", type=Path,
                        default=REPO / "results" / "revision_checkpoints")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--speeds", type=str, default=",".join(f"{s}" for s in HEALTHY_SPEEDS))
    parser.add_argument("--out", type=Path, default=REPO / "paper/revision/residual_margins.json")
    parser.add_argument("--table", type=Path, default=REPO / "paper/revision/tab_residual_margins.tex")
    parser.add_argument("--no-margins", action="store_true", help="linearisation only (quick check)")
    parser.add_argument("--merge", type=Path, nargs="*", default=None,
                        help="combine per-seed piece JSONs into --out and write the table")
    args = parser.parse_args()

    if args.merge:
        pieces = [json.loads(path.read_text(encoding="utf-8")) for path in args.merge]
        merged = dict(pieces[0])
        merged["policies"] = sorted(
            [entry for piece in pieces for entry in piece["policies"]], key=lambda e: e["policy"]
        )
        merged["runtime_s"] = float(sum(piece["runtime_s"] for piece in pieces))
        args.out.write_text(json.dumps(merged, indent=1, default=float), encoding="utf-8")
        write_table(merged, args.table)
        print(f"merged {len(merged['policies'])} policies into {args.out}", flush=True)
        return

    device = torch.device("cpu")
    speeds = tuple(float(s) for s in args.speeds.split(","))
    seeds = [int(s) for s in args.seeds.split(",")]
    start = time.time()
    policies = []
    for seed in seeds:
        name = f"residual_only_s{seed}"
        payload, config, policy, _ = load_policy(
            args.results_root / args.group / f"{name}.json",
            args.weights_root / args.group / f"{name}.pt",
            device,
        )
        config = replace(config, episode_duration=EPISODE_DURATION)
        entry = {"policy": name, "residual_authority_trained": config.residual_authority,
                 "speeds": {}, "nonlinear_check": {}}
        for speed in speeds:
            result, stab = analyse_policy_speed(config, policy, device, speed, full=not args.no_margins)
            entry["speeds"][f"{speed:.2f}"] = result
            print(f"{name} U={speed:.2f}: sigma={result['sigma']:.3f} stable={result['stable']} "
                  f"sigma_base={result['sigma_base_alpha0']:.3f} "
                  f"GM={result.get('gain_margin')}  [{time.time() - start:.0f}s]", flush=True)
        if seed == NONLINEAR_SEED and not args.no_margins:
            # Nonlinear validation: two cases (this policy at two healthy speeds).
            for speed in NONLINEAR_SPEEDS:
                if f"{speed:.2f}" not in entry["speeds"]:
                    continue
                stab = ResidualStability(config, policy, device, speed)
                x0 = stab.set_condition(beta=1.0)
                h, _ = stab.choose_step(x0, 1.0)
                fp, _, _ = stab.analyse(x0, h, 1.0)
                check = nonlinear_check(config, policy, device, speed, stab, fp["z"], fp["jacobian"])
                check["sigma_linear_spectral"] = entry["speeds"][f"{speed:.2f}"]["sigma"]
                entry["nonlinear_check"][f"{speed:.2f}"] = check
                print(f"  nonlinear check U={speed:.2f}: {check}", flush=True)
        policies.append(entry)

    out = {
        "description": "Augmented residual-loop stability margins; scripts/residual_margins.py",
        "group": args.group,
        "control_dt": float(config.control_dt),
        "grid_points": GRID_POINTS,
        "alpha_max": ALPHA_MAX,
        "policies": policies,
        "runtime_s": time.time() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    if not args.no_margins:
        write_table(out, args.table)
    print(f"wrote {args.out} in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
