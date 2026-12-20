"""Re-tune design A directly on the linearised UVLM plant.

Design A (``aegis/control/structured_a.py``) has ten log10 parameters: shared LQR weights,
shared Kalman weights, and per-surface gain and observer scales. Its observer and Riccati
design model is the strip-theory AeroelasticModel. ``scripts/structured_classical.py``
chose theta to minimise the strip-theory worst-case closed-loop growth rate.

This script keeps the parameterisation, the bounds, the Riccati/observer construction and
the gain-norm penalty, and changes only the objective. The objective is the log-sum-exp
(beta = 20 1/s) of the small-signal growth rate sigma of the implemented closed loop on the
UVLM plant at speed indices 1..4 (U/U_f,UVLM = 1.00, 1.05, 1.25, 1.45), plus the same
gain-norm penalty as ``structured_classical.py``.

Fast sigma. The implemented closed loop (plant, actuators, observation, controller) is affine
in the state at small amplitude, so its one-step Jacobian is constant. A single batched
central-difference Jacobian at the origin therefore gives the same spectral radius as
``uvlm_closed_loop.linear_growth`` (which Newton-iterates to the affine fixed point). The
agreement is checked at every speed for design A before the search starts, and again for
the re-tuned design at the end. One Jacobian costs about 0.06 s, against about 0.24 s for
``linear_growth``.

Search. Same optimiser as ``structured_classical.py``: L-BFGS-B (finite differences), then
bounded Nelder-Mead. Starts are design A's theta, the objective-matched start, and two
seeded perturbations of 0.5 decades (``structured_classical.seeded_starts``). The design
speed is design A's chosen ratio plus the strip-theory ratios {1.0, 1.25, 1.5} of the
original search, so the search is over all of them. A wall-clock budget is shared by the
local searches; each finishes or is stopped at its slice, and the best evaluation found is
kept.

Evaluation. The re-tuned design and design A are run with the episode protocol of
``scripts/run_uvlm_closed_loop.py`` (``uvlm_closed_loop.run_episodes``, feature "own") at
speed indices 2, 3 and 4 (1.05, 1.25, 1.45), with sigma from ``linear_growth``.

Outputs: ``paper/revision/structured_uvlm_retune.json`` (small: theta, parameters, per-speed
sigma and decay, best-so-far objective trace) and the full evaluation history in
``results/structured_uvlm_retune_work/history.json.gz``.

Usage::

    python scripts/structured_uvlm_retune.py
    python scripts/structured_uvlm_retune.py --budget-minutes 80
"""

from __future__ import annotations

import os

# Keep CPU use modest: one process, one thread per library. Must precede numpy import.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import structured_classical as sc  # noqa: E402
import uvlm_closed_loop as C  # noqa: E402
import run_uvlm_closed_loop as R  # noqa: E402
from aegis.control.structured_a import (  # noqa: E402
    PlantCache,
    build_fixed_controller,
    decode,
    load_design_a,
)

NPZ = REPO / "paper" / "revision" / "uvlm_plant_rom12.npz"
META = REPO / "paper" / "revision" / "uvlm_plant_rom12_meta.json"
OUT_JSON = REPO / "paper" / "revision" / "structured_uvlm_retune.json"
WORK = REPO / "results" / "structured_uvlm_retune_work"
STORED_UVLM = REPO / "paper" / "revision" / "uvlm_closed_loop.json"

SIGN = 1.0                     # as scripts/run_uvlm_closed_loop.py (--sign default)
OBJECTIVE_INDICES = (1, 2, 3, 4)   # ratios 1.00, 1.05, 1.25, 1.45
EVAL_INDICES = (2, 3, 4)           # ratios 1.05, 1.25, 1.45 (MAIN in run_uvlm_closed_loop)
STRIP_DESIGN_RATIOS = (1.0, 1.25, 1.5)
FAST_STEP = C.STEP_LADDER[1]       # 1e-5, the step linear_growth uses for its fixed point
VERIFY_TOLERANCE = 1.0e-3
DEFAULT_BUDGET_MIN = 80.0          # shared search budget; the total run stays near 90 min
MAX_TRACE_POINTS = 200


class SearchTimeout(Exception):
    """Raised inside the objective when the local search's wall-clock slice is used up."""


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ------------------------------------------------------------------- sigma


def closed_loop_dimension(plant: C.UVLMPlant, setup: C.Setup) -> int:
    """State dimension of the implemented loop, as ``linear_growth`` uses for LQG controllers."""
    return plant.n + plant.n_agents + plant.n_agents * (setup.model.n_states + plant.n_agents)


def fast_sigma(plant: C.UVLMPlant, setup: C.Setup, controller, uvlm_flutter: float) -> float:
    """Small-signal growth rate from one batched Jacobian of the closed-loop step map."""
    dimension = closed_loop_dimension(plant, setup)

    def step_map(batch):
        return C.closed_loop_map(plant, setup, controller, "own", uvlm_flutter, batch, lqg=True)

    jac, _ = C.jacobian_of(step_map, np.zeros(dimension), FAST_STEP)
    return C.growth_rate(C.spectral_radius(jac))


# --------------------------------------------------------------- objective


class UVLMProblem:
    """Log-sum-exp of UVLM growth rates plus the gain-norm penalty, for one design speed."""

    def __init__(self, model, cache, caps, design_ratio, plants, setup, uvlm_flutter, record_sink):
        self.model = model
        self.cache = cache
        self.caps = caps
        self.design_ratio = design_ratio
        self.plants = plants
        self.setup = setup
        self.uvlm_flutter = uvlm_flutter
        self.deadline = float("inf")
        self.record_sink = record_sink      # shared list: (design_ratio, eval index, value, ...)
        self.evaluations = 0
        self.failed = 0
        self.best_value = float("inf")
        self.best_theta: np.ndarray | None = None
        self.best_sigmas: list[float] | None = None

    def __call__(self, theta: np.ndarray) -> float:
        if time.time() > self.deadline:
            raise SearchTimeout()
        theta = sc.clip_parameters(np.asarray(theta, dtype=float))
        began = time.time()
        sigmas = penalty = None
        try:
            controller = build_fixed_controller(self.model, self.cache, self.design_ratio, theta)
            sigmas = np.array([
                fast_sigma(plant, self.setup, controller, self.uvlm_flutter) for plant in self.plants
            ])
            if not np.all(np.isfinite(sigmas)):
                raise FloatingPointError("non-finite closed-loop spectrum")
            penalty = sc.gain_penalty(controller.gains_rows_for_penalty(), self.model, self.caps)
            value = sc.log_sum_exp(sigmas) + penalty
            status, error = "ok", None
        except (np.linalg.LinAlgError, FloatingPointError, ValueError) as failure:
            value = sc.INVALID_VALUE
            status, error = "failed", f"{type(failure).__name__}: {failure}"
            self.failed += 1
        index = self.evaluations
        self.evaluations += 1
        value = float(value)
        self.record_sink.append({
            "design_ratio": self.design_ratio,
            "evaluation": index,
            "objective": value,
            "status": status,
            "error": error,
            "sigma": None if sigmas is None else [float(s) for s in sigmas],
            "gain_penalty": None if penalty is None else float(penalty),
            "theta": [float(v) for v in theta],
            "seconds": time.time() - began,
        })
        if value < self.best_value:
            self.best_value = value
            self.best_theta = theta.copy()
            self.best_sigmas = None if sigmas is None else [float(s) for s in sigmas]
        if self.evaluations % 50 == 0:
            log(f"  U={self.design_ratio:.2f}Uf eval {self.evaluations}: "
                f"best {self.best_value:+.5f}, last {value:+.5f} ({status})")
        return value


def run_local_search(problem: UVLMProblem, start: np.ndarray, label: str, deadline: float) -> dict:
    """L-BFGS-B then bounded Nelder-Mead, as ``structured_classical.run_local_search``."""
    problem.deadline = deadline
    bounds = list(sc.PARAM_BOUNDS)
    sink_start = len(problem.record_sink)
    first_index = problem.evaluations
    record = {"start": label, "x0": [float(v) for v in sc.clip_parameters(start)],
              "status": "completed"}
    began = time.time()
    try:
        first = minimize(
            problem, start, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 60, "eps": 1.0e-4, "ftol": 1.0e-9, "gtol": 1.0e-6},
        )
        record["lbfgsb"] = {"fun": float(first.fun), "nfev": int(first.nfev),
                            "message": str(first.message)}
        second = minimize(
            problem, first.x, method="Nelder-Mead", bounds=bounds,
            options={"maxfev": 150, "xatol": 1.0e-4, "fatol": 1.0e-7, "adaptive": True},
        )
        record["nelder_mead"] = {"fun": float(second.fun), "nfev": int(second.nfev),
                                 "message": str(second.message)}
    except SearchTimeout:
        record["status"] = "time_capped"
    record["evaluations"] = problem.evaluations - first_index
    record["seconds"] = time.time() - began
    values = [h["objective"] for h in problem.record_sink[sink_start:]]
    record["best_objective"] = float(min(values)) if values else None
    log(f"  start '{label}' at U={problem.design_ratio:.2f}Uf: {record['status']}, "
        f"best {record['best_objective']}, {record['evaluations']} evaluations, "
        f"{record['seconds']:.0f}s")
    return record


# -------------------------------------------------------------- evaluation


def episode_protocol(plant_for, setup, controller, uvlm_flutter: float) -> dict:
    """Per-speed decay, divergence and sigma at EVAL_INDICES, as run_uvlm_closed_loop.run_controller."""
    per_speed = {}
    for index in EVAL_INDICES:
        plant = plant_for(index)
        run = C.run_episodes(plant, controller, setup, "own", uvlm_flutter)
        summary = C.summarise_run(run)
        growth = C.linear_growth(plant, setup, controller, "own", uvlm_flutter)
        per_speed[f"{R.RATIOS[index]:.2f}"] = {
            "ratio": R.RATIOS[index],
            "speed": plant.speed,
            "decay": summary["decay"],
            "diverged_percent": 100.0 * summary["diverged_fraction"],
            "peak_tip": summary["peak_tip"],
            "sigma": growth["sigma"],
            "rho": growth["rho"],
            "fixed_point_converged": growth["fixed_point_converged"],
        }
        log(f"  eval U={R.RATIOS[index]:.2f}: decay {summary['decay']:+.3f}, "
            f"diverged {100 * summary['diverged_fraction']:.0f}%, sigma {growth['sigma']:+.4f}")
    return per_speed


def verify_fast_against_linear_growth(plant_for, setup, controller, uvlm_flutter: float) -> dict:
    """Largest |sigma_fast - sigma_linear_growth| over the objective speeds."""
    rows = {}
    for index in OBJECTIVE_INDICES:
        plant = plant_for(index)
        reference = C.linear_growth(plant, setup, controller, "own", uvlm_flutter)["sigma"]
        fast = fast_sigma(plant, setup, controller, uvlm_flutter)
        rows[f"{R.RATIOS[index]:.2f}"] = {"linear_growth": reference, "fast": fast,
                                          "abs_difference": abs(fast - reference)}
    worst = max(row["abs_difference"] for row in rows.values())
    return {"per_speed": rows, "max_abs_difference": worst, "tolerance": VERIFY_TOLERANCE,
            "passed": bool(worst < VERIFY_TOLERANCE)}


def downsample_trace(records: list[dict]) -> list[list[float]]:
    """Best-so-far objective against evaluation index, at most MAX_TRACE_POINTS points."""
    best = float("inf")
    trace = []
    for count, record in enumerate(records):
        if record["objective"] < best:
            best = record["objective"]
            trace.append([count, record["design_ratio"], best])
    if len(trace) > MAX_TRACE_POINTS:
        keep = np.unique(np.linspace(0, len(trace) - 1, MAX_TRACE_POINTS).round().astype(int))
        trace = [trace[i] for i in keep]
    return trace


# ----------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budget-minutes", type=float, default=DEFAULT_BUDGET_MIN,
                        help="wall-clock budget for the local searches (minutes)")
    args = parser.parse_args()

    t0 = time.time()
    control_dt = C.CONTROL_DT
    setup = C.aegis_setup()
    model = setup.model
    cache = PlantCache(model, control_dt)
    meta = json.loads(META.read_text(encoding="utf-8"))
    uvlm_flutter = float(meta["flutter_speed_rom"])

    def plant_for(index: int) -> C.UVLMPlant:
        return C.UVLMPlant(NPZ, META, index, SIGN)

    plants = [plant_for(index) for index in OBJECTIVE_INDICES]
    caps = sc.gain_norm_caps(model, control_dt)
    log(f"gain-norm caps {[round(c, 5) for c in caps]}; UVLM flutter {uvlm_flutter:.3f} m/s; "
        f"setup {time.time() - t0:.1f}s")

    # Design A as stored, and the fast-sigma check against linear_growth.
    ratio_a, theta_a, stored_dt = load_design_a()
    assert abs(stored_dt - control_dt) < 1e-12
    controller_a = build_fixed_controller(model, cache, ratio_a, theta_a)
    verification_a = verify_fast_against_linear_growth(plant_for, setup, controller_a, uvlm_flutter)
    log(f"fast sigma vs linear_growth for design A: max |diff| "
        f"{verification_a['max_abs_difference']:.2e} (passed={verification_a['passed']})")
    if not verification_a["passed"]:
        raise SystemExit("fast sigma does not match linear_growth; not searching")

    # Search.
    search_started = time.time()
    search_deadline = search_started + 60.0 * args.budget_minutes
    ratios = [ratio_a] + [r for r in STRIP_DESIGN_RATIOS if abs(r - ratio_a) > 1e-9]
    starts = [("design_a_theta", sc.clip_parameters(theta_a))] + sc.seeded_starts(
        sc.objective_matched_start(), sc.RANDOM_STARTS)
    starts = [(label, start) for label, start in starts]
    log(f"design speeds {ratios}; starts {[label for label, _ in starts]}; "
        f"budget {args.budget_minutes:.0f} min")

    records: list[dict] = []
    problems = {}
    per_ratio = []
    jobs_left = len(ratios) * len(starts)
    for ratio in ratios:
        problem = UVLMProblem(model, cache, caps, float(ratio), plants, setup, uvlm_flutter, records)
        problems[ratio] = problem
        runs = []
        for label, start in starts:
            slice_end = time.time() + (search_deadline - time.time()) / jobs_left
            jobs_left -= 1
            runs.append(run_local_search(problem, start, label, min(slice_end, search_deadline)))
        per_ratio.append({"design_ratio": float(ratio), "best_objective": problem.best_value,
                          "best_theta": [float(v) for v in problem.best_theta],
                          "best_sigma_uvlm": problem.best_sigmas,
                          "evaluations": problem.evaluations,
                          "failed_evaluations": problem.failed, "starts": runs})
        log(f"design speed {ratio:.2f}Uf: best {problem.best_value:+.5f} "
            f"({problem.evaluations} evaluations)")
    search_seconds = time.time() - search_started

    chosen = min(problems.values(), key=lambda p: p.best_value)
    theta_new = chosen.best_theta
    ratio_new = chosen.design_ratio
    log(f"chosen design speed {ratio_new:.2f}Uf, objective {chosen.best_value:+.5f}, "
        f"search {search_seconds / 60:.1f} min")

    # Evaluation with the run_uvlm_closed_loop protocol, for the re-tuned and the original design.
    eval_started = time.time()
    controller_new = build_fixed_controller(model, cache, ratio_new, theta_new)
    verification_new = verify_fast_against_linear_growth(plant_for, setup, controller_new, uvlm_flutter)
    log(f"fast sigma vs linear_growth, re-tuned: max |diff| {verification_new['max_abs_difference']:.2e}")
    log("evaluating re-tuned design")
    new_eval = episode_protocol(plant_for, setup, controller_new, uvlm_flutter)
    log("evaluating design A")
    old_eval = episode_protocol(plant_for, setup, controller_a, uvlm_flutter)
    eval_seconds = time.time() - eval_started

    stored = json.loads(STORED_UVLM.read_text(encoding="utf-8"))
    stored_a = stored["per_controller"]["structured_a"]["seeds"][0]
    stored_sigma = {f"{R.RATIOS[i]:.2f}": stored_a[str(i)]["growth"]["sigma"] for i in EVAL_INDICES}
    stored_decay = {f"{R.RATIOS[i]:.2f}": stored_a[str(i)]["decay"] for i in EVAL_INDICES}

    WORK.mkdir(parents=True, exist_ok=True)
    with gzip.open(WORK / "history.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(records, handle)

    total_seconds = time.time() - t0
    payload = {
        "description": ("Design A re-tuned on the linearised UVLM plant: same parameterisation, "
                        "bounds and Riccati/observer construction as structured_classical.py "
                        "(strip-theory design model); objective is the log-sum-exp (beta=20) of "
                        "UVLM small-signal sigma at speed indices 1..4 plus the gain-norm penalty."),
        "settings": {
            "objective_indices": list(OBJECTIVE_INDICES),
            "objective_ratios": [R.RATIOS[i] for i in OBJECTIVE_INDICES],
            "evaluation_indices": list(EVAL_INDICES),
            "evaluation_ratios": [R.RATIOS[i] for i in EVAL_INDICES],
            "design_ratios_searched": [float(r) for r in ratios],
            "design_a_design_ratio": float(ratio_a),
            "lse_beta": sc.LSE_BETA,
            "gain_penalty_weight": sc.GAIN_PENALTY,
            "gain_norm_caps": caps,
            "parameter_bounds": [list(b) for b in sc.PARAM_BOUNDS],
            "parameter_names": list(sc.PARAM_NAMES),
            "starts": [label for label, _ in starts],
            "random_start_scale_decades": sc.RANDOM_START_SCALE,
            "optimiser": "L-BFGS-B (maxiter 60, eps 1e-4) then bounded Nelder-Mead (maxfev 150)",
            "sigma_for_search": f"one batched central-difference Jacobian at the origin, step {FAST_STEP:g}",
            "sigma_for_report": "uvlm_closed_loop.linear_growth",
            "episode_protocol": "uvlm_closed_loop.run_episodes, feature 'own', as run_uvlm_closed_loop",
            "uvlm_sign": SIGN,
            "uvlm_flutter_speed_m_s": uvlm_flutter,
            "search_budget_minutes": args.budget_minutes,
        },
        "retuned": {
            "design_ratio": float(ratio_new),
            "objective": chosen.best_value,
            "theta": [float(v) for v in theta_new],
            "decoded": decode(theta_new),
            "per_speed": new_eval,
            "verification": verification_new,
        },
        "original_design_a": {
            "design_ratio": float(ratio_a),
            "theta": [float(v) for v in theta_a],
            "decoded": decode(theta_a),
            "per_speed": old_eval,
            "stored_in_uvlm_closed_loop_json": {"sigma": stored_sigma, "decay": stored_decay},
            "verification": verification_a,
        },
        "search": {
            "per_design_ratio": per_ratio,
            "evaluations": sum(p["evaluations"] for p in per_ratio),
            "failed_evaluations": sum(p["failed_evaluations"] for p in per_ratio),
            "objective_trace_best_so_far": downsample_trace(records),
            "full_history": str(WORK / "history.json.gz"),
        },
        "runtime_s": {"search": search_seconds, "evaluation": eval_seconds,
                      "total": total_seconds},
    }
    OUT_JSON.write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    log(f"wrote {OUT_JSON} in {total_seconds / 60:.1f} min")


if __name__ == "__main__":
    main()
