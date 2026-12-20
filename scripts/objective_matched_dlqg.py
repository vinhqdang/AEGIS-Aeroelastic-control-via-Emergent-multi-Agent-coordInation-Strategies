"""Objective-matched decentralised LQG.

A reviewer objected that the LQG comparison is unfair because the RL policy and
the LQG optimise different objectives: the policy is trained and scored on
healthy energy decay across the training speed range, while the LQG weights were
chosen for a different purpose. This script builds the strongest version of the
same decentralised LQG that is fair on that objective:

1. Tune the four design knobs of :class:`BatchedDecentralizedLQG` (LQR effort
   weight, LQR rate weight, observer process noise, observer measurement noise)
   to minimise the mean healthy energy decay rate over the training speed range.
   The tuning set is healthy conditions only, at speed ratios 1.0 to 1.5, so the
   fault-bearing test grid is never used for tuning.
2. Evaluate the best design on the standard 9-condition grid exactly as
   ``scripts/results.py`` evaluates baselines, and re-run the default
   ``dlqg_local`` in the same process as a cross-check against ``paper/results.json``.
3. Report the decentralised LQG's implementation complexity next to the
   feedforward policy checkpoint's.

Tuning objective (lower is better)::

    score = mean over the 6 tuning conditions of c_i
    c_i   = suppression_rate_i                     if divergence_rate_i == 0
          = PENALTY (+1.0 1/s)                     otherwise

A condition that diverges in any episode is scored as worse than any stable
result. A non-finite suppression rate (too few valid samples to fit a decay
rate) is treated the same way. Tuning uses its own RNG seed (``TUNE_SEED``), not
the grid seed, so the tuning noise realisations are not shared with the test grid.

Search: candidate 0 is the code default. Then 80 log-uniform random candidates
drawn with ``numpy.random.default_rng(0)``. Then 20 refinement candidates drawn
log-normally around the best of the first 81, with one standard deviation equal
to a factor of 3 (sigma = ln 3 in log space), clipped to the search box and drawn
with ``default_rng(1)``. Candidates whose synthesis raises (for example a DARE
failure) are recorded with their error and skipped.

Usage::

    python scripts/objective_matched_dlqg.py
"""

from __future__ import annotations

import os

# Keep CPU use modest: the training jobs share this machine. These must be set
# before numpy is imported.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from aegis.control.batched_baselines import (  # noqa: E402
    _GRID_POINTS,
    BatchedDecentralizedLQG,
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
DEFAULT_OUTDIR = REPO / "paper" / "revision"
DEFAULT_CHECKPOINT = Path(
    REPO / "results" / "revision_checkpoints" / "credit_s005" / "ippo_blended_s0.pt"
)

# Same environment configuration as scripts/results.py.
SPEED_RATIO_RANGE = (1.0, 1.5)
EPISODE_DURATION = 2.0
GRID_EPISODES = 48

# Tuning objective.
TUNE_RATIOS = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
TUNE_EPISODES = 16
TUNE_SEED = 777000
PENALTY = 1.0

# Search space: (low, high), sampled log-uniformly.
SEARCH_SPACE = {
    "effort_weight": (1.0e2, 1.0e7),
    "rate_weight": (1.0e-1, 1.0e4),
    "process_noise": (1.0e-7, 1.0e-1),
    "measurement_noise": (1.0e-8, 1.0e-4),
}
RANDOM_CANDIDATES = 80
REFINE_CANDIDATES = 20
REFINE_FACTOR = 3.0

ROW_KEYS = {
    "dlqg_local": "LQG, fully decentralised (default)",
    "dlqg_robust": "LQG, decentralised, effort-reweighted for margin",
    "dlqg_objective": "LQG, decentralised, objective-matched",
}


def _finite_or_none(value: float) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def default_design() -> dict[str, float]:
    """Constructor defaults, read from the code rather than retyped."""
    signature = inspect.signature(BatchedDecentralizedLQG.__init__).parameters
    design = {name: float(signature[name].default) for name in SEARCH_SPACE}
    for name, value in design.items():
        low, high = SEARCH_SPACE[name]
        if not low <= value <= high:
            raise ValueError(f"default {name}={value} lies outside [{low}, {high}]")
    return design


def sample_log_uniform(rng: np.random.Generator, count: int) -> np.ndarray:
    lows = np.log10([SEARCH_SPACE[k][0] for k in SEARCH_SPACE])
    highs = np.log10([SEARCH_SPACE[k][1] for k in SEARCH_SPACE])
    unit = rng.uniform(size=(count, len(SEARCH_SPACE)))
    return 10.0 ** (lows + unit * (highs - lows))


def clip_to_box(log_values: np.ndarray) -> np.ndarray:
    lows = np.log10([SEARCH_SPACE[k][0] for k in SEARCH_SPACE])
    highs = np.log10([SEARCH_SPACE[k][1] for k in SEARCH_SPACE])
    return np.clip(log_values, lows, highs)


def vector_to_params(vector: np.ndarray) -> dict[str, float]:
    return {name: float(value) for name, value in zip(SEARCH_SPACE, vector)}


def params_to_vector(params: dict[str, float]) -> np.ndarray:
    return np.array([params[name] for name in SEARCH_SPACE], dtype=float)


def tuning_score(
    model: AeroelasticModel,
    config: EnvConfig,
    speed_range: tuple[float, float],
    params: dict[str, float],
) -> tuple[float, list[dict]]:
    controller = BatchedDecentralizedLQG(
        model, speed_range, config.control_dt, **params
    )
    conditions = [EvalCondition(speed_ratio=ratio) for ratio in TUNE_RATIOS]
    results = evaluate(
        controller, config, conditions, n_episodes=TUNE_EPISODES, seed=TUNE_SEED
    )
    per_condition, values = [], []
    for result in results:
        penalised = result.divergence_rate > 0.0 or not np.isfinite(
            result.suppression_rate
        )
        value = PENALTY if penalised else float(result.suppression_rate)
        values.append(value)
        per_condition.append(
            {
                "speed_ratio": result.condition.speed_ratio,
                "divergence_rate": float(result.divergence_rate),
                "suppression_rate": _finite_or_none(result.suppression_rate),
                "objective_value": value,
                "penalised": penalised,
            }
        )
    return float(np.mean(values)), per_condition


def grid_summary(
    rows: list[dict], conditions: list[EvalCondition], feasible: list[bool]
) -> dict:
    healthy_values, excluded = [], []
    for index, condition in enumerate(conditions):
        if condition.jam_surface >= 0:
            continue
        if rows[index]["divergence_rate"] == 0.0 and rows[index]["suppression_rate"] is not None:
            healthy_values.append(rows[index]["suppression_rate"])
        else:
            excluded.append(condition.describe())
    stabilised = sum(
        1 for index, ok in enumerate(feasible)
        if ok and rows[index]["divergence_rate"] == 0.0
    )
    return {
        "healthy_mean": float(np.mean(healthy_values)) if healthy_values else None,
        "healthy_excluded_count": len(excluded),
        "healthy_excluded_conditions": excluded,
        "stabilised": stabilised,
        "feasible_cells": int(sum(feasible)),
    }


def grid_rows(controller, config: EnvConfig, conditions: list[EvalCondition]) -> list[dict]:
    results = evaluate(controller, config, conditions, n_episodes=GRID_EPISODES)
    return [
        {
            "label": condition.describe(),
            "speed_ratio": condition.speed_ratio,
            "jam_surface": condition.jam_surface,
            "divergence_rate": float(result.divergence_rate),
            "suppression_rate": _finite_or_none(result.suppression_rate),
            "rms_deflection": float(result.rms_deflection),
        }
        for condition, result in zip(conditions, results)
    ]


def decentralised_complexity(controller: BatchedDecentralizedLQG) -> dict:
    """Per-agent storage and per-step arithmetic, read from the built arrays."""
    dimension = controller.dimension
    n_surfaces = controller.n_surfaces
    n_speeds = len(controller.speeds)
    gain = controller.gains[0][0]
    observer = controller.observer_gains[0][0]
    transition = controller.transitions[0][0]
    input_matrix = controller.inputs[0][0]
    measurement = controller.measurements[0][0]

    runtime_entries = gain.size + observer.size
    implemented_entries = runtime_entries + transition.size + input_matrix.size + measurement.size

    dense_macs = (
        gain.size            # gain @ estimate (all surface rows, as implemented)
        + measurement.size   # measurement @ estimate
        + transition.size    # transition @ estimate
        + input_matrix.size  # input @ command (all surface columns, as implemented)
        + observer.size      # observer gain @ innovation
    )
    own_channel_macs = (
        dimension            # only the agent's own gain row is used
        + measurement.size
        + transition.size
        + dimension          # only the agent's own input column is non-zero
        + observer.size
    )
    interpolation_ops = 3 * implemented_entries  # 2 multiplies + 1 add per blended entry

    return {
        "observer_state_dimension": int(dimension),
        "plant_states": int(dimension - n_surfaces),
        "actuator_states": int(n_surfaces),
        "design_speeds": int(n_speeds),
        "stored_entries_per_speed_runtime": int(runtime_entries),
        "stored_entries_per_speed_gain": int(gain.size),
        "stored_entries_per_speed_observer": int(observer.size),
        "stored_entries_per_speed_implemented": int(implemented_entries),
        "stored_entries_total_per_agent_implemented": int(implemented_entries * n_speeds),
        "macs_per_step_dense_as_implemented": int(dense_macs),
        "macs_per_step_own_channel_minimum": int(own_channel_macs),
        "interpolation_ops_per_step": int(interpolation_ops),
        "agents": int(n_surfaces),
        "parameters_shared_across_agents": False,
    }


def policy_complexity(checkpoint: Path, env_obs_dim: int) -> dict:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    n_agents = int(state["identity"].shape[0])
    obs_dim = int(state["trunk.0.weight"].shape[1]) - n_agents
    actor_keys = [k for k in state if k.startswith(("trunk.", "action_head."))]
    critic_keys = [k for k in state if k.startswith("critic.")]
    actor_params = sum(state[k].numel() for k in actor_keys)
    critic_params = sum(state[k].numel() for k in critic_keys)
    macs = 0
    for key in actor_keys:
        if key.endswith(".weight"):
            out_dim, in_dim = state[key].shape
            macs += int(out_dim) * int(in_dim)
    return {
        "checkpoint": str(checkpoint),
        "observation_dim_from_checkpoint": obs_dim,
        "observation_dim_from_environment": int(env_obs_dim),
        "observation_dims_match": obs_dim == env_obs_dim,
        "agent_identity_one_hot_dim": n_agents,
        "architecture": "shared MLP trunk (tanh) + tanh action head; no GRU or phasor encoder",
        "actor_parameters_excluding_log_std": int(actor_params),
        "log_std_parameters": int(state["log_std"].numel()),
        "actor_parameters_including_log_std": int(actor_params + state["log_std"].numel()),
        "critic_parameters_excluded": int(critic_params),
        "parameters_shared_across_agents": True,
        "parameters_stored_once_for_all_agents": int(actor_params + state["log_std"].numel()),
        "macs_per_agent_per_step": int(macs),
        "recurrent_state_per_agent": 0,
    }


def _sci(value: float) -> str:
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / 10**exponent
    return f"${mantissa:.2f}\\times10^{{{exponent}}}$"


def _cell(divergence: float, suppression: float | None) -> str:
    if divergence > 0.0:
        return f"D{divergence * 100:.0f}\\%"
    if suppression is None:
        return "--"
    return f"{suppression:.2f}"


def write_objective_table(path: Path, entries: dict[str, dict], conditions, tuned: dict) -> None:
    healthy_index = [i for i, c in enumerate(conditions) if c.jam_surface < 0]
    headers = " & ".join(
        f"$U={conditions[i].speed_ratio:.2f}U_f$" for i in healthy_index
    )
    lines = [
        "% Footnote-ready: Objective-matched design tuned on healthy energy decay at "
        f"$U/U_f\\in[1.0,1.5]$ (6 speeds, {TUNE_EPISODES} episodes each, seed {TUNE_SEED}); "
        "divergent tuning conditions scored $+1.0$\\,s$^{-1}$. Tuned weights: "
        f"effort {_sci(tuned['effort_weight'])}, rate {_sci(tuned['rate_weight'])}, "
        f"process noise {_sci(tuned['process_noise'])}, measurement noise "
        f"{_sci(tuned['measurement_noise'])}.",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        "Controller & " + headers + r" & Healthy mean & Stabilised \\",
        r"\midrule",
    ]
    for key, label in ROW_KEYS.items():
        entry = entries[key]
        cells = [
            _cell(entry["rows"][i]["divergence_rate"], entry["rows"][i]["suppression_rate"])
            for i in healthy_index
        ]
        summary = entry["summary"]
        mean = "--" if summary["healthy_mean"] is None else f"{summary['healthy_mean']:.2f}"
        if summary["healthy_excluded_count"]:
            mean += f" ({summary['healthy_excluded_count']} excl.)"
        lines.append(
            f"{label} & " + " & ".join(cells)
            + f" & {mean} & {summary['stabilised']}/{summary['feasible_cells']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_complexity_table(path: Path, dlqg: dict, policy: dict) -> None:
    rows = [
        ("Observer state dimension", f"{dlqg['observer_state_dimension']}", "0 (no recurrent state)"),
        ("Design speeds (gain-scheduling grid)", f"{dlqg['design_speeds']}", "--"),
        (
            "Stored gain + observer entries per design speed",
            f"{dlqg['stored_entries_per_speed_runtime']}",
            "--",
        ),
        (
            "Stored entries per design speed, as implemented",
            f"{dlqg['stored_entries_per_speed_implemented']}",
            "--",
        ),
        (
            "Stored parameters, per agent",
            f"{dlqg['stored_entries_total_per_agent_implemented']}",
            f"{policy['parameters_stored_once_for_all_agents']} (shared by all agents)",
        ),
        (
            "Multiply-accumulates per step, per agent",
            f"{dlqg['macs_per_step_dense_as_implemented']} "
            f"({dlqg['macs_per_step_own_channel_minimum']} own-channel minimum)",
            f"{policy['macs_per_agent_per_step']}",
        ),
        (
            "Interpolation ops per step (speed blending), per agent",
            f"{dlqg['interpolation_ops_per_step']}",
            "--",
        ),
    ]
    lines = [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Quantity & Decentralised LQG (per agent) & Feedforward policy (per agent) \\",
        r"\midrule",
    ]
    for label, left, right in rows:
        lines.append(f"{label} & {left} & {right} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = _parse_args()
    started = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    config = EnvConfig(episode_duration=EPISODE_DURATION, speed_ratio_range=SPEED_RATIO_RANGE)
    model = AeroelasticModel(GOLAND_WING)
    flutter = model.flutter_point().airspeed
    speed_range = (flutter * SPEED_RATIO_RANGE[0], flutter * SPEED_RATIO_RANGE[1])
    stored = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    print(f"flutter speed {flutter:.4f} m/s (results.json {stored['flutter_speed']:.4f})")

    defaults = default_design()
    print(f"code defaults: {defaults}")
    print(f"tuning on healthy speed ratios {TUNE_RATIOS}, {TUNE_EPISODES} episodes, "
          f"seed {TUNE_SEED}, penalty {PENALTY}\n")

    candidates: list[dict] = []
    total = 1 + RANDOM_CANDIDATES + REFINE_CANDIDATES

    def run(stage: str, params: dict[str, float]) -> dict:
        index = len(candidates)
        began = time.time()
        record = {"index": index, "stage": stage, "params": params}
        try:
            score, per_condition = tuning_score(model, config, speed_range, params)
        except Exception as error:  # DARE or other synthesis failure
            record.update(status="failed", score=None, per_condition=None,
                          error=f"{type(error).__name__}: {error}")
            print(f"[{index:3d}/{total - 1}] {stage:9s} FAILED ({record['error']})", flush=True)
        else:
            record.update(status="ok", score=score, per_condition=per_condition, error=None)
            print(
                f"[{index:3d}/{total - 1}] {stage:9s} score={score:+.4f} "
                f"effort={params['effort_weight']:.3e} rate={params['rate_weight']:.3e} "
                f"proc={params['process_noise']:.3e} meas={params['measurement_noise']:.3e} "
                f"({time.time() - began:.1f}s)",
                flush=True,
            )
        record["seconds"] = time.time() - began
        candidates.append(record)
        return record

    print("== stage 0: default design ==")
    run("default", dict(defaults))

    print("== stage 1: seeded random search (default_rng(0)) ==")
    random_draws = sample_log_uniform(np.random.default_rng(0), RANDOM_CANDIDATES)
    for vector in random_draws:
        run("random", vector_to_params(vector))

    valid = [c for c in candidates if c["status"] == "ok"]
    centre = min(valid, key=lambda c: c["score"])
    print(f"\nbest after stage 1: candidate {centre['index']} score={centre['score']:+.4f}")

    print("== stage 2: log-normal refinement (default_rng(1), factor-3 spread) ==")
    refine_rng = np.random.default_rng(1)
    centre_log = np.log10(params_to_vector(centre["params"]))
    for _ in range(REFINE_CANDIDATES):
        draw = centre_log + refine_rng.normal(0.0, np.log(REFINE_FACTOR), size=centre_log.size) / np.log(10.0)
        run("refine", vector_to_params(10.0 ** clip_to_box(draw)))

    valid = [c for c in candidates if c["status"] == "ok"]
    best = min(valid, key=lambda c: c["score"])
    default_record = candidates[0]
    failed = [c for c in candidates if c["status"] != "ok"]
    print(f"\nsearch done: {len(valid)} scored, {len(failed)} failed")
    print(f"best candidate {best['index']} ({best['stage']}): score {best['score']:+.4f} "
          f"vs default {default_record['score']:+.4f}")
    print(f"best params: {best['params']}")

    best_params = best["params"]
    print("\n== evaluation on the standard grid (48 episodes, results.py settings) ==")
    conditions = standard_conditions()
    stored_conditions = stored["conditions"]
    for condition, meta in zip(conditions, stored_conditions):
        if condition.describe() != meta["label"]:
            raise RuntimeError(f"grid order mismatch: {condition.describe()} vs {meta['label']}")
    feasible = [bool(meta["feasible"]) for meta in stored_conditions]
    print(f"feasible cells (from results.json, oracle-defined): {sum(feasible)}/{len(feasible)}")

    default_controller = BatchedDecentralizedLQG(model, speed_range, config.control_dt)
    print("evaluating dlqg_local (default, re-run)...", flush=True)
    default_rows = grid_rows(default_controller, config, conditions)

    objective_controller = BatchedDecentralizedLQG(
        model, speed_range, config.control_dt, **best_params
    )
    print("evaluating dlqg_objective...", flush=True)
    objective_rows = grid_rows(objective_controller, config, conditions)

    stored_local = next(c for c in stored["controllers"] if c["key"] == "dlqg_local")
    stored_robust = next(c for c in stored["controllers"] if c["key"] == "dlqg_robust")
    stored_rows = {
        "dlqg_local": [
            {
                "label": meta["label"],
                "divergence_rate": stored_local["divergence"][i],
                "suppression_rate": stored_local["suppression"][i],
                "rms_deflection": stored_local["rms_deflection"][i],
            }
            for i, meta in enumerate(stored_conditions)
        ],
        "dlqg_robust": [
            {
                "label": meta["label"],
                "divergence_rate": stored_robust["divergence"][i],
                "suppression_rate": stored_robust["suppression"][i],
                "rms_deflection": stored_robust["rms_deflection"][i],
            }
            for i, meta in enumerate(stored_conditions)
        ],
    }

    reproduction = []
    for index, (new, old) in enumerate(zip(default_rows, stored_rows["dlqg_local"])):
        diff = None
        if new["suppression_rate"] is not None and old["suppression_rate"] is not None:
            diff = abs(new["suppression_rate"] - old["suppression_rate"])
        reproduction.append(
            {
                "label": new["label"],
                "divergence_match": new["divergence_rate"] == old["divergence_rate"],
                "abs_suppression_difference": diff,
                "rerun_suppression": new["suppression_rate"],
                "stored_suppression": old["suppression_rate"],
            }
        )
    finite_diffs = [r["abs_suppression_difference"] for r in reproduction
                    if r["abs_suppression_difference"] is not None]
    max_diff = max(finite_diffs) if finite_diffs else None
    matches = all(r["divergence_match"] for r in reproduction) and (
        max_diff is not None and max_diff < 1e-6
    )
    print(f"\ndefault re-run vs results.json dlqg_local: "
          f"{'MATCH' if matches else 'DIFFERS'} (max |Δ decay| = {max_diff})")

    entries = {
        "dlqg_local": {
            "rows": default_rows,
            "summary": grid_summary(default_rows, conditions, feasible),
            "source": "re-run in this script (results.json shown for comparison)",
        },
        "dlqg_robust": {
            "rows": stored_rows["dlqg_robust"],
            "summary": grid_summary(stored_rows["dlqg_robust"], conditions, feasible),
            "source": "paper/results.json",
        },
        "dlqg_objective": {
            "rows": objective_rows,
            "summary": grid_summary(objective_rows, conditions, feasible),
            "source": "re-run in this script with the tuned design",
        },
    }
    for key in ROW_KEYS:
        summary = entries[key]["summary"]
        print(f"{key:15s} healthy mean {summary['healthy_mean']} "
              f"(excluded {summary['healthy_excluded_count']}), "
              f"stabilised {summary['stabilised']}/{summary['feasible_cells']}")
        for row in entries[key]["rows"]:
            print(f"    {row['label']:24s} decay={row['suppression_rate']} "
                  f"div={row['divergence_rate']:.3f}")

    print("\n== complexity ==")
    dlqg_complexity = decentralised_complexity(default_controller)
    env = BatchedFlutterEnv(config, n_envs=1, seed=0, auto_reset=False)
    observation = env.reset_to(
        np.full(1, env.flutter_speed), np.zeros(1),
        jam_surface=np.full(1, -1), jam_angle=np.zeros(1), gust_seed=0,
    )
    env_obs_dim = int(observation.shape[-1])
    policy_complexity_record = policy_complexity(args.checkpoint, env_obs_dim)
    print(json.dumps({"decentralised_lqg": dlqg_complexity,
                      "policy": policy_complexity_record}, indent=2))
    if not policy_complexity_record["observation_dims_match"]:
        print("WARNING: checkpoint observation dimension does not match the environment")

    tuned = {**best_params}
    payload = {
        "description": (
            "Decentralised LQG whose four design weights are tuned to the RL objective "
            "(mean healthy energy decay over the training speed range), then evaluated "
            "on the standard grid."
        ),
        "objective": {
            "definition": "mean over tuning conditions of suppression_rate (lower is better)",
            "tuning_speed_ratios": list(TUNE_RATIOS),
            "tuning_episodes": TUNE_EPISODES,
            "tuning_seed": TUNE_SEED,
            "penalty_for_divergent_or_nonfinite_condition": PENALTY,
            "tuning_conditions": "healthy only (no jam); grid is not used for tuning",
        },
        "search": {
            "space_log_uniform": SEARCH_SPACE,
            "code_defaults": defaults,
            "default_in_space": True,
            "random_candidates": RANDOM_CANDIDATES,
            "random_seed": 0,
            "refine_candidates": REFINE_CANDIDATES,
            "refine_seed": 1,
            "refine_spread_factor": REFINE_FACTOR,
            "refine_centre_candidate": centre["index"],
            "candidates": candidates,
            "failed_candidates": len(failed),
        },
        "best": {
            "candidate_index": best["index"],
            "stage": best["stage"],
            "params": best_params,
            "tuning_score": best["score"],
        },
        "default_tuning_score": default_record["score"],
        "tuning_score_improvement": default_record["score"] - best["score"],
        "grid": {
            "episodes": GRID_EPISODES,
            "conditions": [
                {"label": c.describe(), "speed_ratio": c.speed_ratio,
                 "jam_surface": c.jam_surface, "feasible": feasible[i]}
                for i, c in enumerate(conditions)
            ],
            "feasibility_source": "paper/results.json (oracle-defined)",
            "controllers": entries,
        },
        "reproduction_check": {
            "rerun_dlqg_local_matches_results_json": bool(matches),
            "max_abs_suppression_difference": max_diff,
            "per_condition": reproduction,
            "note": (
                "Uncommitted edits exist in aegis/envs/batched.py, aegis/envs/flutter_marl.py "
                "and aegis/physics/aeroelastic.py; a difference here can come from those."
            ),
        },
        "complexity": {
            "decentralised_lqg_per_agent": dlqg_complexity,
            "policy_per_agent": policy_complexity_record,
        },
        "runtime_seconds": time.time() - started,
    }

    json_path = outdir / "objective_matched_dlqg.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_objective_table(outdir / "tab_objective_dlqg.tex", entries, conditions, tuned)
    write_complexity_table(outdir / "tab_complexity.tex", dlqg_complexity, policy_complexity_record)
    print(f"\nwrote {json_path}")
    print(f"wrote {outdir / 'tab_objective_dlqg.tex'}")
    print(f"wrote {outdir / 'tab_complexity.tex'}")
    print(f"runtime {time.time() - started:.1f}s")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    return parser.parse_args()


if __name__ == "__main__":
    main()
