"""Robustness of trained and classical flutter controllers, without retraining.

Revision study answering reviewer requests for robustness to sensor noise,
actuator uncertainty, off-design operation and disturbance rejection. Every
trained policy and every classical baseline is evaluated exactly as it was built.
Only the plant or the sensing is perturbed, and each perturbation is applied
alone from nominal.

Parametric settings (healthy surfaces, scored with ``aegis.learning.evaluate``):

* ``sensor_noise_std`` in {0.05, 0.1, 0.2, 0.4} (normalised observation units,
  on the five measured local channels); 0.0 is the nominal setting.
* ``plant_authority_mismatch`` in {0.5, 0.75, 1.25, 1.5} (true plant only).
* ``actuator_tau_scale`` in {2, 4}; ``actuator_rate_scale`` in {0.5, 0.25}.
* Off-design speed ratios 1.55 and 1.60, outside the 1.0--1.5 training range.
  These settings evaluate their own speed ratio; all others evaluate 1.05, 1.25
  and 1.45 with ``n_episodes`` matched episodes per condition.

Disturbance rejection uses Dryden vertical turbulence. ``DrydenTurbulence``
takes its intensity in m/s, so the three levels are sigma_w = 0.5 (light),
1.0 (moderate) and 2.0 m/s (severe), at speed ratios 1.05 and 1.25. Each episode
starts from a 2 mm tip plunge, with the sign alternating as in ``evaluate``. The
gust realisation is set by a fixed ``gust_seed`` per (intensity, speed) cell, so
every controller sees the same turbulence. The ratio reported is closed-loop
RMS tip plunge over t in [0.5, 2] s divided by open-loop RMS (zero command, no
base controller) on the same realisations. Closed-loop RMS values use the episodes
the controller kept bounded. The ratio uses episodes bounded in both runs, and is
undefined when the uncontrolled wing diverges (above 1.0 Uf, typically); the
table then reports the open-loop divergence and the closed-loop RMS in mm.

Controllers:

* Classical (deterministic, one value each): ``local_fb``, ``lqg_local``,
  ``dlqg_local``. They are designed on the NOMINAL model over (1.0, 1.5) Uf, as
  in ``scripts/results.py``, so every perturbation is genuine model mismatch.
* Learned: rebuilt from each run JSON with the training ``reward_mode``,
  ``comm_mode``, ``base_controller`` and ``residual_authority``, evaluated on the
  same ``EnvConfig`` the training script uses for its own evaluation.

Usage::

    python scripts/robustness_revision.py --root <runs_revision dir> \\
        --out paper/revision/robustness.json [--seeds N] [--episodes 16]

Classical rows are deterministic, so they can be added without re-running the
learned policies::

    python scripts/robustness_revision.py --only-classical structured_robust,structured_scheduled \\
        --out paper/revision/robustness.json [--episodes 16]

This evaluates only the named controllers with the stored episode count, and merges
their rows into the existing ``--out`` JSON. It regenerates the two tables and leaves
the figure alone. Episodes and perturbation settings must match the stored file.

Writes the JSON, ``tab_robustness.tex`` and ``tab_disturbance.tex`` next to
``--out``, and the figure to ``--figure`` (default ``paper/figures/fig_robustness.pdf``).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from aegis.control.batched_baselines import (
    BatchedDecentralizedLQG,
    BatchedLocalFeedback,
    BatchedLQG,
)
from aegis.envs.batched import BatchedFlutterEnv
from aegis.envs.flutter_marl import EnvConfig
from aegis.learning.evaluate import EvalCondition, LearnedController, evaluate
from aegis.learning.networks import MultiAgentPolicy, PolicySpec
from aegis.physics.aeroelastic import AeroelasticModel
from aegis.physics.wing import GOLAND_WING
from aegis.viz.paper import CONTROLLER_COLORS, INK, INK_MUTED, use_paper_style

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
# Imported here, before _cache_base_laws() rebinds BatchedDecentralizedLQG: the
# structured controller subclasses the original class.
import structured_classical as sc  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "paper" / "revision" / "robustness.json"
DEFAULT_FIGURE = REPO_ROOT / "paper" / "figures" / "fig_robustness.pdf"

TRAINING_SPEED_RATIOS = (1.0, 1.5)
EPISODE_DURATION = 2.0
DEFAULT_EPISODES = 16
HEALTHY_RATIOS = (1.05, 1.25, 1.45)

SENSOR_NOISE = (0.05, 0.1, 0.2, 0.4)
AUTHORITY_MISMATCH = (0.5, 0.75, 1.25, 1.5)
TAU_SCALES = (2.0, 4.0)
RATE_SCALES = (0.5, 0.25)
OFF_DESIGN_RATIOS = (1.55, 1.60)

#: Disturbance levels, sigma_w in m/s (DrydenTurbulence.intensity).
GUST_INTENSITIES = {"light": 0.5, "moderate": 1.0, "severe": 2.0}
GUST_RATIOS = (1.05, 1.25)
GUST_TIP_PLUNGE = 0.002  # m
RESPONSE_WINDOW = (0.5, 2.0)  # s

#: Learned variants to evaluate: (run group directory, variant names).
LEARNED_SELECTION = (
    ("credit_s005", ("ippo_shared", "vdn_shared", "mappo_shared", "shaped_shared",
                     "ippo_physics", "ippo_blended")),
    ("arch_s005", ("comm_raw",)),
    ("sweep_residual_s005", ("residual_only",)),
)
#: Structured robust decentralised controllers: design A (fixed) and B (scheduled),
#: built by scripts/structured_classical.py from paper/revision/structured_classical.json.
STRUCTURED_RESULTS = REPO_ROOT / "paper" / "revision" / "structured_classical.json"
OBJECTIVE_RESULTS = REPO_ROOT / "paper" / "revision" / "objective_matched_dlqg.json"
CLASSICAL_KEYS = ("local_fb", "lqg_local", "dlqg_local", "dlqg_objective",
                  "structured_robust", "structured_scheduled")

LABELS = {
    "local_fb": "Local rate feedback",
    "lqg_local": "LQG, centralised",
    "dlqg_local": "LQG, decentralised",
    "dlqg_objective": "LQG, decentralised, objective-matched",
    "structured_robust": "Structured robust decentralised, fixed (A)",
    "structured_scheduled": "Structured robust decentralised, scheduled (B)",
    "ippo_shared": "IPPO, shared reward",
    "vdn_shared": "VDN, shared reward",
    "mappo_shared": "MAPPO, shared reward",
    "shaped_shared": "Shaped shared, no credit",
    "ippo_physics": "Physics credit",
    "ippo_blended": "Blended credit",
    "comm_raw": "Raw neighbour comms",
    "residual_only": "Residual on decentralised LQG",
}

# Figure rows: the credit ablation, then the communication and residual variants.
FIGURE_ROWS = (
    ("Credit ablation", ("ippo_shared", "vdn_shared", "mappo_shared",
                         "shaped_shared", "ippo_physics", "ippo_blended")),
    ("Communication and residual", ("comm_raw", "residual_only")),
)
#: Classical references, drawn in every row so each panel has the same baselines.
NOISE_CURVE = (("nominal", 0.0), ("noise_0.05", 0.05), ("noise_0.1", 0.1),
               ("noise_0.2", 0.2), ("noise_0.4", 0.4))
AUTHORITY_CURVE = (("authority_0.5", 0.5), ("authority_0.75", 0.75),
                   ("nominal", 1.0), ("authority_1.25", 1.25), ("authority_1.5", 1.5))

#: Observation-space centralised-critic width used by the training script.
CENTRAL_STATE_DIM = 12


# ---------------------------------------------------------------- settings
@dataclass(frozen=True)
class Setting:
    name: str
    group: str
    overrides: dict
    speed_ratios: tuple[float, ...]


def perturbation_settings() -> list[Setting]:
    settings = [Setting("nominal", "nominal", {}, HEALTHY_RATIOS)]
    for value in SENSOR_NOISE:
        settings.append(Setting(f"noise_{value:g}", "noise",
                                {"sensor_noise_std": value}, HEALTHY_RATIOS))
    for value in AUTHORITY_MISMATCH:
        settings.append(Setting(f"authority_{value:g}", "authority",
                                {"plant_authority_mismatch": value}, HEALTHY_RATIOS))
    for value in TAU_SCALES:
        settings.append(Setting(f"tau_{value:g}", "tau",
                                {"actuator_tau_scale": value}, HEALTHY_RATIOS))
    for value in RATE_SCALES:
        settings.append(Setting(f"rate_{value:g}", "rate",
                                {"actuator_rate_scale": value}, HEALTHY_RATIOS))
    for ratio in OFF_DESIGN_RATIOS:
        settings.append(Setting(f"offdesign_{ratio:.2f}", "offdesign", {}, (ratio,)))
    return settings


# -------------------------------------------------------------- controllers
@dataclass
class Subject:
    """One controller under test, with the EnvConfig it was trained or designed for."""

    key: str
    label: str
    kind: str  # "classical" or "learned"
    group: str | None
    seed: int | None
    controller: object
    base_config: EnvConfig


class ZeroCommand:
    """Open-loop reference: commands nothing."""

    name = "open_loop"

    def reset(self, n_envs: int) -> None:
        return None

    def __call__(self, env, observation: np.ndarray) -> np.ndarray:
        return np.zeros((env.n_envs, env.n_agents))


def _cache_base_laws() -> None:
    """Build each decentralised-LQG base law once per process.

    ``BatchedFlutterEnv`` builds its base law in every instance, and ``evaluate``
    creates one environment per condition. That construction takes about a minute,
    which would dominate the residual controller's runtime. The base law depends
    only on the nominal wing, the speed range and the control interval, none of
    which the perturbations change, and every environment reset zeroes its
    estimator state. Sharing one instance between sequential environments is
    therefore exact: the equivalence was checked against fresh builds on
    identical episodes during development.
    """
    from aegis.control import batched_baselines

    original = batched_baselines.BatchedDecentralizedLQG
    if getattr(original, "robustness_cached", False):
        return
    cache: dict[tuple, object] = {}

    def cached(model, speed_range, control_dt, *args, **kwargs):
        key = (id(model.wing), tuple(float(s) for s in speed_range), float(control_dt),
               args, tuple(sorted(kwargs.items())))
        if key not in cache:
            cache[key] = original(model, speed_range, control_dt, *args, **kwargs)
        return cache[key]

    cached.robustness_cached = True
    batched_baselines.BatchedDecentralizedLQG = cached


def discover_seeds(root: Path, group: str, variant: str) -> list[int]:
    """Seeds whose JSON and checkpoint are both present. Partial pairs are reported."""
    folder = root / group
    if not folder.is_dir():
        return []
    pattern = re.compile(rf"^{re.escape(variant)}_s(\d+)\.json$")
    seeds = []
    for path in sorted(folder.iterdir()):
        match = pattern.match(path.name)
        if not match:
            continue
        seed = int(match.group(1))
        if path.with_suffix(".pt").exists():
            seeds.append(seed)
        else:
            print(f"  skipping {group}/{path.name}: checkpoint not written yet")
    return sorted(seeds)


def load_learned(root: Path, group: str, variant: str, seed: int) -> Subject:
    """Rebuild a trained policy and the EnvConfig it was trained with."""
    folder = root / group
    payload = json.loads((folder / f"{variant}_s{seed}.json").read_text(encoding="utf-8"))
    spec_variant = payload["variant"]
    if spec_variant["name"] != variant:
        raise ValueError(f"{group}/{variant}_s{seed}.json holds variant "
                         f"{spec_variant['name']!r}")

    config = EnvConfig(
        reward_mode=spec_variant["reward_mode"],
        comm_mode=spec_variant["comm_mode"],
        base_controller=spec_variant.get("base_controller", "none"),
        residual_authority=float(spec_variant.get("residual_authority", 1.0)),
        speed_ratio_range=TRAINING_SPEED_RATIOS,
        episode_duration=EPISODE_DURATION,
    )
    probe = BatchedFlutterEnv(config, n_envs=1, seed=0)
    spec = PolicySpec(
        obs_dim=probe.obs_dim,
        n_agents=probe.n_agents,
        use_phasor_consensus=spec_variant["use_phasor_consensus"],
        use_phase_locked_head=spec_variant["use_phase_locked_head"],
        consensus_rounds=spec_variant.get("consensus_rounds", 2),
        use_health_channel=spec_variant.get("use_health_channel", False),
        central_state_dim=CENTRAL_STATE_DIM if spec_variant["central_critic"] else None,
    )
    policy = MultiAgentPolicy(spec)
    state = torch.load(folder / f"{variant}_s{seed}.pt", map_location="cpu",
                       weights_only=True)
    policy.load_state_dict(state)  # strict: a mismatched architecture fails here
    policy.eval()
    controller = LearnedController(policy, torch.device("cpu"))
    return Subject(variant, LABELS[variant], "learned", group, seed, controller, config)


def _objective_matched_dlqg(model, speed_range, control_dt):
    # Objective-matched decentralised LQG: the four design weights tuned to the
    # RL objective by scripts/objective_matched_dlqg.py (stored in its JSON).
    if not OBJECTIVE_RESULTS.exists():
        return None
    params = json.loads(OBJECTIVE_RESULTS.read_text())["best"]["params"]
    return BatchedDecentralizedLQG(model, speed_range, control_dt, **params)


def _structured_controllers(model: AeroelasticModel, control_dt: float) -> dict:
    """Design A and B exactly as scripts/structured_classical.py builds them.

    The builders are imported, not copied. The parameters come from the committed
    JSON: design A is ``design_a.best_theta`` at ``design_a.search.chosen_design_ratio``,
    design B is each grid point's ``run.theta`` on ``design_b.grid_ratios``.
    """
    stored = json.loads(STRUCTURED_RESULTS.read_text(encoding="utf-8"))
    if abs(float(stored["control_dt"]) - control_dt) > 1e-12:
        raise ValueError("structured_classical.json was built with a different control_dt")
    cache = sc.PlantCache(model, control_dt)

    design_a = stored["design_a"]
    fixed = sc.build_fixed_controller(
        model, cache, float(design_a["search"]["chosen_design_ratio"]),
        np.asarray(design_a["best_theta"], dtype=float))

    grid = np.asarray(stored["design_b"]["grid_ratios"], dtype=float)
    thetas = [np.asarray(point["run"]["theta"], dtype=float)
              for point in stored["design_b"]["points"]]
    scheduled = sc.scheduled_controller(model, cache, grid, thetas)
    return {"structured_robust": fixed, "structured_scheduled": scheduled}


def classical_subjects(model: AeroelasticModel, speed_range, control_dt: float,
                       only: list[str] | None = None) -> list[Subject]:
    """Classical controllers, all of them or the named ``only`` subset.

    Construction is lazy, so a subset does not pay for the others (the decentralised
    LQG builds take about a minute each).
    """
    base = EnvConfig(episode_duration=EPISODE_DURATION,
                     speed_ratio_range=TRAINING_SPEED_RATIOS)
    wanted = CLASSICAL_KEYS if only is None else tuple(only)
    structured = None
    subjects = []
    for key in CLASSICAL_KEYS:
        if key not in wanted:
            continue
        if key in ("structured_robust", "structured_scheduled"):
            if structured is None:
                structured = _structured_controllers(model, control_dt)
            controller = structured[key]
        elif key == "local_fb":
            controller = BatchedLocalFeedback()
        elif key == "lqg_local":
            controller = BatchedLQG(model, speed_range, control_dt)
        elif key == "dlqg_local":
            controller = BatchedDecentralizedLQG(model, speed_range, control_dt)
        else:  # dlqg_objective
            controller = _objective_matched_dlqg(model, speed_range, control_dt)
            if controller is None:
                continue
        subjects.append(Subject(key, LABELS[key], "classical", None, None, controller, base))
    return subjects


# ------------------------------------------------------------ evaluation
def _nan_to_none(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _nan_to_none(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_nan_to_none(v) for v in value]
    return value


def run_setting(subject: Subject, setting: Setting, episodes: int) -> dict:
    """Score one controller on one perturbation setting."""
    config = replace(subject.base_config, **setting.overrides)
    conditions = [EvalCondition(speed_ratio=r) for r in setting.speed_ratios]
    started = time.perf_counter()
    results = evaluate(subject.controller, config, conditions, n_episodes=episodes)
    elapsed = time.perf_counter() - started

    cells = [
        {
            "speed_ratio": r.condition.speed_ratio,
            "divergence_rate": r.divergence_rate,
            "suppression_rate": r.suppression_rate,
            "peak_tip_plunge": r.peak_tip_plunge,
            "rms_deflection": r.rms_deflection,
        }
        for r in results
    ]
    # Inclusive convention (as in revision_stats.py): a diverged condition
    # keeps its measured, positive growth rate instead of being dropped.
    healthy = [c["suppression_rate"] for c in cells
               if math.isfinite(c["suppression_rate"])]
    return {
        "conditions": cells,
        # Mean decay over all conditions (negative is better).
        "healthy_decay": float(np.mean(healthy)) if healthy else None,
        "n_diverged": int(sum(c["divergence_rate"] > 0.0 for c in cells)),
        "n_conditions": len(cells),
        "max_divergence_rate": float(max(c["divergence_rate"] for c in cells)),
        "seconds": elapsed,
    }


def rollout_disturbance(controller, base_config: EnvConfig, speed_ratio: float,
                        intensity: float, flutter_speed: float, episodes: int,
                        gust_seed: int) -> dict:
    """Closed-loop response to Dryden turbulence on a fixed set of gust realisations."""
    config = replace(base_config, turbulence_intensity=intensity)
    env = BatchedFlutterEnv(config, n_envs=episodes, seed=gust_seed, auto_reset=False)
    speeds = np.full(episodes, flutter_speed * speed_ratio)
    signs = np.where(np.arange(episodes) % 2 == 0, 1.0, -1.0)
    observation = env.reset_to(speeds, signs * GUST_TIP_PLUNGE, gust_seed=gust_seed)
    controller.reset(episodes)

    n_steps = round(config.episode_duration / config.control_dt)
    tips = np.zeros((n_steps, episodes))
    deflections = np.zeros((n_steps, episodes, env.n_agents))
    diverged = np.zeros(episodes, dtype=bool)
    tip_row = env.model.tip_rows()[0]
    for step in range(n_steps):
        action = controller(env, observation)
        observation, _, _, info = env.step(action)
        tips[step] = env.plant_state[:, : env.n_modes] @ tip_row
        deflections[step] = env.deflection
        diverged |= info["diverged"]

    time_axis = (np.arange(n_steps) + 1) * config.control_dt
    window = (time_axis >= RESPONSE_WINDOW[0] - 1e-9) & (time_axis <= RESPONSE_WINDOW[1] + 1e-9)
    tip_rms = np.sqrt(np.mean(tips[window] ** 2, axis=0))
    deflection_rms = np.sqrt(np.mean(deflections[window] ** 2, axis=(0, 2)))
    return {"tip_rms": tip_rms, "deflection_rms": deflection_rms, "diverged": diverged}


def open_loop_references(flutter_speed: float, episodes: int) -> dict:
    """Zero-command RMS per (intensity, speed) cell, shared by every controller."""
    base = EnvConfig(episode_duration=EPISODE_DURATION,
                     speed_ratio_range=TRAINING_SPEED_RATIOS)
    references = {}
    for index, (name, intensity) in enumerate(GUST_INTENSITIES.items()):
        for jndex, ratio in enumerate(GUST_RATIOS):
            references[(name, ratio)] = rollout_disturbance(
                ZeroCommand(), base, ratio, intensity, flutter_speed, episodes,
                gust_seed=_gust_seed(index, jndex),
            )
    return references


def _gust_seed(intensity_index: int, ratio_index: int) -> int:
    return 1000 + 10 * intensity_index + ratio_index


def run_disturbance(subject: Subject, references: dict, flutter_speed: float,
                    episodes: int) -> dict:
    cells = {}
    for index, (name, intensity) in enumerate(GUST_INTENSITIES.items()):
        for jndex, ratio in enumerate(GUST_RATIOS):
            closed = rollout_disturbance(subject.controller, subject.base_config, ratio,
                                         intensity, flutter_speed, episodes,
                                         gust_seed=_gust_seed(index, jndex))
            open_loop = references[(name, ratio)]
            # Closed-loop statistics use the episodes this controller kept bounded.
            # The ratio also needs the open-loop run bounded on the same gust, and
            # above 1.0 Uf the uncontrolled wing usually is not, so the ratio is
            # then undefined and the cell reports the open-loop divergence instead.
            closed_ok = ~closed["diverged"]
            both_ok = closed_ok & ~open_loop["diverged"]
            key = f"{name}@{ratio:.2f}"
            closed_tip = (float(np.mean(closed["tip_rms"][closed_ok]))
                          if closed_ok.any() else None)
            defl = (float(np.mean(closed["deflection_rms"][closed_ok]))
                    if closed_ok.any() else None)
            if both_ok.any():
                open_tip = float(np.mean(open_loop["tip_rms"][both_ok]))
                ratio_value = float(np.mean(closed["tip_rms"][both_ok])) / open_tip
            else:
                open_tip = ratio_value = None
            cells[key] = {
                "sigma_w": intensity,
                "speed_ratio": ratio,
                "rms_tip_closed": closed_tip,
                "rms_tip_open": open_tip,
                "rejection_ratio": ratio_value,
                "rms_deflection": defl,
                "divergence_rate": float(closed["diverged"].mean()),
                "open_loop_divergence_rate": float(open_loop["diverged"].mean()),
                "episodes_used": int(both_ok.sum()),
            }
    return cells


# ------------------------------------------------------------ aggregation
def _stats(values) -> dict:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return {"mean": None, "sd": None, "n": 0}
    sd = float(np.std(finite, ddof=1)) if len(finite) > 1 else None
    return {"mean": float(np.mean(finite)), "sd": sd, "n": len(finite)}


def summarise_settings(runs: list[dict], setting_names: list[str]) -> dict:
    """Mean and SD across seeds for each setting, plus divergence counts."""
    summary = {}
    for name in setting_names:
        per_seed = [run["settings"][name] for run in runs]
        summary[name] = {
            "healthy_decay": _stats([s["healthy_decay"] for s in per_seed]),
            "n_diverged_mean": float(np.mean([s["n_diverged"] for s in per_seed])),
            "n_conditions": per_seed[0]["n_conditions"],
            "max_divergence_rate": float(max(s["max_divergence_rate"] for s in per_seed)),
        }
    return summary


def summarise_disturbance(runs: list[dict]) -> dict:
    summary = {}
    for key in runs[0]["disturbance"]:
        cells = [run["disturbance"][key] for run in runs]
        summary[key] = {
            "rejection_ratio": _stats([c["rejection_ratio"] for c in cells]),
            "rms_tip_closed": _stats([c["rms_tip_closed"] for c in cells]),
            "rms_deflection": _stats([c["rms_deflection"] for c in cells]),
            "divergence_rate_mean": float(np.mean([c["divergence_rate"] for c in cells])),
            "open_loop_divergence_rate": float(np.mean(
                [c["open_loop_divergence_rate"] for c in cells])),
        }
    return summary


# ------------------------------------------------------------------ tables
def _fmt_count(value: float) -> str:
    return f"{value:.0f}" if abs(value - round(value)) < 1e-9 else f"{value:.1f}"


def _decay_cell(stats: dict | None) -> str:
    if stats is None or stats["healthy_decay"]["mean"] is None:
        return "--"
    n_div = stats["n_diverged_mean"]
    if n_div > 1e-9:
        return f"D({_fmt_count(n_div)})"
    decay = stats["healthy_decay"]
    if decay["sd"] is None:
        return f"{decay['mean']:.2f}"
    return f"{decay['mean']:.2f} $\\pm$ {decay['sd']:.2f}"


def _ordered_keys(controllers: dict) -> list[str]:
    learned = [k for k in controllers if controllers[k]["kind"] == "learned"]
    order = {v: i for i, v in enumerate(
        v for _, group in LEARNED_SELECTION for v in group)}
    learned.sort(key=lambda k: order.get(k, len(order)))
    return [k for k in CLASSICAL_KEYS if k in controllers] + learned


def write_robustness_table(path: Path, controllers: dict) -> None:
    columns = [
        ("nominal", "nominal"),
        ("noise_0.1", r"noise 0.1"),
        ("noise_0.4", r"noise 0.4"),
        ("authority_0.5", r"authority 0.5"),
        ("authority_1.5", r"authority 1.5"),
        ("tau_4", r"$\tau\times4$"),
        ("rate_0.25", r"rate $\times0.25$"),
        ("offdesign_1.60", r"off-design 1.60"),
    ]
    lines = [
        "% Robustness of learned and classical controllers (generated by",
        "% scripts/robustness_revision.py). Cells: mean healthy decay rate in 1/s over",
        "% all conditions, diverged ones included (negative is better); mean $\\pm$ SD across seeds",
        "% for learned variants. D(n): n conditions diverged, averaged over seeds.",
        "\\begin{tabular}{l" + "c" * len(columns) + "}",
        "\\toprule",
        "Controller & " + " & ".join(label for _, label in columns) + " \\\\",
        "\\midrule",
    ]
    previous_kind = None
    for key in _ordered_keys(controllers):
        entry = controllers[key]
        if previous_kind is not None and entry["kind"] != previous_kind:
            lines.append("\\midrule")
        previous_kind = entry["kind"]
        name = entry["label"]
        if entry["kind"] == "learned":
            name += f" ($n{{=}}{entry['n_seeds']}$)"
        cells = [_decay_cell(entry["summary"]["settings"].get(setting))
                 for setting, _ in columns]
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_disturbance_table(path: Path, controllers: dict) -> None:
    keys = [f"{name}@{ratio:.2f}" for ratio in GUST_RATIOS for name in GUST_INTENSITIES]
    lines = [
        "% Disturbance rejection (generated by scripts/robustness_revision.py).",
        "% Cells: closed-loop / open-loop RMS tip plunge over t in [0.5, 2] s on the same",
        "% Dryden gust realisations; lower is better, 1 means no rejection. Mean $\\pm$ SD",
        "% across seeds for learned variants. (D x\\%): share of episodes that diverged.",
        "% OL div.: the uncontrolled wing diverges, so the ratio is undefined; the closed-loop",
        "% RMS tip is given in mm instead.",
        "\\begin{tabular}{l" + "c" * len(keys) + "}",
        "\\toprule",
        " & \\multicolumn{3}{c}{$U/U_f=1.05$} & \\multicolumn{3}{c}{$U/U_f=1.25$} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Controller & light & moderate & severe & light & moderate & severe \\\\",
        "$\\sigma_w$ [m/s] & 0.5 & 1.0 & 2.0 & 0.5 & 1.0 & 2.0 \\\\",
        "\\midrule",
    ]
    previous_kind = None
    for key in _ordered_keys(controllers):
        entry = controllers[key]
        if previous_kind is not None and entry["kind"] != previous_kind:
            lines.append("\\midrule")
        previous_kind = entry["kind"]
        cells = []
        for cell_key in keys:
            stats = entry["summary"]["disturbance"][cell_key]
            ratio = stats["rejection_ratio"]
            closed_tip = stats["rms_tip_closed"]["mean"]
            if ratio["mean"] is None and stats["open_loop_divergence_rate"] > 0.5:
                text = ("OL div." if closed_tip is None
                        else f"OL div. ({1e3 * closed_tip:.1f} mm)")
            elif ratio["mean"] is None:
                text = "--"
            elif ratio["sd"] is None:
                text = f"{ratio['mean']:.2f}"
            else:
                text = f"{ratio['mean']:.2f} $\\pm$ {ratio['sd']:.2f}"
            if stats["divergence_rate_mean"] > 0.0:
                text += f" (D{100 * stats['divergence_rate_mean']:.0f}\\%)"
            cells.append(text)
        name = entry["label"]
        if entry["kind"] == "learned":
            name += f" ($n{{=}}{entry['n_seeds']}$)"
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ figure
def write_figure(path: Path, controllers: dict) -> None:
    import matplotlib.pyplot as plt

    use_paper_style()
    figure, axes = plt.subplots(
        2, 3, figsize=(7.7, 5.4),
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.7], "hspace": 0.42, "wspace": 0.28},
    )
    panels = (
        (NOISE_CURVE, "sensor noise std (normalised units)", "noise"),
        (AUTHORITY_CURVE, "plant authority mismatch (scale)", "authority"),
    )
    for row, (row_title, keys) in enumerate(FIGURE_ROWS):
        handles, labels = [], []
        for column, (curve, xlabel, _) in enumerate(panels):
            ax = axes[row, column]
            learned_index = 0
            for key in (*CLASSICAL_KEYS, *keys):
                if key not in controllers:
                    continue
                entry = controllers[key]
                if entry["kind"] == "learned":
                    learned_index += 1
                style = _line_style(entry, learned_index - 1)
                x, mean, sd, div = _curve(entry, curve)
                if entry["kind"] == "learned" and np.any(np.isfinite(sd)):
                    ax.fill_between(x, mean - sd, mean + sd, color=style["color"],
                                    alpha=0.18, linewidth=0)
                line, = ax.plot(x, mean, color=style["color"], linestyle=style["ls"],
                                marker=style["marker"], label=entry["label"])
                if np.any(div):
                    ax.scatter(x[div], mean[div], s=22, facecolors="white",
                               edgecolors=style["color"], zorder=5, linewidths=1.0)
                if column == 0:
                    handles.append(line)
                    labels.append(entry["label"])
            ax.set_xlabel(xlabel)
            ax.set_ylabel("healthy decay [1/s]" if column == 0 else "")
            ax.set_title(f"{row_title}" if column == 0 else "", loc="left", fontsize=8.5)
        legend_axis = axes[row, 2]
        legend_axis.axis("off")
        legend_axis.legend(handles, labels, loc="center left", fontsize=7.5,
                           handlelength=2.2)
    figure.text(0.01, 0.005,
                "Open markers: at least one condition diverged. Gaps: every "
                "condition diverged. Shading: SD across seeds. Lower decay is better.",
                fontsize=7, color=INK_MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def _line_style(entry: dict, index: int) -> dict:
    if entry["kind"] == "classical":
        dash = ("--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 1)),
                (0, (3, 1, 1, 1)))[CLASSICAL_KEYS.index(entry["key"])]
        return {"color": INK, "ls": dash, "marker": None}
    return {"color": CONTROLLER_COLORS[index % len(CONTROLLER_COLORS)], "ls": "-",
            "marker": "o"}


def _curve(entry: dict, curve) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x, mean, sd, div = [], [], [], []
    for setting, value in curve:
        stats = entry["summary"]["settings"][setting]
        decay = stats["healthy_decay"]
        x.append(value)
        mean.append(np.nan if decay["mean"] is None else decay["mean"])
        sd.append(np.nan if decay["sd"] is None else decay["sd"])
        div.append(stats["n_diverged_mean"] > 1e-9)
    return (np.asarray(x), np.asarray(mean), np.asarray(sd), np.asarray(div, dtype=bool))


# -------------------------------------------------------------------- main
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=None,
                        help="runs_revision directory holding the group sub-directories "
                             "(required unless --only-classical is given)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--seeds", type=int, default=5,
                        help="use at most this many seeds per learned variant")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--only-classical", default=None, metavar="NAME[,NAME...]",
                        help="evaluate only these classical controllers (keys from "
                             f"{', '.join(CLASSICAL_KEYS)}) and merge their rows into the "
                             "existing --out JSON; regenerates the two tables, not the figure")
    args = parser.parse_args()
    if args.only_classical is not None:
        args.only_classical = [name.strip() for name in args.only_classical.split(",")
                               if name.strip()]
        unknown = sorted(set(args.only_classical) - set(CLASSICAL_KEYS))
        if unknown or not args.only_classical:
            parser.error(f"--only-classical: unknown or empty names {unknown or '(none)'}")
    elif args.root is None:
        parser.error("--root is required unless --only-classical is given")
    return args


def main() -> None:
    args = _parse_args()
    torch.set_num_threads(1)
    _cache_base_laws()
    started = time.perf_counter()

    model = AeroelasticModel(GOLAND_WING)
    flutter = model.flutter_point().airspeed
    speed_range = (flutter * TRAINING_SPEED_RATIOS[0], flutter * TRAINING_SPEED_RATIOS[1])
    control_dt = EnvConfig().control_dt
    settings = perturbation_settings()
    setting_names = [s.name for s in settings]

    print(f"flutter speed {flutter:.2f} m/s, {len(settings)} settings, "
          f"{args.episodes} episodes per condition")
    references = open_loop_references(flutter, args.episodes)

    if args.only_classical is not None:
        subjects = classical_subjects(model, speed_range, control_dt, only=args.only_classical)
        missing = sorted(set(args.only_classical) - {s.key for s in subjects})
        if missing:
            raise SystemExit(f"could not build {missing} (is the parameter file present?)")
        _merge_classical(args, subjects, settings, references, flutter, started)
        return

    # Plan first, then load one policy at a time so only one is held in memory.
    plan: list[tuple[str, str, int | None]] = []
    for group, variants in LEARNED_SELECTION:
        for variant in variants:
            seeds = discover_seeds(args.root, group, variant)
            if args.seeds is not None:
                seeds = seeds[: args.seeds]
            if not seeds:
                print(f"  (no finished checkpoints for {group}/{variant})")
            plan += [(group, variant, seed) for seed in seeds]

    controllers: dict[str, dict] = {}
    subjects = classical_subjects(model, speed_range, control_dt)
    for subject in subjects:
        _evaluate_subject(subject, controllers, settings, references, flutter, args.episodes)
    for group, variant, seed in plan:
        subject = load_learned(args.root, group, variant, seed)
        _evaluate_subject(subject, controllers, settings, references, flutter, args.episodes)

    for entry in controllers.values():
        runs = entry["runs"]
        entry["n_seeds"] = len(runs) if entry["kind"] == "learned" else 1
        entry["summary"] = {
            "settings": summarise_settings(runs, setting_names),
            "disturbance": summarise_disturbance(runs),
        }

    _write_outputs(args, controllers, settings, flutter, started)


def _merge_classical(args: argparse.Namespace, subjects: list[Subject], settings: list[Setting],
                     references: dict, flutter: float, started: float) -> None:
    """Evaluate deterministic classical rows and merge them into an existing JSON.

    The existing file supplies the episode count, settings and disturbance protocol,
    which must match this run. Rows for other controllers are left untouched, and both
    tables are regenerated from the merged file.
    """
    if not args.out.exists():
        raise SystemExit(f"{args.out} does not exist; run the full study first")
    payload = json.loads(args.out.read_text(encoding="utf-8"))
    meta = payload["meta"]
    if meta["episodes_per_condition"] != args.episodes:
        raise SystemExit(f"--episodes {args.episodes} differs from the stored "
                         f"{meta['episodes_per_condition']}; rows would not be comparable")
    if abs(meta["flutter_speed_mps"] - flutter) > 1e-9:
        raise SystemExit("stored flutter speed differs from this model; refusing to merge")
    if list(meta["settings"]) != [s.name for s in settings]:
        raise SystemExit("stored perturbation settings differ from this script; refusing to merge")

    print(f"merging classical rows {[s.key for s in subjects]} into {args.out}")
    new: dict[str, dict] = {}
    for subject in subjects:
        _evaluate_subject(subject, new, settings, references, flutter, args.episodes)
    setting_names = [s.name for s in settings]
    for entry in new.values():
        entry["n_seeds"] = 1
        entry["summary"] = {
            "settings": summarise_settings(entry["runs"], setting_names),
            "disturbance": summarise_disturbance(entry["runs"]),
        }

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload["controllers"].update(new)
    payload["generated"] = stamp
    meta.setdefault("classical_merges", []).append({
        "keys": list(new), "generated": stamp, "episodes_per_condition": args.episodes,
        "seconds": time.perf_counter() - started,
    })
    args.out.write_text(json.dumps(_nan_to_none(payload), indent=2), encoding="utf-8")
    write_robustness_table(args.out.parent / "tab_robustness.tex", payload["controllers"])
    write_disturbance_table(args.out.parent / "tab_disturbance.tex", payload["controllers"])
    print(f"\nmerged {list(new)} into {args.out}; regenerated tab_robustness.tex and "
          f"tab_disturbance.tex (figure not regenerated)")
    print(f"total wall time {time.perf_counter() - started:.0f}s")


def _evaluate_subject(subject: Subject, controllers: dict, settings: list[Setting],
                      references: dict, flutter: float, episodes: int) -> None:
    label = subject.key if subject.seed is None else f"{subject.key} s{subject.seed}"
    print(f"\n{label}")
    run = {"settings": {}, "disturbance": {}}
    for setting in settings:
        run["settings"][setting.name] = run_setting(subject, setting, episodes)
        cell = run["settings"][setting.name]
        print(f"  {setting.name:18s} decay={_fmt(cell['healthy_decay']):>8}  "
              f"diverged={cell['n_diverged']}/{cell['n_conditions']}  "
              f"{cell['seconds']:6.1f}s")
    run["disturbance"] = run_disturbance(subject, references, flutter, episodes)
    entry = controllers.setdefault(subject.key, {
        "label": subject.label, "kind": subject.kind, "group": subject.group,
        "key": subject.key, "runs": [], "seeds": [],
    })
    entry["runs"].append(run)
    if subject.seed is not None:
        entry["seeds"].append(subject.seed)


def _write_outputs(args: argparse.Namespace, controllers: dict, settings: list[Setting],
                   flutter: float, started: float) -> None:
    payload = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "meta": {
            "flutter_speed_mps": flutter,
            "episodes_per_condition": args.episodes,
            "seeds_limit": args.seeds,
            "training_speed_ratios": TRAINING_SPEED_RATIOS,
            "episode_duration_s": EPISODE_DURATION,
            "settings": {s.name: {"group": s.group, "overrides": s.overrides,
                                  "speed_ratios": list(s.speed_ratios)} for s in settings},
            "disturbance": {
                "sigma_w_mps": GUST_INTENSITIES,
                "speed_ratios": list(GUST_RATIOS),
                "initial_tip_plunge_m": GUST_TIP_PLUNGE,
                "response_window_s": list(RESPONSE_WINDOW),
                "gust_seed_rule": "1000 + 10 * intensity_index + speed_index",
                "open_loop": "zero command, base_controller none",
            },
            "wall_seconds": time.perf_counter() - started,
        },
        "controllers": controllers,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_nan_to_none(payload), indent=2), encoding="utf-8")
    write_robustness_table(args.out.parent / "tab_robustness.tex", controllers)
    write_disturbance_table(args.out.parent / "tab_disturbance.tex", controllers)
    write_figure(args.figure, controllers)
    print(f"\nwrote {args.out}, {args.out.parent / 'tab_robustness.tex'}, "
          f"{args.out.parent / 'tab_disturbance.tex'}, {args.figure}")
    print(f"total wall time {time.perf_counter() - started:.0f}s")


def _fmt(value) -> str:
    return "--" if value is None else f"{value:+.2f}"


if __name__ == "__main__":
    main()
