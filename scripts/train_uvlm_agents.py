"""Train AEGIS PPO variants directly on the linearised SHARPy UVLM ROM plant.

Same presets, task distribution and PPO settings as ``scripts/train_agents.py``
(imported, not copied), but the environment is :class:`BatchedUVLMEnv`. After
training, each policy is scored deterministically on the UVLM plant: speeds
1.05, 1.25 and 1.45 x U_f, healthy and with surface 1 jammed at 8 and 14 degrees,
using the same grid function and summary as ``aegis.learning.evaluate``.

Usage::

    python scripts/train_uvlm_agents.py --preset ippo_blended --seeds 0 --steps 60000 \
        --group smoke --outdir /tmp/x --ckptdir /tmp/x
"""

from __future__ import annotations

import os

# Keep BLAS from spawning threads that compete with the other runs on this machine.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aegis.envs.flutter_marl import EnvConfig  # noqa: E402
from aegis.envs.uvlm_batched import (  # noqa: E402
    DEFAULT_SPEED_INDICES,
    BatchedUVLMEnv,
    load_uvlm_plants,
)
from aegis.learning.evaluate import (  # noqa: E402
    LearnedController,
    _summarise,
    standard_conditions,
)
from aegis.learning.networks import PolicySpec  # noqa: E402
from aegis.learning.ppo import PPOConfig, PPOTrainer  # noqa: E402
from train_agents import CENTRAL_STATE_DIM, TRAIN_TASK, VARIANTS  # noqa: E402

EVAL_SPEED_RATIOS = (1.05, 1.25, 1.45)  # speed indices 2, 3, 4
EVAL_SPEED_INDICES = (2, 3, 4)
EVAL_JAM_SURFACE = 1  # middle surface
EVAL_JAM_ANGLES_DEG = (0.0, 8.0, 14.0)
INITIAL_TIP_PLUNGE = 0.05  # as in aegis.learning.evaluate.evaluate
EVAL_SEED = 12345
PLANT_NAME = "uvlm_rom12"


def evaluate_uvlm(controller, env: BatchedUVLMEnv, conditions, config: EnvConfig,
                  seed: int = EVAL_SEED):
    """Mirror of ``aegis.learning.evaluate.evaluate`` on the UVLM environment.

    Identical episode construction (alternating pluck sign, per-condition seed,
    no auto-reset, same episode length and summary). The environment is reused across
    conditions through ``reset_to``, which resets every piece of episode state.
    """
    results = []
    n_episodes = env.n_envs
    n_steps = round(config.episode_duration / config.control_dt)
    for index, condition in enumerate(conditions):
        signs = np.where(np.arange(n_episodes) % 2 == 0, 1.0, -1.0)
        speeds = np.full(n_episodes, env.flutter_speed * condition.speed_ratio)
        jam = np.full(n_episodes, condition.jam_surface)
        angle = np.full(n_episodes, condition.jam_angle)
        observation = env.reset_to(
            speeds, signs * INITIAL_TIP_PLUNGE,
            jam_surface=jam, jam_angle=angle, gust_seed=seed + index,
        )
        controller.reset(n_episodes)

        energies = np.zeros((n_steps, n_episodes))
        tips = np.zeros((n_steps, n_episodes))
        deflections = np.zeros((n_steps, n_episodes, env.n_agents))
        diverged = np.zeros(n_episodes, dtype=bool)
        alive = np.ones((n_steps, n_episodes), dtype=bool)
        for step in range(n_steps):
            action = controller(env, observation)
            observation, _, dones, info = env.step(action)
            energies[step] = info["energy"]
            tips[step] = env.tip_plunge()
            deflections[step] = env.deflection
            alive[step] = ~info["finished"] | dones
            diverged |= info["diverged"]
        results.append(
            _summarise(condition, energies, tips, deflections, diverged, alive, config)
        )
    return results


def main() -> None:
    args = _parse_args()
    speed_indices = _parse_indices(args.speed_indices)
    names = list(VARIANTS) if args.preset == "all" else args.preset.split(",")
    for name in names:
        if name not in VARIANTS:
            raise SystemExit(f"unknown preset {name!r}; choose from {list(VARIANTS)} or 'all'")
        variant = VARIANTS[name]
        if variant.comm_mode != "none" or variant.base_controller != "none":
            raise SystemExit(
                f"preset {name!r} needs comm_mode={variant.comm_mode!r} or "
                f"base_controller={variant.base_controller!r}; BatchedUVLMEnv supports only "
                "comm 'none' and no base controller"
            )

    group = args.group
    outdir = Path(args.outdir) if args.outdir else REPO / "results" / "uvlm_runs" / group
    ckptdir = (Path(args.ckptdir) if args.ckptdir
               else REPO / "results" / "uvlm_checkpoints" / group)
    outdir.mkdir(parents=True, exist_ok=True)
    ckptdir.mkdir(parents=True, exist_ok=True)

    needed = sorted(set(speed_indices) | set(EVAL_SPEED_INDICES) | {1})
    plants = load_uvlm_plants(needed)
    seeds = _parse_indices(args.seeds)
    for name in names:
        for seed in seeds:
            _run_one(VARIANTS[name], seed, args, speed_indices, plants, outdir, ckptdir)


def _run_one(variant, seed, args, speed_indices, plants, outdir: Path, ckptdir: Path) -> None:
    tag = f"{variant.name}_s{seed}"
    print(f"\n=== {tag} :: {variant.note} [UVLM ROM12, speeds {list(speed_indices)}]")

    task = dict(TRAIN_TASK)
    task["jam_probability"] = args.jam_probability
    train_config = EnvConfig(reward_mode=variant.reward_mode, comm_mode="none",
                             base_controller="none", **task)
    env = BatchedUVLMEnv(train_config, n_envs=args.n_envs, seed=seed,
                         speed_indices=speed_indices, plants=plants)
    spec = PolicySpec(
        obs_dim=env.obs_dim,
        n_agents=env.n_agents,
        use_phasor_consensus=variant.use_phasor_consensus,
        use_phase_locked_head=variant.use_phase_locked_head,
        consensus_rounds=variant.consensus_rounds,
        use_health_channel=variant.use_health_channel,
        central_state_dim=CENTRAL_STATE_DIM if variant.central_critic else None,
    )
    config = PPOConfig(
        total_steps=args.steps,
        n_envs=args.n_envs,
        rollout_length=args.rollout,
        aux_coefficient=variant.aux_coefficient,
        initial_log_std=args.log_std,
        entropy_coefficient=args.entropy,
        seed=seed,
        decompose_value=variant.decompose_value,
    )
    # PPOTrainer shuffles minibatches with the global numpy RNG, which it does not seed.
    # Seed it here so a campaign is reproducible; ppo.py itself is left unchanged.
    np.random.seed(seed)
    trainer = PPOTrainer(env, spec, config)

    started = time.perf_counter()
    log = trainer.train()
    elapsed = time.perf_counter() - started
    steps_per_update = config.rollout_length * config.n_envs
    steps_done = max(1, config.total_steps // steps_per_update) * steps_per_update
    seconds_per_10k = elapsed / (steps_done / 1.0e4)
    print(f"    trained in {elapsed:.0f}s ({steps_done:,} steps, "
          f"{seconds_per_10k:.2f} s per 10k steps)")

    eval_indices = tuple(sorted(set(speed_indices) | set(EVAL_SPEED_INDICES)))
    eval_config = EnvConfig(reward_mode=variant.reward_mode, comm_mode="none",
                            base_controller="none")
    eval_env = BatchedUVLMEnv(eval_config, n_envs=args.eval_episodes, seed=EVAL_SEED,
                              auto_reset=False, speed_indices=eval_indices, plants=plants)
    conditions = standard_conditions(
        speed_ratios=EVAL_SPEED_RATIOS,
        jam_angles_deg=EVAL_JAM_ANGLES_DEG,
        jam_surface=EVAL_JAM_SURFACE,
    )
    controller = LearnedController(trainer.policy, trainer.device)
    results = evaluate_uvlm(controller, eval_env, conditions, eval_config)

    worst = max(r.divergence_rate for r in results)
    healthy = [r for r in results if r.condition.jam_surface < 0]
    print(
        f"    worst divergence {worst * 100:5.1f}%   "
        f"healthy suppression {np.mean([r.suppression_rate for r in healthy]):+.3f} 1/s"
    )

    payload = {
        "variant": asdict(variant),
        "seed": seed,
        "steps": args.steps,
        "steps_run": steps_done,
        "plant": PLANT_NAME,
        "speed_indices": list(speed_indices),
        "eval_speed_indices": list(EVAL_SPEED_INDICES),
        "flutter_speed": eval_env.flutter_speed,
        "energy_scale": eval_env.energy_scale,
        "jam_probability": args.jam_probability,
        "initial_sigma": float(np.exp(args.log_std)),
        "control_authority_scale": 1.0,
        "credit_surface_error": None,
        "credit_surface_error_draw": None,
        "entropy_coefficient": args.entropy,
        "train_seconds": elapsed,
        "seconds_per_10k_steps": seconds_per_10k,
        "log": log.as_dict(),
        "results": [
            {
                "condition": {
                    "speed_ratio": r.condition.speed_ratio,
                    "jam_surface": r.condition.jam_surface,
                    "jam_angle": r.condition.jam_angle,
                    "label": r.condition.describe(),
                },
                "divergence_rate": r.divergence_rate,
                "suppression_rate": r.suppression_rate,
                "suppression_rate_std": r.suppression_rate_std,
                "peak_tip_plunge": r.peak_tip_plunge,
                "rms_deflection": r.rms_deflection,
            }
            for r in results
        ],
    }
    (outdir / f"{tag}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    torch.save(trainer.policy.state_dict(), ckptdir / f"{tag}.pt")
    print(f"    wrote {outdir / f'{tag}.json'} and {ckptdir / f'{tag}.pt'}")


def _parse_indices(text: str) -> tuple[int, ...]:
    """Comma-separated integers (speed indices or seed ids)."""
    try:
        values = tuple(int(part) for part in text.split(",") if part.strip() != "")
    except ValueError as exc:
        raise SystemExit(f"expected comma-separated integers, got {text!r}") from exc
    if not values:
        raise SystemExit("the list must not be empty")
    return values


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="ippo_blended",
                        help="variant name, comma list, or 'all' (see train_agents.VARIANTS)")
    parser.add_argument("--seeds", default="0",
                        help="comma-separated seed ids, e.g. 0 or 0,1,2 (not a count)")
    parser.add_argument("--steps", type=int, default=1_500_000)
    parser.add_argument("--n-envs", type=int, default=128)
    parser.add_argument("--rollout", type=int, default=128)
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument("--log-std", type=float, default=-1.2,
                        help="initial exploration log sigma (same default as train_agents)")
    parser.add_argument("--entropy", type=float, default=2.0e-3,
                        help="entropy bonus (same default as train_agents)")
    parser.add_argument("--speed-indices", default=",".join(map(str, DEFAULT_SPEED_INDICES)),
                        help="UVLM speed indices to train on (0..4)")
    parser.add_argument("--jam-probability", type=float, default=TRAIN_TASK["jam_probability"])
    parser.add_argument("--group", default="default",
                        help="campaign name used for the default output directories")
    parser.add_argument("--outdir", default=None,
                        help="default: results/uvlm_runs/<group>")
    parser.add_argument("--ckptdir", default=None,
                        help="default: results/uvlm_checkpoints/<group>")
    return parser.parse_args()


if __name__ == "__main__":
    main()
