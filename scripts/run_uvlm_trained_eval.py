"""Evaluate controllers designed or trained ON the UVLM plant, with the protocol of tab_uvlm.

Same episodes (six tip plucks of +-2, 4, 6 cm per speed), decay-rate convention and
small-signal rate sigma as ``scripts/run_uvlm_closed_loop.py``, so the rows can be read
next to the transfer results in ``paper/revision/uvlm_closed_loop.json``.

Rows:
  * policies trained directly on the UVLM plant (``scripts/train_uvlm_agents.py``,
    ``results/uvlm_runs/<group>``), ten seeds per variant;
  * structured design A re-tuned on the UVLM plant (``scripts/structured_uvlm_retune.py``,
    ``paper/revision/structured_uvlm_retune.json``);
  * a centralised full-state LQR designed on the UVLM ROM (all 56 ROM states plus the
    actuator states measured), as a feasibility reference that no implementable
    decentralised controller can reach;
  * for comparison, the transfer rows (open loop, design A tuned on strip theory, and the
    blended-credit policies trained on strip theory) copied from uvlm_closed_loop.json.

Writes ``paper/revision/uvlm_trained.json`` and ``paper/revision/tab_uvlm_trained.tex``.

Usage::

    python scripts/run_uvlm_trained_eval.py --group uvlm_s005
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import linearized_stability as LS  # noqa: E402
import run_uvlm_closed_loop as R  # noqa: E402
import uvlm_closed_loop as C  # noqa: E402
from aegis.learning.evaluate import LearnedController  # noqa: E402

VARIANTS = ["ippo_blended", "shaped_shared", "ippo_physics", "ippo_shared",
            "mappo_shared", "vdn_shared"]
LQR_EFFORT = 1.0e4  # input weight per surface [1/rad^2]; smallest weight tried that holds all
                    # three speeds without saturation-induced divergence (1e2, 1e3 do not at 1.45)


class FullStateLQR:
    """Centralised LQR on the UVLM ROM state and actuator deflections (reference only)."""

    def __init__(self, plant: C.UVLMPlant, effort: float = LQR_EFFORT):
        n, tau, dt = plant.n, plant.tau, C.CONTROL_DT
        b_defl, b_rate = plant.Bc[:, :3], plant.Bc[:, 3:]
        a_aug = np.zeros((n + 3, n + 3))
        a_aug[:n, :n] = plant.Ac
        a_aug[:n, n:] = b_defl - b_rate / tau
        a_aug[n:, n:] = -np.eye(3) / tau
        b_aug = np.zeros((n + 3, 3))
        b_aug[:n] = b_rate / tau
        b_aug[n:] = np.eye(3) / tau
        block = np.zeros((n + 6, n + 6))
        block[: n + 3, : n + 3] = a_aug * dt
        block[: n + 3, n + 3 :] = b_aug * dt
        expo = sla.expm(block)
        a_d, b_d = expo[: n + 3, : n + 3], expo[: n + 3, n + 3 :]
        weight = np.zeros((n + 3, n + 3))
        for i, index in enumerate(plant.qi):
            weight[index, index] = plant.omega[i] ** 2
        for index in plant.qdi:
            weight[index, index] = plant.time_scale ** 2
        weight += 1.0e-9 * np.eye(n + 3)
        r = effort * np.eye(3)
        riccati = sla.solve_discrete_are(a_d, b_d, weight, r)
        self.gain = np.linalg.solve(r + b_d.T @ riccati @ b_d, b_d.T @ riccati @ a_d)
        self.sigma = float(np.log(np.max(np.abs(np.linalg.eigvals(a_d - b_d @ self.gain)))) / dt)
        self.travel = plant.travel


def run_lqr(plant: C.UVLMPlant) -> dict:
    controller = FullStateLQR(plant)
    amplitudes = np.asarray([a * s for a in C.INITIAL_AMPLITUDES for s in (1.0, -1.0)])
    batch = amplitudes.size
    state = plant.initial_state(amplitudes)
    deflection = np.zeros((batch, plant.n_agents))
    n_steps = round(C.EPISODE_DURATION / C.CONTROL_DT)
    energies = np.zeros((n_steps, batch))
    alive = np.ones((n_steps, batch), dtype=bool)
    diverged = np.zeros(batch, dtype=bool)
    for step in range(n_steps):
        command = -(np.hstack([state, deflection]) @ controller.gain.T)
        nxt, nxt_d = plant.step(state, deflection, command / controller.travel)
        energies[step] = plant.modal_energy(state)
        tip = plant.tip_plunge(nxt)
        bad = ~np.isfinite(tip) | (np.abs(tip) > C.DIVERGENCE_LIMIT)
        newly = bad & ~diverged
        diverged |= bad
        alive[step] = ~diverged | newly
        state = np.where(diverged[:, None], state, nxt)
        deflection = np.where(diverged[:, None], deflection, nxt_d)
    summary = C.summarise_run({"energy": energies, "alive": alive, "diverged": diverged,
                               "tip": np.zeros_like(energies), "max_action": np.zeros(batch)})
    return {**summary, "growth": {"sigma": controller.sigma}}


def retuned_controller(setup: C.Setup, path: Path):
    from aegis.control.structured_a import PlantCache, build_fixed_controller

    stored = json.loads(path.read_text(encoding="utf-8"))["retuned"]
    cache = PlantCache(setup.model, C.CONTROL_DT)
    return build_fixed_controller(setup.model, cache, float(stored["design_ratio"]),
                                  np.asarray(stored["theta"], dtype=float))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", default="uvlm_s005")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--plant-npz", type=Path, default=REPO / "paper/revision/uvlm_plant_rom12.npz")
    parser.add_argument("--plant-meta", type=Path,
                        default=REPO / "paper/revision/uvlm_plant_rom12_meta.json")
    parser.add_argument("--retune", type=Path,
                        default=REPO / "paper/revision/structured_uvlm_retune.json")
    parser.add_argument("--transfer", type=Path,
                        default=REPO / "paper/revision/uvlm_closed_loop.json")
    parser.add_argument("--out-json", type=Path, default=REPO / "paper/revision/uvlm_trained.json")
    parser.add_argument("--out-tex", type=Path,
                        default=REPO / "paper/revision/tab_uvlm_trained.tex")
    args = parser.parse_args()

    started = time.time()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    setup = C.aegis_setup()
    meta = json.loads(args.plant_meta.read_text(encoding="utf-8"))
    uvlm_flutter = float(meta["flutter_speed_rom"])
    plants = {i: C.UVLMPlant(args.plant_npz, args.plant_meta, i, 1.0) for i in R.RATIOS}

    def plant_for(index: int) -> C.UVLMPlant:
        return plants[index]

    results: dict[str, dict] = {}

    # Full-state LQR reference.
    results["lqr_full_state"] = {"seeds": [{str(i): {"ratio": R.RATIOS[i], "speed": plants[i].speed,
                                                     **run_lqr(plants[i])} for i in R.MAIN}]}
    print(f"done lqr ({time.time() - started:.0f}s)", flush=True)

    # Structured design A re-tuned on the UVLM plant.
    if args.retune.exists():
        design = retuned_controller(setup, args.retune)
        results["structured_a_uvlm"] = {"seeds": [R.run_controller(lambda: design, plant_for, setup,
                                                                   "own", uvlm_flutter)]}
        print(f"done structured_a_uvlm ({time.time() - started:.0f}s)", flush=True)

    # Policies trained on the UVLM plant.
    run_dir = REPO / "results/uvlm_runs" / args.group
    ckpt_dir = REPO / "results/uvlm_checkpoints" / args.group
    for name in VARIANTS:
        rows, seeds = [], []
        for seed in args.seeds:
            payload_path = run_dir / f"{name}_s{seed}.json"
            pt_path = ckpt_dir / f"{name}_s{seed}.pt"
            if not (payload_path.exists() and pt_path.exists()):
                continue
            _p, _c, policy, _s = LS.load_policy(payload_path, pt_path, device)
            policy.eval()
            rows.append(R.run_controller(
                lambda policy=policy: LearnedController(policy, device, deterministic=True),
                plant_for, setup, "own", uvlm_flutter))
            seeds.append(seed)
        if rows:
            results[f"uvlm:{name}"] = {"seeds": rows, "seed_list": seeds}
            print(f"done uvlm:{name} n={len(rows)} ({time.time() - started:.0f}s)", flush=True)

    summaries = {}
    for key, value in results.items():
        rows = value["seeds"]
        summary = {}
        for index in R.MAIN:
            k = str(index)
            entry = {"decay": R.mean_sd([r[k]["decay"] for r in rows]),
                     "diverged_percent": R.mean_sd([100.0 * r[k]["diverged_fraction"] for r in rows]),
                     "n_seeds": len(rows)}
            if all("growth" in r[k] for r in rows):
                sig = [r[k]["growth"]["sigma"] for r in rows]
                entry["sigma"] = R.mean_sd(sig)
                entry["n_small_signal_stable"] = int(sum(s < 0 for s in sig))
            summary[k] = entry
        summaries[key] = summary

    transfer = json.loads(args.transfer.read_text(encoding="utf-8"))["summary"]
    for key in ("open_loop", "structured_a", "credit_s005:ippo_blended", "authority_s005:ippo_blended"):
        summaries[f"transfer:{key}"] = {str(i): transfer[key][str(i)] for i in R.MAIN}

    labels = {
        "transfer:open_loop": "open loop",
        "transfer:structured_a": "structured A, tuned on strip theory",
        "structured_a_uvlm": "structured A, re-tuned on UVLM",
        "transfer:credit_s005:ippo_blended": "blended credit, trained on strip theory ($B$)",
        "transfer:authority_s005:ippo_blended": "blended credit, trained on strip theory ($B/1.9$)",
        "uvlm:ippo_blended": "blended credit, trained on UVLM",
        "uvlm:shaped_shared": "shaping only, trained on UVLM",
        "uvlm:ippo_physics": "closed-form credit only, trained on UVLM",
        "uvlm:ippo_shared": "naive shared reward, trained on UVLM",
        "uvlm:mappo_shared": "MAPPO, trained on UVLM",
        "uvlm:vdn_shared": "VDN, trained on UVLM",
        "lqr_full_state": "full-state centralised LQR on UVLM (reference)",
    }
    order = [k for k in labels if k in summaries]
    R.write_table(args.out_tex, {labels[k]: summaries[k] for k in order}, [labels[k] for k in order])
    text = args.out_tex.read_text(encoding="utf-8").replace(
        "run_uvlm_closed_loop.py", "run_uvlm_trained_eval.py")
    args.out_tex.write_text(text, encoding="utf-8")

    payload = {
        "description": __doc__,
        "settings": {"group": args.group, "seeds": args.seeds, "lqr_effort_weight": LQR_EFFORT,
                     "protocol": "as run_uvlm_closed_loop.py: six plucks per speed, decay = "
                                 "0.5 d ln E/dt over the pre-divergence window, sigma = "
                                 "ln rho / control_dt of the closed-loop step map"},
        "per_controller": results,
        "summary": summaries,
        "runtime_s": time.time() - started,
    }
    args.out_json.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    print(f"wrote {args.out_json} and {args.out_tex} ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
