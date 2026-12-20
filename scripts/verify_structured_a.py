"""Independent re-evaluation of structured design A (fixed-gain decentralised controller).

Own code path: rebuilds the ten-parameter controller from the stored log10 parameters in
``paper/revision/structured_classical.json`` with a plain per-agent loop (no import from
``scripts/structured_classical.py`` and no ``BatchedDecentralizedLQG`` subclass), then
scores it with ``aegis.learning.evaluate.evaluate`` on the standard grid.

The controller reads only the agent's own two accelerometer channels and its own previous
command, holds a single design (U/U_f = 1.5), and never reads the airspeed.

    python scripts/verify_structured_a.py [--seeds 12345 777] [--episodes 48]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.linalg import solve_discrete_are  # noqa: E402

from aegis.control.batched_baselines import (  # noqa: E402
    _cost_matrices,
    _discrete_plant,
    _measurement_model,
)
from aegis.envs.flutter_marl import EnvConfig  # noqa: E402
from aegis.learning.evaluate import evaluate, standard_conditions  # noqa: E402
from aegis.physics.aeroelastic import AeroelasticModel  # noqa: E402
from aegis.physics.wing import GOLAND_WING  # noqa: E402

torch.set_num_threads(1)
REPO = Path(__file__).resolve().parents[1]
STORED = REPO / "paper" / "revision" / "structured_classical.json"


class LocalFixedController:
    """Per-surface Kalman predictor + own-row state feedback, one fixed design speed."""

    def __init__(self, model, theta, ratio, dt):
        th = np.asarray(theta, dtype=float)
        eff, rate, qn, rn = 10.0 ** th[0], 10.0 ** th[1], 10.0 ** th[2], 10.0 ** th[3]
        gscale, oscale = 10.0 ** th[4:7], 10.0 ** th[7:10]
        speed = ratio * model.flutter_point().airspeed
        A, B = _discrete_plant(model, speed, dt)
        C = _measurement_model(model, speed)
        Q, R = _cost_matrices(model, eff, rate)
        self.A, self.B, self.C = A, B, C
        self.travel = np.array([s.max_deflection for s in model.wing.surfaces])
        d = A.shape[0]
        self.K, self.L = [], []
        for k in range(3):
            Bk = np.zeros_like(B)
            Bk[:, k] = B[:, k]
            P = solve_discrete_are(A, Bk, Q, R)
            K = np.linalg.solve(R + Bk.T @ P @ Bk, Bk.T @ P @ A)[k] * gscale[k]
            Ck = C[2 * k : 2 * k + 2]
            Vn = rn * np.diag(np.linalg.norm(Ck, axis=1) ** 2)
            S = solve_discrete_are(A.T, Ck.T, qn * np.eye(d), Vn)
            L = A @ S @ Ck.T @ np.linalg.inv(Ck @ S @ Ck.T + Vn) * oscale[k]
            self.K.append(K)
            self.L.append(L)
        self.x = None

    def reset(self, n):
        self.x = [np.zeros((n, self.A.shape[0])) for _ in range(3)]

    def __call__(self, env, obs):
        n = env.n_envs
        if self.x is None or self.x[0].shape[0] != n:
            self.reset(n)
        cmd = np.zeros((n, 3))
        for k in range(3):
            y = obs[:, k, 0:2] * env.scales.acceleration      # own two accelerometers only
            u = np.clip(-self.x[k] @ self.K[k], -self.travel[k], self.travel[k])
            cmd[:, k] = u
            innov = y - self.x[k] @ self.C[2 * k : 2 * k + 2].T
            xn = self.x[k] @ self.A.T + np.outer(u, self.B[:, k]) + innov @ self.L[k].T
            self.x[k] = np.clip(np.nan_to_num(xn), -1e8, 1e8)
        return np.clip(cmd / self.travel, -1.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[12345, 777])
    ap.add_argument("--episodes", type=int, default=48)
    ap.add_argument("--mismatch", type=float, nargs="*", default=[],
                    help="plant_authority_mismatch values (true control influence scale) to stress")
    ap.add_argument("--noise", type=float, default=0.0, help="also run a sensor-noise stress")
    a = ap.parse_args()
    cfg = EnvConfig(episode_duration=2.0, speed_ratio_range=(1.0, 1.5))
    model = AeroelasticModel(GOLAND_WING)
    stored = json.loads(STORED.read_text())
    theta = stored["design_a"]["best_theta"]
    ratio = stored["design_a"]["search"]["chosen_design_ratio"]
    ctrl = LocalFixedController(model, theta, ratio, cfg.control_dt)
    # Linear cross-check through the library's own-command observer model (design at the fixed speed).
    from aegis.analysis.decentralized_robustness import (
        DecentralizedDesign,
        control_authority_margin,
        decentralized_closed_loop_matrix,
    )

    designs = [DecentralizedDesign(ctrl.K[k], ctrl.L[k], (2 * k, 2 * k + 1)) for k in range(3)]
    design_speed = ratio * model.flutter_point().airspeed
    for r in (1.05, 1.25, 1.45):
        speed = r * model.flutter_point().airspeed
        closed = decentralized_closed_loop_matrix(model, designs, speed, cfg.control_dt,
                                                  observer_input="own", design_speed=design_speed)
        sigma = np.log(np.max(np.abs(np.linalg.eigvals(closed)))) / cfg.control_dt
        beta = control_authority_margin(model, designs, speed, cfg.control_dt, observer_input="own",
                                        design_speed=design_speed)
        print(f"linear A @ {r:.2f}: sigma {sigma:+.3f} 1/s, beta* {beta:.3f} (paper convention; "
              f"1-beta* = {1 - beta:.3f})")
    conds = standard_conditions()
    feasible = json.loads((REPO / "paper" / "results.json").read_text())["conditions"]
    feasible = [bool(c["feasible"]) for c in feasible]
    out = {}
    for seed in a.seeds:
        res = evaluate(ctrl, cfg, conds, n_episodes=a.episodes, seed=seed)
        cells = [(c.describe(), float(r.suppression_rate), float(r.divergence_rate)) for c, r in zip(conds, res)]
        healthy = [r for c, r in zip(conds, res) if c.jam_surface < 0]
        hm = float(np.mean([r.suppression_rate for r in healthy])) if all(r.divergence_rate == 0 for r in healthy) else None
        held = sum(1 for f, r in zip(feasible, res) if f and r.divergence_rate == 0)
        out[seed] = {"cells": cells, "healthy_mean": hm, "held": held}
        print(f"seed {seed}: healthy mean {hm}, held {held}/{sum(feasible)}")
        for (lab, s, d), f in zip(cells, feasible):
            print(f"   {lab:28s} decay {s:+.3f} div {d:.2f} {'' if f else '(infeasible)'}")
    if a.noise > 0.0:
        # The default evaluation is deterministic (no gust, no sensor noise), so the seed has no
        # effect on it. Seed-dependent stress: sensor noise on the normalised observation,
        # compared with the objective-matched dLQG under the same noise realisations.
        from dataclasses import replace

        from aegis.control.batched_baselines import BatchedDecentralizedLQG

        tuned = json.loads((REPO / "paper" / "revision" / "objective_matched_dlqg.json").read_text())["best"]["params"]
        speed_range = (model.flutter_point().airspeed, 1.5 * model.flutter_point().airspeed)
        ref = BatchedDecentralizedLQG(model, speed_range, cfg.control_dt, **tuned)
        noisy = replace(cfg, sensor_noise_std=a.noise)
        healthy = [c for c in conds if c.jam_surface < 0]
        for seed in a.seeds:
            for name, c in (("A", ctrl), ("dLQG objective-matched", ref)):
                res = evaluate(c, noisy, healthy, n_episodes=a.episodes, seed=seed)
                print(f"noise {a.noise} seed {seed} {name:24s} decay "
                      + " ".join(f"{r.suppression_rate:+.2f}(D{r.divergence_rate:.2f})" for r in res))
    for scale in a.mismatch:
        from dataclasses import replace

        mism = replace(cfg, plant_authority_mismatch=scale)
        healthy = [c for c in conds if c.jam_surface < 0]
        res = evaluate(ctrl, mism, healthy, n_episodes=a.episodes, seed=a.seeds[0])
        print(f"authority x{scale}: A healthy decay "
              + " ".join(f"{r.suppression_rate:+.2f}(D{r.divergence_rate:.2f})" for r in res))
    return out


if __name__ == "__main__":
    main()
