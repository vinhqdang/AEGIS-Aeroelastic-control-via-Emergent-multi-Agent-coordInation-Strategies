"""Healthy decay of the implemented (gain-scheduled) decentralised LQG at
1.45 Uf against the initial tip-plunge amplitude.

The linearised stability analysis designs the decentralised LQG at each
evaluation speed; the evaluated controller instead interpolates between nine
design speeds. This check asks whether the evaluated controller's growth at
1.45 Uf is a large-amplitude (saturation) effect or present at small amplitude.

Usage::

    PYTHONPATH=$PWD python scripts/dlqg_amplitude_check.py \
        --out paper/revision/dlqg_amplitude.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aegis.control.batched_baselines import BatchedDecentralizedLQG
from aegis.envs.flutter_marl import EnvConfig
from aegis.learning.evaluate import EvalCondition, evaluate
from aegis.physics.aeroelastic import AeroelasticModel
from aegis.physics.wing import GOLAND_WING

SPEED_RATIO_RANGE = (1.0, 1.5)
AMPLITUDES = (0.05, 0.02, 0.005, 0.001, 0.0001)
TUNED = Path("paper/revision/objective_matched_dlqg.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("paper/revision/dlqg_amplitude.json"))
    parser.add_argument("--episodes", type=int, default=16)
    args = parser.parse_args()

    config = EnvConfig(episode_duration=2.0, speed_ratio_range=SPEED_RATIO_RANGE)
    model = AeroelasticModel(GOLAND_WING)
    flutter = model.flutter_point().airspeed
    speed_range = (flutter * SPEED_RATIO_RANGE[0], flutter * SPEED_RATIO_RANGE[1])
    tuned = json.loads(TUNED.read_text())["best"]["params"]
    controllers = {
        "dlqg_local": BatchedDecentralizedLQG(model, speed_range, config.control_dt),
        "dlqg_objective": BatchedDecentralizedLQG(model, speed_range, config.control_dt, **tuned),
    }
    rows = []
    for name, controller in controllers.items():
        for amplitude in AMPLITUDES:
            result = evaluate(controller, config, [EvalCondition(1.45)],
                              n_episodes=args.episodes, initial_tip_plunge=amplitude)[0]
            rows.append({"controller": name, "initial_tip_plunge_m": amplitude,
                         "decay_rate": result.suppression_rate,
                         "divergence_rate": result.divergence_rate,
                         "rms_deflection_rad": result.rms_deflection})
            print(f"{name:15s} {amplitude:8.4f} m  decay={result.suppression_rate:+.3f}  "
                  f"div={result.divergence_rate:.2f}")
    args.out.write_text(json.dumps({"speed_ratio": 1.45, "rows": rows}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
