"""Flap-to-tip-plunge frequency response of the UVLM plant and of the strip-theory plant.

For each of the three surfaces, the response of the tip plunge to a unit sinusoidal flap
deflection (deflection and deflection-rate aerodynamics together) at the UVLM flutter
frequency, at U/U_f = 1.05, 1.25 and 1.45 of each plant's own flutter speed. Uses only the
exported UVLM plant (paper/revision/uvlm_plant_rom12.*) and the AEGIS model; no SHARPy.

Writes paper/revision/uvlm_flap_phase.json.

Usage::

    python scripts/uvlm_flap_phase.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import uvlm_closed_loop as C  # noqa: E402
from aegis.physics.aeroelastic import AeroelasticModel  # noqa: E402
from aegis.physics.modes import bending_shape  # noqa: E402
from aegis.physics.wing import GOLAND_WING  # noqa: E402

NPZ = REPO / "paper" / "revision" / "uvlm_plant_rom12.npz"
META = REPO / "paper" / "revision" / "uvlm_plant_rom12_meta.json"
SPEEDS = {2: 1.05, 3: 1.25, 4: 1.45}  # export index -> U / U_f


def main() -> None:
    meta = json.loads(META.read_text(encoding="utf-8"))
    omega = float(meta["flutter_omega_rom"])
    model = AeroelasticModel(GOLAND_WING)
    tip_modes = np.array([bending_shape(np.array([GOLAND_WING.semispan]), GOLAND_WING.semispan,
                                        k + 1)[0] for k in range(2)])
    out = {"omega_rad_s": omega, "convention": "tip plunge (m, positive down) per rad of flap "
           "deflection; phase in degrees", "speeds": {}}
    for index, ratio in SPEEDS.items():
        plant = C.UVLMPlant(NPZ, META, index, 1.0)
        n = plant.n
        response = np.linalg.solve(1j * omega * np.eye(n) - plant.Ac,
                                   plant.Bc[:, :3] + 1j * omega * plant.Bc[:, 3:])
        uvlm = plant.P_tip @ response[plant.qi, :]
        ss = model.state_space(ratio * C.AEGIS_FLUTTER_SPEED)
        response = np.linalg.solve(1j * omega * np.eye(ss.a_matrix.shape[0]) - ss.a_matrix,
                                   ss.control_matrix)
        strip = tip_modes @ response[:2, :]
        lag = np.angle(strip / uvlm, deg=True)
        out["speeds"][f"{ratio:.2f}"] = {
            "uvlm_magnitude": np.abs(uvlm).tolist(),
            "uvlm_phase_deg": np.angle(uvlm, deg=True).tolist(),
            "strip_magnitude": np.abs(strip).tolist(),
            "strip_phase_deg": np.angle(strip, deg=True).tolist(),
            "strip_minus_uvlm_phase_deg": lag.tolist(),
        }
        print(f"U/U_f={ratio:.2f}  UVLM |G| {np.round(np.abs(uvlm), 3)} "
              f"phase {np.round(np.angle(uvlm, deg=True))}  strip |G| {np.round(np.abs(strip), 3)} "
              f"phase {np.round(np.angle(strip, deg=True))}  strip-UVLM {np.round(lag)}")
    path = REPO / "paper" / "revision" / "uvlm_flap_phase.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
