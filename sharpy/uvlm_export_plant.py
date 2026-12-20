"""Export the three-surface linear UVLM aeroelastic plant for closed-loop simulation.

For each requested airspeed the coupled aeroelastic system is re-scaled by SHARPy
(``linear_system.update(U)``) and the following are written to one ``.npz``:

* ``A_<i>``, ``B_<i>`` (6 flap-deflection columns then 6 flap-rate columns, in the
  SHARPy surface order: right-half surfaces 0-2, left-half surfaces 3-5),
  ``Cq_<i>``, ``Cqd_<i>``, ``Dq_<i>``, ``Dqd_<i>``: discrete-time matrices with
  step ``dt_<i>`` (physical seconds, ``dt_tau * L / U``).
* ``modal_U`` (physical DOF per modal coordinate), ``node_xyz`` (undeformed nodes),
  ``modal_omega`` (undamped structural frequencies, rad/s).
* index ranges of the modal states ``q`` and ``q_dot`` inside the state vector.

Usage (SHARPy interpreter)::

    python sharpy/uvlm_export_plant.py --krylov-order 12 --speeds 135.4 154.35 \\
        --cores 2 --workdir <dir> --out-npz <file> --out-json <file>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uvlm_aegis_layout as layout  # noqa: E402
from uvlm_rom_check import as_dense  # noqa: E402

_VAR = re.compile(r"\((?:State|Input|Output)Variable: (\w+), size: (\d+), index: \d+, "
                  r"starting at: (\d+), finishing at: (\d+)\)")


def parse_variables(vector) -> dict:
    found = {}
    for item in vector.vector_variables:
        match = _VAR.search(str(item))
        if match is None:
            raise RuntimeError(f"cannot parse variable: {item}")
        name, _, start, end = match.group(1), match.group(2), match.group(3), match.group(4)
        found[name] = (int(start), int(end))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", type=int, default=8)
    parser.add_argument("--chordwise", type=int, default=16)
    parser.add_argument("--spanwise", type=int, default=32)
    parser.add_argument("--wake-factor", type=int, default=10)
    parser.add_argument("--density", type=float, default=1.225)
    parser.add_argument("--krylov-order", type=int, default=12)
    parser.add_argument("--krylov-freqs", type=float, nargs="+", default=[0.0])
    parser.add_argument("--speeds", type=float, nargs="+", required=True)
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--workdir", default="uvlm_export_cases")
    parser.add_argument("--out-npz", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    data, wing, route = layout.assemble(args)
    ls = data.linear.linear_system
    length = float(ls.uvlm.sys.ScalingFacts["length"])
    dt_tau = float(ls.ss.dt)

    arrays = {}
    speed_meta = []
    state_index = None
    input_index = None
    for i, speed in enumerate(args.speeds):
        ss = ls.update(float(speed))
        A = as_dense(ss.A)
        B = as_dense(ss.B)
        C = as_dense(ss.C)
        D = as_dense(ss.D)
        if i == 0:
            states = parse_variables(ss.state_variables)
            inputs = parse_variables(ss.input_variables)
            outputs = parse_variables(ss.output_variables)
            state_index = {k: list(v) for k, v in states.items()}
            input_index = {k: list(v) for k, v in inputs.items()}
            output_index = {k: list(v) for k, v in outputs.items()}
            assert inputs["control_surface_deflection"][1] - inputs["control_surface_deflection"][0] == 6
        cs = list(range(*inputs["control_surface_deflection"]))
        cs_dot = list(range(*inputs["dot_control_surface_deflection"]))
        q_out = list(range(*outputs["q"]))
        qd_out = list(range(*outputs["q_dot"]))
        dt = dt_tau * length / float(speed)
        # Structural (beam-only) frequencies at this speed, rad/s. Speed-independent
        # in principle; stored per speed as a consistency check against AEGIS.
        beam_A = as_dense(ls.beam.ss.A)
        angles = np.abs(np.angle(np.linalg.eigvals(beam_A)))
        # Each mode appears as a conjugate pair, so keep every second value.
        omega_beam = np.sort(angles[angles > 1e-9]) / dt_tau * float(speed) / length
        arrays[f"omega_{i}"] = omega_beam[::2]
        print(f"  beam omega (rad/s): {np.round(omega_beam[::2], 3)}", flush=True)
        arrays[f"A_{i}"] = A
        arrays[f"Bdefl_{i}"] = B[:, cs]
        arrays[f"Bdot_{i}"] = B[:, cs_dot]
        arrays[f"Cq_{i}"] = C[q_out, :]
        arrays[f"Cqd_{i}"] = C[qd_out, :]
        arrays[f"Dq_{i}"] = D[q_out][:, cs + cs_dot]
        arrays[f"Dqd_{i}"] = D[qd_out][:, cs + cs_dot]
        arrays[f"dt_{i}"] = np.asarray(dt)
        speed_meta.append({"index": i, "speed": float(speed), "dt": dt,
                           "states": int(A.shape[0])})
        print(f"U={speed:.3f} states={A.shape[0]} dt={dt:.6e}", flush=True)

    # Physical structure: modal shapes and node coordinates for the sensor maps.
    modal_U = np.asarray(ls.beam.sys.U)
    import h5py
    fem = sorted(Path(route).glob("*.fem.h5"))[0]
    with h5py.File(fem, "r") as h:
        node_xyz = np.asarray(h["coordinates"][:])
    omega = None
    for attr in ("eigenvalues",):
        value = getattr(data.structure, attr, None)
        if value is not None:
            omega = np.sqrt(np.abs(np.real(np.asarray(value))))
            break

    arrays["modal_U"] = modal_U
    arrays["node_xyz"] = node_xyz
    if omega is not None:
        arrays["modal_omega_raw"] = omega
    np.savez(args.out_npz, **arrays)

    meta = {
        "route": route,
        "krylov_order": args.krylov_order,
        "krylov_freqs": args.krylov_freqs,
        "modes": args.modes,
        "chordwise": args.chordwise,
        "spanwise": args.spanwise,
        "dt_tau": dt_tau,
        "length": length,
        "state_index": state_index,
        "input_index": input_index,
        "output_index": output_index,
        "speeds": speed_meta,
        "modal_U_shape": list(modal_U.shape),
        "node_xyz_shape": list(node_xyz.shape),
        "modal_omega_available": omega is not None,
        "modal_omega_raw": None if omega is None else omega.tolist(),
        "elements_per_half": int(wing.num_elem_surf),
    }
    Path(args.out_json).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"wrote {args.out_npz} and {args.out_json}")


if __name__ == "__main__":
    main()
