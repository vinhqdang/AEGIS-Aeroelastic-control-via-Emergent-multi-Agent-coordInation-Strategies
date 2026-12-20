"""Open-loop eigen-check of the three-surface linear UVLM model and its Krylov ROM.

For each requested speed the coupled aeroelastic system is re-scaled by SHARPy
(``linear_system.update(U)``), converted to continuous time with the physical
step ``dt = dt_tau * L / U`` (``L`` = ``ScalingFacts['length']``), and its least
stable oscillatory eigenvalue is tracked. Full systems (thousands of states) are
analysed with a shift-invert sparse solver around the target frequency; reduced
systems with a dense solver. The flutter speed is the first upward crossing of
the maximum oscillatory real part.

Usage (SHARPy interpreter)::

    python sharpy/uvlm_rom_check.py --modes 8 --krylov-order 12 --krylov-freqs 0 0.46 \\
        --speeds 120 137.35 154.46 --cores 2 --workdir <dir> --out <json>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uvlm_aegis_layout as layout  # noqa: E402


def as_dense(matrix) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        return np.asarray(matrix.toarray())
    return np.asarray(matrix)


def continuous_modes(A_d: np.ndarray, dt: float, sigma_hz: float | None = None,
                     k: int = 24):
    """Continuous eigenvalues from a discrete matrix.

    Dense for small systems; shift-invert around the frequency ``sigma_hz`` (rad/s)
    for large ones. Returns eigenvalues ``lam`` (1/s) of the continuous system.
    """
    import scipy.linalg as sla
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    n = A_d.shape[0]
    if n <= 900 or sigma_hz is None:
        mu = sla.eigvals(A_d)
    else:
        target = np.exp(1j * sigma_hz * dt)
        mu, _ = spl.eigs(sp.csr_matrix(A_d), k=k, sigma=target, which="LM")
    lam = np.log(mu.astype(complex)) / dt
    return lam


def least_stable_oscillatory(lam: np.ndarray):
    osc = np.abs(lam.imag) > 1e-6
    if not osc.any():
        return float("-inf"), 0.0
    lam_o = lam[osc]
    k = int(np.argmax(lam_o.real))
    return float(lam_o[k].real), float(abs(lam_o[k].imag))


def analyse(ls, speeds, dt_tau: float, length: float, sigma_guess: float,
            use_sparse: bool):
    rows = []
    for u in speeds:
        ss = ls.update(float(u))
        A = as_dense(ss.A)
        dt = dt_tau * length / float(u)
        lam = continuous_modes(A, dt, sigma_hz=sigma_guess if use_sparse else None)
        growth, omega = least_stable_oscillatory(lam)
        rows.append({"speed": float(u), "max_real_osc": growth, "omega": omega,
                     "max_real_all": float(lam.real.max())})
    return rows


def flutter_crossing(rows):
    for a, b in zip(rows[:-1], rows[1:]):
        if a["max_real_osc"] <= 0.0 < b["max_real_osc"]:
            w = -a["max_real_osc"] / (b["max_real_osc"] - a["max_real_osc"])
            speed = a["speed"] + w * (b["speed"] - a["speed"])
            omega = a["omega"] + w * (b["omega"] - a["omega"])
            return float(speed), float(omega)
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", type=int, default=8)
    parser.add_argument("--chordwise", type=int, default=16)
    parser.add_argument("--spanwise", type=int, default=32)
    parser.add_argument("--wake-factor", type=int, default=10)
    parser.add_argument("--density", type=float, default=1.225)
    parser.add_argument("--krylov-order", type=int, default=0)
    parser.add_argument("--krylov-freqs", type=float, nargs="+", default=[0.0])
    parser.add_argument("--speeds", type=float, nargs="+",
                        default=list(np.arange(120.0, 190.0 + 1e-9, 2.0)))
    parser.add_argument("--sigma-hz", type=float, default=69.3,
                        help="target angular frequency (rad/s) for shift-invert")
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--workdir", default="uvlm_rom_cases")
    parser.add_argument("--out", default="uvlm_rom_check.json")
    args = parser.parse_args()

    args.krylov_freqs = args.krylov_freqs
    data, wing, route = layout.assemble(args)
    ls = data.linear.linear_system
    length = float(ls.uvlm.sys.ScalingFacts["length"])
    dt_tau = float(ls.ss.dt)
    full = ls.ss.states > 900 and args.krylov_order == 0
    print(f"states: {ls.ss.states}  inputs: {ls.ss.inputs}  outputs: {ls.ss.outputs}  "
          f"dt_tau: {dt_tau}  L: {length}", flush=True)

    sigma = args.sigma_hz if full else None
    rows = analyse(ls, args.speeds, dt_tau, length, sigma_guess=args.sigma_hz,
                   use_sparse=full)
    speed, omega = flutter_crossing(rows)
    for r in rows:
        print(f"  U={r['speed']:8.2f}  max Re(osc)={r['max_real_osc']:+10.4f}  "
              f"omega={r['omega']:9.3f}  max Re(all)={r['max_real_all']:+10.4f}")
    print(f"flutter speed: {speed}  omega: {omega}", flush=True)
    out = {
        "modes": args.modes,
        "chordwise": args.chordwise,
        "spanwise": args.spanwise,
        "krylov_order": args.krylov_order,
        "krylov_freqs": args.krylov_freqs,
        "states": int(ls.ss.states),
        "inputs": int(ls.ss.inputs),
        "outputs": int(ls.ss.outputs),
        "uvlm_states": int(ls.uvlm.ss.states),
        "dt_tau": dt_tau,
        "length": length,
        "full_shift_invert": bool(full),
        "rows": rows,
        "flutter_speed": speed,
        "flutter_omega": omega,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
