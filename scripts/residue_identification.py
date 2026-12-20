"""Identification of the control-influence columns b_k(U) from a simulated ground test.

The revision asks how accurately an engineer could identify the modal
control-influence columns ``b_k(U)`` (the quantities in the closed-form credit,
Eq. dk) from a test, and what test length and sensor SNR keep the resulting error
below the levels at which retraining showed no detectable loss (s = 0.3 and 0.6).

Test procedure simulated here (one surface excited at a time)
--------------------------------------------------------------
* Subcritical test speeds U/U_f in {0.5, 0.7, 0.9}.
* Surface k is driven by a periodic multisine on the grid f_m = m / T inside
  1-60 Hz, so every excited line sits on a DFT bin of a T-second record. The
  command has a constant-rate spectrum (amplitude ~ 1/f) and fixed random phases,
  scaled to an rms surface rate of 0.3 rad/s (limit 3.49 rad/s). The actuator's
  first-order lag is applied exactly, so the input spectrum is the true deflection.
  The surface position is taken as measured without noise (LVDT).
* The six station accelerometer channels (forward and aft at each of the three
  stations, i.e. the modal accelerations recovered as in ``aegis.sensors``) are
  recorded at 200 Hz for T seconds. White Gaussian sensor noise is set by an SNR in
  dB per channel, relative to the clean record's power (Parseval over the lines).
* Steady-state periodic response: the transient is assumed to have decayed.

Estimation
----------
On each line, the response is ``Y_l = Phi(w_l) b_k D_l``, with
``Phi(w) = S_acc [A_acc (jwI - A)^{-1} E + M^{-1}]``, where ``E = [0; M^{-1}; 0]``
maps the modal column ``b`` into the state equation. ``Phi`` is linear in ``b``, so
``b_k`` (four modal rows) comes from a weighted real least-squares fit over all
excited lines and channels, with noise variance per channel set by the SNR.

The engineer's model of everything except ``b_k`` is nominal, except that the
structural modal frequencies carry an independent relative error
``eps_i ~ N(0, sigma_f)`` (ground-vibration-test error). Those errors bias the
fit, so they are part of the study. The aerodynamic damping and stiffness are
taken as known; the test does not identify them here.

Speed extrapolation
-------------------
The three columns ``b_k(U_test)`` are fitted, entry by entry, with the law
``b_k(U) = p_k + q_k U^2`` (inertial plus aerodynamic part) and extrapolated to
U/U_f in {1.05, 1.25, 1.45}. In this plant ``p = 0`` exactly (``B = U^2 * const``),
so a non-zero fitted ``p`` would reveal model error.

Metrics (definitions as in sec:credit-sensitivity and
``scripts/credit_sensitivity_structured.py``)
---------------------------------------------------------------------
* ``entry_rel_fro``: ||B_hat - B||_F / ||B||_F.
* ``entry_rel_max``: max |B_hat - B| / |B| over entries with |B| >= 1e-3 max|B|.
* ``s_col``: realised column-structured error scale, sqrt(mean_k e_k^2), with
  e_k = b_k^T b_hat_k / ||b_k||^2 - 1, the best scalar gain error per column. This
  is the ``s`` in ``b_hat_k = b_k (1 + s z_k)``.
* ``residue_rel_max``: max over modes and surfaces of |R_hat - R| / |R| with
  ``R = V^T B`` as in ``AeroelasticModel.modal_residues`` (V the true modes).
  Compared with the paper's sign-flip thresholds s* (iid 1.8%, column rho=0.5 46.5%).
* ``flip_any``: 1 if any residue changes sign.
* ``m``: energy-weighted misattribution along the least-stable open-loop mode at
  72 phases (Eq. misattribution), at U/U_f = 1.25, using the functions of
  ``scripts/credit_sensitivity_structured.py``.

Usage::

    OMP_NUM_THREADS=1 python scripts/residue_identification.py --draws 100
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import eigh  # noqa: E402

from aegis.physics.aeroelastic import AeroelasticModel  # noqa: E402
from aegis.physics.wing import GOLAND_WING  # noqa: E402
from aegis.sensors import SensorArray  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TEST_SPEEDS = (0.5, 0.7, 0.9)
EVAL_SPEEDS = (1.05, 1.25, 1.45)
MISATTRIBUTION_SPEED = 1.25
SAMPLE_RATE = 200.0  # Hz, matches the environment control interval
BAND_HZ = (1.0, 60.0)
RATE_RMS = 0.3  # rad/s, rms surface rate of the excitation
RATE_LIMIT = 3.4907  # rad/s, actuator limit of the Goland surfaces
FREQ_ERRORS = (0.0, 0.01, 0.02)
TEST_LENGTHS = (10.0, 30.0, 60.0)
SNRS_DB = (20.0, 30.0, 40.0)
S_LEVELS = (0.3, 0.6)
S_STAR_IID = 0.0177  # paper/revision/credit_sensitivity_structured.json
S_STAR_COLUMN = 0.4650  # column rho = 0.5, same file


def _load_credit_module():
    path = REPO / "scripts" / "credit_sensitivity_structured.py"
    spec = importlib.util.spec_from_file_location("css_metrics", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------- model matrices
class PlantFamily:
    """Plant state matrices with an optional structural frequency error.

    Aerodynamic blocks are the model's own speed-independent factors, assembled
    exactly as in ``AeroelasticModel.state_space``. Only the structural stiffness
    can be replaced, which is how a ground-test frequency error enters the model.
    """

    def __init__(self, model: AeroelasticModel):
        self.model = model
        self.n = model.n_modes
        self.n_states = model.n_states
        self.n_surfaces = model.n_inputs
        self.inverse_mass = np.linalg.inv(model.mass + model._aero_mass)
        eigenvalues, self.v = eigh(model.stiffness, model.mass)  # V^T M V = I
        self.omega = np.sqrt(np.maximum(eigenvalues, 0.0))
        # State input of a modal column b: x_dot gets M^{-1} b in the modal-rate rows.
        self.input_basis = np.zeros((self.n_states, self.n))
        self.input_basis[self.n : 2 * self.n, :] = self.inverse_mass

    def stiffness(self, relative_error: np.ndarray | None) -> np.ndarray:
        if relative_error is None or not np.any(relative_error):
            return self.model.stiffness
        scale = self.omega * (1.0 + relative_error)
        m = self.model.mass
        return m @ self.v @ np.diag(scale**2) @ self.v.T @ m

    def matrix(self, speed: float, relative_error: np.ndarray | None = None) -> np.ndarray:
        model, n = self.model, self.n
        total_stiffness = self.stiffness(relative_error) + speed**2 * model._aero_stiffness_unit
        damping = model.damping + speed * model._aero_damping_unit
        a = np.zeros((self.n_states, self.n_states))
        a[:n, n : 2 * n] = np.eye(n)
        a[n : 2 * n, :n] = -self.inverse_mass @ total_stiffness
        a[n : 2 * n, n : 2 * n] = -self.inverse_mass @ damping
        a[n : 2 * n, 2 * n :] = self.inverse_mass @ (speed**2 * model._lag_gain_unit)
        a[2 * n :, :n] = speed * model._lag_from_state
        a[2 * n :, n : 2 * n] = model._lag_from_rate
        a[2 * n :, 2 * n :] = -np.diag(speed * model._lag_decay_unit)
        return a


def station_channel_matrix(model: AeroelasticModel) -> np.ndarray:
    """Rows mapping modal acceleration to the six channels (forward, aft per station)."""
    rows = []
    for station in SensorArray(model).stations:
        rows.append(station.plunge_row - station.forward_offset * station.twist_row)
        rows.append(station.plunge_row + station.aft_offset * station.twist_row)
    return np.asarray(rows)


def response_operator(family: PlantFamily, a: np.ndarray, freqs_hz: np.ndarray, sensor: np.ndarray) -> np.ndarray:
    """``Phi[l]`` (channels x modes): response per unit ``b`` and unit deflection at line l."""
    n = family.n
    out = np.zeros((freqs_hz.size, sensor.shape[0], n), dtype=complex)
    for index, freq in enumerate(freqs_hz):
        w = 2.0 * np.pi * freq
        state_response = np.linalg.solve(1j * w * np.eye(family.n_states) - a, family.input_basis)
        acceleration = a[n : 2 * n, :] @ state_response + family.inverse_mass
        out[index] = sensor @ acceleration
    return out


# -------------------------------------------------------------- test design
def test_lines(length_s: float) -> np.ndarray:
    """Excitation frequencies m / T inside the band."""
    low, high = BAND_HZ
    first = int(np.ceil(low * length_s))
    last = int(np.floor(high * length_s))
    return np.arange(first, last + 1) / length_s


def multisine_deflection(freqs: np.ndarray, tau: float) -> np.ndarray:
    """Complex line amplitudes of the measured surface deflection (constant rate)."""
    phases = np.random.default_rng(12345).uniform(0.0, 2.0 * np.pi, size=freqs.size)
    actuator = 1.0 / (1.0 + 1j * 2.0 * np.pi * freqs * tau)
    shape = np.exp(1j * phases) / (2.0 * np.pi * freqs) * actuator
    # Rate amplitude of line l is w_l |D_l| = c |H_l|; choose c for the rms rate.
    scale = RATE_RMS * np.sqrt(2.0 / np.sum(np.abs(actuator) ** 2))
    return scale * shape


def peak_rate(freqs: np.ndarray, deflection: np.ndarray, length_s: float) -> float:
    """Peak surface rate of delta(t) = sum Re(D_l exp(i w_l t)) over one record."""
    t = np.linspace(0.0, length_s, 4096, endpoint=False)
    w = 2.0 * np.pi * freqs
    rate = np.real((1j * w[:, None] * deflection[:, None]) * np.exp(1j * np.outer(w, t))).sum(axis=0)
    return float(np.max(np.abs(rate)))


# ----------------------------------------------------------------- estimation
def estimate_columns(
    phi: np.ndarray,
    deflection: np.ndarray,
    truth_response: np.ndarray,
    n_samples: float,
    snr_db: float,
    rng: np.random.Generator | None,
) -> np.ndarray:
    """Weighted LS for every surface's b_k at one speed. Returns (modes, surfaces).

    ``truth_response``: (lines, channels, surfaces) of the true ``Phi b_k`` per line,
    before multiplying by the deflection. The noise is generated per channel with the
    SNR referenced to the clean record's power, as in the test description.
    """
    n_lines, n_channels, n_surfaces = truth_response.shape
    modes = phi.shape[2]
    estimated = np.zeros((modes, n_surfaces))
    for k in range(n_surfaces):
        clean = truth_response[:, :, k] * deflection[:, None]  # complex line amplitudes
        if rng is None or not np.isfinite(snr_db):
            variance = np.ones(n_channels)
            observed = clean
        else:
            # Amplitude estimator noise: E|eps|^2 = 2 sum|Y|^2 / (N SNR) per channel.
            energy = 2.0 * np.sum(np.abs(clean) ** 2, axis=0)
            variance = energy / (n_samples * 10.0 ** (snr_db / 10.0))
            noise = (
                rng.standard_normal((n_lines, n_channels))
                + 1j * rng.standard_normal((n_lines, n_channels))
            ) * np.sqrt(variance / 2.0)[None, :]
            observed = clean + noise
        weight = 1.0 / np.sqrt(variance)
        design = phi * deflection[:, None, None] * weight[None, :, None]
        rhs = observed * weight[None, :]
        a_real = np.concatenate([design.real, design.imag], axis=0).reshape(-1, modes)
        b_real = np.concatenate([rhs.real, rhs.imag], axis=0).reshape(-1)
        estimated[:, k] = np.linalg.lstsq(a_real, b_real, rcond=None)[0]
    return estimated


def fit_speed_law(speeds: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Entry-wise fit b(U) = p + q U^2 over test speeds. ``columns``: (speeds, modes, surfaces)."""
    design = np.column_stack([np.ones(speeds.size), speeds**2])
    flat = columns.reshape(speeds.size, -1)
    coefficients = np.linalg.lstsq(design, flat, rcond=None)[0]
    return coefficients[0].reshape(columns.shape[1:]), coefficients[1].reshape(columns.shape[1:])


def relative_metrics(truth: np.ndarray, estimate: np.ndarray, v: np.ndarray) -> dict:
    """Error metrics of an estimated column set against the truth at one speed."""
    scale = np.max(np.abs(truth))
    big = np.abs(truth) >= 1.0e-3 * scale
    entry_rel_max = float(np.max(np.abs(estimate - truth)[big] / np.abs(truth)[big]))
    entry_rel_fro = float(np.linalg.norm(estimate - truth) / np.linalg.norm(truth))
    gains = np.einsum("rk,rk->k", truth, estimate) / np.einsum("rk,rk->k", truth, truth) - 1.0
    s_col = float(np.sqrt(np.mean(gains**2)))
    r_true = v.T @ truth
    r_hat = v.T @ estimate
    nonzero = np.abs(r_true) > 1e-12 * np.abs(r_true).max()
    residue_rel = float(np.max(np.abs(r_hat - r_true)[nonzero] / np.abs(r_true)[nonzero]))
    flip = bool(np.any((np.sign(r_hat) != np.sign(r_true)) & nonzero))
    return {
        "entry_rel_max": entry_rel_max,
        "entry_rel_fro": entry_rel_fro,
        "s_col": s_col,
        "residue_rel_max": residue_rel,
        "flip_any": int(flip),
    }


# ----------------------------------------------------------------- campaign
def run_cell(model, family, credit, sensor, flutter, length_s, snr_db, sigma_freq, draws, cell_seed) -> dict:
    freqs = test_lines(length_s)
    tau = model.wing.surfaces[0].actuator_tau
    deflection = multisine_deflection(freqs, tau)
    peak = peak_rate(freqs, deflection, length_s)
    n_samples = SAMPLE_RATE * length_s

    truth = {r: model.control_influence(r * flutter) for r in TEST_SPEEDS + EVAL_SPEEDS}
    true_phi = {r: response_operator(family, family.matrix(r * flutter), freqs, sensor) for r in TEST_SPEEDS}
    truth_response = {
        r: np.einsum("lcj,jk->lck", true_phi[r], truth[r]) for r in TEST_SPEEDS
    }

    extrap_rows = {f"{r:.2f}": [] for r in EVAL_SPEEDS}
    test_rows = {f"{r:.2f}": [] for r in TEST_SPEEDS}
    inertial_fraction, m_values = [], []
    for draw in range(draws):
        rng = np.random.default_rng(cell_seed * 100000 + draw)
        error = sigma_freq * rng.standard_normal(family.n) if sigma_freq > 0 else None
        noise_rng = np.random.default_rng(cell_seed * 100000 + draw + 7)
        columns = []
        for ratio in TEST_SPEEDS:
            speed = ratio * flutter
            phi = response_operator(family, family.matrix(speed, error), freqs, sensor)
            estimate = estimate_columns(
                phi, deflection, truth_response[ratio], n_samples, snr_db,
                noise_rng if np.isfinite(snr_db) else None,
            )
            columns.append(estimate)
            test_rows[f"{ratio:.2f}"].append(relative_metrics(truth[ratio], estimate, family.v))
        stack = np.stack(columns)
        p_fit, q_fit = fit_speed_law(np.asarray(TEST_SPEEDS), stack)
        ref = np.max(np.abs(q_fit)) * MISATTRIBUTION_SPEED**2
        inertial_fraction.append(float(np.max(np.abs(p_fit)) / max(ref, 1e-300)))
        for ratio in EVAL_SPEEDS:
            extrapolated = p_fit + q_fit * ratio**2
            extrap_rows[f"{ratio:.2f}"].append(relative_metrics(truth[ratio], extrapolated, family.v))
            if abs(ratio - MISATTRIBUTION_SPEED) < 1e-12:
                qdot = credit.dominant_modal_rates(model, ratio * flutter)
                m_values.append(float(np.mean(credit.misattribution(qdot, truth[ratio], extrapolated[None]))))

    return {
        "length_s": length_s,
        "snr_db": snr_db,
        "sigma_freq": sigma_freq,
        "draws": draws,
        "lines": int(freqs.size),
        "peak_surface_rate_rad_s": peak,
        "peak_rate_within_limit": bool(peak <= 0.5 * RATE_LIMIT),
        "inertial_over_aero_max_fraction_median": float(np.median(inertial_fraction)),
        "extrapolated": {key: _summarise_rows(rows) for key, rows in extrap_rows.items()},
        "test_speeds": {key: _summarise_rows(rows) for key, rows in test_rows.items()},
        "misattribution_at_1.25": _summarise_values(m_values),
    }


def _summarise_values(values) -> dict:
    arr = np.asarray(values, dtype=float)
    return {"median": float(np.median(arr)), "p95": float(np.percentile(arr, 95)), "mean": float(np.mean(arr))}


def _summarise_rows(rows: list[dict]) -> dict:
    out = {}
    for key in rows[0]:
        out[key] = _summarise_values([row[key] for row in rows]) | {
            "max": float(np.max([row[key] for row in rows]))
        }
    s = np.asarray([row["s_col"] for row in rows])
    out["frac_s_col_le_0.3"] = float(np.mean(s <= S_LEVELS[0]))
    out["frac_s_col_le_0.6"] = float(np.mean(s <= S_LEVELS[1]))
    return out


def validation(model, family, sensor) -> dict:
    """Noise-free, exact-mode identification must recover b_k to discretisation precision."""
    flutter = model.flutter_point().airspeed
    state_gap = max(
        float(np.max(np.abs(family.matrix(r * flutter) - model.state_space(r * flutter).a_matrix)))
        for r in TEST_SPEEDS + EVAL_SPEEDS
    )
    freqs = test_lines(20.0)
    deflection = multisine_deflection(freqs, model.wing.surfaces[0].actuator_tau)
    recovered_test, recovered_extrap = {}, {}
    columns = []
    for ratio in TEST_SPEEDS:
        speed = ratio * flutter
        phi = response_operator(family, family.matrix(speed), freqs, sensor)
        truth = model.control_influence(speed)
        estimate = estimate_columns(phi, deflection, np.einsum("lcj,jk->lck", phi, truth), 1.0, np.inf, None)
        recovered_test[f"{ratio:.2f}"] = float(np.max(np.abs(estimate - truth)) / np.max(np.abs(truth)))
        columns.append(estimate)
    p_fit, q_fit = fit_speed_law(np.asarray(TEST_SPEEDS), np.stack(columns))
    for ratio in EVAL_SPEEDS:
        truth = model.control_influence(ratio * flutter)
        recovered_extrap[f"{ratio:.2f}"] = float(
            np.max(np.abs(p_fit + q_fit * ratio**2 - truth)) / np.max(np.abs(truth))
        )
    return {
        "max_abs_plant_matrix_gap_to_model_state_space": state_gap,
        "relative_b_error_at_test_speeds": recovered_test,
        "relative_b_error_extrapolated": recovered_extrap,
        "fitted_inertial_part_max_abs": float(np.max(np.abs(p_fit))),
    }


def write_table(results: list[dict], path: Path) -> None:
    lines = [
        "% Generated by scripts/residue_identification.py. Do not edit by hand.",
        "% Identified b_k fitted at U/U_f = 0.5--0.9 and extrapolated to 1.05--1.45.",
        "% $s$: realised column-structured error scale, 95th percentile over draws,",
        "% worst of the three evaluation speeds. Probabilities: fraction of draws with",
        "% $s \\le 0.3$ and $s \\le 0.6$ (worst speed). $\\bar m$: energy-weighted misattribution",
        "% at $U/U_f=1.25$, median and 95th percentile.",
        "\\begin{tabular}{rrrrrrrr}",
        "\\toprule",
        "$T$ (s) & SNR (dB) & $\\sigma_f$ (\\%) & $\\|\\hat B-B\\|_F/\\|B\\|_F$ (\\%) & "
        "$s$ (p95) & $\\Pr(s\\le0.3)$ & $\\Pr(s\\le0.6)$ & $\\bar m$ (med / p95, \\%) \\\\",
        "\\midrule",
    ]
    for row in results:
        worst_s = max(row["extrapolated"][f"{r:.2f}"]["s_col"]["p95"] for r in EVAL_SPEEDS)
        p03 = min(row["extrapolated"][f"{r:.2f}"]["frac_s_col_le_0.3"] for r in EVAL_SPEEDS)
        p06 = min(row["extrapolated"][f"{r:.2f}"]["frac_s_col_le_0.6"] for r in EVAL_SPEEDS)
        fro = row["extrapolated"]["1.25"]["entry_rel_fro"]["median"]
        mis = row["misattribution_at_1.25"]
        lines.append(
            f"{row['length_s']:.0f} & {row['snr_db']:.0f} & {row['sigma_freq'] * 100:.0f} & "
            f"{fro * 100:.1f} & {worst_s:.3f} & {p03:.2f} & {p06:.2f} & "
            f"{mis['median'] * 100:.2f} / {mis['p95'] * 100:.1f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--out", type=Path, default=REPO / "paper/revision/residue_id.json")
    parser.add_argument("--table", type=Path, default=REPO / "paper/revision/tab_residue_id.tex")
    parser.add_argument("--quick", action="store_true", help="validation plus the T=10 s row only")
    args = parser.parse_args()

    start = time.time()
    model = AeroelasticModel(GOLAND_WING, 1.225)
    family = PlantFamily(model)
    sensor = station_channel_matrix(model)
    credit = _load_credit_module()
    flutter = model.flutter_point().airspeed

    check = validation(model, family, sensor)
    print("validation:", json.dumps(check), flush=True)

    lengths = (10.0,) if args.quick else TEST_LENGTHS
    results = []
    index = 0
    for sigma_freq in FREQ_ERRORS:
        for length_s in lengths:
            for snr in SNRS_DB:
                index += 1
                row = run_cell(model, family, credit, sensor, flutter, length_s, snr,
                               sigma_freq, args.draws, cell_seed=index)
                results.append(row)
                worst = max(row["extrapolated"][f"{r:.2f}"]["s_col"]["p95"] for r in EVAL_SPEEDS)
                print(f"T={length_s:>4.0f}s SNR={snr:>3.0f}dB sigma_f={sigma_freq:.2f}: "
                      f"s_col p95 (worst speed)={worst:.3f}  "
                      f"m median={row['misattribution_at_1.25']['median']:.4f}  "
                      f"[{time.time() - start:.0f}s]", flush=True)

    reference = run_cell(model, family, credit, sensor, flutter, 60.0, np.inf, 0.0, 1, cell_seed=0)
    payload = {
        "description": "Identification of b_k(U) from simulated ground tests; scripts/residue_identification.py",
        "flutter_airspeed": flutter,
        "test_speeds": list(TEST_SPEEDS),
        "eval_speeds": list(EVAL_SPEEDS),
        "band_hz": list(BAND_HZ),
        "sample_rate_hz": SAMPLE_RATE,
        "rate_rms_rad_s": RATE_RMS,
        "s_levels": list(S_LEVELS),
        "s_star_iid": S_STAR_IID,
        "s_star_column_rho05": S_STAR_COLUMN,
        "validation": check,
        "noise_free_reference": reference,
        "cells": results,
        "runtime_s": time.time() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    write_table(results, args.table)
    print(f"wrote {args.out} and {args.table} in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
