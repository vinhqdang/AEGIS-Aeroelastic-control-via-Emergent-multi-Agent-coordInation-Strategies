"""Structured and correlated control-influence identification error.

``scripts/credit_sensitivity.py`` models identification error as independent
noise on each entry of the control-influence matrix ``B``. A structured error
(a wrong per-surface effectiveness, a wrong modal force, a rank-one error
shared across modes and surfaces, or a wrong flap hinge station) need not look
like that. This script asks, for each of several error models, how often at
least one modal residue ``v_r^T b_k`` changes sign as the error magnitude ``s``
grows.

Definitions reproduced from the existing analysis:

* residues are ``V^T B`` with ``V`` the mass-normalised eigenvectors of
  ``(K, M)``, exactly as ``AeroelasticModel.modal_residues`` forms them;
* all ``n_modes x n_surfaces`` residues are considered;
* ``B(U) = U^2 * unit``, so every residue is a positive multiple of ``U^2``
  times a speed-independent quantity. Multiplicative errors therefore give
  speed-invariant sign-flip probabilities. The three speed columns are
  computed, not assumed, and are expected to coincide.

Error models (``s`` is the relative error magnitude, ``z`` standard normal):

1. ``iid``: ``B_ik * (1 + s z_ik)``, independent per entry (baseline).
2. ``column``: surface effectiveness error ``B_:k * (1 + s z_k)`` with
   ``z ~ N(0, R)``, ``R_kl = rho^|k-l|``, ``rho`` in {0, 0.5, 0.9}.
3. ``row``: modal-force error ``B_r: * (1 + s z_r)``, ``z`` iid.
4. ``lowrank``: ``B + s * ||B||_F / sqrt(n m) * u v^T`` with ``u``, ``v``
   standard normal, so the perturbation is correlated across modes and surfaces.
5. ``hinge``: physical flap hinge error. The hinge angle
   ``theta = arccos(1 - 2 h)`` of each surface is perturbed as
   ``theta (1 + s z_k)``, the flap derivatives are recomputed with
   ``aegis.physics.thin_airfoil.flap_derivatives``, and the surface's column
   of ``B`` is rebuilt from the model's own strip weights and modal rows.

Monte Carlo uses ``numpy.random.default_rng(0)`` with 10,000 draws per
setting. Each model draws its base variates once, so the curves use common
random numbers across ``s``.

Usage::

    OMP_NUM_THREADS=1 python scripts/credit_sensitivity_structured.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, eigh

from aegis.physics.aeroelastic import AeroelasticModel
from aegis.physics.thin_airfoil import flap_derivatives
from aegis.physics.wing import GOLAND_WING

REPO_ROOT = Path(__file__).resolve().parents[1]

N_DRAWS = 10_000
SEED = 0
S_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)
SPEED_RATIOS = (1.05, 1.25, 1.45)
RHOS = (0.0, 0.5, 0.9)
THRESHOLD = 0.05
HINGE_ANGLE_CLIP = 0.02  # radians, keeps hinge angle strictly inside (0, pi)
N_PHASES = 72  # phases of the dominant open-loop mode used for misattribution
MISATTRIBUTION_THRESHOLD = 0.05

#: Display name for each error model, in plotting order.
MODEL_LABELS = {
    "iid": "iid entries (baseline)",
    "column_rho0.0": r"column, $\rho=0$",
    "column_rho0.5": r"column, $\rho=0.5$",
    "column_rho0.9": r"column, $\rho=0.9$",
    "row": "modal-force (row)",
    "lowrank": r"low-rank $u v^\top$",
    "hinge": "flap hinge angle",
}


def _load_existing():
    """Import the existing analysis so its fragility definition is reused exactly."""
    path = REPO_ROOT / "scripts" / "credit_sensitivity.py"
    spec = importlib.util.spec_from_file_location("credit_sensitivity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- consistency
def consistency_check(model: AeroelasticModel, flutter: float, v: np.ndarray) -> dict:
    """Reproduce the existing headline numbers and reconcile their definitions."""
    existing = _load_existing()
    report = existing.fragility_report(model, list(SPEED_RATIOS))
    rows = [(key, row) for key, rs in report.items() for row in rs]
    key, most = min(rows, key=lambda kr: kr[1]["relative_noise_at_sign_flip"])
    fragile_by_speed = {
        k: min(rs, key=lambda r: r["relative_noise_at_sign_flip"])[
            "relative_noise_at_sign_flip"
        ]
        for k, rs in report.items()
    }

    # Uniform per-surface scale error on B: residues scale by (1 + e). First
    # e (scanning from 0 downward) at which any residue flips sign.
    speed = SPEED_RATIOS[1] * flutter
    b = model.control_influence(speed)
    r0 = v.T @ b
    es = np.linspace(0.0, -1.5, 150_001)
    flips = np.any(
        np.sign((1.0 + es)[:, None, None] * r0[None]) != np.sign(r0)[None], axis=(1, 2)
    )
    uniform_first = float(es[np.argmax(flips)])

    # Single-entry multiplicative error on B: residue (r, k) changes by
    # V_ir B_ik e, so its sign flips at e = -R_rk / (V_ir B_ik).
    best = (np.inf, None)
    n, m = r0.shape
    for r in range(n):
        for k in range(m):
            for i in range(n):
                coeff = v[i, r] * b[i, k]
                if coeff == 0.0:
                    continue
                e_star = -r0[r, k] / coeff
                if abs(e_star) < best[0]:
                    best = (abs(e_star), (r, k, i, float(e_star)))

    return {
        "existing_most_fragile": {
            "speed_key": key,
            "mode": most["mode"],
            "surface": most["surface"],
            "residue": most["residue"],
            "relative_noise_at_sign_flip": most["relative_noise_at_sign_flip"],
        },
        "existing_most_fragile_by_speed": fragile_by_speed,
        "uniform_scale_first_flip_e": uniform_first,
        "single_B_entry_min_relative_error_to_flip": {
            "value": best[0],
            "residue_mode_surface": [best[1][0], best[1][1]],
            "perturbed_B_mode": best[1][2],
            "signed_relative_error": best[1][3],
        },
    }


# ------------------------------------------------------------- error models
def _chol_corr(m: int, rho: float) -> np.ndarray:
    idx = np.arange(m)
    corr = rho ** np.abs(idx[:, None] - idx[None, :])
    return cholesky(corr, lower=True)


def _hinge_columns(model: AeroelasticModel, h_noise: np.ndarray, s: float) -> np.ndarray:
    """Unit-speed control columns with each surface's hinge angle perturbed.

    Returns shape (N, n_modes, n_surfaces), the B/U^2 analogue of
    ``AeroelasticModel._assemble_control``.
    """
    wing = model.wing
    weights = model.surface_strip_weights  # (n_surfaces, n_strips)
    plunge_k = weights @ model._plunge_rows  # (n_surfaces, n_modes)
    twist_k = weights @ model._twist_rows
    n_draws, n_surf = h_noise.shape
    cols = np.empty((n_draws, model.n_modes, n_surf))
    for k, surface in enumerate(wing.surfaces):
        theta0 = np.arccos(1.0 - 2.0 * surface.hinge_frac)
        theta = np.clip(
            theta0 * (1.0 + s * h_noise[:, k]), HINGE_ANGLE_CLIP, np.pi - HINGE_ANGLE_CLIP
        )
        hinge = 0.5 * (1.0 - np.cos(theta))
        for j in range(n_draws):
            d = flap_derivatives(float(hinge[j]), wing.ea_frac)
            cols[j, :, k] = 0.5 * model.density * (
                -wing.chord * d.cl_delta * plunge_k[k]
                + wing.chord**2 * d.cm_delta_elastic_axis * twist_k[k]
            )
    return cols


def perturbed_B(
    model: AeroelasticModel,
    name: str,
    b: np.ndarray,
    speed: float,
    s: float,
    base: dict,
) -> np.ndarray:
    """Error-perturbed control matrices, shape (N, n_modes, n_surfaces)."""
    if name == "iid":
        return b[None] * (1.0 + s * base["iid"])
    if name.startswith("column"):
        return b[None] * (1.0 + s * base[name])[:, None, :]
    if name == "row":
        return b[None] * (1.0 + s * base["row"])[:, :, None]
    if name == "lowrank":
        rms = np.linalg.norm(b) / np.sqrt(b.size)
        u, w = base["lowrank"]
        return b[None] + s * rms * u[:, :, None] * w[:, None, :]
    if name == "hinge":
        return speed**2 * _hinge_columns(model, base["hinge"], s)
    raise ValueError(name)


def make_base_draws(model: AeroelasticModel) -> dict[str, dict]:
    """Base variates per model, drawn once from default_rng(SEED) each."""
    n, m = model.n_modes, model.n_inputs
    out: dict[str, dict] = {}
    rng = np.random.default_rng(SEED)
    out["iid"] = {"iid": rng.standard_normal((N_DRAWS, n, m))}
    for rho in RHOS:
        rng = np.random.default_rng(SEED)
        g = rng.standard_normal((N_DRAWS, m))
        z = g @ _chol_corr(m, rho).T
        out[f"column_rho{rho}"] = {f"column_rho{rho}": z}
    rng = np.random.default_rng(SEED)
    out["row"] = {"row": rng.standard_normal((N_DRAWS, n))}
    rng = np.random.default_rng(SEED)
    out["lowrank"] = {"lowrank": (rng.standard_normal((N_DRAWS, n)),
                                  rng.standard_normal((N_DRAWS, m)))}
    rng = np.random.default_rng(SEED)
    out["hinge"] = {"hinge": rng.standard_normal((N_DRAWS, m))}
    return out


def flip_mask(r_err: np.ndarray, r0: np.ndarray) -> np.ndarray:
    """Boolean (N, n_modes, n_surfaces): residue sign differs from nominal."""
    tol = 1e-12 * np.abs(r0).max()
    nonzero = np.abs(r0) > tol
    return (np.sign(r_err) != np.sign(r0)[None]) & nonzero[None]


def interpolated_s_star(s_grid, probs, threshold: float = THRESHOLD) -> float | None:
    """Smallest s with probs >= threshold, linearly interpolated from (0, 0)."""
    xs = np.concatenate([[0.0], np.asarray(s_grid, dtype=float)])
    ps = np.concatenate([[0.0], np.asarray(probs, dtype=float)])
    above = np.nonzero(ps >= threshold)[0]
    if above.size == 0:
        return None
    i = above[0]
    x0, x1, p0, p1 = xs[i - 1], xs[i], ps[i - 1], ps[i]
    if p1 == p0:
        return float(x1)
    return float(x0 + (threshold - p0) * (x1 - x0) / (p1 - p0))


def dominant_modal_rates(model: AeroelasticModel, speed: float) -> np.ndarray:
    """Modal-rate phasors of the least-stable open-loop mode, shape (N_PHASES, n_modes).

    Takes the open-loop eigenvalue with the largest real part, and returns
    qdot(phi) = Re(v e^{i phi})[n:2n] over N_PHASES equally spaced phases,
    normalised to unit Euclidean norm (sign and misattribution fractions are
    scale-free).
    """
    n = model.n_modes
    eigenvalues, eigenvectors = np.linalg.eig(model.state_space(speed).a_matrix)
    v = eigenvectors[:, int(np.argmax(eigenvalues.real))]
    phases = 2.0 * np.pi * np.arange(N_PHASES) / N_PHASES
    phasors = np.real(v[None, :] * np.exp(1j * phases)[:, None])
    qdot = phasors[:, n : 2 * n]
    return qdot / np.linalg.norm(qdot)


def misattribution(qdot: np.ndarray, b: np.ndarray, b_err: np.ndarray) -> np.ndarray:
    """Energy-weighted misattribution fraction per draw, shape (N,).

    c_k(phi) = qdot^T b_k is the true per-unit-deflection credit; the perturbed
    credit uses ``b_err``. m = sum |c| 1[sign differs] / sum |c|, over phases
    and surfaces.
    """
    c = qdot @ b  # (P, m)
    c_hat = np.einsum("pn,Nnk->Npk", qdot, b_err)
    weight = np.abs(c)
    wrong = (np.sign(c_hat) != np.sign(c)[None]) * weight[None]
    return wrong.sum(axis=(1, 2)) / weight.sum()


# -------------------------------------------------------------------- main
def run(model: AeroelasticModel) -> dict:
    flutter = model.flutter_point().airspeed
    _, v = eigh(model.stiffness, model.mass)
    freqs = model.structural_frequencies

    # Check the residue construction used here against the library's own.
    speed0 = SPEED_RATIOS[0] * flutter
    if not np.allclose(v.T @ model.control_influence(speed0), model.modal_residues(speed0)):
        raise RuntimeError("residue construction does not match modal_residues")

    check = consistency_check(model, flutter, v)
    print("Consistency check (existing definitions):")
    fm = check["existing_most_fragile"]
    print(
        f"  most fragile entry: mode {fm['mode']}, surface {fm['surface']}, "
        f"row-scaled threshold {fm['relative_noise_at_sign_flip'] * 100:.2f}%"
    )
    print(
        "  by speed:",
        {k: f"{v_ * 100:.2f}%" for k, v_ in check["existing_most_fragile_by_speed"].items()},
    )
    print(f"  uniform per-surface scale: first sign flip at e = {check['uniform_scale_first_flip_e']:.5f}")
    sb = check["single_B_entry_min_relative_error_to_flip"]
    print(
        f"  single B entry (multiplicative): min flip error {sb['value'] * 100:.1f}% "
        f"(residue mode {sb['residue_mode_surface'][0]}, surface {sb['residue_mode_surface'][1]}, "
        f"perturbed B mode {sb['perturbed_B_mode']})"
    )

    base_all = make_base_draws(model)
    models = list(MODEL_LABELS)
    results: dict[str, dict] = {m: {} for m in models}
    n, m = model.n_modes, model.n_inputs

    for ratio in SPEED_RATIOS:
        speed = ratio * flutter
        b = model.control_influence(speed)
        r0 = v.T @ b
        qdot = dominant_modal_rates(model, speed)
        eig_all = np.linalg.eigvals(model.state_space(speed).a_matrix)
        lead = eig_all[np.argmax(eig_all.real)]
        print(f"  U={ratio:.2f}Uf dominant open-loop mode: "
              f"{lead.real:+.3f} {lead.imag:+.2f}i 1/s, |omega| = {abs(lead.imag):.2f} rad/s")
        for name in models:
            base = base_all[name]
            probs, pair_counts = [], {}
            mis_mean, mis_p95 = [], []
            for s in S_GRID:
                b_err = perturbed_B(model, name, b, speed, s, base)
                r_err = np.einsum("ri,Nik->Nrk", v.T, b_err)
                flips = flip_mask(r_err, r0)
                any_flip = flips.reshape(N_DRAWS, -1).any(axis=1)
                probs.append(float(any_flip.mean()))
                pair_counts[f"{s:g}"] = flips.sum(axis=0).astype(int).tolist()
                # Residue map round trip: B^ = V^{-T} R^ recovers the perturbed B.
                b_back = np.linalg.solve(v.T, r_err)
                if not np.allclose(b_back, b_err, rtol=1e-9, atol=1e-9 * np.abs(b).max()):
                    raise RuntimeError("residue round trip failed")
                m_draw = misattribution(qdot, b, b_err)
                mis_mean.append(float(m_draw.mean()))
                mis_p95.append(float(np.percentile(m_draw, 95)))
            results[name][f"{ratio:.2f}"] = {
                "P_flip": probs,
                "s_star": interpolated_s_star(S_GRID, probs),
                "pair_flip_counts": pair_counts,
                "misattribution_mean": mis_mean,
                "misattribution_p95": mis_p95,
                "s_star_misattribution": interpolated_s_star(
                    S_GRID, mis_mean, MISATTRIBUTION_THRESHOLD
                ),
            }
            print(f"  U={ratio:.2f}Uf {name:>14s}: P(flip) = "
                  + " ".join(f"{p:.3f}" for p in probs))
            print(f"  {'':>20s}  m_mean = " + " ".join(f"{p:.3f}" for p in mis_mean))

    return {
        "flutter_airspeed": flutter,
        "structural_frequencies_rad_s": freqs.tolist(),
        "n_modes": n,
        "n_surfaces": m,
        "surface_names": [s.name for s in model.wing.surfaces],
        "consistency_check": check,
        "results": results,
    }


def most_flipped_pairs(res: dict, model_name: str, s: float, ratio: str, top: int = 3):
    counts = np.asarray(res["results"][model_name][ratio]["pair_flip_counts"][f"{s:g}"])
    order = np.argsort(counts, axis=None)[::-1]
    out = []
    for flat in order[:top]:
        r, k = np.unravel_index(flat, counts.shape)
        if counts[r, k] == 0:
            break
        out.append({"mode": int(r), "surface": res["surface_names"][k],
                    "flips": int(counts[r, k]), "P": float(counts[r, k] / N_DRAWS)})
    return out


def write_table(res: dict, path: Path) -> None:
    ratios = [f"{r:.2f}" for r in SPEED_RATIOS]
    lines = [
        "% Generated by scripts/credit_sensitivity_structured.py. Do not edit by hand.",
        "% s* = smallest relative error with P(at least one residue sign flip) >= 0.05.",
        "% Columns are identical by construction: B(U) = U^2 * unit, so residue signs",
        "% do not depend on airspeed under multiplicative error models.",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Error model & \multicolumn{3}{c}{$s^*$ at $U/U_f$ (\%)} \\",
        r"\cmidrule(lr){2-4}",
        r" & $1.05$ & $1.25$ & $1.45$ \\",
        r"\midrule",
    ]
    for name, label in MODEL_LABELS.items():
        cells = []
        for r in ratios:
            s_star = res["results"][name][r]["s_star"]
            cells.append(f"${s_star * 100:.1f}$" if s_star is not None else r"$>100$")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_misattribution_table(res: dict, path: Path) -> None:
    ratios = [f"{r:.2f}" for r in SPEED_RATIOS]
    lines = [
        "% Generated by scripts/credit_sensitivity_structured.py. Do not edit by hand.",
        "% s** = smallest relative error with mean energy-weighted misattribution >= 0.05.",
        "% m(s) = mean over 10,000 draws of the fraction of |credit| carried by",
        "% surface-phase pairs whose credit sign is wrong, at U = 1.25 Uf.",
        r"\begin{tabular}{lcccrr}",
        r"\toprule",
        r"Error model & \multicolumn{3}{c}{$s^{**}$ at $U/U_f$ (\%)} & "
        r"\multicolumn{2}{c}{$\bar m$ at $U=1.25\,U_f$ (\%)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
        r" & $1.05$ & $1.25$ & $1.45$ & $s=0.1$ & $s=0.3$ \\",
        r"\midrule",
    ]
    mid = f"{SPEED_RATIOS[1]:.2f}"
    s_index = {s: i for i, s in enumerate(S_GRID)}
    for name, label in MODEL_LABELS.items():
        cells = []
        for r in ratios:
            s_ss = res["results"][name][r]["s_star_misattribution"]
            cells.append(f"${s_ss * 100:.1f}$" if s_ss is not None else r"$>100$")
        means = res["results"][name][mid]["misattribution_mean"]
        cells += [f"${means[s_index[s]] * 100:.2f}$" for s in (0.1, 0.3)]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_figure(
    res: dict,
    path: Path,
    key: str = "P_flip",
    ylabel: str = r"$P(\mathrm{any\ residue\ sign\ flips})$",
    threshold: float = THRESHOLD,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from aegis.viz.paper import INK_MUTED, controller_color, use_paper_style

    use_paper_style()
    styles = {
        "iid": ("-", 0),
        "column_rho0.0": ("-", 1),
        "column_rho0.5": ("--", 1),
        "column_rho0.9": (":", 1),
        "row": ("-", 2),
        "lowrank": ("-", 3),
        "hinge": ("-", 4),
    }
    fig, axes = plt.subplots(1, len(SPEED_RATIOS), figsize=(7.2, 2.9), sharey=True)
    s_arr = np.asarray(S_GRID)
    ymax = 0.0
    for ax, ratio in zip(axes, SPEED_RATIOS):
        ratio_key = f"{ratio:.2f}"
        for name, label in MODEL_LABELS.items():
            ls, colour_idx = styles[name]
            probs = np.asarray(res["results"][name][ratio_key][key])
            ymax = max(ymax, probs.max())
            ax.plot(s_arr, probs, linestyle=ls, color=controller_color(colour_idx),
                    marker="o", markersize=2.5, label=label)
        ax.axhline(threshold, color=INK_MUTED, linewidth=0.6, linestyle="-.")
        ax.set_title(rf"$U = {ratio:.2f}\,U_f$")
        ax.set_xlabel(r"relative error $s$")
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlim(0.0, 1.0)
    axes[0].set_ylabel(ylabel)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_ylim(0.0, max(0.2, 1.1 * ymax))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.30, wspace=0.12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default=str(REPO_ROOT / "paper" / "revision"))
    parser.add_argument("--figure", default=str(REPO_ROOT / "paper" / "figures" / "fig_credit_structured.pdf"))
    args = parser.parse_args()

    model = AeroelasticModel(GOLAND_WING)
    res = run(model)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    s_star_table = {
        name: {r: res["results"][name][r]["s_star"] for r in res["results"][name]}
        for name in MODEL_LABELS
    }
    examples = {
        name: most_flipped_pairs(res, name, 0.5, f"{SPEED_RATIOS[1]:.2f}")
        for name in MODEL_LABELS
    }
    payload = {
        "draws_per_setting": N_DRAWS,
        "seed": SEED,
        "s_grid": list(S_GRID),
        "speed_ratios": list(SPEED_RATIOS),
        "rho_values": list(RHOS),
        "threshold": THRESHOLD,
        "models": MODEL_LABELS,
        "s_star": s_star_table,
        "misattribution_threshold": MISATTRIBUTION_THRESHOLD,
        "n_phases": N_PHASES,
        "s_star_misattribution": {
            name: {r: res["results"][name][r]["s_star_misattribution"]
                   for r in res["results"][name]}
            for name in MODEL_LABELS
        },
        "most_flipped_pairs_at_s0.5_U1.25": examples,
        **res,
    }
    json_path = outdir / "credit_sensitivity_structured.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_table(res, outdir / "tab_credit_structured.tex")
    write_misattribution_table(res, outdir / "tab_credit_misattribution.tex")
    write_figure(res, Path(args.figure))
    misattrib_fig = Path(args.figure).with_name("fig_credit_misattribution.pdf")
    write_figure(
        res,
        misattrib_fig,
        key="misattribution_mean",
        ylabel=r"$\bar m$ (energy-weighted misattribution)",
        threshold=MISATTRIBUTION_THRESHOLD,
    )

    print("\nmisattribution s** (percent), mean m=0.05 crossing:")
    for name, label in MODEL_LABELS.items():
        vals = [
            "none<=100%" if res["results"][name][r]["s_star_misattribution"] is None
            else f"{res['results'][name][r]['s_star_misattribution'] * 100:.2f}"
            for r in s_star_table[name]
        ]
        print(f"  {label:<26s} " + "  ".join(vals))
    print("\nmean m (percent) at U=1.25 Uf, s=0.1 and 0.3; 95th pct at s=0.3:")
    mid = f"{SPEED_RATIOS[1]:.2f}"
    i1, i3 = S_GRID.index(0.1), S_GRID.index(0.3)
    for name, label in MODEL_LABELS.items():
        d = res["results"][name][mid]
        print(f"  {label:<26s} {d['misattribution_mean'][i1] * 100:6.2f} "
              f"{d['misattribution_mean'][i3] * 100:6.2f} "
              f"(p95 {d['misattribution_p95'][i3] * 100:6.2f})")
    print(f"wrote {outdir / 'tab_credit_misattribution.tex'}")
    print(f"wrote {misattrib_fig}")

    print("\ns* (percent):")
    for name, label in MODEL_LABELS.items():
        vals = []
        for r in s_star_table[name]:
            v_ = s_star_table[name][r]
            vals.append("none<=100%" if v_ is None else f"{v_ * 100:.2f}")
        print(f"  {label:<26s} " + "  ".join(vals))
    print("\nmost-flipped (mode, surface) pairs at s=0.5, U=1.25 Uf:")
    for name in MODEL_LABELS:
        print(f"  {name:<14s} {examples[name]}")
    print(f"\nwrote {json_path}")
    print(f"wrote {outdir / 'tab_credit_structured.tex'}")
    print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
