"""Goland UVLM with the AEGIS control-surface layout, linearised for closed-loop use.

The stock SHARPy ``GolandControlSurface`` template carries one flap per half wing,
hinged at 50 per cent chord (``control_surface_chord = M // 2``) on the outboard
quarter of the span. AEGIS instead has three trailing-edge surfaces, each on its
own spanwise band, hinged at 75 per cent chord. This module keeps the same solver
chain as ``goland_uvlm_flutter.py`` and overrides only the control-surface
description, so the linear model has six deflection inputs: each of the three AEGIS
bands on the right half wing and on the mirrored left half wing.

Element-to-band assignment uses the spanwise centre of each beam element. Bands are
therefore quantised to the element grid; this is reported in the output JSON.

Element storage (checked against the generated FEM file): elements ``0..E-1`` run
root to tip on the right half, elements ``E..2E-1`` run tip to root on the left
half, where ``E`` is the number of elements per half wing.

Usage (inside the SHARPy interpreter)::

    python sharpy/uvlm_aegis_layout.py --chordwise 16 --spanwise 32 --cores 2 \\
        --workdir <dir> --out <json>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

# AEGIS bands (fractions of the semispan), from aegis/physics/wing.py GOLAND layout.
AEGIS_BANDS = ((0.05, 0.40), (0.40, 0.72), (0.72, 0.98))
AEGIS_HINGE_FRAC = 0.75


def band_of_fraction(y_frac: float) -> int:
    """Index of the AEGIS band containing ``y_frac`` (or -1 if outside all bands)."""
    for index, (start, end) in enumerate(AEGIS_BANDS):
        if start <= y_frac < end:
            return index
    return -1


def make_wing_class():
    """Build the subclass lazily so that importing this module does not need SHARPy."""
    import sharpy.cases.templates.flying_wings as wings

    class AegisLayoutGoland(wings.GolandControlSurface):
        """Goland template with three spanwise bands per half wing, 75 % chord hinge."""

        def update_aero_prop(self):
            super().update_aero_prop()
            elements_per_half = self.num_elem_surf
            n_total = self.num_elem_tot
            n_nodes_elem = self.num_node_elem
            # Hinge at node M - chord; M - chord = 0.75 M  =>  chord = 0.25 M panels.
            chord_panels = max(1, int(round((1.0 - AEGIS_HINGE_FRAC) * self.M)))

            control = -np.ones((n_total, n_nodes_elem), dtype=int)
            for element in range(n_total):
                half = 0 if element < elements_per_half else 1
                local = element if half == 0 else element - elements_per_half
                # Spanwise centre fraction, root = 0, tip = 1.
                if half == 0:
                    centre = (local + 0.5) / elements_per_half
                else:
                    # Left half is stored tip to root.
                    centre = (elements_per_half - local - 0.5) / elements_per_half
                band = band_of_fraction(centre)
                if band >= 0:
                    control[element, :] = band + 3 * half
            self.control_surface = control
            self.n_control_surfaces = 6
            self.control_surface_deflection = np.zeros(6, dtype=float)
            self.control_surface_chord = chord_panels * np.ones(6, dtype=int)
            self.control_surface_type = np.zeros(6, dtype=int)
            self.control_surface_hinge_coord = np.zeros(6, dtype=int)

    return AegisLayoutGoland


def element_band_table(wing) -> dict:
    """Spanwise centre fraction and band index of every beam element (for the JSON)."""
    elements_per_half = wing.num_elem_surf
    rows = []
    for element in range(wing.num_elem_tot):
        half = 0 if element < elements_per_half else 1
        local = element if half == 0 else element - elements_per_half
        centre = ((local + 0.5) / elements_per_half if half == 0
                  else (elements_per_half - local - 0.5) / elements_per_half)
        rows.append({"element": element, "half": half, "centre_frac": float(centre),
                     "band": band_of_fraction(centre)})
    return {"elements_per_half": int(elements_per_half), "rows": rows}


def build(args, route: str, case_name: str):
    AegisLayoutGoland = make_wing_class()
    reference_speed = 1.0
    wing = AegisLayoutGoland(
        M=args.chordwise,
        N=args.spanwise,
        Mstar_fact=args.wake_factor,
        u_inf=reference_speed,
        alpha=0.0,
        cs_deflection=[0.0] * 6,
        n_control_surfaces=6,
        rho=args.density,
        sweep=0,
        physical_time=2,
        n_surfaces=2,
        route=route,
        case_name=case_name,
        pct_flap=0.25,
    )
    wing.gust_intensity = 0.01
    wing.sigma = 1
    wing.clean_test_files()
    wing.update_derived_params()
    wing.set_default_config_dict()
    wing.generate_aero_file()
    wing.generate_fem_file()

    wing.config["SHARPy"] = {
        "flow": [
            "BeamLoader",
            "AerogridLoader",
            "StaticCoupled",
            "Modal",
            "LinearAssembler",
        ],
        "case": case_name,
        "route": route,
        "write_screen": "off",
        "write_log": "on",
        "log_folder": route + "/output/",
        "log_file": case_name + ".log",
    }
    wing.config["BeamLoader"] = {"unsteady": "off", "orientation": wing.quat}
    wing.config["AerogridLoader"] = {
        "unsteady": "off",
        "aligned_grid": "on",
        "mstar": wing.Mstar_fact * wing.M,
        "freestream_dir": wing.u_inf_direction,
        "wake_shape_generator": "StraightWake",
        "wake_shape_generator_input": {
            "u_inf": reference_speed,
            "u_inf_direction": wing.u_inf_direction,
            "dt": wing.dt,
        },
    }
    aero_settings = {
        "rho": wing.rho,
        "print_info": "off",
        "horseshoe": "off",
        "num_cores": args.cores,
        "n_rollup": 0,
        "rollup_dt": wing.dt,
        "rollup_aic_refresh": 1,
        "rollup_tolerance": 1e-4,
        "velocity_field_generator": "SteadyVelocityField",
        "velocity_field_input": {
            "u_inf": reference_speed,
            "u_inf_direction": wing.u_inf_direction,
        },
    }
    wing.config["StaticUvlm"] = dict(aero_settings)
    wing.config["StaticCoupled"] = {
        "print_info": "off",
        "max_iter": 200,
        "n_load_steps": 1,
        "tolerance": 1e-10,
        "relaxation_factor": 0.0,
        "aero_solver": "StaticUvlm",
        "aero_solver_settings": aero_settings,
        "structural_solver": "NonLinearStatic",
        "structural_solver_settings": {
            "print_info": "off",
            "max_iterations": 150,
            "num_load_steps": 4,
            "delta_curved": 1e-1,
            "min_delta": 1e-10,
            "gravity_on": "on",
            "gravity": 9.81,
        },
    }
    wing.config["Modal"] = {
        "NumLambda": 20,
        "rigid_body_modes": "off",
        "print_matrices": "off",
        "save_data": "off",
        "rigid_modes_cg": "off",
        "continuous_eigenvalues": "off",
        "dt": 0,
        "plot_eigenvalues": False,
        "max_rotation_deg": 15.0,
        "max_displacement": 0.15,
        "write_modes_vtk": False,
        "use_undamped_modes": True,
    }
    rom_settings = {}
    aero_linear = {
        "dt": wing.dt,
        "ScalingDict": {
            "length": 0.5 * wing.c_ref,
            "speed": reference_speed,
            "density": args.density,
        },
        "integr_order": 2,
        "density": wing.rho,
        "remove_predictor": False,
        "use_sparse": True,
        "remove_inputs": ["u_gust"],
    }
    if args.krylov_order > 0:
        rom_settings = {
            "algorithm": "mimo_rational_arnoldi",
            "r": args.krylov_order,
            "single_side": "observability",
            "frequency": np.asarray(args.krylov_freqs, dtype=float),
            "tangent_input_file": route + "/" + case_name + ".rom.h5",
        }
        aero_linear["rom_method"] = ["Krylov"]
        aero_linear["rom_method_settings"] = {"Krylov": rom_settings}
    wing.config["LinearAssembler"] = {
        "linear_system": "LinearAeroelastic",
        "linear_system_settings": {
            "beam_settings": {
                "modal_projection": "on",
                "inout_coords": "modes",
                "discrete_time": "on",
                "newmark_damp": 0.5e-4,
                "discr_method": "newmark",
                "dt": wing.dt,
                "proj_modes": "undamped",
                "use_euler": "off",
                "num_modes": args.modes,
                "print_info": "off",
                "gravity": "on",
                "remove_sym_modes": "on",
                "remove_dofs": [],
            },
            "aero_settings": aero_linear,
        },
    }
    wing.config.write()
    return wing


def assemble(args):
    """Run SHARPy up to the linear assembler and return the SHARPy data object."""
    import sharpy.sharpy_main

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    freq_tag = "-".join(f"{f:.2f}" for f in args.krylov_freqs).replace(".", "p")
    case_name = (f"aegis_layout_m{args.chordwise}_n{args.spanwise}_md{args.modes}"
                 f"_k{args.krylov_order}_f{freq_tag}_rho{int(args.density * 1000):04d}")
    route = str(workdir / case_name)
    os.makedirs(route, exist_ok=True)
    wing = build(args, route, case_name)
    data = sharpy.sharpy_main.main(["", route + "/" + case_name + ".sharpy"])
    return data, wing, route


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--density", type=float, default=1.225)
    parser.add_argument("--chordwise", type=int, default=16)
    parser.add_argument("--spanwise", type=int, default=32)
    parser.add_argument("--wake-factor", type=int, default=10)
    parser.add_argument("--modes", type=int, default=4)
    parser.add_argument("--krylov-order", type=int, default=0,
                        help="0 keeps the full linear system (no Krylov ROM)")
    parser.add_argument("--krylov-freqs", type=float, nargs="+", default=[0.0],
                        help="Krylov expansion frequencies, dimensionless (omega*L/U, L=c/2)")
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--workdir", default="uvlm_layout_cases")
    parser.add_argument("--out", default="uvlm_layout_probe.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    data, wing, route = assemble(args)
    ls = data.linear.linear_system
    ss = ls.ss
    info = {
        "route": route,
        "dt": float(wing.dt),
        "elements_per_half": int(wing.num_elem_surf),
        "num_elem_tot": int(wing.num_elem_tot),
        "n_states": int(ss.states),
        "n_inputs": int(ss.inputs),
        "n_outputs": int(ss.outputs),
        "discrete": bool(getattr(ss, "dt", None)),
        "band_table": element_band_table(wing),
        "reference_speed": 1.0,
    }
    Path(args.out).write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "band_table"}, indent=2))
