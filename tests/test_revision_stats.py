"""Unit tests for scripts/revision_stats.py on synthetic run JSONs."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "revision_stats.py"

_spec = importlib.util.spec_from_file_location("revision_stats", SCRIPT)
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)

# Nine cells in results.json order: (speed, jam_surface); healthy cells have jam_surface < 0.
CELLS = [
    (1.05, -1), (1.05, 2), (1.05, 2),
    (1.25, -1), (1.25, 2), (1.25, 2),
    (1.45, -1), (1.45, 2), (1.45, 2),
]
FEASIBLE = [True, True, True, True, True, False, True, False, False]  # 6 feasible


def _feasibility_payload() -> dict:
    return {
        "conditions": [
            {"speed_ratio": s, "jam_surface": j, "feasible": f} for (s, j), f in zip(CELLS, FEASIBLE)
        ]
    }


def _run_payload(variant: str, seed: int, sigma: float, diverged: set[int] | None = None,
                 suppression: float = -0.5) -> dict:
    diverged = diverged or set()
    results = []
    for i, (speed, surface) in enumerate(CELLS):
        div = 0.5 if i in diverged else 0.0
        results.append(
            {
                "condition": {"speed_ratio": speed, "jam_surface": surface, "jam_angle": 0.0, "label": f"c{i}"},
                "divergence_rate": div,
                "suppression_rate": suppression - 0.01 * i,
                "suppression_rate_std": 0.0,
                "peak_tip_plunge": 0.0,
                "rms_deflection": 0.0,
            }
        )
    return {
        "variant": {"name": variant},
        "seed": seed,
        "initial_sigma": sigma,
        "control_authority_scale": 1.0,
        "results": results,
    }


@pytest.fixture()
def feasibility() -> tuple[list[bool], list[tuple[float, int]]]:
    return FEASIBLE, [(round(s, 4), j) for s, j in CELLS]


# --------------------------------------------------------------------------
# Per-run logic
# --------------------------------------------------------------------------


def test_parse_run_healthy_decay_and_held(feasibility):
    flags, cells = feasibility
    payload = _run_payload("ippo_blended", 0, 0.05, diverged={4})  # cell 4 is jam 2 @1.25, feasible
    record = rs.parse_run(payload, flags, cells)
    # Healthy cells are indices 0, 3, 6 and none diverged.
    expected = np.mean([-0.5, -0.5 - 0.03, -0.5 - 0.06])
    assert record["healthy_decay"] == pytest.approx(expected)
    assert record["healthy_excluded"] == 0
    # Feasible cells: 0,1,2,3,4,6 ; diverged cell 4 removed -> 5 held.
    assert record["held"] == 5
    assert record["per_speed"][0] == pytest.approx(-0.5)
    assert record["per_speed"][1] == pytest.approx(-0.53)
    assert record["per_speed"][2] == pytest.approx(-0.56)


def test_parse_run_excludes_diverged_healthy_cell(feasibility):
    flags, cells = feasibility
    payload = _run_payload("ippo_blended", 1, 0.05, diverged={3})  # healthy @1.25 diverged
    record = rs.parse_run(payload, flags, cells)
    assert record["healthy_excluded"] == 1
    assert math.isnan(record["per_speed"][1])
    # The diverged healthy condition keeps its measured rate (inclusive mean).
    assert record["healthy_decay"] == pytest.approx(np.mean([-0.5, -0.53, -0.56]))
    assert record["held"] == 5  # feasible cells 0,1,2,3,4,6 minus diverged 3


def test_parse_run_all_healthy_diverged_keeps_rates(feasibility):
    flags, cells = feasibility
    payload = _run_payload("residual_only", 2, 0.30, diverged={0, 3, 6})
    record = rs.parse_run(payload, flags, cells)
    assert record["healthy_decay"] == pytest.approx(np.mean([-0.5, -0.53, -0.56]))
    assert all(math.isnan(v) for v in record["per_speed"])
    assert record["healthy_excluded"] == 3
    assert record["held"] == 3  # feasible cells 1,2,4 remain (cell 5 infeasible)


def test_parse_run_infeasible_cells_do_not_count_toward_held(feasibility):
    flags, cells = feasibility
    payload = _run_payload("ippo_blended", 3, 0.05)  # nothing diverged
    record = rs.parse_run(payload, flags, cells)
    assert record["held"] == 6


# --------------------------------------------------------------------------
# Holm, Hedges g
# --------------------------------------------------------------------------


def test_holm_matches_hand_computed_example():
    # Sorted: 0.005 (x4)=0.02, 0.01 (x3)=0.03, 0.03 (x2)=0.06, 0.04 (x1)=0.04 -> running max 0.06.
    adjusted = rs.holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_skips_nan():
    adjusted = rs.holm_adjust([0.6, math.nan, 0.9])
    assert adjusted[0] == pytest.approx(1.0)
    assert math.isnan(adjusted[1])
    assert adjusted[2] == pytest.approx(1.0)


def test_hedges_g_matches_hand_computation():
    # a = [1,2,3]: mean 2, var 1. b = [2,3,4,5]: mean 3.5, var 5/3.
    # pooled var = (2*1 + 3*5/3)/5 = 1.4 ; d = -1.5/sqrt(1.4); J = 1 - 3/19.
    expected = (-1.5 / math.sqrt(1.4)) * (1 - 3 / 19)
    assert rs.hedges_g([1, 2, 3], [2, 3, 4, 5]) == pytest.approx(expected, rel=1e-12)
    assert expected == pytest.approx(-1.0675, abs=1e-4)


def test_compare_reports_same_hedges_g():
    a, b = [1.0, 2.0, 3.0], [2.0, 3.0, 4.0, 5.0]
    row = rs.compare(a, b, "A", "B")
    assert row["hedges_g"] == pytest.approx(rs.hedges_g(a, b), rel=1e-12)
    assert row["welch_p"] == pytest.approx(stats.ttest_ind(a, b, equal_var=False).pvalue)


def test_compare_bootstrap_is_deterministic_and_brackets_difference():
    rng = np.random.default_rng(5)
    a = rng.normal(-0.5, 0.05, 8)
    b = rng.normal(-0.4, 0.05, 8)
    first = rs.compare(a, b, "A", "B")
    second = rs.compare(a, b, "A", "B")
    assert first["diff_ci_low"] == second["diff_ci_low"]
    assert first["diff_ci_low"] < first["diff"] < first["diff_ci_high"]
    assert first["sd_ratio_ci_low"] < first["sd_ratio"] < first["sd_ratio_ci_high"]


def test_compare_handles_n_below_two():
    row = rs.compare([1.0], [2.0, 3.0], "A", "B")
    assert row["diff"] == pytest.approx(-1.5)
    assert math.isnan(row["welch_p"]) and math.isnan(row["hedges_g"])


# --------------------------------------------------------------------------
# Two-way ANOVA
# --------------------------------------------------------------------------


def test_two_way_balanced_hand_computed():
    # Cells: (a0,b0)=[1,2] (a0,b1)=[3,4] (a1,b0)=[2,3] (a1,b1)=[6,7].
    y = np.array([1, 2, 3, 4, 2, 3, 6, 7], dtype=float)
    a = np.array(["0", "0", "0", "0", "1", "1", "1", "1"], dtype=object)
    b = np.array(["0", "0", "1", "1", "0", "0", "1", "1"], dtype=object)
    out = rs.two_way_anova_type2(y, a, b)
    # Hand-computed: SS_A = 8, SS_B = 18, SS_AB = 2, SS_E = 2 (df 4), MSE = 0.5.
    assert out["sigma"]["ss"] == pytest.approx(8.0)
    assert out["variant"]["ss"] == pytest.approx(18.0)
    assert out["interaction"]["ss"] == pytest.approx(2.0)
    assert out["error"]["ss"] == pytest.approx(2.0)
    assert out["error"]["df"] == 4
    assert out["sigma"]["F"] == pytest.approx(16.0)
    assert out["variant"]["F"] == pytest.approx(36.0)
    assert out["interaction"]["F"] == pytest.approx(4.0)
    assert out["sigma"]["p"] == pytest.approx(stats.f.sf(16.0, 1, 4))
    assert out["sigma"]["partial_eta2"] == pytest.approx(8 / 10)


def test_two_way_single_level_factor_matches_one_way_anova():
    rng = np.random.default_rng(1)
    groups = [rng.normal(loc, 0.1, 5) for loc in (0.0, 0.2, 0.5)]
    y = np.concatenate(groups)
    b = np.array(["x"] * 5 + ["y"] * 5 + ["z"] * 5, dtype=object)
    a = np.array(["only"] * 15, dtype=object)
    out = rs.two_way_anova_type2(y, a, b)
    f_ref, p_ref = stats.f_oneway(*groups)
    assert out["variant"]["F"] == pytest.approx(f_ref, rel=1e-9)
    assert out["variant"]["p"] == pytest.approx(p_ref, rel=1e-7)
    assert out["variant"]["df"] == 2
    assert out["sigma"]["df"] == 0 and math.isnan(out["sigma"]["F"])


# --------------------------------------------------------------------------
# End to end on synthetic directories
# --------------------------------------------------------------------------


def _write_group(root: Path, group: str, variants: dict[str, list[float]], sigma: float,
                 seed_offset: int = 0) -> None:
    directory = root / group
    directory.mkdir(parents=True, exist_ok=True)
    for variant, values in variants.items():
        for k, value in enumerate(values):
            seed = seed_offset + k
            payload = _run_payload(variant, seed, sigma, suppression=value)
            (directory / f"{variant}_s{seed}.json").write_text(json.dumps(payload), encoding="utf-8")


def _feas_file(tmp_path: Path) -> Path:
    path = tmp_path / "results.json"
    path.write_text(json.dumps(_feasibility_payload()), encoding="utf-8")
    return path


def test_cli_end_to_end_with_partial_and_missing_groups(tmp_path):
    runs = tmp_path / "runs"
    _write_group(runs, "credit_s005", {
        "ippo_blended": [-0.50, -0.52, -0.48, -0.51],
        "ippo_shared": [-0.40, -0.42, -0.38, -0.41],
        "vdn_shared": [-0.45],  # n = 1: placeholders, no crash
    }, sigma=0.05)
    _write_group(runs, "credit_s030", {
        "ippo_blended": [-0.30, -0.33],
    }, sigma=0.30)
    _write_group(runs, "arch_s005", {"aux_residual": [-0.44, -0.46, -0.45]}, sigma=0.05)
    _write_group(runs, "sweep_residual_s001", {"residual_only": [-0.20, -0.22]}, sigma=0.01)
    # surf8_s005 and authority_s005 are absent on purpose.
    out = tmp_path / "out"
    rs.main(["--root", str(runs), "--out", str(out), "--results", str(_feas_file(tmp_path))])

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert "surf8_s005" in summary["groups_missing"]
    assert "authority_s005" in summary["groups_missing"]
    single = summary["variant_stats"]["credit_s005"]["vdn_shared"]["healthy_decay"]
    assert single["n"] == 1 and single["sd"] is None
    assert "NaN" not in (out / "summary.json").read_text(encoding="utf-8")

    f1 = summary["families"]["F1_credit_s005"]["comparisons"]
    assert len(f1) == 3  # 3 variants -> 3 pairs
    f2 = summary["families"]["F2_arch_vs_blended"]["comparisons"]
    assert len(f2) == 1 and f2[0]["B"] == "ippo_blended"

    assert summary["factorial"] is not None
    assert summary["factorial"]["variants"] == ["ippo_blended"]

    sweep = {(r["variant"], r["sigma"]): r for r in summary["sweep"]}
    assert ("residual_only", 0.01) in sweep
    assert ("ippo_blended", 0.30) in sweep

    per_seed = (out / "per_seed.csv").read_text(encoding="utf-8").splitlines()
    assert per_seed[0].startswith("group,variant,seed,sigma,healthy_decay")
    # header + 9 credit_s005 + 2 credit_s030 + 3 arch_s005 + 2 sweep_residual_s001 runs
    assert len(per_seed) == 1 + 16
    tex_files = sorted(p.name for p in out.glob("*.tex"))
    assert "tab_credit_s005.tex" in tex_files and "tab_sweep.tex" in tex_files
    assert "tab_surf8.tex" not in tex_files

    body = (out / "tab_credit_s005_tests.tex").read_text(encoding="utf-8")
    assert r"\toprule" in body and r"\bottomrule" in body
    assert "table}" not in body
    assert r"\texttt{ippo\_blended}" in body


def test_cli_empty_root_does_not_crash(tmp_path):
    out = tmp_path / "out"
    rs.main(["--root", str(tmp_path / "missing"), "--out", str(out), "--results", str(_feas_file(tmp_path))])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["families"]["F1_credit_s005"]["comparisons"] == []
    assert summary["factorial"] is None
    assert summary["kendall_tau_credit_vs_authority"]["tau"] is None


def test_parse_run_rejects_condition_order_mismatch(feasibility):
    flags, cells = feasibility
    shuffled = list(reversed(cells))
    with pytest.raises(ValueError, match="results.json"):
        rs.parse_run(_run_payload("ippo_blended", 0, 0.05), flags, shuffled)
