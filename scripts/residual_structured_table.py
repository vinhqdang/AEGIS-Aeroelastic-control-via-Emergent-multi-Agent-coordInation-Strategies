"""Per-cell table and statistics for residual learning on design A.

Design A (``scripts/structured_classical.py``) is one deterministic controller: its
standard-grid numbers come from the committed JSON and have no seed spread. Each residual
variant is a set of training seeds, each evaluated on the same standard grid with the
same evaluation seed as the classical rungs.

Statistics, all within one family of five tests (Holm over the family):
  * each residual variant vs design A on the healthy mean. Design A has no variance, so a
    Welch test is undefined; the test is one-sample (seed healthy means against design A's
    value). Hedges' g uses the one-sample form, J = hedges_correction(n, 1).
  * blended vs naive shared residual (both authority 0.3): Welch t-test and Hedges' g from
    ``scripts/revision_stats.py``.

Usage::

    python scripts/residual_structured_table.py
    python scripts/residual_structured_table.py --runs runs_revision/residual_structured_s005
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import revision_stats as rs  # noqa: E402

REPO = rs.REPO_ROOT
GROUP = "residual_structured_s005"
DEFAULT_RUNS = REPO / "results" / "revision_runs" / GROUP
STRUCTURED_JSON = REPO / "paper" / "revision" / "structured_classical.json"
OUT_TEX = REPO / "paper" / "revision" / "tab_residual_structured.tex"
OUT_TESTS_TEX = REPO / "paper" / "revision" / "tab_residual_structured_tests.tex"
OUT_JSON = REPO / "paper" / "revision" / "tab_residual_structured.json"

VARIANTS = (
    ("residual_structured_blended", "Residual on A, blended credit, $\\alpha{=}0.3$"),
    ("residual_structured_shared", "Residual on A, naive shared reward, $\\alpha{=}0.3$"),
    ("residual_structured_shaped", "Residual on A, shaping only, $\\alpha{=}0.3$"),
    ("residual_structured_blended_a1", "Residual on A, blended credit, $\\alpha{=}1.0$"),
)
DESIGN_LABEL = "Design A alone (fixed structured)"

# Column order: the six cells of tab_main (feasible for the oracle), then the three
# cells marked infeasible there. Indices refer to the standard grid order in
# paper/results.json, which is also the order the campaign evaluates.
CELL_ORDER = (0, 1, 2, 3, 4, 6, 5, 7, 8)
CELL_HEADERS = (
    "1.05 healthy", "1.05 jam 8\\textdegree", "1.05 jam 14\\textdegree",
    "1.25 healthy", "1.25 jam 8\\textdegree", "1.45 healthy",
    "1.25 jam 14\\textdegree$^{\\dagger}$", "1.45 jam 8\\textdegree$^{\\dagger}$",
    "1.45 jam 14\\textdegree$^{\\dagger}$",
)


def _cells_from_results(results: list[dict], feasible_cells: list[tuple[float, int]]):
    """Suppression and divergence rate per standard-grid cell, in results.json order."""
    if len(results) != len(feasible_cells):
        raise ValueError(f"expected {len(feasible_cells)} results, got {len(results)}")
    suppression = np.full(len(results), np.nan)
    divergence = np.full(len(results), np.nan)
    for index, result in enumerate(results):
        cond = result["condition"]
        key = (round(float(cond["speed_ratio"]), 4), int(cond["jam_surface"]))
        if key != feasible_cells[index]:
            raise ValueError(f"cell {index} is {key}, expected {feasible_cells[index]}")
        suppression[index] = float(result["suppression_rate"])
        divergence[index] = float(result["divergence_rate"])
    return suppression, divergence


def _healthy_mean(suppression: np.ndarray, feasible_cells) -> float:
    healthy = [suppression[i] for i, (_, surface) in enumerate(feasible_cells) if surface < 0]
    return float(np.mean(healthy))


def load_design_a(feasible_cells):
    payload = json.loads(STRUCTURED_JSON.read_text(encoding="utf-8"))
    rows = payload["controllers"]["structured_robust"]["grid"]["rows"]
    suppression = np.array([float(r["suppression_rate"]) for r in rows])
    divergence = np.array([float(r["divergence_rate"]) for r in rows])
    # Rows are in the same grid order; check it rather than assume it.
    for index, row in enumerate(rows):
        key = (round(float(row["speed_ratio"]), 4), int(row["jam_surface"]))
        if key != feasible_cells[index]:
            raise ValueError(f"design A row {index} is {key}, expected {feasible_cells[index]}")
    return suppression, divergence


def load_variant(runs_dir: Path, variant: str, feasible_flags, feasible_cells) -> dict:
    """Per-seed arrays for one residual variant, all seeds found in runs_dir."""
    paths = sorted(glob.glob(str(runs_dir / f"{variant}_s*.json")))
    seeds, healthy, held, suppression, divergence = [], [], [], [], []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload["variant"]["name"] != variant:
            raise ValueError(f"{path} holds variant {payload['variant']['name']}")
        record = rs.parse_run(payload, feasible_flags, feasible_cells)
        s, d = _cells_from_results(payload["results"], feasible_cells)
        seeds.append(int(payload["seed"]))
        healthy.append(record["healthy_decay"])
        held.append(record["held"])
        suppression.append(s)
        divergence.append(d)
    return {
        "seeds": seeds,
        "healthy": np.asarray(healthy, dtype=float),
        "held": np.asarray(held, dtype=float),
        "suppression": np.asarray(suppression, dtype=float).reshape(len(seeds), -1),
        "divergence": np.asarray(divergence, dtype=float).reshape(len(seeds), -1),
        "train_seconds": [
            float(json.loads(Path(p).read_text(encoding="utf-8"))["train_seconds"]) for p in paths
        ],
    }


def _mean_sd(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return math.nan, math.nan
    sd = float(values.std(ddof=1)) if values.size > 1 else math.nan
    return float(values.mean()), sd


def _fmt(value: float) -> str:
    if not math.isfinite(value):
        return "--"
    return f"${value:+.2f}$"


def _strict(value):
    """NaN and infinities become null so the JSON parses everywhere."""
    if isinstance(value, dict):
        return {k: _strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def _fmt_mean_sd(mean: float, sd: float) -> str:
    if not math.isfinite(mean):
        return "--"
    if not math.isfinite(sd):
        return _fmt(mean)
    return f"${mean:+.2f} \\pm {sd:.2f}$"


def one_sample_tests(samples: dict[str, np.ndarray], reference: float) -> dict[str, dict]:
    """Each variant's seed healthy means vs design A's value (one-sample t, one-sample g)."""
    out = {}
    for name, values in samples.items():
        x = values[np.isfinite(values)]
        n = x.size
        row = {"n": int(n), "reference": reference, "diff": math.nan, "t": math.nan,
               "p": math.nan, "hedges_g": math.nan}
        if n >= 2:
            row["diff"] = float(x.mean() - reference)
            ttest = stats.ttest_1samp(x, reference)
            row["t"] = float(ttest.statistic)
            row["p"] = float(ttest.pvalue)
            sd = float(x.std(ddof=1))
            if sd > 0:
                row["hedges_g"] = float(row["diff"] / sd * rs.hedges_correction(n, 1))
        out[name] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    args = parser.parse_args()

    feasible_flags, feasible_cells = rs.load_feasibility(rs.DEFAULT_RESULTS)
    a_suppression, a_divergence = load_design_a(feasible_cells)
    a_healthy = _healthy_mean(a_suppression, feasible_cells)

    variants = {name: load_variant(args.runs, name, feasible_flags, feasible_cells)
                for name, _ in VARIANTS}
    for name, data in variants.items():
        if not data["seeds"]:
            raise SystemExit(f"no runs for {name} in {args.runs}")

    # Per-cell summary rows.
    def cell_summary(data) -> list[dict]:
        cells = []
        for index in CELL_ORDER:
            s = data["suppression"][:, index]
            d = data["divergence"][:, index]
            mean, sd = _mean_sd(s)
            cells.append({
                "cell": index,
                "feasible_for_oracle": bool(feasible_flags[index]),
                "mean": mean,
                "sd": sd,
                "divergence_pct": float(100.0 * np.mean(d)),
                "seeds_diverged": int(np.sum(d > 0.0)),
                "n": int(np.sum(np.isfinite(s))),
            })
        return cells

    design_cells = []
    for index in CELL_ORDER:
        design_cells.append({
            "cell": index,
            "feasible_for_oracle": bool(feasible_flags[index]),
            "mean": float(a_suppression[index]),
            "sd": math.nan,
            "divergence_pct": float(100.0 * a_divergence[index]),
            "seeds_diverged": int(a_divergence[index] > 0.0),
            "n": 1,
        })

    summary = {"design_a": {
        "healthy_mean": a_healthy,
        "held": int(sum(1 for i, f in enumerate(feasible_flags)
                        if f and a_divergence[i] == 0.0)),
        "n_feasible": int(sum(feasible_flags)),
        "cells": design_cells,
    }}
    healthy_samples = {}
    for name, _ in VARIANTS:
        data = variants[name]
        healthy_mean, healthy_sd = _mean_sd(data["healthy"])
        held_mean, held_sd = _mean_sd(data["held"])
        summary[name] = {
            "seeds": data["seeds"],
            "n": len(data["seeds"]),
            "healthy_mean": healthy_mean,
            "healthy_sd": healthy_sd,
            "held_mean": held_mean,
            "held_sd": held_sd,
            "n_feasible": int(sum(feasible_flags)),
            "train_seconds_mean": float(np.mean(data["train_seconds"])),
            "cells": cell_summary(data),
        }
        healthy_samples[name] = data["healthy"]

    # Family of five tests.
    vs_a = one_sample_tests(healthy_samples, a_healthy)
    blended_vs_shared = rs.compare(
        healthy_samples["residual_structured_blended"],
        healthy_samples["residual_structured_shared"],
        "residual_structured_blended", "residual_structured_shared",
    )
    family_labels = [f"{name} vs design A" for name, _ in VARIANTS] + [
        "residual_structured_blended vs residual_structured_shared"]
    family_p = [vs_a[name]["p"] for name, _ in VARIANTS] + [blended_vs_shared["welch_p"]]
    holm = rs.holm_adjust(family_p)
    tests = []
    for index, label in enumerate(family_labels):
        if index < len(VARIANTS):
            name = VARIANTS[index][0]
            row = dict(vs_a[name])
            row.update({"test": label, "kind": "one-sample t vs design A"})
        else:
            row = dict(blended_vs_shared)
            row.update({"test": label, "kind": "Welch t-test"})
        row["p_raw"] = family_p[index]
        row["p_holm"] = holm[index]
        tests.append(row)
    summary["tests"] = tests
    summary["family_m"] = int(sum(math.isfinite(p) for p in family_p))

    OUT_JSON.write_text(json.dumps(_strict(summary), indent=2), encoding="utf-8")
    OUT_TEX.write_text(_main_table(summary), encoding="utf-8")
    OUT_TESTS_TEX.write_text(_tests_table(tests), encoding="utf-8")

    print(f"design A healthy mean {a_healthy:+.3f} 1/s")
    for name, label in VARIANTS:
        s = summary[name]
        print(f"{name}: n={s['n']} healthy {s['healthy_mean']:+.3f} +- {s['healthy_sd']:.3f}, "
              f"held {s['held_mean']:.1f}/{s['n_feasible']}")
    for test in tests:
        print(f"{test['test']}: diff {test['diff']:+.3f} p_raw {test['p_raw']:.4f} "
              f"p_holm {test['p_holm']:.4f} g {test['hedges_g']:+.2f}")
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_TEX}")
    print(f"wrote {OUT_TESTS_TEX}")


def _cell_text(cell: dict, with_sd: bool) -> str:
    mean, sd = cell["mean"], cell["sd"]
    if not math.isfinite(mean):
        return "--"
    text = _fmt_mean_sd(mean, sd) if with_sd and math.isfinite(sd) else _fmt(mean)
    if cell["divergence_pct"] > 0.0:
        text += f" (\\texttt{{D}} {cell['divergence_pct']:.0f}\\%)"
    return text


def _main_table(summary: dict) -> str:
    lines = [
        "% Residual learning on design A (structured_classical.py). Cells: mean suppression",
        "% rate over seeds (1/s, negative is decay), +- SD over seeds where n>1; (D x%) is the",
        "% mean diverged-episode fraction across seeds. Design A is deterministic (n=1).",
        "% Columns marked with a dagger are infeasible for the oracle (tab_main).",
        "\\begin{tabular}{l" + "r" * (len(CELL_HEADERS) + 3) + "}",
        "\\toprule",
        "Controller & " + " & ".join(CELL_HEADERS) + " & $n$ & Healthy mean & Held \\\\",
        "\\midrule",
    ]
    design = summary["design_a"]
    design_row = [_cell_text(c, with_sd=False) for c in design["cells"]]
    lines.append(
        f"{DESIGN_LABEL} & " + " & ".join(design_row)
        + f" & 1 & {_fmt(design['healthy_mean'])} & {design['held']}/{design['n_feasible']} \\\\"
    )
    lines.append("\\midrule")
    for name, label in VARIANTS:
        s = summary[name]
        row = [_cell_text(c, with_sd=True) for c in s["cells"]]
        lines.append(
            f"{label} & " + " & ".join(row)
            + f" & {s['n']} & {_fmt_mean_sd(s['healthy_mean'], s['healthy_sd'])}"
            + f" & {s['held_mean']:.1f}$\\pm${s['held_sd']:.1f}/{s['n_feasible']} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def _p_text(p: float) -> str:
    if not math.isfinite(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.4f}"


def _tests_table(tests: list[dict]) -> str:
    lines = [
        "% Family of five tests, Holm-corrected within the family. Healthy mean = mean over the",
        "% three healthy speeds. Diff is variant minus reference (negative = more damping).",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Comparison & $\\Delta$ healthy mean & Hedges' $g$ & $p_{\\mathrm{raw}}$ & $p_{\\mathrm{Holm}}$ & Test \\\\",
        "\\midrule",
    ]
    for test in tests:
        label = test["test"].replace("_", "\\_")
        p_raw = _p_text(test["p_raw"])
        p_holm = _p_text(test["p_holm"])
        g = "--" if not math.isfinite(test["hedges_g"]) else f"${test['hedges_g']:+.2f}$"
        diff = "--" if not math.isfinite(test["diff"]) else f"${test['diff']:+.2f}$"
        lines.append(f"\\texttt{{{label}}} & {diff} & {g} & {p_raw} & {p_holm} & {test['kind']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
