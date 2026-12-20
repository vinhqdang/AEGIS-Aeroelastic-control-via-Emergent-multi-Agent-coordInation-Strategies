"""Main results table and exploration figure for the revised manuscript.

Builds, from the revision campaign's per-seed run JSONs and the classical
controllers stored in paper/results.json:

    tab_main.tex          one row per controller, one column per feasible
                          condition, plus healthy mean and conditions held
    fig_exploration.pdf   healthy decay against initial exploration sigma for
                          the blended-credit and residual policies (95% CI)

Definitions (identical to scripts/revision_stats.py):

    per-condition value   decay rate lambda_T averaged over the 48 evaluation
                          episodes of one run (one trained policy)
    held                  a feasible condition in which no evaluation episode
                          diverged; a run's "held" is the count over the six
                          feasible conditions
    healthy decay         per run, the mean of the per-condition value over the
                          three healthy conditions; a condition with divergence
                          keeps its measured (positive) growth rate

For a learned variant, a cell reports the mean over the runs that held that
condition, and the number of runs that did not hold it is written as a
superscript D count. Classical controllers are deterministic (one design).

Usage::

    python scripts/revision_main_table.py --root runs_revision \
        --out paper/revision/tab_main.tex --fig paper/figures/fig_exploration.pdf
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
CLASSICAL = (
    ("local_fb", "Local rate feedback"),
    ("lqr_sched", "LQR, full state, scheduled"),
    ("lqg_local", "LQG, centralised"),
    ("dlqg_local", "LQG, decentralised"),
    ("dlqg_robust", "LQG, decentralised, margin-tuned"),
    ("dlqg_objective", "LQG, decentralised, objective-matched"),
    ("structured_robust", "Structured robust decentralised, fixed (A)"),
    ("structured_scheduled", "Structured robust decentralised, scheduled (B)"),
    ("lqr_oracle", "Fault-aware oracle"),
)
LEARNED = (
    ("credit_s005", "ippo_blended", "Blended credit"),
    ("credit_s005", "ippo_physics", "Closed-form credit only"),
    ("credit_s005", "shaped_shared", "Shaping only"),
    ("credit_s005", "ippo_shared", "Naive shared reward"),
    ("credit_s005", "vdn_shared", "Value decomposition (VDN-style)"),
    ("credit_s005", "mappo_shared", "Centralised critic (MAPPO)"),
    ("sweep_residual_s005", "residual_only", "Residual on decentralised LQG"),
    ("residual_structured_s005", "residual_structured_blended", "Residual on structured design A (blended)"),
)


def _feasible(results: dict) -> list[int]:
    return [i for i, c in enumerate(results["conditions"]) if c["feasible"]]


def _short_label(condition: dict) -> str:
    speed = f"{condition['speed_ratio']:.2f}"
    if condition["jam_surface"] < 0:
        return f"{speed}, healthy"
    return f"{speed}, jam {condition['jam_angle_deg']:.0f}\\textdegree"


def _classical_rows(results: dict, objective: dict | None,
                    structured: dict | None = None) -> dict[str, dict]:
    rows = {c["key"]: c for c in results["controllers"]}
    if structured is not None:
        for key in ("structured_robust", "structured_scheduled"):
            grid = structured["controllers"][key]["grid"]["rows"]
            rows[key] = {
                "divergence": [r["divergence_rate"] for r in grid],
                "suppression": [r["suppression_rate"] for r in grid],
            }
    if objective is not None:
        ctrl = objective["grid"]["controllers"]["dlqg_objective"]
        rows["dlqg_objective"] = {
            "divergence": [r["divergence_rate"] for r in ctrl["rows"]],
            "suppression": [r["suppression_rate"] for r in ctrl["rows"]],
        }
    return rows


def _load_runs(root: Path, group: str, variant: str) -> list[dict]:
    runs = []
    for path in sorted(glob.glob(str(root / group / f"{variant}_s*.json"))):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload["variant"]["name"] != variant:
            continue
        runs.append(payload)
    return runs


def _healthy_decay(divergence: list[float], suppression: list[float], conditions: list[dict]) -> float:
    vals = [s for s, c in zip(suppression, conditions) if c["jam_surface"] < 0 and math.isfinite(s)]
    return float(np.mean(vals)) if vals else math.nan


def _fmt(value: float) -> str:
    return f"${value:+.2f}$"


def build_table(root: Path, results: dict, objective: dict | None,
                structured: dict | None = None) -> str:
    conditions = results["conditions"]
    feasible = _feasible(results)
    classical = _classical_rows(results, objective, structured)
    header = " & ".join(_short_label(conditions[i]) for i in feasible)
    lines = [
        r"\begin{tabular}{l" + "r" * len(feasible) + "rrr}",
        r"\toprule",
        r"Controller & " + header + r" & $n$ & Healthy mean & Held \\",
        r"\midrule",
    ]
    for key, label in CLASSICAL:
        row = classical.get(key)
        if row is None:
            continue
        cells = []
        for i in feasible:
            d, s = row["divergence"][i], row["suppression"][i]
            cells.append(r"\texttt{D}" if d > 0 else _fmt(s))
        healthy = _healthy_decay(row["divergence"], row["suppression"], conditions)
        held = sum(1 for i in feasible if row["divergence"][i] == 0.0)
        lines.append(f"{label} & " + " & ".join(cells) + f" & 1 & {_fmt(healthy)} & {held}/6 \\\\")
    lines.append(r"\midrule")
    for group, variant, label in LEARNED:
        runs = _load_runs(root, group, variant)
        if not runs:
            continue
        n = len(runs)
        cells = []
        for i in feasible:
            values = [r["results"][i]["suppression_rate"] for r in runs if r["results"][i]["divergence_rate"] == 0.0]
            failed = n - len(values)
            text = _fmt(float(np.mean(values))) if values else r"\texttt{D}"
            if failed and values:
                text += f"$^{{\\mathrm{{D}}{failed}}}$"
            cells.append(text)
        decays = []
        helds = []
        for r in runs:
            div = [x["divergence_rate"] for x in r["results"]]
            sup = [x["suppression_rate"] for x in r["results"]]
            decays.append(_healthy_decay(div, sup, conditions))
            helds.append(sum(1 for i in feasible if div[i] == 0.0))
        finite = [d for d in decays if math.isfinite(d)]
        mean = _fmt(float(np.mean(finite))) if finite else "--"
        if len(finite) >= 2:
            mean = f"${np.mean(finite):+.2f}\\pm{np.std(finite, ddof=1):.2f}$"
        lines.append(
            f"{label} & " + " & ".join(cells) + f" & {n} & {mean} & ${np.mean(helds):.1f}/6$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def exploration_points(root: Path) -> dict[str, dict[float, list[float]]]:
    """variant -> sigma -> per-run healthy decay, pooled over every group."""
    points: dict[str, dict[float, list[float]]] = {}
    seen = set()
    for path in sorted(glob.glob(str(root / "*" / "*.json"))):
        group = Path(path).parent.name
        if not (group.startswith("sweep_") or group in ("credit_s005", "credit_s030")):
            continue
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        variant = payload["variant"]["name"]
        if variant not in ("ippo_blended", "residual_only"):
            continue
        sigma = round(float(payload["initial_sigma"]), 2)
        key = (variant, sigma, int(payload["seed"]))
        if key in seen:
            continue
        seen.add(key)
        healthy = [
            r["suppression_rate"]
            for r in payload["results"]
            if r["condition"]["jam_surface"] < 0 and math.isfinite(r["suppression_rate"])
        ]
        if healthy:
            points.setdefault(variant, {}).setdefault(sigma, []).append(float(np.mean(healthy)))
    return points


def plot_exploration(points: dict, path: Path, dlqg_healthy: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from aegis.viz.paper import INK_MUTED, controller_color, use_paper_style

    use_paper_style()
    figure, axes = plt.subplots(figsize=(5.8, 3.7))
    axes.invert_yaxis()
    axes.axhline(dlqg_healthy, color=INK_MUTED, lw=1.0, ls=":")
    axes.text(0.0105, dlqg_healthy, "decentralised LQG (default weights)", va="bottom",
              ha="left", color=INK_MUTED, fontsize=7.5)
    labels = {"ippo_blended": ("blended credit", 3), "residual_only": ("residual on decentralised LQG", 5)}
    for variant, by_sigma in sorted(points.items()):
        sigmas = np.asarray(sorted(by_sigma))
        means, half = [], []
        for s in sigmas:
            v = np.asarray(by_sigma[s])
            means.append(v.mean())
            half.append(stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / math.sqrt(v.size) if v.size > 1 else 0.0)
            axes.scatter(np.full(v.size, s), v, s=8, alpha=0.35, color=controller_color(labels[variant][1]))
        n_text = f"n = {min(len(by_sigma[s]) for s in sigmas)}--{max(len(by_sigma[s]) for s in sigmas)} seeds"
        axes.errorbar(sigmas, means, yerr=half, fmt="o-", capsize=3, lw=1.6,
                      color=controller_color(labels[variant][1]),
                      label=f"{labels[variant][0]} (mean, 95% CI; {n_text})")
    axes.set_xscale("log")
    axes.set_xlabel("initial exploration $\\sigma_0$  [normalised action units]")
    axes.set_ylabel("healthy decay rate  [1/s]\nbetter $\\longrightarrow$")
    axes.legend(loc="lower left", fontsize=7)
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--results", default=str(REPO_ROOT / "paper" / "results.json"))
    parser.add_argument("--objective", default=str(REPO_ROOT / "paper" / "revision" / "objective_matched_dlqg.json"))
    parser.add_argument("--out", default=str(REPO_ROOT / "paper" / "revision" / "tab_main.tex"))
    parser.add_argument("--structured", default=str(REPO_ROOT / "paper" / "revision" / "structured_classical.json"))
    parser.add_argument("--fig", default=str(REPO_ROOT / "paper" / "figures" / "fig_exploration.pdf"))
    args = parser.parse_args()

    root = Path(args.root)
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    objective_path = Path(args.objective)
    objective = json.loads(objective_path.read_text(encoding="utf-8")) if objective_path.exists() else None
    structured_path = Path(args.structured)
    structured = json.loads(structured_path.read_text(encoding="utf-8")) if structured_path.exists() else None
    table = build_table(root, results, objective, structured)
    Path(args.out).write_text(table, encoding="utf-8")
    print(table)

    points = exploration_points(root)
    for variant, by_sigma in points.items():
        for sigma in sorted(by_sigma):
            v = np.asarray(by_sigma[sigma])
            print(f"{variant:14s} sigma={sigma:.2f} n={v.size} mean={v.mean():+.3f} sd={v.std(ddof=1) if v.size > 1 else 0:.3f}")
    dlqg = next(c for c in results["controllers"] if c["key"] == "dlqg_local")["healthy_suppression"]
    if points:
        plot_exploration(points, Path(args.fig), dlqg)
        print(f"wrote {args.fig}")


if __name__ == "__main__":
    main()
