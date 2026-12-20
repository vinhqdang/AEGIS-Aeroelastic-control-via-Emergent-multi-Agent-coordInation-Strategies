"""Revision statistics computed from per-seed training-run JSONs.

Reads every run JSON written by scripts/train_agents.py under a root directory
(one subdirectory per campaign group) and produces, in an output directory:

    summary.json        all statistics (NaN written as null)
    per_seed.csv        one row per run
    tab_*.tex           booktabs tabular fragments for the manuscript

Per run:
    healthy_decay       mean suppression_rate over the three healthy conditions
                        (jam_surface < 0); a condition with divergence keeps its
                        measured growth rate (positive), so it is penalised
    healthy_excluded    healthy conditions with divergence_rate > 0
    held                feasible conditions (paper/results.json) with divergence 0
    per-speed values    healthy suppression at 1.05, 1.25, 1.45 (NaN, printed D,
                        if any episode diverged)

Usage::

    python scripts/revision_stats.py --root runs_revision --out paper/revision
"""

from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

HEALTHY_SPEEDS = (1.05, 1.25, 1.45)
N_CONDITIONS = 9
N_BOOT = 10_000
BOOT_SEED = 0
MAIN_GROUPS = (
    "credit_s005",
    "credit_s030",
    "arch_s005",
    "surf8_s005",
    "authority_s005",
    "crediterr_col030",
    "crediterr_col060",
)
CREDITERR_GROUPS = ("crediterr_col030", "crediterr_col060")
SWEEP_GLOBS = ("sweep_blended_s*", "sweep_residual_s*")
SWEEP_VARIANTS = ("ippo_blended", "residual_only")
SWEEP_SOURCE_GROUPS = ("credit_s005", "credit_s030")
FACTORIAL_SIGMAS = (0.05, 0.30)
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = REPO_ROOT / "paper" / "results.json"


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_feasibility(path: Path) -> tuple[list[bool], list[tuple[float, int]]]:
    """Feasibility flags and (speed, jam_surface) per condition, in results.json order.

    Cells are matched to run results by position, the same order the campaign
    evaluates them in. (speed, surface) alone is not a key: the two jam cells at
    each speed share a surface and differ only by jam angle."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    conditions = payload["conditions"]
    if len(conditions) != N_CONDITIONS:
        raise ValueError(f"{path}: expected {N_CONDITIONS} conditions, got {len(conditions)}")
    flags = [bool(c["feasible"]) for c in conditions]
    cells = [(round(float(c["speed_ratio"]), 4), int(c["jam_surface"])) for c in conditions]
    return flags, cells


def parse_run(
    payload: dict,
    feasible_flags: list[bool],
    feasible_cells: list[tuple[float, int]],
) -> dict:
    """Reduce one run JSON to the per-run quantities used by all statistics.

    Raises ValueError if the run's conditions are not in results.json order."""
    if len(payload["results"]) != N_CONDITIONS:
        raise ValueError(f"expected {N_CONDITIONS} results, got {len(payload['results'])}")
    healthy_all: list[float] = []
    per_speed = [math.nan] * len(HEALTHY_SPEEDS)
    excluded = 0
    held = 0
    for index, result in enumerate(payload["results"]):
        cond = result["condition"]
        speed = float(cond["speed_ratio"])
        surface = int(cond["jam_surface"])
        divergence = float(result["divergence_rate"])
        suppression = float(result["suppression_rate"])

        if (round(speed, 4), surface) != feasible_cells[index]:
            raise ValueError(
                f"condition {index} is ({speed}, {surface}) but results.json has {feasible_cells[index]}"
            )
        if feasible_flags[index] and divergence == 0.0:
            held += 1

        if surface < 0:
            # Every healthy condition counts toward the healthy decay, diverged
            # or not: a diverged condition contributes its measured (positive)
            # growth rate, so divergence is penalised rather than dropped.
            if math.isfinite(suppression):
                healthy_all.append(suppression)
            if divergence == 0.0:
                for k, target in enumerate(HEALTHY_SPEEDS):
                    if abs(speed - target) < 1e-6:
                        per_speed[k] = suppression
            else:
                excluded += 1

    healthy_decay = float(np.mean(healthy_all)) if healthy_all else math.nan
    return {
        "variant": str(payload["variant"]["name"]),
        "seed": int(payload["seed"]),
        "sigma": round(float(payload["initial_sigma"]), 2),
        "healthy_decay": healthy_decay,
        "healthy_excluded": excluded,
        "held": held,
        "per_speed": per_speed,
    }


def load_group(
    root: Path,
    group: str,
    feasible_flags: list[bool],
    feasible_cells: list[tuple[float, int]],
    warnings_out: list[str],
) -> list[dict] | None:
    """All run records in root/group, or None if the directory is absent."""
    directory = root / group
    if not directory.is_dir():
        return None
    records = []
    for path in sorted(glob.glob(os.path.join(str(directory), "*.json"))):
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            record = parse_run(payload, feasible_flags, feasible_cells)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            warnings_out.append(f"skipped {path}: {error}")
            continue
        record["group"] = group
        record["path"] = path
        records.append(record)
    return records


# --------------------------------------------------------------------------
# Basic statistics
# --------------------------------------------------------------------------


def _finite(values) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def describe(values) -> dict:
    """n, mean, SD (ddof=1), 95% t-interval of the mean, median, min, max."""
    x = _finite(values)
    n = int(x.size)
    out = {
        "n": n,
        "mean": math.nan,
        "sd": math.nan,
        "ci_low": math.nan,
        "ci_high": math.nan,
        "median": math.nan,
        "min": math.nan,
        "max": math.nan,
    }
    if n == 0:
        return out
    out["mean"] = float(x.mean())
    out["median"] = float(np.median(x))
    out["min"] = float(x.min())
    out["max"] = float(x.max())
    if n >= 2:
        sd = float(x.std(ddof=1))
        half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
        out.update(sd=sd, ci_low=out["mean"] - half, ci_high=out["mean"] + half)
    return out


def hedges_correction(n1: int, n2: int) -> float:
    return 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)


def hedges_g(a, b) -> float:
    """Hedges' g: Cohen's d with pooled SD, times J = 1 - 3/(4(n1+n2)-9)."""
    x, y = _finite(a), _finite(b)
    n1, n2 = x.size, y.size
    if n1 < 2 or n2 < 2 or n1 + n2 <= 2:
        return math.nan
    pooled_var = ((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2)
    if pooled_var <= 0:
        return math.nan
    d = (x.mean() - y.mean()) / math.sqrt(pooled_var)
    return float(d * hedges_correction(n1, n2))


def holm_adjust(pvalues) -> list[float]:
    """Step-down Holm adjustment, monotone and capped at 1. NaN p-values are
    left out of the family size m and returned as NaN."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, math.nan)
    valid = [i for i in range(p.size) if math.isfinite(p[i])]
    m = len(valid)
    running = 0.0
    for rank, index in enumerate(sorted(valid, key=lambda i: p[i])):
        running = max(running, min(1.0, (m - rank) * p[index]))
        out[index] = running
    return out.tolist()


# --------------------------------------------------------------------------
# Pairwise comparisons
# --------------------------------------------------------------------------


def compare(a, b, label_a: str, label_b: str) -> dict:
    """Full comparison record for A - B. Bootstrap resamples A and B
    independently with the same seeded generator for every comparison."""
    x, y = _finite(a), _finite(b)
    na, nb = x.size, y.size
    row = {
        "A": label_a,
        "B": label_b,
        "n_A": int(na),
        "n_B": int(nb),
        "diff": math.nan,
        "diff_ci_low": math.nan,
        "diff_ci_high": math.nan,
        "welch_t": math.nan,
        "welch_p": math.nan,
        "cohen_d": math.nan,
        "hedges_g": math.nan,
        "mannwhitney_p": math.nan,
        "sd_ratio": math.nan,
        "sd_ratio_ci_low": math.nan,
        "sd_ratio_ci_high": math.nan,
        "brown_forsythe_p": math.nan,
        "holm_p": math.nan,
    }
    if na == 0 or nb == 0:
        return row
    row["diff"] = float(x.mean() - y.mean())
    if na < 2 or nb < 2:
        return row

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row["mannwhitney_p"] = float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
        welch = stats.ttest_ind(x, y, equal_var=False)
        row["welch_t"] = float(welch.statistic)
        row["welch_p"] = float(welch.pvalue)
        row["brown_forsythe_p"] = float(stats.levene(x, y, center="median").pvalue)
        pooled = math.sqrt(((na - 1) * x.var(ddof=1) + (nb - 1) * y.var(ddof=1)) / (na + nb - 2))
        if pooled > 0:
            row["cohen_d"] = float(row["diff"] / pooled)
            row["hedges_g"] = float(row["cohen_d"] * hedges_correction(na, nb))
        sd_a, sd_b = x.std(ddof=1), y.std(ddof=1)
        if sd_b > 0:
            row["sd_ratio"] = float(sd_a / sd_b)

    rng = np.random.default_rng(BOOT_SEED)
    idx_a = rng.integers(0, na, size=(N_BOOT, na))
    idx_b = rng.integers(0, nb, size=(N_BOOT, nb))
    boot_a, boot_b = x[idx_a], y[idx_b]
    boot_diff = boot_a.mean(axis=1) - boot_b.mean(axis=1)
    row["diff_ci_low"], row["diff_ci_high"] = (float(v) for v in np.percentile(boot_diff, [2.5, 97.5]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        boot_ratio = boot_a.std(axis=1, ddof=1) / boot_b.std(axis=1, ddof=1)
    boot_ratio = boot_ratio[np.isfinite(boot_ratio)]
    if boot_ratio.size:
        row["sd_ratio_ci_low"], row["sd_ratio_ci_high"] = (
            float(v) for v in np.percentile(boot_ratio, [2.5, 97.5])
        )
    return row


def run_family(name: str, pairs: list[tuple[str, np.ndarray, str, np.ndarray]]) -> dict:
    """pairs: (label_a, values_a, label_b, values_b). Holm over the family's Welch p."""
    rows = [compare(va, vb, la, lb) for la, va, lb, vb in pairs]
    adjusted = holm_adjust([row["welch_p"] for row in rows])
    for row, p_holm in zip(rows, adjusted):
        row["holm_p"] = p_holm
    return {"name": name, "m_tests": int(sum(math.isfinite(r["welch_p"]) for r in rows)), "comparisons": rows}


# --------------------------------------------------------------------------
# Two-way ANOVA (type II, OLS model comparison)
# --------------------------------------------------------------------------


def _dummies(labels: np.ndarray, levels: list) -> np.ndarray:
    """Treatment dummies (first level dropped) for a factor."""
    return np.column_stack([(labels == level).astype(float) for level in levels[1:]]) if len(levels) > 1 else np.zeros((labels.size, 0))


def _rss(design: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    return float(residual @ residual), int(np.linalg.matrix_rank(design))


def two_way_anova_type2(y, factor_a, factor_b) -> dict:
    """Type-II two-way ANOVA via nested OLS models. Works with unbalanced
    cells. Degrees of freedom use matrix ranks, so a single-level factor
    yields a zero-df row rather than an error."""
    y = np.asarray(y, dtype=float)
    a = np.asarray(factor_a)
    b = np.asarray(factor_b)
    levels_a = sorted(set(a.tolist()), key=str)
    levels_b = sorted(set(b.tolist()), key=str)
    intercept = np.ones((y.size, 1))
    xa = _dummies(a, levels_a)
    xb = _dummies(b, levels_b)
    xab = np.column_stack([xa[:, i] * xb[:, j] for i in range(xa.shape[1]) for j in range(xb.shape[1])]) if xa.shape[1] and xb.shape[1] else np.zeros((y.size, 0))

    m_b = np.hstack([intercept, xb])
    m_a = np.hstack([intercept, xa])
    m_ab = np.hstack([intercept, xa, xb])
    m_full = np.hstack([intercept, xa, xb, xab])

    rss_b, r_b = _rss(m_b, y)
    rss_a, r_a = _rss(m_a, y)
    rss_ab, r_ab = _rss(m_ab, y)
    rss_full, r_full = _rss(m_full, y)

    df_e = y.size - r_full
    ms_e = rss_full / df_e if df_e > 0 else math.nan

    def effect(ss: float, df: int) -> dict:
        if df <= 0 or not math.isfinite(ms_e) or ms_e <= 0:
            return {"ss": ss, "df": df, "F": math.nan, "p": math.nan, "partial_eta2": math.nan}
        f_value = (ss / df) / ms_e
        return {
            "ss": ss,
            "df": df,
            "F": float(f_value),
            "p": float(stats.f.sf(f_value, df, df_e)),
            "partial_eta2": float(ss / (ss + rss_full)) if ss + rss_full > 0 else math.nan,
        }

    return {
        "sigma": effect(rss_b - rss_ab, r_ab - r_b),
        "variant": effect(rss_a - rss_ab, r_ab - r_a),
        "interaction": effect(rss_ab - rss_full, r_full - r_ab),
        "error": {"ss": rss_full, "df": df_e},
        "levels_sigma": [str(v) for v in levels_a],
        "levels_variant": [str(v) for v in levels_b],
    }


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------


def _nan_to_none(obj):
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_nan_to_none(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _esc(name: str) -> str:
    return name.replace("_", r"\_")


def _num(value: float, digits: int = 3, signed: bool = False) -> str:
    """Plain number text, or '--' when the value is missing or NaN."""
    if value is None or not math.isfinite(value):
        return "--"
    return f"{value:{'+' if signed else ''}.{digits}f}"


def _m(value: float, digits: int = 3, signed: bool = False) -> str:
    """Math-mode number, or a plain '--' placeholder when missing."""
    text = _num(value, digits, signed)
    return text if text == "--" else f"${text}$"


def _p(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "--"
    if value < 0.001:
        return "$<0.001$"
    decimals = max(0, 2 - int(math.floor(math.log10(value))))
    return f"${value:.{decimals}f}$"


def _star(holm: float | None) -> str:
    return r"$^{*}$" if holm is not None and math.isfinite(holm) and holm < 0.05 else ""


def _pm(d: dict) -> str:
    if d["n"] == 0:
        return "--"
    if d["n"] < 2:
        return f"{_m(d['mean'])} (n$<$2)"
    return f"${_num(d['mean'])} \\pm {_num(d['sd'])}$"


def _ci(d: dict) -> str:
    if d["n"] < 2:
        return "n$<$2"
    return f"$[{_num(d['ci_low'])}, {_num(d['ci_high'])}]$"


def _held_cell(mean: float) -> str:
    return "--" if not math.isfinite(mean) else f"${mean:.1f}/6$"


def _variant_table(rows: list[tuple[str, dict, dict]], caption_note: str = "") -> str:
    lines = [
        *( [f"% {caption_note}"] if caption_note else [] ),
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Variant & $n$ & Healthy decay [1/s] & 95\% CI & Conditions held \\",
        r"\midrule",
    ]
    for label, dstats, held in rows:
        lines.append(
            f"{label} & {dstats['n']} & {_pm(dstats)} & {_ci(dstats)} & {_held_cell(held['mean'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def _tests_table(comparisons: list[dict], caption_note: str = "") -> str:
    lines = [
        *( [f"% {caption_note}"] if caption_note else [] ),
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Comparison & $\Delta$ mean [95\% CI] & Hedges' $g$ & $p_{\mathrm{Welch}}$ & $p_{\mathrm{Holm}}$ & SD ratio [95\% CI] \\",
        r"\midrule",
    ]
    for row in comparisons:
        delta = _m(row["diff"], signed=True)
        if math.isfinite(row["diff_ci_low"]):
            delta += f" $[{_num(row['diff_ci_low'], signed=True)}, {_num(row['diff_ci_high'], signed=True)}]$"
        g_cell = _m(row["hedges_g"], 2)
        ratio = _m(row["sd_ratio"], 2)
        if math.isfinite(row["sd_ratio_ci_low"]):
            ratio += f" $[{_num(row['sd_ratio_ci_low'], 2)}, {_num(row['sd_ratio_ci_high'], 2)}]$"
        lines.append(
            f"\\texttt{{{_esc(row['A'])}}} vs \\texttt{{{_esc(row['B'])}}} & {delta} & {g_cell} & "
            f"{_p(row['welch_p'])} & {_p(row['holm_p'])}{_star(row['holm_p'])} & {ratio} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def _factorial_table(result: dict) -> str:
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Effect & df & $F$ & $p$ & partial $\eta^{2}$ \\",
        r"\midrule",
    ]
    names = {"sigma": r"Exploration $\sigma$", "variant": "Variant", "interaction": r"$\sigma \times$ variant"}
    for key in ("sigma", "variant", "interaction"):
        effect = result[key]
        lines.append(
            f"{names[key]} & {effect['df']} & {_m(effect['F'], 2)} & {_p(effect['p'])} & "
            f"{_m(effect['partial_eta2'], 2)} \\\\"
        )
    lines += [
        r"\midrule",
        f"Residual & {result['error']['df']} & & & \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    return "\n".join(lines)


def _sweep_table(rows: list[dict]) -> str:
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Variant & $\sigma_0$ & $n$ & Healthy decay [1/s] & 95\% CI & Conditions held \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"\\texttt{{{_esc(row['variant'])}}} & {row['sigma']:.2f} & {row['healthy_decay']['n']} & "
            f"{_pm(row['healthy_decay'])} & {_ci(row['healthy_decay'])} & "
            f"{_held_cell(row['held']['mean'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def _per_seed_table(groups: dict, names: tuple[str, ...]) -> str:
    """Long per-seed table: healthy decay at each speed (D = diverged),
    healthy mean, and conditions held."""
    lines = [
        r"\begin{longtable}{llrrrrrr}",
        r"\caption{Every trained policy: healthy decay rate [1/s] per speed "
        r"(\texttt{D}: episodes diverged in that condition; the healthy mean then "
        r"includes its measured, positive growth rate), healthy mean, and feasible "
        r"conditions held (of six).}\label{tab:per-seed} \\",
        r"\toprule",
        r"Group & Variant & Seed & $1.05\,U_\mathrm{f}$ & $1.25\,U_\mathrm{f}$ & $1.45\,U_\mathrm{f}$ & Healthy mean & Held \\",
        r"\midrule",
        r"\endhead",
    ]

    def cell(v: float) -> str:
        return r"\texttt{D}" if not math.isfinite(v) else f"${v:+.3f}$"

    for name in names:
        for r in sorted(groups.get(name) or [], key=lambda r: (r["variant"], r["seed"])):
            mean = "--" if not math.isfinite(r["healthy_decay"]) else f"${r['healthy_decay']:+.3f}$"
            lines.append(
                f"\\texttt{{{_esc(name)}}} & \\texttt{{{_esc(r['variant'])}}} & {r['seed']} & "
                + " & ".join(cell(v) for v in r["per_speed"])
                + f" & {mean} & {r['held']} \\\\"
            )
    lines += [r"\bottomrule", r"\end{longtable}", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def _values(records: list[dict], key: str) -> np.ndarray:
    return np.asarray([r[key] for r in records], dtype=float)


def _variant_records(records: list[dict] | None, variant: str) -> list[dict]:
    return [r for r in (records or []) if r["variant"] == variant]


def _variants(records: list[dict] | None) -> list[str]:
    return sorted({r["variant"] for r in (records or [])})


def analyse(root: Path, results_path: Path) -> dict:
    notes: list[str] = []
    feasible_flags, feasible_cells = load_feasibility(results_path)

    group_names = list(MAIN_GROUPS)
    sweep_dirs = []
    for pattern in SWEEP_GLOBS:
        sweep_dirs += sorted(Path(p).name for p in glob.glob(str(root / pattern)) if Path(p).is_dir())
    group_names += sweep_dirs

    groups: dict[str, list[dict] | None] = {}
    for name in group_names:
        groups[name] = load_group(root, name, feasible_flags, feasible_cells, notes)

    present = {name: (len(recs) if recs is not None else None) for name, recs in groups.items()}
    missing = [name for name in MAIN_GROUPS if groups[name] is None]

    # Per (group, variant) descriptive statistics.
    variant_stats: dict[str, dict] = {}
    for name in MAIN_GROUPS:
        records = groups.get(name)
        if records is None:
            continue
        variant_stats[name] = {}
        for variant in _variants(records):
            recs = _variant_records(records, variant)
            variant_stats[name][variant] = {
                "n_runs": len(recs),
                "healthy_decay": describe(_values(recs, "healthy_decay")),
                "held": describe(_values(recs, "held")),
                "healthy_excluded_total": int(sum(r["healthy_excluded"] for r in recs)),
            }

    def sample(name: str, variant: str) -> np.ndarray:
        return _finite(_values(_variant_records(groups.get(name), variant), "healthy_decay"))

    def family_all_pairs(name: str, group: str) -> dict:
        variants = _variants(groups.get(group))
        pairs = [
            (f"{a}", sample(group, a), f"{b}", sample(group, b))
            for a, b in itertools.combinations(variants, 2)
        ]
        return run_family(name, pairs)

    families: dict[str, dict] = {}
    families["F1_credit_s005"] = family_all_pairs("F1_credit_s005", "credit_s005")
    families["F3_credit_s030"] = family_all_pairs("F3_credit_s030", "credit_s030")
    families["F4_surf8"] = family_all_pairs("F4_surf8", "surf8_s005")
    families["F5_authority"] = family_all_pairs("F5_authority", "authority_s005")

    arch_pairs = []
    for variant in _variants(groups.get("arch_s005")):
        if variant == "ippo_blended" or groups.get("credit_s005") is None:
            continue
        arch_pairs.append((variant, sample("arch_s005", variant), "ippo_blended", sample("credit_s005", "ippo_blended")))
    families["F2_arch_vs_blended"] = run_family("F2_arch_vs_blended", arch_pairs)

    # F8: blended credit computed from a wrong per-surface effectiveness
    # (plant unchanged) against the exact-credit blended runs.
    crediterr_pairs = []
    if groups.get("credit_s005") is not None:
        for group in CREDITERR_GROUPS:
            if groups.get(group):
                crediterr_pairs.append(
                    (group, sample(group, "ippo_blended"), "ippo_blended", sample("credit_s005", "ippo_blended"))
                )
    families["F8_crediterr"] = run_family("F8_crediterr", crediterr_pairs)

    # F6: two-way ANOVA on the variants present in both credit groups.
    factorial = None
    shared = sorted(set(_variants(groups.get("credit_s005"))) & set(_variants(groups.get("credit_s030"))))
    if shared:
        rows = []
        for group, sigma in (("credit_s005", FACTORIAL_SIGMAS[0]), ("credit_s030", FACTORIAL_SIGMAS[1])):
            for variant in shared:
                for r in _variant_records(groups.get(group), variant):
                    if math.isfinite(r["healthy_decay"]) and round(r["sigma"], 2) == round(sigma, 2):
                        rows.append((r["healthy_decay"], round(r["sigma"], 2), variant))
        if rows:
            y = np.asarray([r[0] for r in rows])
            sig = np.asarray([f"{r[1]:.2f}" for r in rows], dtype=object)
            var = np.asarray([r[2] for r in rows], dtype=object)
            factorial = {"variants": shared, "n": int(y.size), **two_way_anova_type2(y, sig, var)}

    # F7: Kendall tau between variant rankings in credit_s005 and authority_s005.
    kendall = {"common_variants": [], "tau": None, "p": None}
    common = sorted(set(_variants(groups.get("credit_s005"))) & set(_variants(groups.get("authority_s005"))))
    kendall["common_variants"] = common
    if len(common) >= 2:
        means_c = [describe(sample("credit_s005", v))["mean"] for v in common]
        means_a = [describe(sample("authority_s005", v))["mean"] for v in common]
        if all(math.isfinite(v) for v in means_c + means_a):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                tau, p = stats.kendalltau(means_c, means_a)
            kendall["tau"] = float(tau) if math.isfinite(tau) else None
            kendall["p"] = float(p) if math.isfinite(p) else None

    # Exploration sweep: blended and residual, keyed by recorded initial_sigma.
    sweep_pool: list[dict] = []
    for name in list(SWEEP_SOURCE_GROUPS) + sweep_dirs:
        for r in groups.get(name) or []:
            if r["variant"] in SWEEP_VARIANTS:
                sweep_pool.append(r)
    keys = [(r["variant"], r["sigma"], r["seed"]) for r in sweep_pool]
    duplicates = len(keys) - len(set(keys))
    if duplicates:
        notes.append(f"{duplicates} duplicate (variant, sigma, seed) runs across sweep groups were kept")
    sweep_rows = []
    for variant in SWEEP_VARIANTS:
        for sigma in sorted({r["sigma"] for r in sweep_pool if r["variant"] == variant}):
            recs = [r for r in sweep_pool if r["variant"] == variant and r["sigma"] == sigma]
            sweep_rows.append(
                {
                    "variant": variant,
                    "sigma": sigma,
                    "healthy_decay": describe(_values(recs, "healthy_decay")),
                    "held": describe(_values(recs, "held")),
                }
            )

    if missing:
        notes.append("missing groups: " + ", ".join(missing))
    if groups.get("surf8_s005") is not None:
        notes.append(
            "8-surface runs (surf8_s005) use the 3-surface feasibility list from results.json; "
            "their held counts are not validated against an 8-surface feasibility analysis"
        )

    return {
        "root": str(root),
        "results_json": str(results_path),
        "feasible_flags": feasible_flags,
        "groups_present": present,
        "groups_missing": missing,
        "notes": notes,
        "variant_stats": variant_stats,
        "families": families,
        "factorial": factorial,
        "kendall_tau_credit_vs_authority": kendall,
        "sweep": sweep_rows,
        "_groups": groups,
    }


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def write_outputs(result: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    groups = result.pop("_groups")

    with (out / "per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["group", "variant", "seed", "sigma", "healthy_decay", "healthy_excluded", "held",
             *[f"healthy_{s:.2f}" for s in HEALTHY_SPEEDS]]
        )
        for name, recs in groups.items():
            for r in recs or []:
                def cell(v: float) -> str:
                    return "" if not math.isfinite(v) else f"{v:.6g}"

                writer.writerow(
                    [name, r["variant"], r["seed"], f"{r['sigma']:.2f}", cell(r["healthy_decay"]),
                     r["healthy_excluded"], r["held"], *[cell(v) for v in r["per_speed"]]]
                )

    (out / "summary.json").write_text(
        json.dumps(_nan_to_none(result), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    vs = result["variant_stats"]
    fams = result["families"]

    def rows_for(group: str, extra_reference: bool = False) -> list[tuple[str, dict, dict]]:
        rows = []
        for variant, st in vs.get(group, {}).items():
            rows.append((f"\\texttt{{{_esc(variant)}}}", st["healthy_decay"], st["held"]))
        if extra_reference and "ippo_blended" in vs.get("credit_s005", {}):
            ref = vs["credit_s005"]["ippo_blended"]
            rows.append(("\\texttt{ippo\\_blended} (ref.)", ref["healthy_decay"], ref["held"]))
        return rows

    tex: dict[str, str] = {}
    if vs.get("credit_s005") is not None:
        tex["tab_credit_s005.tex"] = _variant_table(rows_for("credit_s005"))
        tex["tab_credit_s005_tests.tex"] = _tests_table(fams["F1_credit_s005"]["comparisons"])
    if vs.get("arch_s005") is not None:
        tex["tab_arch.tex"] = _variant_table(rows_for("arch_s005", extra_reference=True))
        tex["tab_arch_tests.tex"] = _tests_table(fams["F2_arch_vs_blended"]["comparisons"])
    if vs.get("surf8_s005") is not None:
        note = "held uses the 3-surface feasibility list (not validated for 8 surfaces)"
        tex["tab_surf8.tex"] = _variant_table(rows_for("surf8_s005"), note)
        tex["tab_surf8_tests.tex"] = _tests_table(fams["F4_surf8"]["comparisons"], note)
    if vs.get("authority_s005") is not None:
        tex["tab_authority.tex"] = _variant_table(rows_for("authority_s005"))
        tex["tab_authority_tests.tex"] = _tests_table(fams["F5_authority"]["comparisons"])
    if any(vs.get(g) for g in CREDITERR_GROUPS):
        rows = []
        if "ippo_blended" in vs.get("credit_s005", {}):
            ref = vs["credit_s005"]["ippo_blended"]
            rows.append(("exact $b_k$", ref["healthy_decay"], ref["held"]))
        for group, label in zip(CREDITERR_GROUPS, ("$s=0.3$", "$s=0.6$")):
            st = vs.get(group, {}).get("ippo_blended")
            if st is not None:
                rows.append((label, st["healthy_decay"], st["held"]))
        tex["tab_crediterr.tex"] = _variant_table(rows)
        tex["tab_crediterr_tests.tex"] = _tests_table(fams["F8_crediterr"]["comparisons"])
    per_seed_groups = ("credit_s005", "credit_s030", "arch_s005", "authority_s005", "surf8_s005", *CREDITERR_GROUPS)
    tex["tab_per_seed.tex"] = _per_seed_table(groups, per_seed_groups)
    if result["factorial"] is not None:
        tex["tab_factorial.tex"] = _factorial_table(result["factorial"])
    if result["sweep"]:
        tex["tab_sweep.tex"] = _sweep_table(result["sweep"])
    for filename, body in tex.items():
        (out / filename).write_text(body, encoding="utf-8")


def _format_console(result: dict) -> str:
    lines = ["groups:"]
    for name, count in result["groups_present"].items():
        if name in MAIN_GROUPS or count is not None:
            lines.append(f"  {name:20s} {'missing' if count is None else f'{count} runs'}")
    for name, st in result["variant_stats"].items():
        for variant, s in st.items():
            d = s["healthy_decay"]
            if d["n"] < 2:
                summary_cell = "n<2"
            else:
                summary_cell = f"mean={d['mean']:+.3f} sd={d['sd']:.3f}"
            held_mean = s["held"]["mean"]
            held_cell = "--" if not math.isfinite(held_mean) else f"{held_mean:.2f}/6"
            lines.append(
                f"  {name:16s} {variant:16s} n={d['n']:<3d} {summary_cell}  held={held_cell}"
            )
    for key, fam in result["families"].items():
        lines.append(f"{key}: {len(fam['comparisons'])} comparisons")
        for row in fam["comparisons"]:
            if math.isfinite(row["welch_p"]):
                lines.append(
                    f"  {row['A']} vs {row['B']}: diff={_num(row['diff'], signed=True)} "
                    f"g={_num(row['hedges_g'], 2)} p={_num(row['welch_p'])} p_holm={_num(row['holm_p'])}"
                )
            else:
                lines.append(f"  {row['A']} vs {row['B']}: n<2 (no test)")
    if result["factorial"] is None:
        lines.append("factorial: no shared variants/sigma levels yet")
    else:
        f = result["factorial"]
        lines.append(f"factorial: n={f['n']}, variants={f['variants']}")
        for key in ("sigma", "variant", "interaction"):
            e = f[key]
            lines.append(f"  {key}: df={e['df']} F={_num(e['F'], 2)} p={_num(e['p'])}")
    k = result["kendall_tau_credit_vs_authority"]
    lines.append(f"kendall tau (credit_s005 vs authority_s005): {k['tau'] if k['tau'] is not None else 'n<2'}")
    lines.append("sweep:")
    for row in result["sweep"]:
        d = row["healthy_decay"]
        lines.append(
            f"  {row['variant']:14s} sigma={row['sigma']:.2f} n={d['n']}"
            + ("" if d["n"] < 2 else f" mean={d['mean']:+.3f} sd={d['sd']:.3f}")
        )
    for note in result["notes"]:
        lines.append(f"note: {note}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="results/revision_runs", help="directory containing group subdirectories")
    parser.add_argument("--out", default="paper/revision", help="output directory")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS), help="paper/results.json for feasibility")
    args = parser.parse_args(argv)

    result = analyse(Path(args.root), Path(args.results))
    out = Path(args.out)
    write_outputs(result, out)
    print(_format_console(result))
    print(f"\nwrote {out / 'summary.json'}, {out / 'per_seed.csv'} and tex fragments to {out}")


if __name__ == "__main__":
    main()
