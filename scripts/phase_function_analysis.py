"""Does the learned spanwise phase pattern matter for suppression?

The paper's "emergent spanwise phase coordination" finding is a measured
property of trained policies (see scripts/phase_figure.py and
aegis/analysis/phase.py). A reviewer's objection is that the pattern is only
descriptive: nothing shows it does any work. This script provides two pieces of
evidence.

(A) Correlation across trained policies. Every ``<variant>_s<seed>.pt`` in the
    given run directories is rebuilt exactly as scripts/phase_figure.py rebuilds
    a variant (but for that seed file), its phase profile is measured, and the
    spanwise phase gradient is correlated with the healthy-condition decay
    recorded in the run's own JSON. More negative decay is better.

(B) Intervention. A controller wrapper delays the command of surface k by d_k
    control steps (dt = 5 ms). Uniform delays shift absolute phase and keep the
    spanwise gradient; differential delays with the same mean change it. Each
    case is evaluated with aegis.learning.evaluate on the three healthy
    conditions and its phase gradient is measured again, so the question "does
    changing the gradient hurt more than a uniform lag?" is answered directly.

Outputs (under --out-dir and --fig)::

    phase_function.json        raw per-run and per-case numbers, statistics
    tab_phase_function.tex     booktabs tabular fragment (no float)
    fig_phase_function.pdf     phase gradient vs decay; intervention cases

Usage (from the repository root)::

    python scripts/phase_function_analysis.py \\
        --runs runs_revision/credit_s005 --runs runs_revision/arch_s005

Smoke test::

    python scripts/phase_function_analysis.py --runs <campaign>/credit_s005 \\
        --max-runs 4 --eval-episodes 4 --out-dir <scratch>/phase_smoke \\
        --fig <scratch>/phase_smoke/fig_phase_function.pdf
"""

from __future__ import annotations

import os

# One thread per process by default; set before numpy/torch are imported.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from collections import deque  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402

from aegis.analysis.phase import measure_phase_profile  # noqa: E402
from aegis.envs.batched import BatchedFlutterEnv  # noqa: E402
from aegis.envs.flutter_marl import EnvConfig  # noqa: E402
from aegis.learning.evaluate import LearnedController, evaluate, standard_conditions  # noqa: E402
from aegis.learning.networks import MultiAgentPolicy, PolicySpec  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = REPO_ROOT / "paper" / "results.json"
EXPECTED_SURFACES = 3
CENTRAL_STATE_DIM = 12  # as scripts/phase_figure.py and scripts/train_agents.py

# Delay cases, (d_1, d_2, d_3) in control steps. Mean delay is 2 for every
# case except the baseline, so the differential cases differ from the uniform
# case only in how the delay is spread along the span.
CASES: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("baseline", (0, 0, 0)),
    ("uniform", (2, 2, 2)),
    ("diff_420", (4, 2, 0)),
    ("diff_024", (0, 2, 4)),
    ("diff_321", (3, 2, 1)),
    ("diff_123", (1, 2, 3)),
)
UNIFORM_CASE = "uniform"
DIFFERENTIAL_CASES = ("diff_420", "diff_024", "diff_321", "diff_123")
# Okabe-Ito palette: colourblind-safe.
PALETTE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000")

_CHECKPOINT_RE = re.compile(r"^(?P<variant>.+?)(?:_n(?P<surfaces>\d+))?_s(?P<seed>\d+)$")


# --------------------------------------------------------------------------
# Delay wrapper
# --------------------------------------------------------------------------


class DelayedController:
    """Delays each surface's command by a fixed number of control steps.

    Surface k is driven by the action the wrapped controller produced ``d_k``
    steps earlier; until then its FIFO holds zeros. ``reset`` rebuilds the FIFOs
    and resets the wrapped controller. ``evaluate`` and ``measure_phase_profile``
    both call it at the start of every episode, so no delayed command leaks from
    one episode into the next. With all delays zero the output is a copy of the
    wrapped controller's output, bitwise.
    """

    def __init__(self, controller, delays) -> None:
        delays = tuple(int(d) for d in delays)
        if any(d < 0 for d in delays):
            raise ValueError(f"delays must be non-negative, got {delays}")
        self.controller = controller
        self.delays = delays
        self._queues: list[deque] | None = None

    def reset(self, n_envs: int) -> None:
        self.controller.reset(n_envs)
        self._queues = [deque(np.zeros(n_envs) for _ in range(d)) for d in self.delays]

    def __call__(self, env, observation: np.ndarray) -> np.ndarray:
        if self._queues is None:
            self.reset(env.n_envs)
        action = np.asarray(self.controller(env, observation))
        output = np.array(action, copy=True)
        for surface, delay in enumerate(self.delays):
            if delay == 0:
                continue
            queue = self._queues[surface]
            queue.append(np.array(action[:, surface], dtype=np.float64))
            output[:, surface] = queue.popleft()
        return output


# --------------------------------------------------------------------------
# Loading policies
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyFile:
    group: str
    variant: str
    seed: int
    n_surfaces: int
    checkpoint: Path
    metadata: Path

    @property
    def key(self) -> str:
        return f"{self.group}/{self.variant}_s{self.seed}"


def _surface_count(payload: dict, filename_tag: str | None) -> int:
    """Surface count of a run. train_agents.py does not write it to the JSON, so
    the fallback is the ``_n<k>_`` tag it adds to filenames when --surfaces is
    given; without a tag the run used the default 3-surface layout."""
    for key in ("n_surfaces", "surfaces"):
        value = payload.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, list):
            return len(value)
    if filename_tag is not None:
        return int(filename_tag)
    return EXPECTED_SURFACES


def discover_policies(
    run_dirs: list[Path], max_runs: int, log
) -> tuple[list[PolicyFile], list[str]]:
    """Every checkpoint with a sibling JSON and the expected surface count."""
    found: list[PolicyFile] = []
    skipped: list[str] = []
    for run_dir in run_dirs:
        if not run_dir.is_dir():
            log(f"warning: run directory {run_dir} does not exist; skipped")
            continue
        for checkpoint in sorted(run_dir.glob("*.pt")):
            match = _CHECKPOINT_RE.match(checkpoint.stem)
            if match is None:
                skipped.append(f"{checkpoint}: name is not <variant>_s<seed>.pt")
                continue
            metadata = checkpoint.with_suffix(".json")
            if not metadata.is_file():
                skipped.append(f"{checkpoint}: no sibling .json")
                continue
            payload = json.loads(metadata.read_text(encoding="utf-8"))
            surfaces = _surface_count(payload, match.group("surfaces"))
            if surfaces != EXPECTED_SURFACES:
                skipped.append(f"{checkpoint}: {surfaces} surfaces, analysis needs {EXPECTED_SURFACES}")
                continue
            found.append(
                PolicyFile(
                    group=run_dir.name,
                    variant=match.group("variant"),
                    seed=int(match.group("seed")),
                    n_surfaces=surfaces,
                    checkpoint=checkpoint,
                    metadata=metadata,
                )
            )
    found.sort(key=lambda p: (p.group, p.variant, p.seed))
    if max_runs > 0:
        found = found[:max_runs]
    return found, skipped


def rebuild_policy(policy: PolicyFile, device: torch.device) -> tuple[LearnedController, EnvConfig]:
    """Rebuild one trained policy and its environment, as scripts/phase_figure.py
    does for metadata[0], but for this checkpoint's own JSON and seed."""
    payload = json.loads(policy.metadata.read_text(encoding="utf-8"))
    variant = payload["variant"]
    config = EnvConfig(
        reward_mode=variant["reward_mode"],
        comm_mode=variant["comm_mode"],
        base_controller=variant.get("base_controller", "none"),
        residual_authority=variant.get("residual_authority", 1.0),
        speed_ratio_range=(1.0, 1.5),
        episode_duration=2.0,
        control_authority_scale=float(payload.get("control_authority_scale", 1.0)),
    )
    probe = BatchedFlutterEnv(config, n_envs=1, seed=0)
    spec = PolicySpec(
        obs_dim=probe.obs_dim,
        n_agents=probe.n_agents,
        use_phasor_consensus=variant["use_phasor_consensus"],
        use_phase_locked_head=variant["use_phase_locked_head"],
        consensus_rounds=variant.get("consensus_rounds", 2),
        # phase_figure.py omits this flag; health-channel variants need it to load.
        use_health_channel=variant.get("use_health_channel", False),
        central_state_dim=CENTRAL_STATE_DIM if variant.get("central_critic") else None,
    )
    policy_net = MultiAgentPolicy(spec).to(device)
    policy_net.load_state_dict(
        torch.load(policy.checkpoint, map_location=device, weights_only=True)
    )
    policy_net.eval()
    return LearnedController(policy_net, device), config


def _load_revision_stats():
    """Import scripts/revision_stats.py by path, to reuse its healthy_decay code."""
    path = REPO_ROOT / "scripts" / "revision_stats.py"
    spec = importlib.util.spec_from_file_location("revision_stats", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# Part A: correlation across policies
# --------------------------------------------------------------------------


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def measure_policies(policies, device, rs, feasible_flags, feasible_cells, log) -> list[dict]:
    rows = []
    for policy in policies:
        payload = json.loads(policy.metadata.read_text(encoding="utf-8"))
        try:
            record = rs.parse_run(payload, feasible_flags, feasible_cells)
            decay = record["healthy_decay"]
            excluded = record["healthy_excluded"]
        except ValueError as error:
            log(f"warning: {policy.key}: healthy decay unavailable ({error})")
            decay, excluded = math.nan, None
        controller, config = rebuild_policy(policy, device)
        profile = measure_phase_profile(controller, config, policy.key)
        row = {
            "group": policy.group,
            "variant": policy.variant,
            "seed": policy.seed,
            "key": policy.key,
            "n_surfaces": policy.n_surfaces,
            "dominant_hz": profile.dominant_hz,
            "phase_gradient": profile.phase_gradient(),
            "authority_fraction": profile.authority_fraction,
            "healthy_decay": decay,
            "healthy_excluded": excluded,
        }
        rows.append(row)
        log(
            f"  A {policy.key:38s} f*={row['dominant_hz']:6.2f} Hz  "
            f"grad={row['phase_gradient']:+8.1f} deg/span  "
            f"decay={decay:+.3f} 1/s"
        )
    return rows


def _correlate(x: np.ndarray, y: np.ndarray, n_boot: int, boot_seed: int) -> dict:
    n = int(x.size)
    out = {
        "n": n,
        "spearman_rho": math.nan,
        "spearman_p": math.nan,
        "kendall_tau": math.nan,
        "kendall_p": math.nan,
        "spearman_ci95": [math.nan, math.nan],
    }
    if n < 3 or np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spearman = stats.spearmanr(x, y)
        kendall = stats.kendalltau(x, y)
    out.update(
        spearman_rho=float(spearman.statistic),
        spearman_p=float(spearman.pvalue),
        kendall_tau=float(kendall.statistic),
        kendall_p=float(kendall.pvalue),
    )
    if n_boot > 0:
        rng = np.random.default_rng(boot_seed)
        draws = []
        for indices in rng.integers(0, n, size=(n_boot, n)):
            xs, ys = x[indices], y[indices]
            if np.ptp(xs) == 0.0 or np.ptp(ys) == 0.0:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                draws.append(float(stats.spearmanr(xs, ys).statistic))
        if draws:
            out["spearman_ci95"] = [
                float(np.percentile(draws, 2.5)),
                float(np.percentile(draws, 97.5)),
            ]
    return out


def correlation_summary(rows: list[dict], n_boot: int, boot_seed: int) -> dict:
    valid = [r for r in rows if _finite(r["phase_gradient"]) and _finite(r["healthy_decay"])]
    x = np.asarray([r["phase_gradient"] for r in valid], dtype=float)
    y = np.asarray([r["healthy_decay"] for r in valid], dtype=float)
    overall = _correlate(x, y, n_boot, boot_seed)
    within = {}
    for variant in sorted({r["variant"] for r in valid}):
        mask = np.asarray([r["variant"] == variant for r in valid])
        if mask.sum() >= 5:
            within[variant] = _correlate(x[mask], y[mask], 0, boot_seed)
    return {"overall": overall, "within_variant": within, "n_valid": len(valid)}


# --------------------------------------------------------------------------
# Part B: delay intervention
# --------------------------------------------------------------------------


def _healthy_decay(results) -> float:
    """Revision-stats convention: mean suppression over all healthy conditions,
    a diverged condition keeping its measured growth rate; NaN if none is finite."""
    values = [r.suppression_rate for r in results if math.isfinite(r.suppression_rate)]
    return float(np.mean(values)) if values else math.nan


def intervene(policies, device, eval_episodes: int, log) -> tuple[list[dict], list[dict]]:
    """Evaluate every delay case on every policy. Returns (per-run rows, checks)."""
    healthy = [c for c in standard_conditions() if c.jam_surface < 0]
    rows: list[dict] = []
    checks: list[dict] = []
    for policy in policies:
        base, config = rebuild_policy(policy, device)

        # Transparency check: the wrapper at zero delay must not change anything.
        plain = evaluate(base, config, healthy, n_episodes=eval_episodes)
        zero = evaluate(DelayedController(base, (0, 0, 0)), config, healthy, n_episodes=eval_episodes)
        identical = all(
            a.suppression_rate == b.suppression_rate and a.divergence_rate == b.divergence_rate
            for a, b in zip(plain, zero, strict=True)
        )
        checks.append({"key": policy.key, "zero_delay_identical": bool(identical)})
        if not identical:
            log(f"warning: {policy.key}: zero-delay wrapper changed the evaluation")

        for case, delays in CASES:
            controller = DelayedController(base, delays)
            results = evaluate(controller, config, healthy, n_episodes=eval_episodes)
            profile = measure_phase_profile(controller, config, f"{policy.key}:{case}")
            row = {
                "case": case,
                "delays": list(delays),
                "key": policy.key,
                "group": policy.group,
                "variant": policy.variant,
                "seed": policy.seed,
                "healthy_decay": _healthy_decay(results),
                "divergence_pct": 100.0 * float(np.mean([r.divergence_rate for r in results])),
                "phase_gradient": profile.phase_gradient(),
                "dominant_hz": profile.dominant_hz,
                "authority_fraction": profile.authority_fraction,
                "per_condition": [
                    {
                        "speed_ratio": r.condition.speed_ratio,
                        "suppression_rate": r.suppression_rate,
                        "divergence_rate": r.divergence_rate,
                        "peak_tip_plunge": r.peak_tip_plunge,
                    }
                    for r in results
                ],
            }
            rows.append(row)
            log(
                f"  B {policy.key:34s} {case:9s} {str(tuple(delays)):10s} "
                f"decay={row['healthy_decay']:+.3f}  div={row['divergence_pct']:5.1f}%  "
                f"grad={row['phase_gradient']:+8.1f}"
            )
    return rows, checks


def _mean_sd(values) -> tuple[float, float, int]:
    finite = np.asarray([v for v in values if _finite(v)], dtype=float)
    if finite.size == 0:
        return math.nan, math.nan, 0
    sd = float(np.std(finite, ddof=1)) if finite.size >= 2 else math.nan
    return float(finite.mean()), sd, int(finite.size)


def case_summary(rows: list[dict]) -> list[dict]:
    summary = []
    for case, delays in CASES:
        subset = [r for r in rows if r["case"] == case]
        decay_mean, decay_sd, n = _mean_sd([r["healthy_decay"] for r in subset])
        div_mean, div_sd, _ = _mean_sd([r["divergence_pct"] for r in subset])
        grad_mean, grad_sd, _ = _mean_sd([r["phase_gradient"] for r in subset])
        hz_mean, _, _ = _mean_sd([r["dominant_hz"] for r in subset])
        summary.append(
            {
                "case": case,
                "delays": list(delays),
                "label": "(" + ",".join(str(d) for d in delays) + ")",
                "n_seeds": n,
                "healthy_decay_mean": decay_mean,
                "healthy_decay_sd": decay_sd,
                "divergence_pct_mean": div_mean,
                "divergence_pct_sd": div_sd,
                "phase_gradient_mean": grad_mean,
                "phase_gradient_sd": grad_sd,
                "dominant_hz_mean": hz_mean,
            }
        )
    return summary


def _holm(pvalues: list[float]) -> list[float]:
    """Step-down Holm adjustment; NaN entries are left out of the family size."""
    out = [math.nan] * len(pvalues)
    valid = sorted((i for i, p in enumerate(pvalues) if _finite(p)), key=lambda i: pvalues[i])
    running = 0.0
    for rank, index in enumerate(valid):
        running = max(running, min(1.0, (len(valid) - rank) * pvalues[index]))
        out[index] = running
    return out


def _paired_block(by_case: dict[str, dict[str, float]], case: str, n_boot: int,
                  boot_seed: int) -> dict:
    """Paired comparison of one case against the uniform case, by policy seed.

    Seeds where either value is undefined are dropped; for healthy decay that is
    every seed in which all healthy conditions diverged, which is why the
    divergence comparison is reported alongside it."""
    reference = by_case[UNIFORM_CASE]
    keys = sorted(
        k for k in by_case[case]
        if k in reference and _finite(by_case[case][k]) and _finite(reference[k])
    )
    a = np.asarray([by_case[case][k] for k in keys], dtype=float)
    b = np.asarray([reference[k] for k in keys], dtype=float)
    diff = a - b
    result = {
        "n_pairs": int(diff.size),
        "keys": keys,
        "mean_diff": math.nan,
        "ci95": [math.nan, math.nan],
        "t_statistic": math.nan,
        "p_t": math.nan,
        "p_wilcoxon": math.nan,
    }
    if diff.size >= 1:
        result["mean_diff"] = float(diff.mean())
    if diff.size >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t_test = stats.ttest_rel(a, b)
        result["t_statistic"] = float(t_test.statistic)
        result["p_t"] = float(t_test.pvalue)
        if np.any(diff != 0.0):
            try:
                result["p_wilcoxon"] = float(stats.wilcoxon(diff).pvalue)
            except ValueError:
                pass
        rng = np.random.default_rng(boot_seed)
        resamples = diff[rng.integers(0, diff.size, size=(n_boot, diff.size))].mean(axis=1)
        result["ci95"] = [
            float(np.percentile(resamples, 2.5)),
            float(np.percentile(resamples, 97.5)),
        ]
    return result


def paired_vs_uniform(rows: list[dict], n_boot: int, boot_seed: int) -> dict:
    """Each differential case minus the uniform-delay case, for healthy decay and
    for divergence. Holm adjustment is applied across the four differential cases
    within each metric."""
    out: dict[str, dict] = {c: {} for c in DIFFERENTIAL_CASES}
    for metric in ("healthy_decay", "divergence_pct"):
        by_case: dict[str, dict[str, float]] = {
            case: {r["key"]: r[metric] for r in rows if r["case"] == case} for case, _ in CASES
        }
        blocks = {c: _paired_block(by_case, c, n_boot, boot_seed) for c in DIFFERENTIAL_CASES}
        holm = _holm([blocks[c]["p_t"] for c in DIFFERENTIAL_CASES])
        for case, adjusted in zip(DIFFERENTIAL_CASES, holm, strict=True):
            blocks[case]["p_t_holm"] = adjusted
            out[case][metric] = blocks[case]
    return out


def gradient_effects(summary: list[dict]) -> dict[str, str]:
    """Classify each case's measured gradient against the baseline gradient.

    'reverses' if the sign flips; 'flattens' if the magnitude drops; otherwise
    'steepens'. The uniform case is expected to leave the gradient unchanged.
    """
    base = next(s for s in summary if s["case"] == "baseline")["phase_gradient_mean"]
    effects = {}
    for entry in summary:
        if entry["case"] == "baseline":
            continue
        g = entry["phase_gradient_mean"]
        if not _finite(g) or not _finite(base):
            effects[entry["case"]] = "n/a"
        elif g * base < 0.0:
            effects[entry["case"]] = "reverses"
        elif abs(g) < abs(base):
            effects[entry["case"]] = "flattens"
        else:
            effects[entry["case"]] = "steepens"
    return effects


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _fmt(value, digits: int = 2, signed: bool = False) -> str:
    if not _finite(value):
        return "--"
    return f"{float(value):{'+' if signed else ''}.{digits}f}"


def write_table(path: Path, summary: list[dict], paired: dict) -> None:
    lines = [
        r"\begin{tabular}{l l r r r r r}",
        r"\toprule",
        r"Case & Delays $(d_1,d_2,d_3)$ & Gradient [deg/span] & Healthy decay [1/s] "
        r"& Diverged [\%] & $\Delta$ vs uniform [1/s] [95\% CI] & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    names = {
        "baseline": "Baseline",
        "uniform": "Uniform delay",
        "diff_420": "Differential",
        "diff_024": "Differential",
        "diff_321": "Differential",
        "diff_123": "Differential",
    }
    for entry in summary:
        case = entry["case"]
        grad = f"${_fmt(entry['phase_gradient_mean'], 1, True)} \\pm {_fmt(entry['phase_gradient_sd'], 1)}$"
        decay = f"${_fmt(entry['healthy_decay_mean'], 3, True)} \\pm {_fmt(entry['healthy_decay_sd'], 3)}$"
        div = f"${_fmt(entry['divergence_pct_mean'], 1)}$"
        if case in DIFFERENTIAL_CASES:
            p = paired[case]["healthy_decay"]
            ci = p["ci95"]
            delta = (
                f"${_fmt(p['mean_diff'], 3, True)}$ "
                f"[${_fmt(ci[0], 3, True)}$, ${_fmt(ci[1], 3, True)}$]"
            )
            pval = f"${_fmt(p['p_t_holm'], 3)}$"
        else:
            delta, pval = "--", "--"
        lines.append(
            f"{names[case]} & ${entry['label']}$ & {grad} & {decay} & {div} & {delta} & {pval} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def plot(path: Path, corr_rows: list[dict], summary: list[dict], correlation: dict,
         intervene_variants: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from aegis.viz.paper import INK_MUTED, use_paper_style

    use_paper_style()
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6})
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1.0, 1.1]}
    )

    variants = sorted({r["variant"] for r in corr_rows})
    colour = {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(variants)}
    for variant in variants:
        pts = [
            (r["phase_gradient"], r["healthy_decay"])
            for r in corr_rows
            if r["variant"] == variant and _finite(r["phase_gradient"]) and _finite(r["healthy_decay"])
        ]
        if pts:
            xs, ys = zip(*pts, strict=True)
            left.scatter(xs, ys, s=16, color=colour[variant], label=variant,
                         edgecolor="white", linewidth=0.4, zorder=3)
    left.axhline(0.0, color=INK_MUTED, lw=0.5, ls=":")
    left.set_xlabel("spanwise phase gradient [deg/span]")
    left.set_ylabel("healthy decay [1/s]  (lower is better)")
    overall = correlation["overall"]
    left.set_title(
        f"Across policies: $\\rho$ = {_fmt(overall['spearman_rho'], 2, True)}, "
        f"n = {overall['n']}",
        loc="left",
    )
    if variants:
        left.legend(frameon=False, loc="best", handletextpad=0.2)

    positions = np.arange(len(summary))
    for pos, entry in zip(positions, summary, strict=True):
        is_diff = entry["case"] in DIFFERENTIAL_CASES
        colour = PALETTE[3] if is_diff else PALETTE[0]
        if _finite(entry["healthy_decay_mean"]):
            right.errorbar(
                pos, entry["healthy_decay_mean"], yerr=entry["healthy_decay_sd"],
                fmt="o", ms=4, lw=0.9, capsize=2.5, color=colour,
            )
        else:
            # Decay is undefined when every healthy condition diverged.
            right.text(pos, 0.0, "diverged", ha="center", va="center", fontsize=6,
                       color=colour, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    right.set_xticks(positions)
    right.set_xticklabels([e["label"] for e in summary], rotation=0)
    right.set_xlabel("delays $(d_1,d_2,d_3)$ [control steps, 5 ms each]")
    right.set_ylabel("healthy decay [1/s]")
    right.set_title(
        f"Intervention ({', '.join(intervene_variants)}): mean $\\pm$ sd over seeds",
        loc="left",
    )
    if not summary or all(e["n_seeds"] == 0 for e in summary):
        right.text(0.5, 0.5, "no intervention data", transform=right.transAxes, ha="center")

    figure.subplots_adjust(left=0.10, right=0.98, bottom=0.20, top=0.88, wspace=0.32)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", action="append", default=[],
                        help="run directory containing <variant>_s<seed>.pt/.json (repeatable)")
    parser.add_argument("--intervene-variants", default="ippo_blended",
                        help="comma list of variants for part B (all their seeds are used)")
    parser.add_argument("--eval-episodes", type=int, default=16,
                        help="episodes per healthy condition in part B")
    parser.add_argument("--out-dir", default="paper/revision")
    parser.add_argument("--fig", default="paper/figures/fig_phase_function.pdf")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS),
                        help="paper/results.json, for feasibility cells in revision_stats")
    parser.add_argument("--max-runs", type=int, default=0,
                        help="keep only the first N policies (0 = all), for smoke tests")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--boot-seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if not args.runs:
        parser.error("pass at least one --runs directory")
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    started = time.perf_counter()

    def log(message: str) -> None:
        print(message, flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rs = _load_revision_stats()
    feasible_flags, feasible_cells = rs.load_feasibility(Path(args.results))

    policies, skipped = discover_policies([Path(r) for r in args.runs], args.max_runs, log)
    for line in skipped:
        log(f"skipped: {line}")
    if not policies:
        raise SystemExit("no usable <variant>_s<seed>.pt policies found")
    log(f"{len(policies)} policies; part A measures every one, part B uses the intervention variants")

    corr_rows = measure_policies(policies, device, rs, feasible_flags, feasible_cells, log)
    correlation = correlation_summary(corr_rows, args.n_boot, args.boot_seed)

    intervene_set = [v for v in args.intervene_variants.split(",") if v]
    intervention_policies = [p for p in policies if p.variant in intervene_set]
    if not intervention_policies:
        log(f"warning: no policies for intervention variants {intervene_set}; part B skipped")
    b_rows, checks = intervene(intervention_policies, device, args.eval_episodes, log)
    summary = case_summary(b_rows) if b_rows else []
    paired = paired_vs_uniform(b_rows, args.n_boot, args.boot_seed) if b_rows else {}
    effects = gradient_effects(summary) if summary else {}

    payload = {
        "meta": {
            "script": "scripts/phase_function_analysis.py",
            "runs": args.runs,
            "intervene_variants": intervene_set,
            "eval_episodes": args.eval_episodes,
            "n_boot": args.n_boot,
            "boot_seed": args.boot_seed,
            "max_runs": args.max_runs,
            "healthy_decay": "mean suppression_rate over all healthy conditions, a diverged one keeping its "
                             "measured growth rate (scripts/revision_stats.py parse_run); more negative is better",
            "delay_convention": "surface k receives the action produced d_k control steps earlier; "
                                "zeros before the first action; control_dt = 5 ms",
            "policies": [
                {"key": p.key, "checkpoint": p.checkpoint, "n_surfaces": p.n_surfaces}
                for p in policies
            ],
            "skipped": skipped,
            "seconds": time.perf_counter() - started,
        },
        "part_a": {
            "runs": corr_rows,
            "correlation": correlation,
        },
        "part_b": {
            "runs": b_rows,
            "cases": summary,
            "paired_vs_uniform": paired,
            "gradient_effect": effects,
            "zero_delay_checks": checks,
        },
    }
    json_path = out_dir / "phase_function.json"
    json_path.write_text(json.dumps(_clean(payload), indent=2), encoding="utf-8")
    log(f"wrote {json_path}")

    if summary:
        table_path = out_dir / "tab_phase_function.tex"
        write_table(table_path, summary, paired)
        log(f"wrote {table_path}")

    fig_path = Path(args.fig)
    plot(fig_path, corr_rows, summary, correlation, intervene_set)
    log(f"wrote {fig_path}")

    overall = correlation["overall"]
    log(
        f"\nPart A: Spearman rho = {overall['spearman_rho']:+.3f} "
        f"(p = {overall['spearman_p']:.3g}), Kendall tau = {overall['kendall_tau']:+.3f} "
        f"(p = {overall['kendall_p']:.3g}), n = {overall['n']}, "
        f"95% CI {overall['spearman_ci95'][0]:+.3f} to {overall['spearman_ci95'][1]:+.3f}"
    )
    for entry in summary:
        case = entry["case"]
        line = (
            f"  {case:9s} grad {entry['phase_gradient_mean']:+8.1f}  "
            f"decay {entry['healthy_decay_mean']:+.3f} (sd {entry['healthy_decay_sd']:.3f})  "
            f"div {entry['divergence_pct_mean']:5.1f}%  n={entry['n_seeds']}"
        )
        if case in paired:
            decay_diff = paired[case]["healthy_decay"]
            div_diff = paired[case]["divergence_pct"]
            line += (
                f"  vs uniform: decay {decay_diff['mean_diff']:+.3f} (n={decay_diff['n_pairs']}), "
                f"div {div_diff['mean_diff']:+.1f} pts (n={div_diff['n_pairs']})  "
                f"effect: {effects.get(case, '-')}"
            )
        log(line)
    log(f"done in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
