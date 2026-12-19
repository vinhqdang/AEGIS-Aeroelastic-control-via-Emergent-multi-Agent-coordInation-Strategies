"""Training curves for the revision campaign (Supplemental Figure S1).

Reads the run JSONs written by ``scripts/train_agents.py`` (one per run, with a
``log`` of ``steps``, ``mean_energy`` and ``divergence_rate``) and plots, for
each credit and architecture variant at sigma=0.05, the seed-mean training
energy (log scale) and divergence rate against environment steps.

Usage::

    python scripts/revision_learning_curves.py --root results/revision_runs \
        --out paper/figures/fig_learning.pdf
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GROUPS = ("credit_s005", "arch_s005", "sweep_residual_s005")
GRID = np.linspace(0.0, 1.5e6, 151)


def load(root: Path) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = defaultdict(list)
    for group in GROUPS:
        for path in sorted((root / group).glob("*.json")):
            variant = re.sub(r"_s\d+$", "", path.stem)
            runs[variant].append(json.loads(path.read_text())["log"])
    return runs


def resample(log: dict, key: str) -> np.ndarray:
    steps = np.asarray(log["steps"], dtype=float)
    values = np.asarray(log[key], dtype=float)
    return np.interp(GRID, steps, values, left=np.nan, right=np.nan)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("results/revision_runs"))
    parser.add_argument("--out", type=Path, default=Path("paper/figures/fig_learning.pdf"))
    args = parser.parse_args()

    runs = load(args.root)
    fig, (ax_e, ax_d) = plt.subplots(1, 2, figsize=(10, 3.6))
    cmap = plt.get_cmap("tab10")
    for index, (variant, logs) in enumerate(sorted(runs.items())):
        energy = np.nanmean([resample(log, "mean_energy") for log in logs], axis=0)
        diverge = np.nanmean([resample(log, "divergence_rate") for log in logs], axis=0)
        label = f"{variant} ({len(logs)})"
        ax_e.plot(GRID / 1e6, energy, color=cmap(index % 10), lw=1.2, label=label)
        ax_d.plot(GRID / 1e6, 100 * diverge, color=cmap(index % 10), lw=1.2)
    ax_e.set_yscale("log")
    ax_e.set_xlabel("environment steps [millions]")
    ax_e.set_ylabel("mean structural energy")
    ax_d.set_xlabel("environment steps [millions]")
    ax_d.set_ylabel("divergence rate [%]")
    ax_e.legend(fontsize=7, ncol=2, frameon=False)
    for ax in (ax_e, ax_d):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
