"""Run the revision training campaign in parallel worker processes, resumably.

Each named group expands to a fixed list of scripts/train_agents.py jobs, ordered
seed-major so that partial completion leaves every preset with the same number of
seeds. A job whose output JSON already exists is skipped, so an interrupted campaign
can be restarted with the same command. Per-job logs go to runs_revision/logs.

Usage::

    python scripts/run_revision_campaign.py --groups credit_s005,arch_s005 --workers 4
    python scripts/run_revision_campaign.py --groups credit_s005,authority_s005 --dry-run
"""

from __future__ import annotations

import argparse
import math
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN_ROOT = "runs_revision"
STEPS = 1_500_000
EVAL_EPISODES = 48
SEEDS = range(10)
SWEEP_SEEDS = range(5)  # exploration sweeps: five seeds per sigma
THREAD_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

CREDIT_PRESETS = ["ippo_blended", "ippo_physics", "shaped_shared", "ippo_shared", "vdn_shared", "mappo_shared"]
AUTHORITY_ARGS = ("--authority-scale", "0.5263")


@dataclass(frozen=True)
class Job:
    preset: str
    seed: int
    sigma: float
    surfaces: int
    outdir: str
    extra_args: tuple[str, ...] = ()

    @property
    def stem(self) -> str:
        if self.surfaces:
            return f"{self.preset}_n{self.surfaces}_s{self.seed}"
        return f"{self.preset}_s{self.seed}"

    @property
    def output(self) -> Path:
        return ROOT / self.outdir / f"{self.stem}.json"

    def command(self) -> list[str]:
        cmd = [
            sys.executable, "scripts/train_agents.py",
            "--preset", self.preset,
            "--seeds", "1",
            "--seed-offset", str(self.seed),
            "--steps", str(STEPS),
            "--eval-episodes", str(EVAL_EPISODES),
            "--log-std", repr(math.log(self.sigma)),
            "--outdir", self.outdir,
        ]
        if self.surfaces:
            cmd += ["--surfaces", str(self.surfaces)]
        return cmd + list(self.extra_args)


def expand(specs, seeds=SEEDS) -> list[Job]:
    """specs: (presets, sigma, outdir, surfaces, extra_args) tuples, expanded seed-major."""
    return [
        Job(preset, seed, sigma, surfaces, outdir, tuple(extra))
        for seed in seeds
        for presets, sigma, outdir, surfaces, extra in specs
        for preset in presets
    ]


def sweep_dir(name: str, sigma: float) -> str:
    return f"{RUN_ROOT}/{name}_s{round(sigma * 100):03d}"


GROUPS: dict[str, list[Job]] = {
    "credit_s005": expand([(CREDIT_PRESETS, 0.05, f"{RUN_ROOT}/credit_s005", 0, ())]),
    "arch_s005": expand([
        (["comm_raw", "recurrent_only", "mocca_nohead", "mocca"], 0.05, f"{RUN_ROOT}/arch_s005", 0, ()),
    ]),
    "credit_s030": expand([
        (["ippo_blended", "ippo_physics", "shaped_shared", "ippo_shared"], 0.30, f"{RUN_ROOT}/credit_s030", 0, ()),
    ]),
    "surf8_s005": expand([
        (["ippo_blended", "ippo_physics", "ippo_shared", "comm_raw"], 0.05, f"{RUN_ROOT}/surf8_s005", 8, ()),
    ]),
    "sweep_blended": expand([
        (["ippo_blended"], sigma, sweep_dir("sweep_blended", sigma), 0, ())
        for sigma in (0.01, 0.02, 0.10, 0.15)
    ], seeds=SWEEP_SEEDS),
    "sweep_residual": expand([
        (["residual_only"], sigma, sweep_dir("sweep_residual", sigma), 0, ())
        for sigma in (0.01, 0.02, 0.05, 0.10, 0.15, 0.30)
    ], seeds=SWEEP_SEEDS),
    "authority_s005": expand([
        (["ippo_blended", "ippo_physics", "shaped_shared", "ippo_shared"], 0.05,
         f"{RUN_ROOT}/authority_s005", 0, AUTHORITY_ARGS),
    ]),
    # Residual on design A (structured_classical.py) instead of the decentralised LQG:
    # blended credit at authority 0.3, naive shared reward, shaping only, and blended
    # credit at full authority. First pass is seeds 0-4; the two best are extended.
    "residual_structured_s005": expand([
        (["residual_structured_blended", "residual_structured_shared",
          "residual_structured_shaped", "residual_structured_blended_a1"],
         0.05, f"{RUN_ROOT}/residual_structured_s005", 0, ()),
    ], seeds=range(5)),
    # Per-surface credit identification error, drawn as S*z with z ~ N(0, RHO^|k-l|).
    # Not in any default list: run explicitly with --groups.
    "crediterr_col030": expand([
        (["ippo_blended"], 0.05, f"{RUN_ROOT}/crediterr_col030", 0,
         ("--credit-surface-error-draw", "0.3,0.5")),
    ]),
    "crediterr_col060": expand([
        (["ippo_blended"], 0.05, f"{RUN_ROOT}/crediterr_col060", 0,
         ("--credit-surface-error-draw", "0.6,0.5")),
    ]),
}


def run_job(group: str, job: Job, log_dir: Path) -> bool:
    label = f"{group}/{job.stem}"
    log_path = log_dir / f"{group}__{job.stem}.log"
    env = {**os.environ, **THREAD_ENV}
    print(f"START {label}", flush=True)
    started = time.perf_counter()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            returncode = subprocess.run(
                job.command(), cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT, check=False,
            ).returncode
    except OSError as exc:
        log_path.write_text(f"failed to launch: {exc}\n", encoding="utf-8")
        returncode = -1
    elapsed = time.perf_counter() - started
    print(f"DONE  {label} rc={returncode} {elapsed:.0f}s log={log_path}", flush=True)
    return returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", required=True, help="comma-separated group names: " + ", ".join(GROUPS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="print commands and exit")
    args = parser.parse_args()

    names = [g.strip() for g in args.groups.split(",") if g.strip()]
    unknown = [g for g in names if g not in GROUPS]
    if unknown:
        parser.error(f"unknown group(s) {unknown}; choose from {list(GROUPS)}")

    scheduled: list[tuple[str, Job]] = []
    seen: set[Path] = set()
    for name in names:
        for job in GROUPS[name]:
            if job.output not in seen:
                seen.add(job.output)
                scheduled.append((name, job))
    # Seed-major across all requested groups, so an interrupted campaign leaves
    # every variant with the same set of completed seeds.
    scheduled.sort(key=lambda item: item[1].seed)

    if args.dry_run:
        for name, job in scheduled:
            status = "exists" if job.output.exists() else "pending"
            print(f"[{status}] {shlex.join(job.command())} -> {job.output.relative_to(ROOT)}")
        done = sum(job.output.exists() for _, job in scheduled)
        print(f"{len(scheduled)} jobs, {done} already complete", flush=True)
        return 0

    log_dir = ROOT / RUN_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    skipped = 0
    for name, job in scheduled:
        if job.output.exists():
            skipped += 1
            print(f"SKIP  {name}/{job.stem} (output exists)", flush=True)
        else:
            todo.append((name, job))

    results: dict[str, bool] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, name, job, log_dir): f"{name}/{job.stem}" for name, job in todo}
        for future in as_completed(futures):
            results[futures[future]] = future.result()

    failed = [label for label, passed in results.items() if not passed]
    print(f"\nsummary: ok={len(results) - len(failed)} failed={len(failed)} skipped={skipped}", flush=True)
    for label in failed:
        print(f"FAILED {label}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
