#!/usr/bin/env python3
"""Smoke A/B of the cuOpt ideas against main, one script for every host (#238).

    bench/cuopt_smoke.py size              what `run` has left, in core-hours
    bench/cuopt_smoke.py run               every pending solve, resumable
    bench/cuopt_smoke.py report            the ratio table, in Markdown

Every arm is `all` at the binary's defaults with one option moved, so each idea
is measured against main with the others at their defaults, FJ's lanes on; `lp_persona` moves two, since its
lane lives in fpr_lp, and reads against the `fpr_lp` arm, and `no_lanes` moves
two, turning off FJ's lane table and its exchange lanes, which main runs.  Main
against itself at another seed is the noise floor an arm's ratio has to clear,
which matters at few seeds and on a machine in use: at one seed per arm `main`
runs one more for it, at several its own seeds serve.

Results land under `bench/results/cuopt-smoke/<host>`, one tree per host, since
times are never compared across hosts.  The first `run` copies the binary into
the tree and every solve uses that copy, so a rebuild cannot put two binaries in
one comparison; a later `run` with a different binary is refused.

`SMOKE_WRAP` runs each solve under a wrapper, so the host's lock or budget is
held per solve and a build can run between solves:

    SMOKE_WRAP="xk lock --"                   Linux: the machine lock, exclusive
    SMOKE_WRAP="wcp build --here --jobs 8 --" macOS: no lock there; a solve charged
                                              its cores takes all the build budget,
                                              which reduces overlap with a build
                                              rather than excluding it

The GPU FJ arms (#266) need a MIP_HEURISTICS_CUDA binary, and `--dev-log` on
the tree's first run for the report's GPU-lane counts (`[HeurSol] worker=`);
the tree pins it, since dev logging inflates every solve's wall time.  The
Scylla arms (#292) need one too, for cuPDLP on the GPU; `scylla_cuopt` reads
against `scylla` and against main.  Main's per-lane counts of FJ's finds
(`[HeurSol] lane=`, #312) need `--dev-log` the same way.  A lane is FJ slot
`s % 16`, one slot per scheduler thread, so a host's `Thread count` caps which
lanes run.

The long-lived arms (#341) add two slot threads on top of HiGHS's `threads`, so
a gain is one with those extra threads, not at equal resources.  They need
`--dev-log` for the finds, GPU steps and join latencies `report` counts.

Smoke only at one seed: a verdict from those runs is a choice of what to measure
properly, never a default change.  `run_unsolved15.sh` is the measured run (#244).
"""

from __future__ import annotations

import argparse
import filecmp
import json
import math
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import median

from analyze_results import (
    OPTIMAL_STATUS,
    Paired,
    SeedPairing,
    apply_reference_formula,
    build_best_known,
    integral_shift,
    load_results,
    paired,
    parse_mipfeas_z,
    parse_solu_file,
    read_instance_list,
    score_integral,
    scored_time,
    seed_paired_values,
)
from parse_highs_log import HeuristicSample, SolveResult, parse_log_file
from run_benchmark import existing_log

BENCH = Path(__file__).resolve().parent
TIME_LIMIT = 60.0
BASELINE = "main"
CONFIG = "all"

# The shift of the time-to-first-incumbent ratio, in seconds: a difference
# under about a second is not one a 60 s smoke run can tell from noise.
T_FIRST_SHIFT = 1.0

# The shift of the B&B node ratio, in nodes.
NODES_SHIFT = 10.0

# What stops a long-lived slot: a B&B restart, the end of the solve, or the time
# limit, which is how it ends in a run that hits it.  A slot that ends by itself
# says `done` and has no join.
JOIN_REASONS = ("restart", "end", "deadline")

# Two objectives this close, relative to max(1, |x|), are the same point to the
# report: HiGHS's own gap tolerance, below which a proof resolves nothing.
OBJ_TOL = 1e-4

Results = dict[str, dict[int, dict[str, SolveResult]]]

FJ_GPU = "mip_heuristic_fj_gpu=true"
NO_LANES = ("mip_heuristic_fj_personas=false", "mip_heuristic_fj_exchange=false")
FJ_ONLY = ("mip_heuristic_fpr_effort=0", "mip_heuristic_local_mip_effort=0")
# Scylla ships off; its arms turn it on at one vanilla FJ budget, the unit of
# every effort option, with the patience gate left at its default (off).
SCYLLA = ("mip_heuristic_scylla_effort=1.0",)
# Two slots on top of `threads`: FeasibilityJump and LocalMIP, the slot-eligible
# heuristics the defaults enable, dealt in chain order (#335).
LONG_LIVED_ON = "mip_heuristic_long_lived=true"
LONG_LIVED = (LONG_LIVED_ON, "mip_heuristic_long_lived_threads=2")


@dataclass(frozen=True)
class Arm:
    name: str
    options: tuple[str, ...] = ()
    base: str = BASELINE  # the arm this one's ratios are taken against
    vs_main: bool = False  # a row against main as well, when base is not main
    gpu: bool = False  # measured on a MIP_HEURISTICS_CUDA binary: run only if named

    def bases(self) -> tuple[str, ...]:
        """What this arm's rows read against, its base first."""
        if self.vs_main and self.base != BASELINE:
            return (self.base, BASELINE)
        return (self.base,)


ARMS: tuple[Arm, ...] = (
    Arm(BASELINE),
    Arm("early_fj", ("mip_heuristic_early_fj_effort=1.0",)),
    # FJ without its lane table and exchange lanes (#312), which main runs by
    # default: the ablation that asks what the two options buy.
    Arm("no_lanes", NO_LANES),
    Arm("ruin", ("mip_heuristic_ruin_effort=1.0",)),
    Arm("recombine", ("mip_heuristic_recombine_effort=1.0",)),
    # The LP start persona (#217) is a lane of fpr_lp, which ships off, so it
    # moves two options; `fpr_lp` alone is the arm it is read against.
    Arm("fpr_lp", ("mip_heuristic_fpr_lp_effort=1.0",)),
    Arm(
        "lp_persona",
        ("mip_heuristic_fpr_lp_effort=1.0", "mip_heuristic_fj_lp_persona=true"),
        base="fpr_lp",
    ),
    # GPU FJ (#266): climbers raced against the CPU FJ workers, on a
    # MIP_HEURISTICS_CUDA binary.  The FJ-only pair takes FPR and LocalMIP out,
    # so the first incumbent is FJ's or B&B's and the race shows on its own.
    Arm("fj_gpu", (FJ_GPU,), gpu=True),
    Arm("fj_only", FJ_ONLY),
    Arm("fj_only_gpu", (*FJ_ONLY, FJ_GPU), base="fj_only", gpu=True),
    # The cuOpt pump variant (#211, #292): Mexi's pump on, then the same with
    # the variant, read against main and against Mexi's pump.  PDLP runs on
    # cuPDLP's GPU only in a MIP_HEURISTICS_CUDA binary.
    Arm("scylla", SCYLLA, gpu=True),
    Arm(
        "scylla_cuopt",
        (*SCYLLA, "mip_heuristic_scylla_cuopt_pump=true"),
        base="scylla",
        vs_main=True,
        gpu=True,
    ),
    # Long-lived mode (#341): two slots beside B&B, then the same with the
    # whole-solve GPU race, read against the CPU slots and against main.
    Arm("long_lived", LONG_LIVED),
    Arm(
        "long_lived_gpu",
        (*LONG_LIVED, FJ_GPU),
        base="long_lived",
        vs_main=True,
        gpu=True,
    ),
)


@dataclass(frozen=True)
class Solve:
    arm: Arm
    instance: str
    seed: int


def noise_seed(seeds: list[int]) -> int:
    """The extra seed `main` runs when the arms have only one."""
    return max(seeds) + 1


def main_seeds(seeds: list[int]) -> list[int]:
    """`main`'s seeds: two or more already are its noise floor, so none is added."""
    return seeds if len(seeds) > 1 else [*seeds, noise_seed(seeds)]


def plan(instances: list[str], seeds: list[int], arms: tuple[Arm, ...]) -> list[Solve]:
    """Every solve, instance by instance, so a run cut short is still paired."""
    solves: list[Solve] = []
    for instance in instances:
        for arm in arms:
            arm_seeds = main_seeds(seeds) if arm.name == BASELINE else seeds
            solves.extend(Solve(arm, instance, s) for s in arm_seeds)
    return solves


def pending(solves: list[Solve], out: Path) -> list[Solve]:
    """What is left, by the test `run_benchmark --skip-existing` applies."""
    return [
        s
        for s in solves
        if not existing_log(str(out / s.arm.name), CONFIG, s.instance, s.seed)
    ]


def marker(solve: Solve, out: Path) -> Path:
    """Exists from just before a solve until it finished cleanly.  One left behind
    is a solve that crashed, was killed or left no log, and it is not retried:
    `fatal_events` reads it.  Or, rarely, one that never started.
    """
    return out / "unfinished" / f"{solve.arm.name}--{solve.instance}--s{solve.seed}"


def finished(solve: Solve, out: Path) -> bool:
    """Whether the solve left a log with a Solving report and was not killed."""
    if pending([solve], out):
        return False
    log = out / solve.arm.name / CONFIG / f"seed{solve.seed}" / f"{solve.instance}.log"
    result = parse_log_file(str(log))
    return bool(result.status) and not result.killed


def unfinished(out: Path) -> list[str]:
    folder = out / "unfinished"
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


def pin_binary(binary: str, out: Path) -> str:
    """The tree's own copy of `binary`; raises if the tree holds another build."""
    pinned = out / "bin" / "highs"
    if not pinned.exists():
        pinned.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(binary, pinned)
    elif not filecmp.cmp(binary, pinned, shallow=False):
        raise ValueError(
            f"{out} was run with another binary than {binary}: its arms would pair "
            "across builds.  Use a fresh --output, or --binary "
            f"{pinned} to resume."
        )
    return str(pinned)


def tree_dev_log(out: Path, dev_log: bool | None) -> bool:
    """Whether every solve of the tree runs at `log_dev_level=3`.

    A tree holds one log level, as it holds one binary: dev logging inflates
    wall time, so a ratio between solves with and without it is no A/B.  The
    tree's first `run` records it (`record_dev_log`); a flag the record
    contradicts raises.  A tree that ran before the record existed ran without.
    """
    record = out / "settings.json"
    if record.exists():
        loaded = json.loads(record.read_text())
        stored = loaded.get("dev_log") if isinstance(loaded, dict) else None
        if not isinstance(stored, bool):
            raise ValueError(f"{record} has no boolean dev_log")
    elif (out / "bin" / "highs").exists():
        stored = False
    else:
        return bool(dev_log)
    if dev_log is not None and dev_log != stored:
        raise ValueError(
            f"{out} runs with dev_log={stored}, not {dev_log}: use a fresh "
            "--output, or leave the flag out to resume."
        )
    return stored


def record_dev_log(out: Path, dev_log: bool) -> None:
    """Pin the log level on the tree's first run, once its binary is pinned."""
    record = out / "settings.json"
    if not record.exists():
        record.write_text(json.dumps({"dev_log": dev_log}) + "\n")


def core_hours(runs: int, cores: int) -> float:
    """Rule 17's size: an upper bound, since a solve may end before the limit."""
    return runs * TIME_LIMIT / 3600.0 * cores


def solve_command(
    solve: Solve, args: argparse.Namespace, dev_log: bool = False
) -> list[str]:
    """One solve, from a one-line list: run_benchmark's --start counts only the
    instances it found on disk, so an index into the full list could name another.
    """
    one_instance = args.output / "one-instance" / f"{solve.instance}.txt"
    one_instance.parent.mkdir(parents=True, exist_ok=True)
    one_instance.write_text(f"{solve.instance}\n")
    command = [
        *shlex.split(os.environ.get("SMOKE_WRAP", "")),
        sys.executable,
        str(BENCH / "run_benchmark.py"),
        "--instances",
        str(one_instance),
        "--binary",
        args.binary,
        "--time-limit",
        str(TIME_LIMIT),
        "--seeds",
        str(solve.seed),
        "--configs",
        CONFIG,
        "--skip-existing",
        "--output",
        str(args.output / solve.arm.name),
    ]
    if args.data_dir:
        command += ["--data-dir", args.data_dir]
    if dev_log:
        command.append("--dev-log")
    if solve.arm.options:
        command += ["--extra-options", *solve.arm.options]
    return command


def run(todo: list[Solve], args: argparse.Namespace, dev_log: bool = False) -> int:
    """Run every pending solve; rerun to resume.

    3 when the wall cap stopped it.  4 at the first solve that did not finish
    cleanly (run_benchmark exits 0 after a failed solve, so only the log and the
    marker tell), or when an earlier one is still recorded.
    """
    cap = 1.5 * len(todo) * TIME_LIMIT if args.wall_cap is None else args.wall_cap
    # Not for main's lane table: every tree has it, and most runs want no counts.
    counted = sorted(
        {s.arm.name for s in todo if {FJ_GPU, LONG_LIVED_ON} & set(s.arm.options)}
    )
    if counted and not dev_log:
        print(
            f"Warning: {', '.join(counted)} run without --dev-log, and the tree "
            "pins that: report will have no GPU-lane or long-lived counts for them.  For "
            "counts, stop and use a fresh --output with --dev-log.",
            file=sys.stderr,
        )
    args.binary = pin_binary(args.binary, args.output)
    record_dev_log(args.output, dev_log)
    failed = unfinished(args.output)
    if failed and not args.past_failed:
        print(
            f"not resuming past failed solves: {', '.join(failed)}.  --past-failed "
            "runs on, leaving them failed in the report (they are not retried); "
            "delete a marker under unfinished/ only for a solve that never started.",
            file=sys.stderr,
        )
        return 4
    todo = [s for s in todo if not marker(s, args.output).exists()]
    start = time.monotonic()
    for i, solve in enumerate(todo, 1):
        if time.monotonic() - start > cap:
            print(f"wall cap of {cap:.0f} s hit, {len(todo) - i + 1} solves left")
            return 3
        print(
            f"[{i}/{len(todo)}] {solve.arm.name} {solve.instance} seed {solve.seed}",
            flush=True,
        )
        mark = marker(solve, args.output)
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()
        code = subprocess.call(solve_command(solve, args, dev_log))
        if code != 0:
            return code
        if not finished(solve, args.output):
            print(f"failed: {mark.name}", file=sys.stderr)
            return 4
        mark.unlink()
    return 0


def t_first(run_result: SolveResult, _instance: str) -> float:
    """Time to the first incumbent, capped at the limit, which is also what a run
    without one scores: a late incumbent must not rank below none, and the primal
    integral ignores one past the limit too.
    """
    found = run_result.time_to_first_feasible
    return TIME_LIMIT if found is None else min(found, TIME_LIMIT)


def t_best(run_result: SolveResult, _instance: str) -> float:
    """Time to the first incumbent within `OBJ_TOL` of the run's last one, capped
    at the limit, which a run without one scores.

    It says when a run stopped improving, not how good its end was: an arm that
    keeps finding better points has a later one, so read it beside the integral.
    """
    if not run_result.incumbents:
        return TIME_LIMIT
    final = run_result.incumbents[-1].objective
    tol = OBJ_TOL * max(1.0, abs(final))
    first = next(
        i.time for i in run_result.incumbents if abs(i.objective - final) <= tol
    )
    return min(first, TIME_LIMIT)


def table_row(
    label: str,
    pi: SeedPairing,
    t1: SeedPairing,
    t_last: SeedPairing,
    feasible: tuple[int, int],
    pi_shift: float,
) -> str:
    """One row: an arm's ratios to its baseline, lower is better."""

    def cells(pairing: SeedPairing, shift: float) -> str:
        if len(pairing.a) < 2:
            return "n/a | n/a | n/a | n/a"
        st = paired(pairing.a, pairing.b, shift)
        ratios = [(x + shift) / (y + shift) for x, y in zip(pairing.a, pairing.b)]
        return (
            f"{st.ratio:.3f} | {st.median_ratio:.3f} | "
            f"[{st.ci_lo:.3f}, {st.ci_hi:.3f}] | {st.better}/{st.tied}/{st.worse} "
            f"(per instance {min(ratios):.3g} to {max(ratios):.3g})"
        )

    return (
        f"| {label} | {len(pi.a)} | {cells(pi, pi_shift)} | "
        f"{feasible[0]} vs {feasible[1]} | {cells(t1, T_FIRST_SHIFT)} | "
        f"{cells(t_last, T_FIRST_SHIFT)} |"
    )


def feasible(r: SolveResult) -> bool:
    return any(inc.time < TIME_LIMIT for inc in r.incumbents)


def feasible_counts(
    results: Results, arm: str, base: str, instances: list[str]
) -> tuple[int, int]:
    """Runs with an incumbent inside the limit, over the runs the two share on
    the list.
    """

    in_arm = in_base = 0
    for seed, runs in results[arm].items():
        for instance in instances:
            r = runs.get(instance)
            other = results[base].get(seed, {}).get(instance)
            if r is not None and other is not None:
                in_arm += feasible(r)
                in_base += feasible(other)
    return in_arm, in_base


def report_rows(
    results: Results,
    seeds: list[int],
    instances: list[str],
    integral: Callable[[SolveResult, str], float],
) -> tuple[list[str], list[str]]:
    """The table's rows, the noise floor first, and what each row left out."""
    shift = integral_shift()

    notes: list[str] = []

    def row(label: str, tree: Results, arm: str, base: str) -> str:
        pi = seed_paired_values(tree, arm, base, instances, integral, shift)
        t1 = seed_paired_values(tree, arm, base, instances, t_first, T_FIRST_SHIFT)
        if pi.unpaired:
            notes.append(f"{label}: no paired run on {', '.join(pi.unpaired)}")
        # Ignoring a noise seed only `main` runs, which is no failed run.
        short = [
            i
            for i, (ran, base_ran) in pi.differing.items()
            if (set(ran) ^ set(base_ran)) & set(seeds)
        ]
        if short:
            notes.append(f"{label}: fewer paired seeds on {', '.join(short)}")
        last = seed_paired_values(tree, arm, base, instances, t_best, T_FIRST_SHIFT)
        runs_feasible = feasible_counts(tree, arm, base, instances)
        return table_row(label, pi, t1, last, runs_feasible, shift)

    # Main on one seed as "main", and on a later seed under the same seed number
    # of its own name, so the seed pairing compares the two.
    main_runs = results.get(BASELINE, {})
    rows: list[str] = []
    for first, other in combinations(main_seeds(seeds), 2):
        if first in main_runs and other in main_runs:
            label = f"noise floor (main seed {other} vs {first})"
            tree = noise_tree(main_runs, first, other)
            rows.append(row(label, tree, "noise", BASELINE))
    # Arms pair on the seeds they ran, so a noise seed of `main`'s takes no part.
    for arm in results:
        if arm == BASELINE or not results[arm]:
            continue
        for base in arm_bases(arm):
            if not results.get(base):
                notes.append(f"{arm}: no row, its base {base} has no runs")
                continue
            rows.append(row(comparison(arm, base), results, arm, base))
    return rows, notes


def noise_tree(
    main_runs: dict[int, dict[str, SolveResult]], first: int, other: int
) -> Results:
    """Main at seed `other` as arm "noise", paired with main at seed `first`."""
    return {"noise": {first: main_runs[other]}, BASELINE: {first: main_runs[first]}}


def is_max(runs: list[SolveResult]) -> bool:
    """Whether the instance maximises: its dual bounds lie above its incumbents.
    Runs whose bounds never part from the incumbent read as minimising.
    """
    votes = 0
    for r in runs:
        for i in r.incumbents:
            if math.isfinite(i.dual_bound) and math.isfinite(i.objective):
                votes += (i.dual_bound > i.objective) - (i.dual_bound < i.objective)
    return votes > 0


def fatal_events(
    results: Results,
    arm: str,
    seeds: list[int],
    instances: list[str],
    refs: dict[str, float | None],
    failed: list[str],
) -> list[str]:
    """What rules an arm out whatever its ratio (#341): a solve that left no log
    or failed on its way, a killed run, an infeasible verdict, an incumbent
    beyond the reference.
    """
    events = [f"unfinished {f}" for f in failed if f.startswith(f"{arm}--")]
    for instance in instances:
        ref = refs.get(instance)
        all_runs = [
            r
            for runs in results.values()
            for by_instance in runs.values()
            if (r := by_instance.get(instance)) is not None
        ]
        maximise = is_max(all_runs)
        for seed in seeds:
            at = f"{instance} s{seed}"
            r = results.get(arm, {}).get(seed, {}).get(instance)
            if r is None:
                events.append(f"missing log {at}")
                continue
            if r.killed:
                events.append(f"killed {at}")
            if not r.status:
                events.append(f"no solving report {at}")
            if "infeasible" in r.status.lower():
                events.append(f"status {r.status} {at}")
            found = [i.objective for i in r.incumbents]
            if math.isfinite(r.primal_bound):
                found.append(r.primal_bound)
            if ref is None or not found:
                continue
            tol = OBJ_TOL * max(1.0, abs(ref))
            beyond = max(found) - ref if maximise else ref - min(found)
            if beyond > tol:
                events.append(f"beyond the reference by {beyond:.3g} {at}")
    return events


def lost_solves(
    results: Results,
    arm: str,
    base: str,
    seeds: list[int],
    instances: list[str],
    held: Callable[[SolveResult], bool],
) -> tuple[int, int, list[str]]:
    """Runs of `arm` and of `base` for which `held` is true, and the instances
    where it is at every seed of `base`'s and at none of `arm`'s."""

    def flags(name: str, instance: str) -> list[bool]:
        runs = [results.get(name, {}).get(s, {}).get(instance) for s in seeds]
        return [r is not None and held(r) for r in runs]

    in_arm = in_base = 0
    lost: list[str] = []
    for instance in instances:
        mine, theirs = flags(arm, instance), flags(base, instance)
        in_arm += sum(mine)
        in_base += sum(theirs)
        if all(theirs) and not any(mine):
            lost.append(instance)
    return in_arm, in_base, lost


def verdict_lines(
    results: Results,
    seeds: list[int],
    instances: list[str],
    integral: Callable[[SolveResult, str], float],
    refs: dict[str, float | None],
    failed: list[str],
) -> list[str]:
    """Each arm's verdict by #341's rule, per base, from this tree alone.

    The bar is the noise floor's interval centred on 1 (its half-width on the
    log scale), since the interval of main at seed 1 vs 0 depends on which seed
    is called 0.  Better needs the interval below 1, the ratio below the bar and
    every seed's ratio below 1; worse is the mirror.
    """
    shift = integral_shift()
    main_runs = results.get(BASELINE, {})
    first, other = main_seeds(seeds)[:2]
    if first not in main_runs or other not in main_runs:
        return []
    floor = seed_paired_values(
        noise_tree(main_runs, first, other),
        "noise",
        BASELINE,
        instances,
        integral,
        shift,
    )
    if len(floor.a) < 2:
        return []
    fl = paired(floor.a, floor.b, shift)
    bar = math.sqrt(fl.ci_hi / fl.ci_lo)
    lines = [f"bar {1 / bar:.3f} to {bar:.3f} (main seed {other} vs {first}, centred)"]
    fatal = fatal_events(results, BASELINE, seeds, instances, refs, failed)
    lines.append(f"{BASELINE}: fatal: {'; '.join(fatal) or 'none'}")
    for arm in results:
        if arm == BASELINE:
            continue
        fatal = fatal_events(results, arm, seeds, instances, refs, failed)
        for base in arm_bases(arm):
            if not results.get(base):
                continue
            names = (arm, base)

            def ratio_at(
                at: list[int],
                score: Callable[[SolveResult, str], float],
                by: float,
                names: tuple[str, str] = names,
            ) -> Paired | None:
                tree = {n: {s: results[n].get(s, {}) for s in at} for n in names}
                pairs = seed_paired_values(tree, *names, instances, score, by)
                return paired(pairs.a, pairs.b, by) if len(pairs.a) > 1 else None

            st = ratio_at(seeds, integral, shift)
            if st is None:
                lines.append(
                    f"{comparison(arm, base)}: not compared; "
                    f"fatal: {'; '.join(fatal) or 'none'}"
                )
                continue
            per_seed = [
                one.ratio if (one := ratio_at([s], integral, shift)) else math.nan
                for s in seeds
            ]
            if st.ci_hi < 1 and st.ratio < 1 / bar and all(r < 1 for r in per_seed):
                word = "better"
            elif st.ci_lo > 1 and st.ratio > bar and all(r > 1 for r in per_seed):
                word = "worse"
            else:
                word = "within noise"
            times = ratio_at(
                seeds, lambda r, _i: scored_time(r, TIME_LIMIT), T_FIRST_SHIFT
            )
            solve_time = f"{times.ratio:.3f}" if times else "n/a"
            gates = []
            for label, held, slack in (
                ("optimal", lambda r: r.status == OPTIMAL_STATUS, 2),
                ("feasible", feasible, 1),
            ):
                n_arm, n_base, lost = lost_solves(
                    results, arm, base, seeds, instances, held
                )
                ok = n_arm >= n_base - slack and not lost
                gates.append(
                    f"{label} {n_arm} vs {n_base} "
                    + ("ok" if ok else "FAILED")
                    + (f" (lost {', '.join(lost)})" if lost else "")
                )
            lines.append(
                f"{comparison(arm, base)}: {word}; ratio {st.ratio:.3f} "
                f"[{st.ci_lo:.3f}, {st.ci_hi:.3f}], seeds "
                f"{', '.join(f'{r:.3f}' for r in per_seed)}; "
                f"{'; '.join(gates)}; solve time ratio {solve_time}; "
                f"fatal: {'; '.join(fatal) or 'none'}"
            )
    return lines


def arm_bases(name: str) -> tuple[str, ...]:
    """The bases of the arm called `name`; main for one ARMS does not list."""
    arm = next((a for a in ARMS if a.name == name), None)
    return arm.bases() if arm is not None else (BASELINE,)


def comparison(arm: str, base: str) -> str:
    return arm if base == BASELINE else f"{arm} vs {base}"


def seed_spread(
    results: Results,
    seeds: list[int],
    instances: list[str],
    integral: Callable[[SolveResult, str], float],
) -> list[str]:
    """Each arm's PI ratio at each seed: one seed against one, the same footing as
    the noise-floor rows, where an arm's table row averages over its seeds.
    """
    shift = integral_shift()
    lines: list[str] = []
    pairs = [
        (arm, base)
        for arm in results
        if arm != BASELINE
        for base in arm_bases(arm)
        if results.get(base)
    ]
    for arm, base in pairs:
        cells: list[str] = []
        ratios: list[float] = []
        for seed in seeds:
            tree: Results = {
                arm: {seed: results[arm].get(seed, {})},
                base: {seed: results[base].get(seed, {})},
            }
            pi = seed_paired_values(tree, arm, base, instances, integral, shift)
            if len(pi.a) < 2:
                cells.append(f"seed {seed} n/a")
                continue
            ratios.append(paired(pi.a, pi.b, shift).ratio)
            short = f" (n={len(pi.a)})" if len(pi.a) < len(instances) else ""
            cells.append(f"seed {seed} {ratios[-1]:.3f}{short}")
        spread = f" (range {max(ratios) - min(ratios):.3f})" if len(ratios) > 1 else ""
        lines.append(f"{comparison(arm, base)}: {', '.join(cells)}{spread}")
    return lines


def gpu_lane_rows(
    results: Results, seeds: list[int], instances: list[str]
) -> list[str]:
    """Which FJ finds the GPU climbers made, per GPU arm, from `[HeurSol]`.

    The race gives climber `c` the trace slot `num_workers + c`, and
    `num_workers` is the thread pool's size, so an FJ acceptance from a slot at
    or past the log's thread count is a GPU one.  Needs a dev-log tree: without
    `[HeurSol]` lines a run counts as one without FJ finds.  Over `seeds`, as
    the table is.
    """
    # Not the long-lived arms: their slots and the whole-solve race are numbered
    # otherwise, and `long_lived_rows` counts them.
    gpu_arms = {
        arm.name
        for arm in ARMS
        if FJ_GPU in arm.options and LONG_LIVED_ON not in arm.options
    }
    lines: list[str] = []
    for arm in results:
        if arm not in gpu_arms:
            continue
        runs = with_finds = with_gpu = first_on_gpu = unknown = 0
        accepted = on_gpu = 0
        for seed in seeds:
            seed_runs = results[arm].get(seed, {})
            for instance in instances:
                r = seed_runs.get(instance)
                if r is None:
                    continue
                runs += 1
                if r.thread_count is None:
                    unknown += 1
                    continue
                fj = [s for s in r.heursol_samples if s.name == "fj" and s.accepted]
                if not fj:
                    continue
                gpu = [s for s in fj if s.worker >= r.thread_count]
                with_finds += 1
                with_gpu += bool(gpu)
                first = min(fj, key=lambda s: (s.dispatch, s.wall_ms))
                first_on_gpu += first.worker >= r.thread_count
                accepted += len(fj)
                on_gpu += len(gpu)
        lines.append(
            f"{arm}: {runs} runs, {with_finds} with FJ finds, {with_gpu} with GPU "
            f"finds, {first_on_gpu} whose first FJ find is a GPU one; "
            f"{on_gpu} of {accepted} FJ acceptances on GPU slots"
            + (f"; {unknown} runs without a thread count" if unknown else "")
        )
    return lines


def fj_lane_rows(results: Results, seeds: list[int], instances: list[str]) -> list[str]:
    """Which lanes of FJ's lane table paid, in main's runs (#312).

    From `[HeurSol] lane=`: per lane, the runs with an accepted FJ find on it,
    its accepted finds, and the runs whose first accepted FJ find is its own.
    A lane shows only once it has a find: `[HeurSol]` logs offers, not starts,
    so the header gives the runs' `Thread count`, past which no lane starts
    (a lane is slot `s % 16`, one slot per thread).  Lane -1 is an FJ find off
    the table, or any find in a log from before #365's `lane=`.  Needs a
    dev-log tree, as `gpu_lane_rows` does; over `seeds`.
    """
    runs = with_finds = unknown = 0
    threads: set[int] = set()
    run_counts: dict[int, int] = {}
    finds: dict[int, int] = {}
    firsts: dict[int, int] = {}
    for seed in seeds:
        seed_runs = results.get(BASELINE, {}).get(seed, {})
        for instance in instances:
            r = seed_runs.get(instance)
            if r is None:
                continue
            runs += 1
            if r.thread_count is None:
                unknown += 1
            else:
                threads.add(r.thread_count)
            fj = [s for s in r.heursol_samples if s.name == "fj" and s.accepted]
            if not fj:
                continue
            with_finds += 1
            for lane in {s.lane for s in fj}:
                run_counts[lane] = run_counts.get(lane, 0) + 1
            for s in fj:
                finds[s.lane] = finds.get(s.lane, 0) + 1
            first = min(fj, key=lambda s: (s.dispatch, s.wall_ms)).lane
            firsts[first] = firsts.get(first, 0) + 1
    if runs == 0:
        return []
    span = f"{min(threads)}-{max(threads)}" if threads else "unknown"
    no_count = f" ({unknown} runs without one)" if unknown and threads else ""
    return [
        (
            f"{BASELINE}: {runs} runs, {with_finds} with FJ finds; "
            f"thread count {span}{no_count}"
        ),
        "",
        "| lane | runs with finds | accepted finds | first FJ find |",
        "|---|---|---|---|",
        *(
            f"| {lane} | {run_counts[lane]} | {finds[lane]} | {firsts.get(lane, 0)} |"
            for lane in sorted(run_counts)
        ),
    ]


def long_lived_rows(
    results: Results, seeds: list[int], instances: list[str]
) -> list[str]:
    """What long-lived mode did, per long-lived arm, from `[Heur]` and `[HeurSol]`.

    Finds are pool accepts, offers the mode's own lines (`phase=longlived`) had
    accepted, per heuristic, the GPU race's told apart by `gpu_steps`; most are
    no incumbent.  Incumbents inside the limit are HiGHS's, by source letter, so
    B&B's show beside them.  A join is how long a slot outlived its stop, by what
    stopped it (`JOIN_REASONS`); a slot that ended by itself has none and is
    counted apart.  Nodes are the arm's over main's where neither run ended
    optimal: what the extra threads cost B&B.  All over the runs the arm and
    main share.  A killed run has no closing lines: its finds, steps and joins
    are not here.
    """

    def runs_of(arm: str, other: str) -> list[SolveResult]:
        return [
            results[arm][seed][instance]
            for seed in seeds
            for instance in instances
            if instance in results[arm].get(seed, {})
            and instance in results[other].get(seed, {})
        ]

    def counts(names: list[str]) -> str:
        tally = Counter(names)
        return ", ".join(f"{k} {tally[k]}" for k in sorted(tally)) or "none"

    def sources(runs: list[SolveResult]) -> str:
        return counts(
            [i.source for r in runs for i in r.incumbents if i.time < TIME_LIMIT]
        )

    def joins(slots: list[HeuristicSample], reason: str) -> str:
        ms = [
            s.join_ms for s in slots if s.join_ms is not None and s.stopped_by == reason
        ]
        if not ms:
            return f"{reason} none"
        return f"{reason} n={len(ms)} median {median(ms):.1f} max {max(ms):.1f} ms"

    def at_limit(r: SolveResult, _instance: str) -> float | None:
        stopped_early = r.killed or r.status == OPTIMAL_STATUS
        return None if stopped_early else float(r.nodes)

    lines: list[str] = []
    for arm in results:
        if arm not in {a.name for a in ARMS if LONG_LIVED_ON in a.options}:
            continue
        runs = runs_of(arm, BASELINE)
        slots = [h for r in runs for h in r.heuristic_samples if h.phase == "longlived"]
        finds: list[str] = []
        for r in runs:
            for s in r.heursol_samples:
                closed = (
                    None if s.heur_index is None else r.heuristic_samples[s.heur_index]
                )
                if s.accepted and closed is not None and closed.phase == "longlived":
                    finds.append("gpu" if closed.gpu_steps is not None else s.name)
        early = [h for h in slots if h.stopped_by == "done"]
        early_gpu = sum(h.gpu_steps is not None for h in early)
        tree = {n: {s: results[n].get(s, {}) for s in seeds} for n in (arm, BASELINE)}
        nodes = seed_paired_values(
            tree, arm, BASELINE, instances, at_limit, NODES_SHIFT
        )
        ratio = (
            f"{paired(nodes.a, nodes.b, NODES_SHIFT).ratio:.3f} (n={len(nodes.a)})"
            if len(nodes.a) > 1
            else "n/a"
        )
        lines.append(
            f"{arm}: {len(runs)} runs, {sum(r.killed for r in runs)} killed; "
            f"long-lived finds (pool accepts, not incumbents) {counts(finds)}; "
            f"incumbents by source {sources(runs)} "
            f"(main: {sources(runs_of(BASELINE, arm))}); "
            f"GPU steps {sum(h.gpu_steps or 0 for h in slots)}, "
            f"{sum(h.gpu_context == 'pending' for h in slots)} GPU slots without a "
            f"context; {len(early)} slots ended by themselves ({early_gpu} GPU); "
            f"join at {', '.join(joins(slots, r) for r in JOIN_REASONS)}; "
            f"B&B nodes vs main {ratio}"
        )
    return lines


TABLE_HEADER = (
    "| arm | n | PI ratio | PI median | PI 95% CI | better/tied/worse | "
    "feasible runs (arm vs base) | T1st ratio | T1st median | T1st 95% CI | "
    "better/tied/worse | Tbest ratio | Tbest median | Tbest 95% CI | "
    "better/tied/worse |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
)


def report(args: argparse.Namespace) -> int:
    names = [arm.name for arm in ARMS]
    config_dirs = {name: str(args.output / name / CONFIG) for name in names}
    results = {
        name: runs
        for name, runs in load_results(str(args.output), names, config_dirs).items()
        if any(runs.values())
    }
    if BASELINE not in results:
        print(f"no {BASELINE} runs under {args.output}", file=sys.stderr)
        return 1
    dev_log = tree_dev_log(args.output, None)
    instances = read_instance_list(args.instances)
    solu = parse_solu_file(str(BENCH / "miplib2017-v36.solu"))
    refs = apply_reference_formula(
        build_best_known(results, list(results), instances, solu, TIME_LIMIT),
        parse_mipfeas_z(str(BENCH / "mipfeas_optimal_objective.csv")),
    )

    def integral(r: SolveResult, instance: str) -> float:
        return score_integral(r, TIME_LIMIT, refs.get(instance))

    print(f"{args.output}: {TIME_LIMIT:.0f} s, ratios to main, lower is better\n")
    print(TABLE_HEADER)
    rows, notes = report_rows(results, args.seeds, instances, integral)
    print("\n".join(rows))
    if notes:
        print("\n" + "\n".join(notes))
    if len(args.seeds) > 1:
        print("\nPI ratio to main per seed, against the noise-floor rows:\n")
        print("\n".join(seed_spread(results, args.seeds, instances, integral)))
    if len(args.seeds) == 2:
        failed = unfinished(args.output)
        verdicts = verdict_lines(results, args.seeds, instances, integral, refs, failed)
        if failed:
            print(f"\nUnfinished solves: {', '.join(failed)}")
        if verdicts:
            print("\nVerdicts by the rule on #341, this tree alone:\n")
            print("\n".join(verdicts))
    gpu_lanes = gpu_lane_rows(results, args.seeds, instances)
    if gpu_lanes and not dev_log:
        print("\nNo GPU FJ lane counts: the tree ran without --dev-log.")
    elif gpu_lanes:
        print("\nGPU FJ lanes, from [HeurSol]:\n")
        print("\n".join(gpu_lanes))
    long_lived = long_lived_rows(results, args.seeds, instances)
    if long_lived and not dev_log:
        print("\nNo long-lived counts: the tree ran without --dev-log.")
    elif long_lived:
        print("\nLong-lived mode, from [Heur] and [HeurSol]:\n")
        print("\n".join(long_lived))
    lane_table = fj_lane_rows(results, args.seeds, instances)
    if lane_table and not dev_log:
        print("\nNo FJ lane-table counts: the tree ran without --dev-log.")
    elif lane_table:
        print("\nFJ lane table, from [HeurSol] lane=:\n")
        print("\n".join(lane_table))
    return 0


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not a positive count")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["size", "run", "report"])
    parser.add_argument("--instances", default=str(BENCH / "instances_small.txt"))
    parser.add_argument("--binary", default=str(BENCH.parent / "build/bin/highs"))
    parser.add_argument(
        "--output",
        type=Path,
        default=BENCH / "results" / "cuopt-smoke" / socket.gethostname().split(".")[0],
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[0], help="Seeds of every arm"
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=[arm.name for arm in ARMS if not arm.gpu],
        choices=[arm.name for arm in ARMS],
        help="Arms to run; main is what the others pair against.  The GPU "
        "arms are named only on a MIP_HEURISTICS_CUDA binary: a CPU build's "
        "GPU FJ solve warns and run_benchmark records it as failed, and its "
        "Scylla arms would time CPU PDLP",
    )
    parser.add_argument(
        "--dev-log",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="log_dev_level=3 on every solve, for [HeurSol]; the tree's first "
        "run pins it",
    )
    parser.add_argument(
        "--cores",
        type=positive_int,
        default=None,
        help="Cores a solve uses, for `size` (default all; HiGHS's pool is its "
        "log's `Thread count`)",
    )
    parser.add_argument(
        "--past-failed",
        action="store_true",
        help="Run on past recorded failed solves, once their failure is posted; "
        "they stay failed in the report and are not retried",
    )
    parser.add_argument(
        "--wall-cap",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Stop launching solves past this (default 1.5 x the pending size)",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "report":
        try:
            return report(args)
        except ValueError as exc:  # a bad settings.json
            print(f"Error: {exc}", file=sys.stderr)
            return 2
    arms = tuple(arm for arm in ARMS if arm.name in args.arms)
    instances = read_instance_list(args.instances)
    todo = pending(plan(instances, args.seeds, arms), args.output)
    if args.command == "run":
        try:
            return run(todo, args, tree_dev_log(args.output, args.dev_log))
        except (ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
    cores = args.cores or os.cpu_count() or 1
    print(
        f"{len(todo)} solves x {TIME_LIMIT:.0f} s x {cores} cores: at most "
        f"{core_hours(len(todo), cores):.1f} core-h, "
        f"{core_hours(len(todo), 1):.2f} h wall"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
