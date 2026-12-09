#!/usr/bin/env python3
"""Analyze benchmark results: compute metrics, generate tables and plots.

Two distinct notions of "best" live in this module and must not be conflated:

*virtual best* (`resolve_reference`) is about the **reference objective** of an
instance — when some config observed a primal that beats the published `.solu`
value, that observed value replaces it, so a config is never punished for
finding something better than the library knew about.  It is a property of an
instance, it produces a number in objective units, and it says nothing about
which config is good.

*oracle* (`build_oracle_config`) is about **config selection** — the
hypothetical selector that, per instance, runs whichever participating config
scores best on the headline metric.  It is a property of a set of configs, it
produces a synthetic extra row in the tables, and it is the ceiling any real
selection mechanism (e.g. the Thompson-sampling selector) could reach.

They are unrelated.  Do not describe the oracle as a "virtual best solver",
however standard that term is elsewhere in the benchmarking literature — in
this file the phrase is already taken.
"""

from __future__ import annotations

import argparse
import csv
import functools
import math
import os
import statistics
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_highs_log import (
    MIPFEAS_LIMIT_GRACE_S,
    MIPFEAS_NO_INCUMBENT,
    MIPFEAS_SHIFT,
    SolveResult,
    parse_log_file,
)


def parse_solu_file(path: str) -> dict[str, tuple[str, float | None]]:
    """Parse a MIPLIB .solu file into {instance: (tag, value)}.

    Tags: "=opt=", "=best=", "=unkn=", "=fea=".  Value is None for =unkn=.
    """
    refs: dict[str, tuple[str, float | None]] = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2 or not parts[0].startswith("="):
                continue
            tag, name = parts[0], parts[1]
            val: float | None = None
            if len(parts) >= 3:
                try:
                    val = float(parts[2])
                except ValueError:
                    val = None
            refs[name] = (tag, val)
    return refs


def resolve_reference(
    solu_value: float | None,
    observed_primals: list[float],
    sense: str = "min",
) -> float | None:
    """Pick reference objective for primal-gap computation.

    When observed primals beat the published =best=, use the virtual best
    instead so we don't punish configs that found better solutions.
    `sense` is "min" (default, MIPLIB convention) or "max".

    NOTE: `build_best_known` below only calls this with sense='min'.  That
    matches the current MIPLIB benchmark subsets (head-to-head instances
    are all minimization); adding a maximization instance to a benchmark
    requires threading sense detection from the HiGHS log or .mps file.
    The assumption is guarded here so a future caller can opt in.
    """
    finite = [p for p in observed_primals if math.isfinite(p)]
    if solu_value is None:
        return (min(finite) if sense == "min" else max(finite)) if finite else None
    if not finite:
        return solu_value
    return min(solu_value, *finite) if sense == "min" else max(solu_value, *finite)


def build_best_known(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    configs: list[str],
    instances: list[str],
    solu_refs: dict[str, tuple[str, float | None]],
    time_limit: float,
) -> dict[str, float | None]:
    """Build {instance: reference_objective} from .solu + observed primals.

    A run's observed primal is `primal_at(time_limit)` (#186): a killed run
    has `primal_bound` inf whatever it found, so its incumbents would never
    enter the reference; `primal_at` reads it off its last incumbent at the
    limit.  For a run that finished it is `primal_bound` exactly.
    """
    refs: dict[str, float | None] = {}
    for inst in instances:
        observed: list[float] = []
        for c in configs:
            for seed_data in results.get(c, {}).values():
                r = seed_data.get(inst)
                if r:
                    p = r.primal_at(time_limit)
                    if p != float("inf"):
                        observed.append(p)
        solu_value = None
        if inst in solu_refs:
            tag, val = solu_refs[inst]
            # =opt= is proven optimal; =best= is best known (may be beatable);
            # =fea= is a feasible objective that is NOT optimal.  We still
            # treat =fea= as a reference because `resolve_reference` takes
            # min(solu_value, min(observed)) — any config that finds better
            # raises the virtual best — so a gap computed against a =fea=
            # reference is a pessimistic lower bound on the true gap.  Skip
            # =unkn= / =inf= / =unbd=.
            if tag in ("=opt=", "=best=", "=fea=") and val is not None:
                solu_value = val
        refs[inst] = resolve_reference(solu_value, observed)
    return refs


# `.solu` tags that positively assert the instance has no finite optimal
# objective.  A primal gap measured against one is not a small error, it is a
# category error: `build_best_known` falls back to the best *observed* primal,
# which makes the gap self-referential — zero for whichever config found it and
# positive for the rest — and that number then enters the headline SGM looking
# exactly like a real one.
#
# This is not hypothetical.  Until 2026-08 the bundled solution file marked
# `supportcase22` `=inf=` while `bench/instances_mipfeas.txt` counted it among the
# 233 feasible mipfeas instances; upstream had since found it feasible.  The data
# is fixed (see the note in `bench/instances_mipfeas.txt`), but the class of bug
# must not be able to recur silently, so the contradiction is now detected
# rather than averaged in.
CONTRADICTED_REFERENCE_TAGS: tuple[str, ...] = ("=inf=", "=unbd=")

# Tags carrying a usable objective.  `=fea=` is a feasible-but-not-optimal
# value; `build_best_known` documents why it is still a sound reference.
USABLE_REFERENCE_TAGS: tuple[str, ...] = ("=opt=", "=best=", "=fea=")


def classify_reference_status(
    instances: list[str],
    solu_refs: dict[str, tuple[str, float | None]],
) -> dict[str, str]:
    """Per instance: "published" | "contradicted" | "unpublished".

    "contradicted" means the solution file asserts no finite objective exists
    (`=inf=` / `=unbd=`) — a reference that cannot be used and must not be
    silently folded into an aggregate.

    "unpublished" means the file simply has nothing usable (absent, `=unkn=`,
    or a tag with no value).  That is *not* an error: it is the ordinary case
    the virtual-best fallback in `resolve_reference` exists to cover, and when
    no config found anything either, every config scores gap 1.0 on it, which
    is the benchmark's own convention rather than a distortion.
    """
    status: dict[str, str] = {}
    for inst in instances:
        entry = solu_refs.get(inst)
        if entry is None:
            status[inst] = "unpublished"
            continue
        tag, val = entry
        if tag in CONTRADICTED_REFERENCE_TAGS:
            status[inst] = "contradicted"
        elif tag in USABLE_REFERENCE_TAGS and val is not None:
            status[inst] = "published"
        else:
            status[inst] = "unpublished"
    return status


def contradicted_reference_instances(
    instances: list[str],
    solu_refs: dict[str, tuple[str, float | None]],
) -> list[str]:
    """Instances whose solution-file status rules out any valid reference."""
    status = classify_reference_status(instances, solu_refs)
    return [i for i in instances if status[i] == "contradicted"]


def print_reference_guard(dropped: list[str], solu_path: str | None) -> None:
    """Announce instances excluded for having no usable reference objective."""
    if not dropped:
        return
    print("\n## Unusable reference objectives\n")
    print(
        f"{len(dropped)} instance(s) are marked "
        f"{' / '.join(CONTRADICTED_REFERENCE_TAGS)} in "
        f"{solu_path or 'the solution file'}, which asserts that no finite\n"
        "optimal objective exists — so no primal gap or primal integral "
        "against them is meaningful.\nThey are EXCLUDED from every table "
        "below and the counts reflect that."
    )
    print(f"Excluded: {', '.join(dropped)}")
    print(
        "\nIf these instances are in fact feasible, the solution file is "
        "stale: refresh it from\nhttps://miplib.zib.de/download.html rather "
        "than re-including them."
    )


def load_results(
    results_dir: str,
    configs: list[str],
    config_dirs: dict[str, str] | None = None,
    instances: set[str] | None = None,
) -> dict[str, dict[int, dict[str, SolveResult]]]:
    """Load all parsed results.

    Returns {config: {seed: {instance: SolveResult}}}.
    Layout is `results/{config}/seed{N}/*.log`, which is what
    `bench/run_benchmark.py` writes.

    `config_dirs` optionally maps a config name to an explicit directory,
    overriding the default `results_dir/<config>`.  This lets one report
    pull its anchor configs from a different results tree than the rest.

    `instances` restricts *parsing*, not just the report: a caller that
    already knows which instances it will look at should not pay to read the
    rest.  It matters once a tree carries traces — a `--dev-log` probe tree
    is gigabytes, and asking it about ten instances used to cost the whole
    read (measured: >2 min against 5 s).  `None` keeps the old behaviour of
    reading everything, which is what an unfiltered report wants.
    """
    config_dirs = config_dirs or {}
    results: dict[str, dict[int, dict[str, SolveResult]]] = {}
    for config in configs:
        config_dir = config_dirs.get(config, os.path.join(results_dir, config))
        if not os.path.isdir(config_dir):
            print(f"Warning: config directory not found: {config_dir}", file=sys.stderr)
            continue
        results[config] = {}

        # Check for seed subdirectories
        seed_dirs = sorted(Path(config_dir).glob("seed*"))
        if not seed_dirs:
            print(
                f"Warning: no seed*/ subdirectory under {config_dir}",
                file=sys.stderr,
            )
        for sd in seed_dirs:
            if not sd.is_dir():
                continue
            seed_num = int(sd.name.removeprefix("seed"))
            results[config][seed_num] = {}
            for log_file in sorted(sd.glob("*.log")):
                name = log_file.stem
                if instances is not None and name not in instances:
                    continue
                results[config][seed_num][name] = parse_log_file(str(log_file))
    return results


def cut_late_runs(
    results: dict[str, dict[int, dict[str, SolveResult]]], time_limit: float
) -> dict[str, dict[int, dict[str, SolveResult]]]:
    """Every run as it stood at `time_limit` (`SolveResult.at_limit`).

    So that every table and the per-run CSV read a run that returned late at
    the limit, never on what it found, closed or proved after it.
    """
    return {
        config: {
            seed: {inst: r.at_limit(time_limit) for inst, r in runs.items()}
            for seed, runs in seeds.items()
        }
        for config, seeds in results.items()
    }


def print_late_runs(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    configs: list[str],
    time_limit: float,
) -> None:
    """Name the runs that returned late, which `cut_late_runs` cut at the limit."""
    late = [
        (config, seed, inst, r.solve_time)
        for config in configs
        for seed in sorted(results.get(config, {}))
        for inst, r in sorted(results[config][seed].items())
        if r.returned_late(time_limit)
    ]
    if not late:
        return
    print(f"\n## Late returns ({len(late)})\n")
    print(
        f"Returned more than {MIPFEAS_LIMIT_GRACE_S:g} s past the {time_limit:g} s "
        "limit.  Every table and the\nper-run CSV read them at the limit: "
        "incumbents, primal bound, status (the time\nlimit); their dual bound, "
        "gap and P-D integral are unknown there.\n"
    )
    header = f"{'Config':<22} {'Seed':>4} {'Instance':<32} {'Returned@':>10}"
    print(header)
    print("-" * len(header))
    for config, seed, inst, at in late:
        print(f"{config:<22} {seed:>4} {inst:<32} {at:>9.1f}s")


def read_instance_list(path: str) -> list[str]:
    """Read an instance-name list file into a de-duplicated, ordered list.

    Same format as `bench/instances_mipfeas.txt` and `bench/instances_small.txt`:
    one bare instance name per line, `#` comments and blank lines ignored.  A
    name is the log stem, i.e. the `.mps.gz` basename without suffixes.
    """
    names: list[str] = []
    seen: set[str] = set()
    with open(path) as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line or line in seen:
                continue
            seen.add(line)
            names.append(line)
    return names


@dataclass
class InstanceFilter:
    """What an include/exclude restriction did to a loaded results tree.

    `kept` is the surviving instance set.  `unknown_included` /
    `unknown_excluded` are names the list files asked for that the tree never
    contained — reported because a typo in a list file otherwise restricts a
    report to silence, and an empty table looks the same as a clean one.
    """

    kept: list[str]
    dropped: list[str]
    unknown_included: list[str]
    unknown_excluded: list[str]
    include_path: str | None = None
    exclude_path: str | None = None

    @property
    def active(self) -> bool:
        return self.include_path is not None or self.exclude_path is not None


def filter_results(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    include_path: str | None = None,
    exclude_path: str | None = None,
) -> tuple[dict[str, dict[int, dict[str, SolveResult]]], InstanceFilter]:
    """Restrict a loaded results tree to an instance list, and/or remove one.

    Applied to the *raw* tree before aggregation, so every downstream table —
    existing ones included — covers the restricted set and reports its own
    count without needing to know a filter was applied.

    Include runs first, then exclude, which is what makes a held-out
    complement expressible as `--instances mipfeas --exclude-instances tuning`
    without materialising the complement as a third file that can drift out of
    sync with the tuning set it is defined against.
    """
    present: set[str] = set()
    for config_data in results.values():
        for seed_data in config_data.values():
            present.update(seed_data.keys())

    keep = set(present)
    unknown_included: list[str] = []
    unknown_excluded: list[str] = []
    if include is not None:
        wanted = set(include)
        unknown_included = sorted(wanted - present)
        keep &= wanted
    if exclude is not None:
        unwanted = set(exclude)
        unknown_excluded = sorted(unwanted - present)
        keep -= unwanted

    filtered: dict[str, dict[int, dict[str, SolveResult]]] = {}
    for config, config_data in results.items():
        filtered[config] = {
            seed: {i: r for i, r in seed_data.items() if i in keep}
            for seed, seed_data in config_data.items()
        }
    return filtered, InstanceFilter(
        kept=sorted(keep),
        dropped=sorted(present - keep),
        unknown_included=unknown_included,
        unknown_excluded=unknown_excluded,
        include_path=include_path,
        exclude_path=exclude_path,
    )


def print_instance_selection(
    filt: InstanceFilter,
    reference_dropped: list[str] | None = None,
    final_count: int | None = None,
) -> None:
    """State which instance list a report covers, so a restricted run is obvious.

    `reference_dropped` and `final_count` exist so the closing sentence is not
    a lie.  The list filter is only the first of two things that shrink the
    set — the unusable-reference guard runs after it — and a block that
    announced its own retained count would be immediately contradicted by
    tables reporting a smaller one.  The number stated here is the number the
    tables actually cover.
    """
    if not filt.active:
        return
    print("\n## Instance selection\n")
    if filt.include_path:
        print(f"Restricted to: {filt.include_path}")
    if filt.exclude_path:
        print(f"Excluding:     {filt.exclude_path}")
    print(f"{len(filt.kept)} instances retained, {len(filt.dropped)} removed by list.")
    if reference_dropped:
        print(
            f"{len(reference_dropped)} further removed for having no usable "
            "reference objective (see above)."
        )
    covered = final_count if final_count is not None else len(filt.kept)
    print(
        f"Every table below covers {covered} instance(s) common to the "
        "requested configs — its\nstated count is not the full tree's."
    )
    for label, missing, path in (
        ("include", filt.unknown_included, filt.include_path),
        ("exclude", filt.unknown_excluded, filt.exclude_path),
    ):
        if missing:
            print(
                f"WARNING: {len(missing)} name(s) in the {label} list "
                f"({path}) are absent from this results tree: "
                f"{', '.join(missing[:10])}" + (" ..." if len(missing) > 10 else "")
            )


def get_seeds(results: dict[str, dict[int, dict[str, SolveResult]]]) -> list[int]:
    """Get sorted list of all seeds across configs."""
    seeds: set[int] = set()
    for config_data in results.values():
        seeds.update(config_data.keys())
    return sorted(seeds)


def get_common_instances(
    results: dict[str, dict[int, dict[str, SolveResult]]], configs: list[str]
) -> list[str]:
    """Get instances present in all configs and at least one seed."""
    per_config: list[set[str]] = []
    for config in configs:
        if config not in results:
            continue
        inst_set: set[str] = set()
        for seed_data in results[config].values():
            inst_set.update(seed_data.keys())
        per_config.append(inst_set)
    if not per_config:
        return []
    return sorted(set.intersection(*per_config))


def aggregate_results(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    configs: list[str],
    time_limit: float | None,
) -> dict[str, dict[str, SolveResult]]:
    """Collapse seeds to one run per instance: the median seed.

    Returns {config: {instance: SolveResult}}, each the whole SolveResult of
    the seed whose `primal_at(time_limit)` is the median (upper-middle for
    even N), so every metric read off the row comes from that one seed.

    The key is `primal_at`, not `primal_bound` (#185): a killed run has no
    Solving report and `primal_bound` inf whatever it found, so it would sort
    last; `primal_at` reads it off its last incumbent at the limit, the value
    `count_wins` compares.  For a run that finished by the limit it is
    `primal_bound` exactly, so a tree without killed or late runs aggregates
    as it always did.
    """
    aggregated: dict[str, dict[str, SolveResult]] = {}
    for config in configs:
        if config not in results:
            continue
        aggregated[config] = {}
        instances = get_common_instances(results, [config])
        seeds = sorted(results[config].keys())

        for inst in instances:
            seed_results = [
                results[config][s][inst] for s in seeds if inst in results[config][s]
            ]
            if not seed_results:
                continue
            if len(seed_results) == 1:
                aggregated[config][inst] = seed_results[0]
                continue

            by_obj = sorted(seed_results, key=lambda r: r.primal_at(time_limit))
            median_r = by_obj[len(by_obj) // 2]

            aggregated[config][inst] = median_r
    return aggregated


# ── Offline config oracle (issue #104, part 1) ───────────────────────────────
#
# The best-of-N-configs ceiling: per instance, the score a selector would get
# if it always ran whichever participating config turns out to score best.  Any
# real selection mechanism — the Thompson-sampling selector this project
# records as a negative result — is bounded above by it, which is what makes it
# worth reporting: a low ceiling says per-instance selection was never going to
# pay, which is a far stronger statement than "our selector did not help".
#
# Read the module docstring before renaming anything here: "virtual best" means
# something else in this file and the two must stay separable.

ORACLE_DEFAULT_NAME = "oracle"

# An oracle over one config is that config, relabelled.  Presenting a
# byte-identical clone of an existing row as a "ceiling" is worse than
# printing nothing, so it is refused.
ORACLE_MIN_PARTICIPANTS = 2


@dataclass
class OracleReport:
    """What `build_oracle_config` formed, and what it had to leave out."""

    name: str
    participants: list[str]
    missing_participants: list[str]
    seeds: list[int]
    instances: list[str]
    dropped_incomplete: list[str]
    dropped_not_common: list[str]
    row_picks: dict[str, str]
    seed_picks: dict[tuple[int, str], str]
    time_limit: float
    refused: str | None = None

    @property
    def dropped(self) -> list[str]:
        """Every candidate that did not make it into the oracle row."""
        return sorted({*self.dropped_incomplete, *self.dropped_not_common})

    @property
    def pick_counts(self) -> dict[str, int]:
        """How often each participant supplied the oracle's row, per instance."""
        counts = {c: 0 for c in self.participants}
        for chosen in self.row_picks.values():
            counts[chosen] = counts.get(chosen, 0) + 1
        return counts

    @property
    def seed_pick_counts(self) -> dict[str, int]:
        """Per-(instance, seed) selection counts — the finer-grained diagnostic."""
        counts = {c: 0 for c in self.participants}
        for chosen in self.seed_picks.values():
            counts[chosen] = counts.get(chosen, 0) + 1
        return counts

    @property
    def formed(self) -> bool:
        return bool(self.instances) and self.refused is None


def _oracle_score(r: SolveResult | None, time_limit: float, ref: float | None) -> float:
    """The headline metric, lower-is-better, with a missing row worst-possible."""
    if r is None:
        return float("inf")
    return score_integral(r, time_limit, ref)


def build_oracle_config(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    participants: list[str],
    best_known: Mapping[str, float | None] | None,
    time_limit: float,
    name: str = ORACLE_DEFAULT_NAME,
    instances: list[str] | None = None,
) -> tuple[dict[int, dict[str, SolveResult]], OracleReport]:
    """Build a synthetic best-of-participants config.

    **The ceiling property is the whole point**, so it is guaranteed by
    construction rather than hoped for: the oracle's row at an instance is the
    row of whichever participant scores best there *as the tables report that
    participant*.  Since every table reads `aggregate_results`' seed-collapsed
    rows, selecting among exactly those rows makes
    `SGM(oracle) <= min_c SGM(c)` hold identically — the shifted geometric
    mean is monotone, and the oracle dominates every participant instance by
    instance.

    Getting this wrong is subtle and was the first version's bug.  Selecting
    per `(instance, seed)` on primal integral and then letting
    `aggregate_results` collapse the picks by *median primal bound* mixes two
    criteria: the per-seed wins are chosen on one metric and then discarded by
    an aggregation reading another, and the resulting row can score **worse**
    than a participant while still being labelled a ceiling.  No collapse of
    per-seed picks can avoid this in general, because a participant's own
    representative seed may be its best one; the only rule that would dominate
    it is "take the best seed", which is precisely the lucky-seed cherry-pick
    the issue rules out.  So the seed collapse is not re-derived here at all —
    it is inherited, identically, from the rows the comparison is against.

    That also settles what the oracle sees across seeds, which is the rule the
    issue asks to be stated: **it never sees an individual seed.**  Each
    participant is represented by its own median-seed row, so the oracle can
    no more pick a lucky seed than a real selector could.  This is strictly
    more conservative than per-seed selection, which is the direction the
    issue's own reasoning points.

    Per-seed selection is still computed, as `seed_picks` — a diagnostic for
    how stable the choice is across seeds, reported alongside but never used
    to build the row.

    `instances` restricts candidates to the set the surrounding tables cover
    (their cross-config common set).  Scoring anything outside it is what made
    the first version mis-select: `best_known` is built over that same common
    set, so an instance outside it has no reference, `primal_integral` falls
    back to the dual bound, and the tie-break hands the instance to whichever
    participant happens to be named first.  Such instances are dropped and
    counted instead — a config the oracle does not even include cannot be
    allowed to silently shrink the table underneath it.

    Ties are broken by `participants` order, so the result is deterministic.
    """
    present = [c for c in participants if c in results]
    missing = [c for c in participants if c not in results]

    def _empty(refused: str | None) -> tuple[dict, OracleReport]:
        return {}, OracleReport(
            name=name,
            participants=present,
            missing_participants=missing,
            seeds=[],
            instances=[],
            dropped_incomplete=[],
            dropped_not_common=[],
            row_picks={},
            seed_picks={},
            time_limit=time_limit,
            refused=refused,
        )

    if len(present) < ORACLE_MIN_PARTICIPANTS:
        return _empty(
            f"an oracle needs at least {ORACLE_MIN_PARTICIPANTS} participating "
            f"configs; {len(present)} of the requested "
            f"{len(participants)} were loaded"
        )

    seed_sets = [set(results[c].keys()) for c in present]
    seeds = sorted(set.intersection(*seed_sets))
    if not seeds:
        return _empty("the participating configs share no common seed")

    # Candidates are the UNION over participants, not the intersection: an
    # instance one participant never ran is exactly the incompleteness the
    # report has to surface, and intersecting first would delete the evidence
    # before it could be counted.
    candidates: set[str] = set()
    for c in present:
        for seed_data in results[c].values():
            candidates.update(seed_data.keys())
    ordered = sorted(candidates)

    agg = aggregate_results(results, present, time_limit)
    in_scope = set(instances) if instances is not None else set(ordered)

    complete: list[str] = []
    dropped_incomplete: list[str] = []
    dropped_not_common: list[str] = []
    for inst in ordered:
        # Incomplete means either "a participant never ran it" or "a
        # participant ran it at only some of the shared seeds".  The second is
        # the same defect as the first wearing a different hat: it would put a
        # row aggregated over two seeds next to one aggregated over one, under
        # a single heading.
        everywhere = all(inst in agg.get(c, {}) for c in present) and all(
            inst in results[c][s] for c in present for s in seeds
        )
        if not everywhere:
            dropped_incomplete.append(inst)
        elif inst not in in_scope:
            dropped_not_common.append(inst)
        else:
            complete.append(inst)

    row_picks: dict[str, str] = {}
    chosen: dict[str, SolveResult] = {}
    for inst in complete:
        ref = best_known.get(inst) if best_known else None
        best_cfg = min(
            present, key=lambda c: _oracle_score(agg[c].get(inst), time_limit, ref)
        )
        row_picks[inst] = best_cfg
        chosen[inst] = agg[best_cfg][inst]

    # Diagnostic only — never used to build the row.  See the docstring.
    seed_picks: dict[tuple[int, str], str] = {}
    for s in seeds:
        for inst in complete:
            if not all(inst in results[c][s] for c in present):
                continue
            ref = best_known.get(inst) if best_known else None
            seed_picks[(s, inst)] = min(
                present,
                key=lambda c: _oracle_score(results[c][s].get(inst), time_limit, ref),
            )

    # The chosen row is replicated across the shared seeds so that per-seed
    # readers (`count_feasible`'s per-seed column) see the oracle at every seed
    # it is defined for, and so `aggregate_results` collapsing identical rows
    # returns that same row unchanged.
    tree: dict[int, dict[str, SolveResult]] = {s: dict(chosen) for s in seeds}

    return tree, OracleReport(
        name=name,
        participants=present,
        missing_participants=missing,
        seeds=seeds,
        instances=complete,
        dropped_incomplete=dropped_incomplete,
        dropped_not_common=dropped_not_common,
        row_picks=row_picks,
        seed_picks=seed_picks,
        time_limit=time_limit,
    )


def print_oracle_report(report: OracleReport) -> None:
    """State how the oracle row was formed, before any table uses it."""
    print("\n## Config oracle\n")
    for miss in report.missing_participants:
        print(
            f"WARNING: oracle participant '{miss}' was not loaded — it must "
            "also be listed in --configs\n         (that is what reads a "
            "config off disk); it is skipped."
        )
    if report.refused is not None:
        print(f"(no oracle row: {report.refused})")
        return
    if not report.participants:
        print("(no participating configs found — no oracle row)")
        return
    print(f"Row '{report.name}' = best of: {', '.join(report.participants)}")
    print(
        "Selection: per instance, the participant with the lowest primal "
        f"integral at {report.time_limit:.0f}s\n"
        "           (the headline metric); ties go to the first named.\n"
        "Seeds:     the oracle never sees an individual seed. Each "
        "participant is represented\n"
        "           by the same seed-collapsed row the tables show for it, so "
        "the oracle can no\n"
        "           more pick a lucky seed than a real selector could, and "
        "the row is a true\n"
        "           ceiling: its headline SGM is <= every participant's, "
        "instance by instance.\n"
        "Other columns report whatever the selected config scored on them; "
        "only the\n"
        "primal integral is being optimised."
    )
    if not report.formed:
        print("(no instance is common to every participant — no oracle row)")
        return
    seeds = ", ".join(str(s) for s in report.seeds)
    print(
        f"\nCoverage: {len(report.instances)} instances "
        f"[seeds {seeds}]; {len(report.dropped)} dropped."
    )
    for label, names in (
        ("absent from at least one participant", report.dropped_incomplete),
        ("outside the common set the tables cover", report.dropped_not_common),
    ):
        if names:
            shown = ", ".join(names[:10])
            print(
                f"  {len(names)} dropped, {label}: {shown}"
                + (" ..." if len(names) > 10 else "")
            )
    counts = report.pick_counts
    print("\nSupplied the oracle row (per instance):")
    for c in report.participants:
        print(f"  {c:<22} {counts.get(c, 0):>6}")
    if len(report.seeds) > 1 and report.seed_picks:
        seed_counts = report.seed_pick_counts
        print(
            "\nPer-(instance, seed) winner, for reference only — this does "
            "NOT build the row:"
        )
        for c in report.participants:
            print(f"  {c:<22} {seed_counts.get(c, 0):>6}")


def shifted_geomean(values: list[float], shift: float = 1.0) -> float:
    """Shifted geometric mean: exp(mean(log(x + shift))) - shift."""
    if not values:
        return float("nan")
    log_sum = sum(math.log(max(v + shift, 1e-12)) for v in values)
    return math.exp(log_sum / len(values)) - shift


# ---------------------------------------------------------------------------
# Which formula scores a run.
#
# `mipfeas` (the default) is the benchmark's published scoring, the one the
# paper reports: `SolveResult.mipfeas_integral` / `mipfeas_gap_at` against the
# benchmark's own z* (`bench/mipfeas_optimal_objective.csv`), no incumbent
# scored 2, SGM shift 0.001 on the normalised integral.  `campaign` is the
# scoring the campaign's stages were run and read under: `primal_integral` /
# `primal_gap_at` in gap-seconds, no incumbent scored 1, against a MIPLIB
# `.solu` reference improved by any better primal an arm observed.  It is
# kept so the ablation write-ups under `bench/ablation_*/` stay reproducible.
# ---------------------------------------------------------------------------

FORMULAS: tuple[str, ...] = ("mipfeas", "campaign")
_state = {"formula": "mipfeas"}


def set_formula(name: str) -> None:
    if name not in FORMULAS:
        raise ValueError(f"unknown formula {name!r}; expected one of {FORMULAS}")
    _state["formula"] = name


def formula() -> str:
    return _state["formula"]


def score_integral(r: SolveResult, time_limit: float, ref: float | None) -> float:
    """The primal integral of one run under the formula in effect."""
    if formula() == "campaign":
        return r.primal_integral(time_limit, ref)
    return r.mipfeas_integral(time_limit, ref)


def score_gap(r: SolveResult, time_cutoff: float, ref: float | None) -> float | None:
    """The primal gap at a cutoff under the formula in effect; None if no incumbent."""
    if formula() == "campaign":
        return r.primal_gap_at(time_cutoff, ref)
    return r.mipfeas_gap_at(time_cutoff, ref)


def missing_gap() -> float:
    """What an instance with no incumbent scores in a gap SGM."""
    return 1.0 if formula() == "campaign" else MIPFEAS_NO_INCUMBENT


def integral_shift() -> float:
    """The SGM shift for the primal integral: 1 gap-second, or the benchmark's 0.001."""
    return 1.0 if formula() == "campaign" else MIPFEAS_SHIFT


def parse_mipfeas_z(path: str) -> dict[str, float]:
    """Read the benchmark's own reference objectives, {instance: z*}.

    `bench/mipfeas_optimal_objective.csv` is the benchmark's
    `optimal_objective.csv`, copied verbatim from its results archive
    (bench/README.md), header spelling included.  Rows without a numeric
    objective are skipped.
    """
    refs: dict[str, float] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        inst_col = next(c for c in reader.fieldnames or () if c.startswith("Instance"))
        obj_col = next(c for c in reader.fieldnames or () if c.startswith("Objective"))
        for row in reader:
            try:
                refs[row[inst_col].strip()] = float(row[obj_col])
            except (TypeError, ValueError):
                continue
    return refs


def apply_reference_formula(
    best_known: dict[str, float | None], mipfeas_z: dict[str, float]
) -> dict[str, float | None]:
    """The reference each instance is scored against under the formula in effect.

    Under `mipfeas` it is the benchmark's z* wherever the file has one, whatever
    the arms found, so a score is the one the benchmark's own script would give
    the same run.  An instance the file lacks keeps the campaign's virtual best.
    Under `campaign` the input is returned unchanged.
    """
    if formula() != "mipfeas":
        return best_known
    return {inst: mipfeas_z.get(inst, ref) for inst, ref in best_known.items()}


# ---------------------------------------------------------------------------
# Paired comparison, the statistics `bench/headline/paired.txt` reports.
# ---------------------------------------------------------------------------

_NORMAL = statistics.NormalDist()


def normal_sf(z: float) -> float:
    """1 - Phi(z), via erfc so the tail keeps its precision."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def sign_test(better: int, worse: int) -> float:
    """Two-sided sign test, normal approximation without continuity correction."""
    n = better + worse
    if n == 0:
        return 1.0
    z = abs(better - n / 2.0) / (math.sqrt(n) / 2.0)
    return 2.0 * normal_sf(z)


def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction of the regularized incomplete beta (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        for aa in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: float) -> float:
    """1 - F(t) of Student's t with `df` degrees of freedom.

    The standard library has no t distribution; this is the textbook identity
    ``P(T > t) = I_{df/(df+t^2)}(df/2, 1/2) / 2`` for t >= 0, exact for every
    df rather than a table with a normal tail.
    """
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return tail if t >= 0.0 else 1.0 - tail


@functools.lru_cache(maxsize=256)
def t_ppf(q: float, df: float) -> float:
    """The q-quantile of Student's t with `df` degrees of freedom, by bisection."""
    if not 0.0 < q < 1.0:
        raise ValueError(f"t_ppf needs 0 < q < 1, got {q}")
    if q < 0.5:
        return -t_ppf(1.0 - q, df)
    lo, hi = 0.0, 1.0
    while t_sf(hi, df) > 1.0 - q:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_sf(mid, df) > 1.0 - q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def min_detectable_decrease(
    sd: float, n: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest proportional decrease a paired test at this n resolves, 1 - exp(-d).

    `d = (z_{1-alpha/2} + z_{power}) * sd / sqrt(n)` is the detectable mean log
    ratio.  Read as a decrease, the side an improvement is quoted on; the same d
    read as an increase, exp(d) - 1, is a different number.
    """
    d = (
        (_NORMAL.inv_cdf(1.0 - alpha / 2.0) + _NORMAL.inv_cdf(power))
        * sd
        / math.sqrt(n)
    )
    return 1.0 - math.exp(-d)


@dataclass(frozen=True)
class Paired:
    """A paired comparison of two arms over a common instance set, lower is better.

    `ci_lo`/`ci_hi`/`p` are the t_{n-1} interval and p-value (#179); the
    normal ones `bench/headline/paired.txt` was written with stay beside them
    as `normal_*`.
    """

    n: int
    ratio: float
    ci_lo: float
    ci_hi: float
    t: float
    p: float
    sd: float
    better: int
    tied: int
    worse: int
    sign_p: float
    shift: float
    median_ratio: float
    normal_ci_lo: float
    normal_ci_hi: float
    normal_p: float

    @property
    def pct(self) -> float:
        """100 * (1 - ratio): the improvement of the numerator arm, in percent."""
        return 100.0 * (1.0 - self.ratio)

    @property
    def mdd80(self) -> float:
        return min_detectable_decrease(self.sd, self.n)


def paired(a: list[float], b: list[float], shift: float) -> Paired:
    """Paired per-instance comparison of `a` against `b` on the log ratio.

    Both lists are aligned per instance.  With ``d_i = log(a_i + s) - log(b_i + s)``
    at the metric's own SGM shift `s`: ratio ``exp(mean d)``, the shifted
    geometric-mean ratio; `median_ratio` ``exp(median d)``, what a typical
    instance sees, so a ratio carried by one instance shows as the two
    disagreeing; sd the sample sd of d; ``t = mean / se``; the interval
    ``exp(mean +- t_{n-1, 0.975} se)`` and the two-sided t_{n-1} p-value,
    since a normal one undercovers at the 10 to 20 instances of a smoke
    benchmark.  The normal interval and p-value are kept as `normal_*`.
    `better` counts instances where `a` is strictly smaller, `tied` exact
    equality, which is what two arms that both found nothing produce.
    """
    if len(a) != len(b):
        raise ValueError(f"paired needs equal-length inputs, got {len(a)} and {len(b)}")
    n = len(a)
    if n < 2:
        raise ValueError(f"paired needs at least 2 observations, got {n}")
    diffs = [
        math.log(max(x + shift, 1e-12)) - math.log(max(y + shift, 1e-12))
        for x, y in zip(a, b)
    ]
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    df = n - 1
    if se > 0.0:
        t = mean / se
        p = 2.0 * t_sf(abs(t), df)
        normal_p = 2.0 * normal_sf(abs(t))
    else:
        t = 0.0 if mean == 0.0 else math.copysign(float("inf"), mean)
        p = normal_p = 1.0 if mean == 0.0 else 0.0
    z = _NORMAL.inv_cdf(0.975)
    tq = t_ppf(0.975, df)
    better = sum(1 for x, y in zip(a, b) if x < y)
    worse = sum(1 for x, y in zip(a, b) if x > y)
    return Paired(
        n=n,
        ratio=math.exp(mean),
        ci_lo=math.exp(mean - tq * se),
        ci_hi=math.exp(mean + tq * se),
        t=t,
        p=p,
        sd=sd,
        better=better,
        tied=n - better - worse,
        worse=worse,
        sign_p=sign_test(better, worse),
        shift=shift,
        median_ratio=math.exp(statistics.median(diffs)),
        normal_ci_lo=math.exp(mean - z * se),
        normal_ci_hi=math.exp(mean + z * se),
        normal_p=normal_p,
    )


@dataclass(frozen=True)
class SeedPairing:
    """Per-instance values for `paired` built from every seed both configs ran (#179).

    `a[i]` / `b[i]` are the shifted geometric means, at the metric's own
    shift, of one config's per-run scores on `instances[i]` over the seeds
    both configs have a scored run at, so ``log(a_i + s)`` is the mean log of
    those runs and, where every instance has the same seeds, the paired ratio
    is the ratio of the two configs' SGMs over all paired runs.  `differing`
    names each instance whose two seed sets are not equal, with both sets:
    a config whose runs failed is otherwise compared on its survivors alone.
    `unpaired` are the instances no common seed scored, left out.
    """

    instances: list[str]
    a: list[float]
    b: list[float]
    differing: dict[str, tuple[list[int], list[int]]]
    unpaired: list[str]


def seed_paired_values(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    c1: str,
    c2: str,
    instances: list[str],
    score: Callable[[SolveResult, str], float | None],
    shift: float,
) -> SeedPairing:
    """Pair `c1` against `c2` per instance over the seeds both ran.

    `score(run, instance)` is one run's metric, or None where it has none (a
    final gap of a run that found nothing); a seed counts only where both
    runs have one.
    """
    kept: list[str] = []
    a: list[float] = []
    b: list[float] = []
    differing: dict[str, tuple[list[int], list[int]]] = {}
    unpaired: list[str] = []
    for inst in instances:
        sa = sorted(s for s, d in results.get(c1, {}).items() if inst in d)
        sb = sorted(s for s, d in results.get(c2, {}).items() if inst in d)
        xs: list[float] = []
        ys: list[float] = []
        for seed in sorted(set(sa) & set(sb)):
            x = score(results[c1][seed][inst], inst)
            y = score(results[c2][seed][inst], inst)
            if x is not None and y is not None:
                xs.append(x)
                ys.append(y)
        if not xs:
            unpaired.append(inst)
            continue
        if sa != sb:
            differing[inst] = (sa, sb)
        kept.append(inst)
        a.append(shifted_geomean(xs, shift))
        b.append(shifted_geomean(ys, shift))
    return SeedPairing(kept, a, b, differing, unpaired)


README_RESULTS_START = "<!-- results:start -->"
README_RESULTS_END = "<!-- results:end -->"
# docs/results.md's table: the same, plus the tuning set's and unseen rows.
RESULTS_PAGE_START = "<!-- results-full:start -->"
RESULTS_PAGE_END = "<!-- results-full:end -->"
# The hard-25 table, the same in both files, from its own per-run CSV.
HARD_RESULTS_START = "<!-- results-hard:start -->"
HARD_RESULTS_END = "<!-- results-hard:end -->"


def read_runs_by_arm(runs_csv: str) -> dict[str, dict[str, dict[str, str]]]:
    """A per-run CSV as `--csv` writes it, as arm -> instance -> row.

    One seed per arm and instance: a CSV with more is refused, since one row
    per instance would silently keep only the last seed.
    """
    arms: dict[str, dict[str, dict[str, str]]] = {}
    with open(runs_csv, newline="") as f:
        for row in csv.DictReader(f):
            per_arm = arms.setdefault(row["config"], {})
            if row["instance"] in per_arm:
                raise ValueError(
                    f"{runs_csv}: {row['config']}/{row['instance']} has more than one run"
                )
            per_arm[row["instance"]] = row
    return arms


def hard_results_table(runs_csv: str) -> str:
    """The hard-25 table: `all` over `vanilla` on every instance both ran.

    The paired primal integral with the t_{n-1} 95% interval, which at n = 25
    is wider than the normal one the 233-instance tables use, and how many
    instances each arm found a solution on by the limit: a primal integral
    below 2, the score of a run with none.  Not `feasible` or `primal_bound`,
    which a finished run also carries for an incumbent found after the limit.
    """
    arms = read_runs_by_arm(runs_csv)
    patched, vanilla = arms["all"], arms["vanilla"]
    names = sorted(patched.keys() & vanilla.keys())
    st = paired(
        [float(patched[i]["primal_integral"]) for i in names],
        [float(vanilla[i]["primal_integral"]) for i in names],
        integral_shift(),
    )
    feasible = [
        sum(float(arm[i]["primal_integral"]) < 2.0 for i in names)
        for arm in (patched, vanilla)
    ]
    header = (
        "| Instances | n | Primal-integral ratio | 95% CI (Student t) "
        "| Better / tied / worse "
        "| Feasible, patched / vanilla |"
    )
    row = (
        f"| Hard 25 | {st.n} | {st.ratio:.3f} | [{st.ci_lo:.3f}, {st.ci_hi:.3f}] | "
        f"{st.better} / {st.tied} / {st.worse} | {feasible[0]} / {feasible[1]} |"
    )
    return "\n".join([header, "|---|---|---|---|---|---|", row])


def readme_results_table(
    runs_csv: str, tuning: str, seen: str | None = None, full: bool = False
) -> str:
    """README's results table, from a per-run CSV as `--csv` writes it.

    The paired primal integral of the shipped arm (`all`) over `vanilla`, under
    the formula in effect, with the normal 95% interval that
    `bench/headline/paired.txt` gives: over every instance both arms ran, and
    over the held-out ones (those not in the tuning set).  `full` adds the
    tuning set and the unseen ones (held-out, less those in `seen`).
    """
    arms = {
        arm: {i: float(row["primal_integral"]) for i, row in runs.items()}
        for arm, runs in read_runs_by_arm(runs_csv).items()
    }
    patched, vanilla = arms["all"], arms["vanilla"]
    every = sorted(patched.keys() & vanilla.keys())
    tuned = set(read_instance_list(tuning))
    held_out = [i for i in every if i not in tuned]
    sets = [("All", every), ("Held-out", held_out)]
    if full:
        sets.append(("Tuning", [i for i in every if i in tuned]))
        if seen:
            earlier = set(read_instance_list(seen))
            sets.append(("Unseen", [i for i in held_out if i not in earlier]))
    lines = [
        "| Instances | n | Primal-integral ratio | 95% CI | Better / tied / worse |",
        "|---|---|---|---|---|",
    ]
    for label, names in sets:
        st = paired(
            [patched[i] for i in names], [vanilla[i] for i in names], integral_shift()
        )
        lines.append(
            f"| {label} | {st.n} | {st.ratio:.3f} | "
            f"[{st.normal_ci_lo:.3f}, {st.normal_ci_hi:.3f}] | "
            f"{st.better} / {st.tied} / {st.worse} |"
        )
    return "\n".join(lines)


def check_readme_results(
    paths: list[str],
    runs_csv: str,
    tuning: str,
    seen: str | None,
    write: bool,
    hard_runs_csv: str,
) -> int:
    """Compare each file's results tables with those the runs give; 0 when all equal.

    A file holds README's table between `README_RESULTS_START`/`_END` and the
    results page's between `RESULTS_PAGE_START`/`_END`, both from `runs_csv`,
    and the hard-25 table between `HARD_RESULTS_START`/`_END`, from
    `hard_runs_csv`; any of them, at least one.  Each marker once, alone on
    its line, with the table on the lines between.  With `write`, a differing
    table is rewritten in place.
    """
    failed = 0
    for path in paths:
        text = Path(path).read_text()
        found = False
        for start, end, source, make in (
            (
                README_RESULTS_START,
                README_RESULTS_END,
                runs_csv,
                lambda: readme_results_table(runs_csv, tuning, seen, False),
            ),
            (
                RESULTS_PAGE_START,
                RESULTS_PAGE_END,
                runs_csv,
                lambda: readme_results_table(runs_csv, tuning, seen, True),
            ),
            (
                HARD_RESULTS_START,
                HARD_RESULTS_END,
                hard_runs_csv,
                lambda: hard_results_table(hard_runs_csv),
            ),
        ):
            if start not in text and end not in text:
                continue
            found = True
            lines = text.split("\n")
            once = text.count(start) == 1 and text.count(end) == 1
            if not once or start not in lines or end not in lines:
                print(
                    f"{path}: {start} and {end} must each appear once, alone on a line"
                )
                failed = 1
                continue
            a, b = lines.index(start), lines.index(end)
            if b < a:
                print(f"{path}: {end} comes before {start}")
                failed = 1
                continue
            current = "\n".join(lines[a + 1 : b])
            table = make()
            if table == current:
                print(f"{path}: the results table matches {source}")
            elif write:
                text = "\n".join([*lines[: a + 1], table, *lines[b:]])
                Path(path).write_text(text)
                print(f"{path}: results table rewritten from {source}")
            else:
                print(f"{path}: the results table differs from {source}:")
                print(f"--- {path}\n{current}\n+++ computed\n{table}")
                failed = 1
        if not found:
            print(f"{path}: no results table markers")
            failed = 1
    return failed


def print_paired(
    agg_results: dict[str, dict[str, SolveResult]],
    configs: list[str],
    instances: list[str],
    time_limit: float,
    best_known: dict[str, float | None],
    synthetic: set[str] | None = None,
    results: dict[str, dict[int, dict[str, SolveResult]]] | None = None,
    normal: bool = False,
) -> None:
    """Print the paired statistics for every pair of configs, first named as numerator.

    Two lines per pair: the primal integral over every instance, and the final
    gap at the limit over the instances both arms made feasible.  With
    `results`, each instance's value is the seed SGM `seed_paired_values`
    builds; without, it is the seed-collapsed row of `agg_results`.  `normal`
    prints the normal interval and p-value in the line format
    `bench/headline/paired.txt` was written in, without the median ratio.
    """
    real = [c for c in configs if c not in (synthetic or set())]
    by_seed = results is not None
    mode = ", seed-paired" if by_seed else ""
    print(
        f"\n## Paired per-instance log-ratio ({len(instances)} instances, "
        f"{time_limit:.0f} s, shift={integral_shift()}, formula={formula()}{mode})\n"
    )
    if normal:
        print(
            "Lower is better; the first named arm is the numerator.  Intervals are\n"
            "normal, exp(mean +- 1.96*se); the sign test is the normal approximation\n"
            "without continuity correction; mdd80 is the smallest decrease this n\n"
            "resolves at 80% power, read on the improvement side, 1 - exp(-d).\n"
        )
    else:
        print(
            "Lower is better; the first named arm is the numerator.  ratio is\n"
            "exp(mean d), median exp(median d); intervals and p are t_{n-1},\n"
            "exp(mean +- t*se); the sign test is the normal approximation without\n"
            "continuity correction; mdd80 is the smallest decrease this n resolves\n"
            "at 80% power, read on the improvement side, 1 - exp(-d), on normal\n"
            "quantiles, so it is a little smaller than the t interval implies.\n"
        )
    line_of = _normal_paired_line if normal else _paired_line
    if by_seed:
        print(
            "Each instance's value is the shifted geometric mean of its runs over\n"
            "the seeds both arms ran (for the final gap, both made feasible).\n"
        )

    def integral(r: SolveResult, inst: str) -> float:
        return score_integral(r, time_limit, best_known.get(inst))

    def gap(r: SolveResult, inst: str) -> float | None:
        return score_gap(r, time_limit, best_known.get(inst))

    width = max((len(f"{c1}/{c2}") for c1 in real for c2 in real), default=8) + 2
    for i, c1 in enumerate(real):
        for c2 in real[i + 1 :]:
            if results is not None:
                pi = seed_paired_values(
                    results, c1, c2, instances, integral, integral_shift()
                )
                pg = seed_paired_values(results, c1, c2, instances, gap, MIPFEAS_SHIFT)
                a, b = pi.a, pi.b
                both = list(zip(pg.a, pg.b))
            else:
                a = [integral(agg_results[c1][inst], inst) for inst in instances]
                b = [integral(agg_results[c2][inst], inst) for inst in instances]
                both = []
                for inst in instances:
                    ga = gap(agg_results[c1][inst], inst)
                    gb = gap(agg_results[c2][inst], inst)
                    if ga is not None and gb is not None:
                        both.append((ga, gb))
            label = c1 + "/" + c2
            if len(a) >= 2:
                st = paired(a, b, integral_shift())
                print(f"{label:<{width}} primal integral  {line_of(st)}")
            else:
                print(f"{label:<{width}} primal integral  n={len(a)}, not compared")
            if len(both) >= 2:
                stg = paired([x for x, _ in both], [y for _, y in both], MIPFEAS_SHIFT)
                print(f"{'':<{width}} final gap        {line_of(stg)}  (both feasible)")
            elif not normal:
                print(
                    f"{'':<{width}} final gap        n={len(both)}, not compared  "
                    "(both feasible)"
                )
            if results is not None and pi.differing:
                print(
                    f"{'':<{width}} seed sets differ on {len(pi.differing)} "
                    "instance(s), paired on the common seeds only:"
                )
                for inst, (sa, sb) in list(pi.differing.items())[:_MAX_SEED_NOTICES]:
                    print(
                        f"{'':<{width}}   {inst}: {c1} {_seed_list(sa)}, "
                        f"{c2} {_seed_list(sb)}"
                    )
                if len(pi.differing) > _MAX_SEED_NOTICES:
                    print(
                        f"{'':<{width}}   ... and "
                        f"{len(pi.differing) - _MAX_SEED_NOTICES} more"
                    )
            if results is not None and pi.unpaired:
                print(
                    f"{'':<{width}} no common seed on {len(pi.unpaired)} "
                    f"instance(s), left out: {', '.join(pi.unpaired)}"
                )


# A config missing a whole seed differs on every instance; name a few, count the rest.
_MAX_SEED_NOTICES = 10


def _seed_list(seeds: list[int]) -> str:
    return "{" + ",".join(str(s) for s in seeds) + "}"


def _paired_tail(st: Paired) -> str:
    """What both line formats share after the p-value."""
    return (
        f"sd={st.sd:.3f} | better/tied/worse "
        f"{st.better}/{st.tied}/{st.worse} sign p={st.sign_p:.2g} | "
        f"mdd80={st.mdd80 * 100:.1f}%"
    )


def _paired_line(st: Paired) -> str:
    return (
        f"n={st.n:>3} ratio={st.ratio:.3f} median={st.median_ratio:.3f} "
        f"CI=[{st.ci_lo:.3f},{st.ci_hi:.3f}] t={st.t:.2f} p={st.p:.4f} "
        + _paired_tail(st)
    )


def _normal_paired_line(st: Paired) -> str:
    """The line `bench/headline/paired.txt` was written in, normal interval."""
    return (
        f"n={st.n:>3} ratio={st.ratio:.3f} "
        f"CI=[{st.normal_ci_lo:.3f},{st.normal_ci_hi:.3f}] "
        f"t={st.t:.2f} p={st.normal_p:.4f} " + _paired_tail(st)
    )


def format_float(v: float | None, width: int = 10, prec: int = 4) -> str:
    if v is None:
        return "-".rjust(width)
    if v == float("inf"):
        return "inf".rjust(width)
    if abs(v) < 1e-8:
        return "0".rjust(width)
    return f"{v:.{prec}f}".rjust(width)


def format_int(v: int | None, width: int = 8, signed: bool = False) -> str:
    """Right-align an integer, rendering a missing value as '-'."""
    if v is None:
        return "-".rjust(width)
    return (f"{v:+d}" if signed else str(v)).rjust(width)


class FeasibleCounts(TypedDict):
    per_seed: dict[int, int]
    any: int


def count_feasible(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    config: str,
    instances: list[str],
) -> FeasibleCounts:
    """Count #Feas: instances with at least one feasible solution across all seeds.

    Returns {"per_seed": {seed: count}, "any": count_any_seed}.
    """
    seeds = sorted(results.get(config, {}).keys())
    per_seed: dict[int, int] = {}
    any_seed_count = 0

    for inst in instances:
        found_any = False
        for s in seeds:
            r = results.get(config, {}).get(s, {}).get(inst)
            if r and r.incumbents:
                per_seed[s] = per_seed.get(s, 0) + 1
                found_any = True
        if found_any:
            any_seed_count += 1

    return {"per_seed": per_seed, "any": any_seed_count}


def count_first(
    agg_results: dict[str, dict[str, SolveResult]],
    configs: list[str],
    instances: list[str],
    tie_tol: float = 0.1,
    synthetic: set[str] | None = None,
) -> dict[str, float]:
    """Count #First: instances where config finds first feasible strictly
    earliest (all others later by > tie_tol seconds). Ties within tie_tol
    split the credit evenly across the tied configs. Returns fractional
    counts per config.

    `synthetic` names rows that are not competitors — the config oracle is a
    relabelled copy of whichever participant it selected, so leaving it in
    would have it tie with that participant on every instance and halve a real
    config's credit.  A reporting row must not move the numbers it sits next
    to; synthetic rows are scored 0.0 and excluded from the field.
    """
    synthetic = synthetic or set()
    contenders = [c for c in configs if c not in synthetic]
    firsts: dict[str, float] = {c: 0.0 for c in configs}
    for inst in instances:
        times: dict[str, float] = {}
        for c in contenders:
            r = agg_results.get(c, {}).get(inst)
            if r and r.time_to_first_feasible is not None:
                times[c] = r.time_to_first_feasible
        if not times:
            continue
        best = min(times.values())
        leaders = [c for c, t in times.items() if t <= best + tie_tol]
        share = 1.0 / len(leaders)
        for c in leaders:
            firsts[c] += share
    return firsts


def count_wins(
    agg_results: dict[str, dict[str, SolveResult]],
    configs: list[str],
    instances: list[str],
    synthetic: set[str] | None = None,
    time_limit: float | None = None,
) -> dict[str, int]:
    """Count #Win: instances where one config finds a strictly better primal bound.

    Ties (all best-bound holders within 1e-6 of each other) are not credited
    to any config. Returns {config: win_count}.

    Each run's bound is `SolveResult.primal_at(time_limit)`: the Solving
    report's for a run that reached one by the limit, the last incumbent at
    the limit for a killed run (#175), which would otherwise lose at inf, and
    for a run that returned late, which would otherwise win on a bound it
    did not have at the limit.

    `synthetic` excludes non-competitor rows; see `count_first` for why a
    reporting row left in the field silently rewrites real configs' counts.
    """
    synthetic = synthetic or set()
    contenders = [c for c in configs if c not in synthetic]
    wins = {c: 0 for c in configs}
    for inst in instances:
        bounds = {}
        for c in contenders:
            r = agg_results.get(c, {}).get(inst)
            bound = r.primal_at(time_limit) if r else float("inf")
            if bound != float("inf"):
                bounds[c] = bound
        if not bounds:
            continue
        best = min(bounds.values())
        winners = [c for c, b in bounds.items() if abs(b - best) < 1e-6]
        if len(winners) == 1:
            wins[winners[0]] += 1
    return wins


# Incumbent source-char → heuristic label.  In the PATCHED build the custom
# heuristics emit these display chars (see the "Src:" legend printed in every
# patched log): A=FPR, D=FPR_LP, M=LocalMIP, G=Scylla, J=FJ.  HiGHS's built-in
# Feasibility-Jump dispatch is patched off, so a 'J' in a patched log is OUR FJ.
# Every other char is a HiGHS built-in source (branching, rounding, sub-MIP, the
# trivial rounders, the presolve 'P' seed, …) and is bucketed as "HiGHS/other".
CUSTOM_SOURCE_LABELS: dict[str, str] = {
    "A": "FPR",
    "D": "FPR_LP",
    "M": "LocalMIP",
    "G": "Scylla",
    "J": "FJ",
    "N": "Ruin",
    "O": "Recombine",
}

# Order used when printing attribution rows (custom heuristics first, then the
# built-in bucket).
ATTRIBUTION_ORDER: list[str] = [
    "FPR",
    "FPR_LP",
    "LocalMIP",
    "Scylla",
    "FJ",
    "Ruin",
    "Recombine",
    "HiGHS/other",
]


def source_label(src: str) -> str:
    """Map an incumbent source char to a heuristic label (see CUSTOM_SOURCE_LABELS)."""
    return CUSTOM_SOURCE_LABELS.get(src, "HiGHS/other")


class Attribution(TypedDict):
    first: dict[str, int]
    best: dict[str, int]
    n_feasible: int


def heuristic_attribution(
    agg_results: dict[str, dict[str, SolveResult]],
    config: str,
    instances: list[str],
) -> Attribution:
    """Attribute, for one config, which heuristic found the first feasible
    incumbent and which produced the best (final) incumbent, per instance.

    Returns {"first": {label: count}, "best": {label: count}, "n_feasible": int},
    where labels come from `source_label`.  Only instances with at least one
    recorded incumbent are counted, so the per-dict totals equal n_feasible.
    """
    first: dict[str, int] = {}
    best: dict[str, int] = {}
    n_feasible = 0
    for inst in instances:
        r = agg_results.get(config, {}).get(inst)
        if not r or not r.incumbents:
            continue
        n_feasible += 1
        f = source_label(r.incumbents[0].source)
        b = source_label(r.incumbents[-1].source)
        first[f] = first.get(f, 0) + 1
        best[b] = best.get(b, 0) + 1
    return {"first": first, "best": best, "n_feasible": n_feasible}


def print_attribution(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    agg_results: dict[str, dict[str, SolveResult]],
    configs: list[str],
) -> None:
    """Print, per config, the first-feasible and best-held heuristic breakdown.

    Reads only the already-parsed incumbent sources — no solves.  Most
    meaningful for the multi-heuristic configs (e.g. all_opp); single-heuristic
    or vanilla configs simply attribute everything to one source.
    """
    instances = get_common_instances(results, configs)
    print(f"\n## Heuristic attribution ({len(instances)} instances)\n")
    print(
        "Columns: #First = found the first feasible incumbent; "
        "#Best = held the best incumbent at termination.\n"
    )

    for c in configs:
        attr = heuristic_attribution(agg_results, c, instances)
        first = attr["first"]
        best = attr["best"]
        n_feas = attr["n_feasible"]
        print(f"### {c}  ({n_feas} feasible)")
        print(f"{'Heuristic':<14} {'#First':>8} {'#Best':>8}")
        print("-" * 32)
        labels = [lbl for lbl in ATTRIBUTION_ORDER if first.get(lbl) or best.get(lbl)]
        for lbl in labels:
            print(f"{lbl:<14} {first.get(lbl, 0):>8} {best.get(lbl, 0):>8}")
        print()


def print_comparison_table(
    agg_results: dict[str, dict[str, SolveResult]],
    configs: list[str],
    time_cutoffs: list[float] | None = None,
    best_known: dict[str, float | None] | None = None,
    time_limit: float = 600.0,
) -> None:
    """Print per-instance comparison table using seed-aggregated values."""
    if time_cutoffs is None:
        time_cutoffs = [10.0, 60.0, 600.0]

    if len(configs) < 2:
        print("Need at least 2 configs for comparison")
        return

    c1, c2 = configs[0], configs[1]
    instances = sorted(
        set(agg_results.get(c1, {}).keys()) & set(agg_results.get(c2, {}).keys())
    )

    if not instances:
        print("No common instances found between configs")
        return

    # Determine which time cutoffs are relevant
    max_solve_time = max(
        max((r.solve_time for r in agg_results[c1].values()), default=0),
        max((r.solve_time for r in agg_results[c2].values()), default=0),
    )
    active_cutoffs = [tc for tc in time_cutoffs if tc <= max_solve_time + 1]

    # Header.  The instance count leads the table as well as closing it: a
    # restricted run must not be readable as a full one from the top of the
    # output alone.
    print(f"\n## Per-instance comparison: {c1} vs {c2} ({len(instances)} instances)\n")
    print(f"{'Instance':<25} ", end="")
    print(f"{'T1st(' + c1 + ')':<10} {'T1st(' + c2 + ')':<10} ", end="")
    for tc in active_cutoffs:
        print(
            f"{'Gap@' + str(int(tc)) + '(' + c1[:3] + ')':<12} {'Gap@' + str(int(tc)) + '(' + c2[:3] + ')':<12} ",
            end="",
        )
    print(
        f"{'PD(' + c1[:3] + ')':<12} {'PD(' + c2[:3] + ')':<12} {'Status(' + c1[:3] + ')':<15} {'Status(' + c2[:3] + ')':<15}"
    )
    print("-" * 180)

    # Per-instance rows
    wins = {"t1st": 0, "pd": 0}
    losses = {"t1st": 0, "pd": 0}
    ties = {"t1st": 0, "pd": 0}
    gap_wins = dict.fromkeys(time_cutoffs, 0)
    gap_losses = dict.fromkeys(time_cutoffs, 0)
    gap_ties = dict.fromkeys(time_cutoffs, 0)

    t1st_vals: dict[str, list[float]] = {c1: [], c2: []}
    gap_vals: dict[float, dict[str, list[float]]] = {
        tc: {c1: [], c2: []} for tc in time_cutoffs
    }
    pd_vals: dict[str, list[float]] = {c1: [], c2: []}
    n_both = n_c1_only = n_c2_only = n_neither = 0

    for inst in instances:
        r1, r2 = agg_results[c1][inst], agg_results[c2][inst]

        print(f"{inst:<25} ", end="")

        # Time to first feasible
        t1 = r1.time_to_first_feasible
        t2 = r2.time_to_first_feasible
        print(f"{format_float(t1, 10, 2)} {format_float(t2, 10, 2)} ", end="")
        if t1 is not None or t2 is not None:
            tl = time_limit
            if t1 is not None:
                t1st_vals[c1].append(min(t1, tl))
            if t2 is not None:
                t1st_vals[c2].append(min(t2, tl))
            if t1 is not None and t2 is not None:
                if t1 < t2 - 0.01:
                    wins["t1st"] += 1
                elif t2 < t1 - 0.01:
                    losses["t1st"] += 1
                else:
                    ties["t1st"] += 1
            elif t1 is not None:
                wins["t1st"] += 1
            else:
                losses["t1st"] += 1

        # Track coverage
        if t1 is not None and t2 is not None:
            n_both += 1
        elif t1 is not None:
            n_c1_only += 1
        elif t2 is not None:
            n_c2_only += 1
        else:
            n_neither += 1

        # Gap at cutoffs — treat no solution as gap=1.0; count when at least
        # one config found a solution, skip only when neither did.
        ref = best_known.get(inst) if best_known else None
        for tc in active_cutoffs:
            g1 = score_gap(r1, tc, ref)
            g2 = score_gap(r2, tc, ref)
            print(f"{format_float(g1, 12, 6)} {format_float(g2, 12, 6)} ", end="")
            if g1 is not None or g2 is not None:
                g1c = g1 if g1 is not None else missing_gap()
                g2c = g2 if g2 is not None else missing_gap()
                gap_vals[tc][c1].append(g1c)
                gap_vals[tc][c2].append(g2c)
                if g1c < g2c - 1e-6:
                    gap_wins[tc] += 1
                elif g2c < g1c - 1e-6:
                    gap_losses[tc] += 1
                else:
                    gap_ties[tc] += 1

        # P-D integral (from HiGHS)
        pd1 = r1.pd_integral if r1.pd_integral != float("inf") else None
        pd2 = r2.pd_integral if r2.pd_integral != float("inf") else None
        print(f"{format_float(pd1, 12, 4)} {format_float(pd2, 12, 4)} ", end="")
        if pd1 is not None and pd2 is not None:
            pd_vals[c1].append(pd1)
            pd_vals[c2].append(pd2)
            if pd1 < pd2 - 1e-6:
                wins["pd"] += 1
            elif pd2 < pd1 - 1e-6:
                losses["pd"] += 1
            else:
                ties["pd"] += 1

        print(f"{r1.status:<15} {r2.status:<15}")

    # Summary
    print("-" * 180)
    print(f"\n## Summary: {c1} vs {c2} ({len(instances)} instances)\n")
    print(
        f"Coverage: {n_both} both solved  |  "
        f"{n_c1_only} {c1}-only  |  {n_c2_only} {c2}-only  |  {n_neither} neither\n"
    )

    print(
        f"{'Metric':<25} {c1 + ' wins':<12} {c2 + ' wins':<12} {'Ties':<8} "
        f"{'SGM(' + c1[:3] + ')':<12} {'SGM(' + c2[:3] + ')':<12}"
    )
    print("-" * 80)

    print(
        f"{'Time to 1st feasible':<25} {wins['t1st']:<12} {losses['t1st']:<12} {ties['t1st']:<8} "
        f"{format_float(shifted_geomean(t1st_vals[c1], 1.0), 12, 4)} "
        f"{format_float(shifted_geomean(t1st_vals[c2], 1.0), 12, 4)}"
    )

    for tc in time_cutoffs:
        if gap_vals[tc][c1]:
            label = f"Gap @ {int(tc)}s"
            print(
                f"{label:<25} {gap_wins[tc]:<12} {gap_losses[tc]:<12} {gap_ties[tc]:<8} "
                f"{format_float(shifted_geomean(gap_vals[tc][c1], 0.001), 12, 6)} "
                f"{format_float(shifted_geomean(gap_vals[tc][c2], 0.001), 12, 6)}"
            )

    print(
        f"{'P-D integral':<25} {wins['pd']:<12} {losses['pd']:<12} {ties['pd']:<8} "
        f"{format_float(shifted_geomean(pd_vals[c1], 1.0), 12, 4)} "
        f"{format_float(shifted_geomean(pd_vals[c2], 1.0), 12, 4)}"
    )


def _categorize_instances(
    agg_results: dict[str, dict[str, SolveResult]],
    instances: list[str],
) -> dict[str, str]:
    """Return {instance: category} using the first config that parsed model stats."""
    cats: dict[str, str] = {}
    for inst in instances:
        for cfg_results in agg_results.values():
            r = cfg_results.get(inst)
            if r and r.category is not None:
                cats[inst] = r.category
                break
    return cats


def _print_category_breakdown(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    agg_results: dict[str, dict[str, SolveResult]],
    configs: list[str],
    instances: list[str],
    time_limit: float,
    best_known: dict[str, float | None] | None,
    synthetic: set[str] | None = None,
) -> None:
    """Local-MIP Table 1 style: #Feas / #Win per category × per time cutoff."""
    synthetic = synthetic or set()
    cats = _categorize_instances(agg_results, instances)
    ordered = ["BP", "IP", "MBP", "MIP"]
    buckets = {c: [i for i in instances if cats.get(i) == c] for c in ordered}
    uncls = [i for i in instances if i not in cats]
    if uncls:
        buckets["?"] = uncls

    print(f"\n### Category breakdown (#Feas / #Win) ({len(instances)} instances)\n")
    header = f"{'Category':<8} {'#Inst':>6}"
    for c in configs:
        header += f"  {'Feas(' + c[:4] + ')':>11} {'Win(' + c[:4] + ')':>11}"
    print(header)
    print("-" * len(header))

    for cat, insts_in_cat in buckets.items():
        if not insts_in_cat:
            continue
        feas = {c: count_feasible(results, c, insts_in_cat)["any"] for c in configs}
        wins = count_wins(
            agg_results,
            configs,
            insts_in_cat,
            synthetic=synthetic,
            time_limit=time_limit,
        )
        row = f"{cat:<8} {len(insts_in_cat):>6}"
        for c in configs:
            win_cell = "-" if c in synthetic else str(wins[c])
            row += f"  {feas[c]:>11} {win_cell:>11}"
        print(row)


def print_paper_metrics(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    agg_results: dict[str, dict[str, SolveResult]],
    configs: list[str],
    time_limit: float,
    best_known: dict[str, float | None] | None = None,
    synthetic: set[str] | None = None,
) -> None:
    """Print paper-standard metrics: #Feas, #Win, SGM of T1st, SGM of gap@cutoff.

    `synthetic` names reporting-only rows (the config oracle).  They keep
    their metric columns, which are meaningful, but are held out of the
    head-to-head counters, which are not: an oracle row is a copy of the
    participant it selected and would tie with it on every instance.
    """
    synthetic = synthetic or set()
    instances = get_common_instances(results, configs)
    seeds = get_seeds(results)

    print(f"\n## Paper Metrics ({len(instances)} instances, {len(seeds)} seed(s))\n")

    # --- #Feas per seed and aggregated ---
    print(f"{'#Feas':<25}", end="")
    for c in configs:
        print(f" {c:<12}", end="")
    print()
    print("-" * (25 + 13 * len(configs)))

    feas_data = {c: count_feasible(results, c, instances) for c in configs}
    for s in seeds:
        print(f"  seed {s:<19}", end="")
        for c in configs:
            count = feas_data[c]["per_seed"].get(s, 0)
            print(f" {count:<12}", end="")
        print()
    if len(seeds) > 1:
        print(f"  {'any seed':<21}", end="")
        for c in configs:
            print(f" {feas_data[c]['any']:<12}", end="")
        print()

    # --- #Win (on aggregated) ---
    win_counts = count_wins(
        agg_results, configs, instances, synthetic=synthetic, time_limit=time_limit
    )
    print(f"\n{'#Win (best obj)':<25}", end="")
    for c in configs:
        cell = "-" if c in synthetic else str(win_counts[c])
        print(f" {cell:<12}", end="")
    print()

    # --- #First (fastest to feasible, tie-split within 0.1s) ---
    first_counts = count_first(agg_results, configs, instances, synthetic=synthetic)
    print(f"{'#First (fastest T1st)':<25}", end="")
    for c in configs:
        cell = "-" if c in synthetic else f"{first_counts[c]:.1f}"
        print(f" {cell:<12}", end="")
    print()

    # --- SGM of time-to-first-feasible (shift=1s, matching FJ/FPR) ---
    # Clamp at time_limit: HiGHS occasionally reports an incumbent found
    # fractionally after the wall-clock limit (node completing mid-timeout).
    # Under the published formula a run with no incumbent counts at the limit,
    # so the SGM is over every instance; the campaign's reading dropped it.
    fill_missing = formula() == "mipfeas"
    t1st_label = "SGM T1st (s=1, none=T)" if fill_missing else "SGM T1st (s=1)"
    print(f"\n{t1st_label:<25}", end="")
    for c in configs:
        t1st = []
        for inst in instances:
            r = agg_results.get(c, {}).get(inst)
            if r and r.time_to_first_feasible is not None:
                t1st.append(min(r.time_to_first_feasible, time_limit))
            elif r and fill_missing:
                t1st.append(time_limit)
        print(f" {format_float(shifted_geomean(t1st, 1.0), 12, 4)}", end="")
    print()

    # --- SGM of time-to-best incumbent (shift=1s) ---
    print(f"{'SGM Tbest (s=1)':<25}", end="")
    for c in configs:
        tbest = []
        for inst in instances:
            r = agg_results.get(c, {}).get(inst)
            if r and r.time_to_best is not None:
                tbest.append(min(r.time_to_best, time_limit))
        print(f" {format_float(shifted_geomean(tbest, 1.0), 12, 4)}", end="")
    print()

    # --- SGM of primal gap at cutoff (shift=0.001, matching mipfeas) ---
    # An instance with no incumbent contributes `missing_gap()` (2 under the
    # published formula, 1 under the campaign's) so all instances are counted.
    print(f"{'SGM Gap@' + str(int(time_limit)) + 's (s=0.001)':<25}", end="")
    for c in configs:
        gaps = []
        for inst in instances:
            r = agg_results.get(c, {}).get(inst)
            if r:
                ref = best_known.get(inst) if best_known else None
                g = score_gap(r, time_limit, ref)
                gaps.append(g if g is not None else missing_gap())
        print(f" {format_float(shifted_geomean(gaps, 0.001), 12, 6)}", end="")
    print()

    # --- SGM of primal integral, at the formula's own shift ---
    pi_label = f"SGM PrimalInt (s={integral_shift():g})"
    print(f"{pi_label:<25}", end="")
    for c in configs:
        pis = []
        for inst in instances:
            r = agg_results.get(c, {}).get(inst)
            if r:
                ref = best_known.get(inst) if best_known else None
                pis.append(score_integral(r, time_limit, ref))
        print(f" {format_float(shifted_geomean(pis, integral_shift()), 12, 6)}", end="")
    print()

    # --- SGM of HiGHS-reported primal-dual integral (shift=1.0) ---
    print(f"{'SGM P-D Integral':<25}", end="")
    for c in configs:
        pdis = []
        for inst in instances:
            r = agg_results.get(c, {}).get(inst)
            if r and math.isfinite(r.pd_integral):
                pdis.append(r.pd_integral)
        print(f" {format_float(shifted_geomean(pdis, 1.0), 12, 4)}", end="")
    print()

    # --- Category breakdown (Local-MIP Table 1 style) ---
    if len(configs) >= 1:
        _print_category_breakdown(
            results,
            agg_results,
            configs,
            instances,
            time_limit,
            best_known,
            synthetic=synthetic,
        )

    # --- Reference coverage ---
    if best_known is not None:
        covered = sum(1 for inst in instances if best_known.get(inst) is not None)
        print(
            f"\n(reference objective available for {covered}/{len(instances)} instances)"
        )


def generate_survival_plot(
    agg_results: dict[str, dict[str, SolveResult]],
    configs: list[str],
    output_path: str,
    gap_threshold: float = 0.01,
) -> None:
    """Generate survival plot: fraction of instances solved to gap% over time."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping survival plot", file=sys.stderr)
        return

    instances = sorted(set.intersection(*(set(agg_results[c].keys()) for c in configs)))
    if not instances:
        return

    _fig, ax = plt.subplots(figsize=(10, 6))

    for config in configs:
        # For each instance, find time when gap <= threshold
        solve_times = []
        for inst in instances:
            r = agg_results[config][inst]
            # Find first incumbent where gap <= threshold
            found = False
            for inc in r.incumbents:
                denom = max(abs(inc.dual_bound), 1.0)
                gap = abs(inc.objective - inc.dual_bound) / denom
                if gap <= gap_threshold:
                    solve_times.append(inc.time)
                    found = True
                    break
            if not found:
                # Check final status — may have reached gap after last logged incumbent
                if r.gap <= gap_threshold:
                    solve_times.append(r.solve_time)
                else:
                    solve_times.append(float("inf"))

        # Sort and create survival curve
        solve_times.sort()
        n = len(solve_times)
        times = [0.0]
        fractions = [0.0]
        for solved, t in enumerate(solve_times, start=1):
            if t == float("inf"):
                break
            times.append(t)
            fractions.append(solved / n)

        # Extend to max time
        max_time = max(r.solve_time for r in agg_results[config].values())
        times.append(max_time)
        fractions.append(fractions[-1])

        ax.step(times, fractions, where="post", label=config, linewidth=2)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"Fraction solved to {gap_threshold * 100:.0f}% gap")
    ax.set_title(
        f"Survival Plot (gap threshold = {gap_threshold * 100:.0f}%, "
        f"{len(instances)} instances)"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Survival plot saved to {output_path}")


# The paper's result tables (§4) report opt. found, opt. proven and a time SGM
# beside feasible and the primal integral (#176).  The time SGM is at shift 1 s.
TIME_SGM_SHIFT = 1.0
OPTIMAL_STATUS = "Optimal"


def opt_found(r: SolveResult, time_limit: float, ref: float | None) -> bool:
    """The last incumbent by the limit (with its grace) scores a zero `mipfeas` penalty.

    Against `ref`, the reference the run is scored against: the benchmark's z*
    under the default formula.  The penalty is rounded to six decimals, so a
    proven-optimal run whose incumbent is merely within `mip_rel_gap` of z* is
    not counted, and an incumbent better than z* is.
    """
    return r.mipfeas_gap_at(time_limit, ref) == 0.0


def opt_proven(r: SolveResult, time_limit: float) -> bool:
    """HiGHS reported `Optimal` within the limit."""
    return r.status == OPTIMAL_STATUS and r.solve_time <= time_limit


def scored_time(r: SolveResult, time_limit: float) -> float:
    """The solve time the time SGM reads: `min(solve_time, T)` if solved, else T.

    Only a run HiGHS reported `Optimal` keeps its own time.  Every other run
    counts as T: one that reached the time limit, one with no Solving report
    (a killed run, whose `solve_time` the parser leaves at 0, or a log that
    never got that far), and one that stopped early without solving (a
    memory limit, an interrupt, a presolve-only solution limit), which would
    otherwise score as a fast solve.  A run with a report followed by a kill
    marker is read off its report, as `primal_at` reads it.
    """
    if r.status != OPTIMAL_STATUS:
        return time_limit
    return min(r.solve_time, time_limit)


def print_mipfeas_summary(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    agg_results: dict[str, dict[str, SolveResult]],
    configs: list[str],
    time_limit: float,
    best_known: dict[str, float | None] | None,
) -> None:
    """Print the mipfeas headline metrics: primal-integral SGM ratio and the counts.

    The mipfeas benchmark scores each run by its primal integral over the 600 s
    window and aggregates with a shifted geometric mean at shift 0.001 across
    all 233 instances, and counts the instances where a feasible solution was
    found within the time limit.  Under the default formula the integral is
    the benchmark's own (normalised by the window, in [0, 2]); under
    `--formula campaign` it is the campaign's, in gap-seconds, at the same
    shift.  Beside them, the paper's other three columns: opt. found
    (`opt_found`), opt. proven (`opt_proven`) and the time SGM at shift 1 s
    (`scored_time`), all read off the same seed-collapsed row.
    """
    instances = get_common_instances(results, configs)
    if not instances:
        return

    # The mipfeas shift matches Mittelmann's published methodology (sh=0.001)
    mipfeas_shift = 0.001

    print(
        f"\n## mipfeas Headline Metrics ({len(instances)} instances, {time_limit:.0f}s, "
        f"SGM shift={mipfeas_shift}, formula={formula()})\n"
    )

    pi_per_config: dict[str, list[float]] = {}
    time_per_config: dict[str, list[float]] = {}
    feas_per_config: dict[str, int] = {}
    found_per_config: dict[str, int] = {}
    proven_per_config: dict[str, int] = {}
    for c in configs:
        pis = []
        times = []
        feas_count = found_count = proven_count = 0
        for inst in instances:
            r = agg_results.get(c, {}).get(inst)
            if r:
                ref = best_known.get(inst) if best_known else None
                pis.append(score_integral(r, time_limit, ref))
                times.append(scored_time(r, time_limit))
                if r.incumbents:
                    feas_count += 1
                found_count += opt_found(r, time_limit, ref)
                proven_count += opt_proven(r, time_limit)
        pi_per_config[c] = pis
        time_per_config[c] = times
        feas_per_config[c] = feas_count
        found_per_config[c] = found_count
        proven_per_config[c] = proven_count

    # Print per-config row
    print(
        f"{'Config':<20} {'SGM(PrimalIntegral)':<22} {'#Feasible':>10} "
        f"{'#OptFound':>10} {'#OptProven':>11} {'SGM(Time)':>10} {'#Instances':>12}"
    )
    print("-" * 101)
    for c in configs:
        sgm = shifted_geomean(pi_per_config[c], mipfeas_shift)
        sgm_t = shifted_geomean(time_per_config[c], TIME_SGM_SHIFT)
        print(
            f"{c:<20} {sgm:<22.6f} {feas_per_config[c]:>10} "
            f"{found_per_config[c]:>10} {proven_per_config[c]:>11} {sgm_t:>10.1f} "
            f"{len(instances):>12}"
        )
    print(
        f"\nSGM(Time) is in seconds at shift {TIME_SGM_SHIFT:g}; a run not reported "
        "Optimal counts as the limit.\n#OptFound: zero mipfeas penalty at the "
        "limit against the reference (z* under\nformula=mipfeas); #OptProven: "
        "status Optimal within the limit."
    )

    # Print pairwise ratios
    if len(configs) >= 2:
        print()
        c1, c2 = configs[0], configs[1]
        sgm1 = shifted_geomean(pi_per_config[c1], mipfeas_shift)
        sgm2 = shifted_geomean(pi_per_config[c2], mipfeas_shift)
        if sgm2 > 0 and math.isfinite(sgm2) and math.isfinite(sgm1):
            ratio = sgm1 / sgm2
            winner = c1 if ratio < 1.0 else c2
            print(
                f"SGM ratio {c1}/{c2}: {ratio:.4f}  (lower is better; winner: {winner})"
            )
        feas1, feas2 = feas_per_config[c1], feas_per_config[c2]
        print(
            f"Feasible delta {c1}-{c2}: {feas1 - feas2:+d}  ({c1}={feas1}, {c2}={feas2})"
        )


CSV_FIELDS: tuple[str, ...] = (
    "config",
    "seed",
    "instance",
    "feasible",
    "t_first",
    "primal_bound",
    "reference",
    "primal_integral",
    "opt_found",
    "opt_proven",
    "time",
    "status",
    "killed",
)


def write_runs_csv(
    path: str,
    results: dict[str, dict[int, dict[str, SolveResult]]],
    configs: list[str],
    instances: list[str],
    time_limit: float,
    best_known: dict[str, float | None],
) -> int:
    """Write one row per (config, seed, instance) run to `path`; returns the row count.

    Every run, not the seed-collapsed rows the tables read.  `primal_bound` is
    `primal_at(time_limit)`, so a killed or late run carries its last incumbent
    at the limit rather than the parser's inf or its final bound;
    `primal_integral` is under the formula
    in effect, `time` is `scored_time`.  A missing or non-finite value (no
    incumbent by the limit, no reference) is an empty cell, so the column
    stays numeric for a reader; booleans are 0/1.
    """

    def cell(v: float | None) -> str:
        return "" if v is None or not math.isfinite(v) else repr(v)

    rows = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_FIELDS)
        for c in configs:
            for seed in sorted(results.get(c, {})):
                for inst in instances:
                    r = results[c][seed].get(inst)
                    if r is None:
                        continue
                    ref = best_known.get(inst)
                    w.writerow(
                        [
                            c,
                            seed,
                            inst,
                            int(bool(r.incumbents)),
                            cell(r.time_to_first_feasible),
                            cell(r.primal_at(time_limit)),
                            cell(ref),
                            cell(score_integral(r, time_limit, ref)),
                            int(opt_found(r, time_limit, ref)),
                            int(opt_proven(r, time_limit)),
                            cell(scored_time(r, time_limit)),
                            r.status,
                            int(r.killed),
                        ]
                    )
                    rows += 1
    return rows


def _config_metrics(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    agg_results: dict[str, dict[str, SolveResult]],
    config: str,
    instances: list[str],
    time_limit: float,
    best_known: dict[str, float | None] | None,
) -> dict[str, float]:
    """Compute the one-row-per-config ablation metrics for a single config.

    Returns #Feasible (any seed) plus shifted-geometric-mean of T1st (shift=1),
    primal gap @time_limit (shift=0.001), primal integral (shift=1), and the
    mipfeas headline (primal integral, shift=0.001).  All reuse the same helpers
    as the headline tables so an ablation row at a horizon T is directly
    comparable to the anchors analyzed at the same T.
    """
    feas = count_feasible(results, config, instances)["any"]
    t1st: list[float] = []
    gaps: list[float] = []
    pis: list[float] = []
    for inst in instances:
        r = agg_results.get(config, {}).get(inst)
        if not r:
            continue
        if r.time_to_first_feasible is not None:
            t1st.append(min(r.time_to_first_feasible, time_limit))
        ref = best_known.get(inst) if best_known else None
        g = score_gap(r, time_limit, ref)
        gaps.append(g if g is not None else missing_gap())
        pis.append(score_integral(r, time_limit, ref))
    return {
        "feasible": float(feas),
        "sgm_t1st": shifted_geomean(t1st, 1.0),
        "sgm_gap": shifted_geomean(gaps, 0.001),
        "sgm_pi": shifted_geomean(pis, integral_shift()),
        "mipfeas_sgm": shifted_geomean(pis, 0.001),
    }


def print_killed_runs(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    configs: list[str],
) -> None:
    """Name the runs the harness had to kill, and say what survived in each.

    A killed run stays in the tables — its incumbent lines are real, and the
    headline metrics read only those — so nothing downstream distinguishes it
    from a clean solve.  That is fine for the arithmetic and bad for the reader:
    a truncated run reporting no feasible solution is a different claim from a
    completed one reporting the same, and only the first is partly an artefact
    of where the kill landed.  Printing the list keeps that visible without
    perturbing any number.
    """
    rows: list[tuple[str, int, str, int, float | None]] = []
    for config in configs:
        for seed in sorted(results.get(config, {})):
            for inst, r in sorted(results[config][seed].items()):
                if r.killed:
                    rows.append((config, seed, inst, len(r.incumbents), r.killed_after))
    if not rows:
        return

    print(f"\n## Killed runs ({len(rows)})\n")
    print(
        "The solver blew past the runner's grace window and was killed; HiGHS "
        "only checks its clock\nbetween work units, so a single long solve can "
        "run over without returning to look.  These\nlogs are truncated, not "
        "invalid: incumbents up to the kill are present and are what the\n"
        "metrics use, but no Solving report was reached.\n"
    )
    header = (
        f"{'Config':<22} {'Seed':>4} {'Instance':<32} {'Incumbents':>10} {'Killed@':>9}"
    )
    print(header)
    print("-" * len(header))
    for config, seed, inst, n_inc, after in rows:
        after_s = f"{after:.0f}s" if after is not None else "?"
        print(f"{config:<22} {seed:>4} {inst:<32} {n_inc:>10} {after_s:>9}")


def print_ablation_summary(
    results: dict[str, dict[int, dict[str, SolveResult]]],
    agg_results: dict[str, dict[str, SolveResult]],
    configs: list[str],
    time_limit: float,
    best_known: dict[str, float | None] | None,
    latex_path: str | None = None,
) -> None:
    """Print a one-row-per-config ablation table (and optionally write LaTeX).

    Unlike `print_comparison_table` (pairwise), this lists every config on its
    own row, the shape needed for the per-component ablation in the paper.
    """
    instances = get_common_instances(results, configs)
    metrics = {
        c: _config_metrics(results, agg_results, c, instances, time_limit, best_known)
        for c in configs
    }

    print(
        f"\n## Ablation summary ({len(instances)} instances, {time_limit:.0f}s horizon)\n"
    )
    header = (
        f"{'Config':<22} {'#Feas':>6} {'SGM T1st':>10} "
        f"{'SGM Gap':>10} {'SGM PI':>10} {'mipfeas SGM':>13}"
    )
    print(header)
    print("-" * len(header))
    for c in configs:
        m = metrics[c]
        print(
            f"{c:<22} {int(m['feasible']):>6} {m['sgm_t1st']:>10.4f} "
            f"{m['sgm_gap']:>10.6f} {m['sgm_pi']:>10.4f} {m['mipfeas_sgm']:>13.4f}"
        )

    if latex_path:
        with open(latex_path, "w") as f:
            f.write(latex_ablation_table(configs, metrics, len(instances), time_limit))
        print(f"\nLaTeX ablation table written to {latex_path}")


# Config names that stand for "no custom heuristic", most-preferred first.
# Used to auto-detect the reference arm of a tree. `bench/make_tuning_set.py`
# imports this to find the vanilla arm it stratifies on, and
# `bench/make_archive.py` keeps its own copy for provenance classification.
BASELINE_CONFIG_NAMES: tuple[str, ...] = (
    "vanilla",
    "off",
    "suite_off",
    "baseline",
)


def latex_ablation_table(
    configs: list[str],
    metrics: dict[str, dict[str, float]],
    n_instances: int,
    time_limit: float,
) -> str:
    """Render the ablation metrics as a booktabs LaTeX table (string).

    Config labels are emitted with underscores escaped for LaTeX.  Kept here
    (rather than in the paper repo) so the table regenerates directly from the
    committed logs, matching the cptp-paper convention.
    """

    def esc(s: str) -> str:
        return s.replace("_", r"\_")

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            rf"\caption{{Per-component ablation on {n_instances} mipfeas instances "
            rf"at a {time_limit:.0f}\,s horizon (single seed). SGM = shifted "
            r"geometric mean; PI = primal integral; mipfeas SGM is the headline "
            r"primal-integral SGM (shift $0.001$). Lower is better except \#Feas.}"
        ),
        r"\label{tbl:ablation}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Config & \#Feas & SGM T1st & SGM Gap & SGM PI & mipfeas SGM \\",
        r"\midrule",
    ]
    for c in configs:
        m = metrics[c]
        lines.append(
            f"{esc(c)} & {int(m['feasible'])} & {m['sgm_t1st']:.4f} & "
            f"{m['sgm_gap']:.6f} & {m['sgm_pi']:.4f} & {m['mipfeas_sgm']:.4f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze HiGHS benchmark results")
    parser.add_argument(
        "results_dir",
        nargs="?",
        help="Directory with config subdirectories of log files (not with --check)",
    )
    parser.add_argument(
        "--check",
        nargs="+",
        metavar="FILE",
        help=(
            "Check the results tables in FILEs (README.md between "
            f"{README_RESULTS_START} and {README_RESULTS_END}, docs/results.md "
            f"between {RESULTS_PAGE_START} and {RESULTS_PAGE_END}) against "
            f"--runs-csv, and the one between {HARD_RESULTS_START} and "
            f"{HARD_RESULTS_END} against --hard-runs-csv, and exit; with --write, "
            "rewrite them. Needs no results tree."
        ),
    )
    parser.add_argument(
        "--runs-csv",
        default="bench/headline/runs.csv",
        help="Per-run CSV (--csv's format) for --check (default: %(default)s)",
    )
    parser.add_argument(
        "--hard-runs-csv",
        default="bench/hard25/runs.csv",
        help="Per-run CSV of the hard-25 run for --check (default: %(default)s)",
    )
    parser.add_argument(
        "--tuning",
        default="bench/instances_tuning.txt",
        help="Tuning set; --check's held-out row is its complement (default: %(default)s)",
    )
    parser.add_argument(
        "--seen",
        default="bench/instances_heldout48.txt",
        help="Held-out instances used before the final run; the results page's "
        "Unseen row leaves them out (default: %(default)s)",
    )
    parser.add_argument(
        "--write", action="store_true", help="With --check: rewrite the table in place"
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["all", "vanilla"],
        help="Configs to compare (default: all vanilla). An entry of the "
        "form NAME=DIR loads that config from an explicit directory instead "
        "of results_dir/NAME (used to pull ablation anchors from "
        "bench/results/mipfeas).",
    )
    parser.add_argument(
        "--plot",
        default=None,
        help="Path to save survival plot (e.g., bench/survival.png)",
    )
    parser.add_argument(
        "--gap-threshold",
        type=float,
        default=0.01,
        help="Gap threshold for survival plot (default: 0.01 = 1%%)",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=600.0,
        help="Time limit used in the benchmark (for gap@cutoff metric)",
    )
    parser.add_argument(
        "--solu",
        default=os.path.join(os.path.dirname(__file__), "miplib2017-v36.solu"),
        help="MIPLIB .solu file with reference objectives",
    )
    parser.add_argument(
        "--formula",
        choices=FORMULAS,
        default="mipfeas",
        help=(
            "How a run is scored. 'mipfeas' (default) is the benchmark's published "
            "formula, the one the paper reports: normalised primal integral in "
            "[0, 2], no incumbent scored 2, against the benchmark's own reference "
            "objectives (--mipfeas-z). 'campaign' is the scoring the campaign's "
            "stages were run under: gap-seconds, no incumbent scored 1, against "
            "the .solu reference improved by any better observed primal."
        ),
    )
    parser.add_argument(
        "--mipfeas-z",
        default=os.path.join(
            os.path.dirname(__file__), "mipfeas_optimal_objective.csv"
        ),
        metavar="CSV",
        help="The benchmark's own reference objectives (its optimal_objective.csv).",
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help=(
            "Print only the paired per-instance statistics for every pair of "
            "configs: log-ratio of the primal integral at the formula's SGM "
            "shift, and of the final gap over the instances both arms made "
            "feasible, with the t_{n-1} interval and the median ratio. "
            "bench/headline/paired.txt is made with --paired-normal."
        ),
    )
    parser.add_argument(
        "--paired-normal",
        action="store_true",
        help=(
            "--paired with the normal interval and p-value, in the line format "
            "bench/headline/paired.txt was written in (no median ratio)."
        ),
    )
    parser.add_argument(
        "--paired-seeds",
        action="store_true",
        help=(
            "--paired, pairing per instance the shifted geometric mean of the "
            "metric over the seeds both configs ran instead of the median-seed "
            "row; names every instance where the two seed sets differ."
        ),
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help=(
            "Print mipfeas headline metrics: primal-integral SGM (shift=0.001, "
            "matching Mittelmann's published methodology) and feasibility counts. "
            "Appended after the standard paper metrics table."
        ),
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help=(
            "Print only the SGM/paper-metrics summary and mipfeas headline; "
            "skip the per-instance comparison table. Implies --baseline."
        ),
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help=(
            "Print a one-row-per-config ablation table (every config on its own "
            "row) instead of the pairwise comparison/paper-metrics tables. Use "
            "for the per-component ablation across many configs."
        ),
    )
    parser.add_argument(
        "--attribution",
        action="store_true",
        help=(
            "Print the per-config heuristic attribution: which heuristic found "
            "the first feasible incumbent and which held the best at termination "
            "(from the recorded incumbent source chars; no solves)."
        ),
    )
    parser.add_argument(
        "--latex",
        default=None,
        metavar="PATH",
        help="With --ablation, also write the ablation table as LaTeX to PATH.",
    )
    parser.add_argument(
        "--instances",
        default=None,
        metavar="FILE",
        help=(
            "Restrict every report to the instance names listed in FILE (one "
            "per line, '#' comments ignored — the format of "
            "bench/instances_mipfeas.txt). Applied to the loaded tree before "
            "aggregation, so every table covers and reports the restricted "
            "count."
        ),
    )
    parser.add_argument(
        "--exclude-instances",
        action="append",
        default=None,
        metavar="FILE",
        help=(
            "Remove the instance names listed in FILE from every report. "
            "Applied after --instances, so the held-out complement of a "
            "tuning set is '--instances instances_mipfeas.txt "
            "--exclude-instances <tuning>' with no third file to drift. "
            "Repeatable; the exclusions are the union."
        ),
    )
    parser.add_argument(
        "--oracle",
        nargs="+",
        default=None,
        metavar="CONFIG",
        help=(
            "Add a best-of-these-configs oracle row: per instance, the "
            "participant with the lowest primal integral at --time-limit, "
            "selected among exactly the seed-collapsed rows the tables show, "
            "which makes the row a true ceiling (its headline SGM is <= every "
            "participant's). The oracle never sees an individual seed, so it "
            "cannot pick a lucky one. Reported alongside the individual "
            "configs under the same headline metric, so the gap between "
            "best-single, combined and ceiling is readable in one table. It "
            "is additive: it does not move any existing row's numbers. "
            "Instances absent from any participant at any shared seed, or "
            "outside the common set the tables cover, are dropped with the "
            "count reported. Needs at least 2 participants, which must also "
            "appear in --configs since that is what gets loaded. NOTE: "
            "unrelated to the 'virtual best' reference-objective handling — "
            "see the module docstring."
        ),
    )
    parser.add_argument(
        "--csv",
        default=None,
        metavar="PATH",
        help=(
            "Also write one row per (config, seed, instance) run to PATH: "
            "feasible, t_first, primal_bound at the limit, reference, primal "
            "integral, opt_found, opt_proven, scored time, status and killed. "
            "Covers every seed of the instances the tables cover, under the "
            "formula in effect; the oracle row is not written."
        ),
    )
    parser.add_argument(
        "--oracle-name",
        default=ORACLE_DEFAULT_NAME,
        metavar="NAME",
        help=(
            f"Row label for the --oracle row (default: {ORACLE_DEFAULT_NAME}). "
            "Change it only to avoid colliding with a real config name."
        ),
    )
    args = parser.parse_args()
    set_formula(args.formula)
    if args.check:
        sys.exit(
            check_readme_results(
                args.check,
                args.runs_csv,
                args.tuning,
                args.seen,
                args.write,
                args.hard_runs_csv,
            )
        )
    if args.results_dir is None:
        parser.error("results_dir is required unless --check is given")

    # Parse NAME=DIR config overrides so ablation anchors can be loaded from a
    # different results directory than the positional results_dir.
    config_dirs: dict[str, str] = {}
    config_names: list[str] = []
    for entry in args.configs:
        if "=" in entry:
            name, path = entry.split("=", 1)
            name, path = name.strip(), path.strip()
            config_dirs[name] = path
            config_names.append(name)
        else:
            config_names.append(entry)

    results = load_results(args.results_dir, config_names, config_dirs)
    if not results:
        print("No results found", file=sys.stderr)
        sys.exit(1)
    results = cut_late_runs(results, args.time_limit)

    active_configs = [c for c in config_names if c in results]

    solu_refs: dict[str, tuple[str, float | None]] = {}
    if args.solu and os.path.exists(args.solu):
        solu_refs = parse_solu_file(args.solu)

    # Instance selection, then the reference guard, then the oracle — all on
    # the raw tree, before aggregation, so every table downstream reports the
    # set it actually covers without having to know any of this happened.
    try:
        include = read_instance_list(args.instances) if args.instances else None
        exclude = None
        if args.exclude_instances:
            exclude = []
            for path in args.exclude_instances:
                exclude.extend(read_instance_list(path))
    except OSError as exc:
        print(f"Error: cannot read instance list: {exc}", file=sys.stderr)
        sys.exit(1)

    filt: InstanceFilter | None = None
    if include is not None or exclude is not None:
        results, filt = filter_results(
            results,
            include,
            exclude,
            include_path=args.instances,
            exclude_path=", ".join(args.exclude_instances)
            if args.exclude_instances
            else None,
        )

    # An instance the solution file says has no finite objective cannot carry a
    # primal gap; folding one into a 233-instance SGM distorts the headline
    # silently.  Drop it loudly instead.  This runs before the selection block
    # is printed so that block can state the count that actually survives —
    # otherwise it announces a retained count the tables below contradict.
    unusable = contradicted_reference_instances(
        get_common_instances(results, active_configs), solu_refs
    )
    if unusable:
        results, _ = filter_results(results, exclude=unusable)

    common = get_common_instances(results, active_configs)
    print_reference_guard(unusable, args.solu)
    if filt is not None:
        print_instance_selection(
            filt, reference_dropped=unusable, final_count=len(common)
        )

    best_known = build_best_known(
        results, active_configs, common, solu_refs, args.time_limit
    )
    if formula() == "mipfeas":
        if not os.path.exists(args.mipfeas_z):
            print(
                f"Error: --formula mipfeas needs the benchmark's reference objectives, "
                f"none at {args.mipfeas_z}",
                file=sys.stderr,
            )
            sys.exit(1)
        best_known = apply_reference_formula(
            best_known, parse_mipfeas_z(args.mipfeas_z)
        )

    # The oracle is additive reporting: it gets its own row and must not move
    # any existing one.  `synthetic` carries that through to the head-to-head
    # counters, which would otherwise treat a
    # relabelled copy of a real run as a competitor to it.
    synthetic: set[str] = set()
    if args.oracle:
        if args.oracle_name in active_configs:
            print(
                f"Error: --oracle-name '{args.oracle_name}' collides with a "
                "real config in this tree; pass a different --oracle-name.",
                file=sys.stderr,
            )
            sys.exit(1)
        oracle_tree, oracle_report = build_oracle_config(
            results,
            args.oracle,
            best_known,
            args.time_limit,
            name=args.oracle_name,
            instances=common,
        )
        print_oracle_report(oracle_report)
        if oracle_report.formed:
            results[oracle_report.name] = oracle_tree
            active_configs = [*active_configs, oracle_report.name]
            synthetic.add(oracle_report.name)

    agg_results = aggregate_results(results, active_configs, args.time_limit)

    if args.csv:
        real = [c for c in active_configs if c not in synthetic]
        n = write_runs_csv(args.csv, results, real, common, args.time_limit, best_known)
        print(f"Wrote {n} runs to {args.csv}", file=sys.stderr)

    if args.paired or args.paired_seeds or args.paired_normal:
        print_paired(
            agg_results,
            active_configs,
            common,
            args.time_limit,
            best_known,
            synthetic=synthetic,
            results=results if args.paired_seeds else None,
            normal=args.paired_normal,
        )
        return

    print_killed_runs(results, active_configs)
    print_late_runs(
        results, [c for c in active_configs if c not in synthetic], args.time_limit
    )

    if args.ablation:
        # Per-component ablation: one row per config, plus optional attribution.
        print_ablation_summary(
            results,
            agg_results,
            active_configs,
            args.time_limit,
            best_known,
            latex_path=args.latex,
        )
        if args.attribution:
            print_attribution(results, agg_results, active_configs)
        if args.plot:
            generate_survival_plot(
                agg_results, active_configs, args.plot, args.gap_threshold
            )
        return

    if not args.summary:
        print_comparison_table(
            agg_results,
            active_configs,
            best_known=best_known,
            time_limit=args.time_limit,
        )
    print_paper_metrics(
        results,
        agg_results,
        active_configs,
        args.time_limit,
        best_known=best_known,
        synthetic=synthetic,
    )

    if args.attribution:
        print_attribution(results, agg_results, active_configs)

    if args.baseline or args.summary:
        print_mipfeas_summary(
            results, agg_results, active_configs, args.time_limit, best_known
        )

    if args.plot:
        generate_survival_plot(
            agg_results, active_configs, args.plot, args.gap_threshold
        )


if __name__ == "__main__":
    main()
