"""The smoke script's plan, resume test and ratio table (#238)."""

from __future__ import annotations

import math
from pathlib import Path

import cuopt_smoke
import pytest
from cuopt_smoke import (
    ARMS,
    BASELINE,
    CONFIG,
    CPU_DEFAULTS,
    TIME_LIMIT,
    Arm,
    build_parser,
    noise_seed,
    pending,
    pin_binary,
    plan,
    record_settings,
    report_rows,
    run,
    solve_command,
    t_first,
    tree_dev_log,
    tree_threads,
)
from parse_highs_log import HeuristicSample, HeurSolSample, Incumbent, SolveResult


def solved(first: float | None) -> SolveResult:
    result = SolveResult()
    if first is not None:
        result.incumbents = [Incumbent(first, 1.0, "J", 0)]
    return result


def by_arm(solves: list) -> dict[str, list]:
    arms: dict[str, list] = {}
    for solve in solves:
        arms.setdefault(solve.arm.name, []).append(solve)
    return arms


def test_only_main_runs_the_noise_seed():
    arms = by_arm(plan(["a", "b"], [0], (*ARMS[:1], Arm("x"))))
    assert [s.seed for s in arms[BASELINE]] == [0, 1, 0, 1]
    assert [s.seed for s in arms["x"]] == [0, 0]


def test_several_seeds_add_no_noise_seed():
    arms = by_arm(plan(["a"], [0, 1, 2], (*ARMS[:1], Arm("x"))))
    assert [s.seed for s in arms[BASELINE]] == [0, 1, 2]
    assert [s.seed for s in arms["x"]] == [0, 1, 2]


def test_pending_skips_a_nonempty_log_and_keeps_an_empty_one(tmp_path: Path):
    arm = Arm("x")
    done, empty, missing = plan(["done", "empty", "missing"], [0], (arm,))
    for solve, text in ((done, "log"), (empty, "")):
        path = tmp_path / "x" / CONFIG / "seed0" / f"{solve.instance}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    assert pending([done, empty, missing], tmp_path) == [empty, missing]


def test_a_solve_names_its_options_and_one_instance(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SMOKE_WRAP", "xk lock --")
    args = build_parser().parse_args(["run", "--output", str(tmp_path)])
    solve = plan(["a", "b"], [3], (Arm("x", ("key=1",)),))[1]
    command = solve_command(solve, args)
    assert command[:3] == ["xk", "lock", "--"]
    listed = Path(command[command.index("--instances") + 1]).read_text()
    assert listed == "b\n"
    assert command[command.index("--seeds") + 1] == "3"
    assert command[command.index("--output") + 1] == str(tmp_path / "x")
    # The CPU defaults first, so the arm's own options override them.
    assert command[command.index("--extra-options") :] == [
        "--extra-options",
        *CPU_DEFAULTS,
        "key=1",
    ]


def test_a_run_without_an_incumbent_scores_the_limit():
    assert t_first(solved(None), "a") == TIME_LIMIT
    assert t_first(solved(2.5), "a") == 2.5


def test_time_to_best_is_the_first_point_as_good_as_the_last():
    creeping = SolveResult()
    creeping.incumbents = [
        Incumbent(3.0, 2.0, "J", 0),
        Incumbent(8.0, 1.0, "J", 0),
        Incumbent(50.0, 1.0 - 1e-6, "J", 0),  # within the tolerance of the 8 s one
    ]
    assert cuopt_smoke.t_best(creeping, "a") == 8.0
    # An incumbent past the limit is the best one, and caps like `t_first`.
    late = SolveResult()
    late.incumbents = [
        Incumbent(3.0, 2.0, "J", 0),
        Incumbent(TIME_LIMIT + 1, 0.5, "J", 0),
    ]
    assert cuopt_smoke.t_best(late, "a") == TIME_LIMIT
    assert cuopt_smoke.t_best(solved(None), "a") == TIME_LIMIT


def test_a_late_incumbent_does_not_rank_below_none():
    assert t_first(solved(TIME_LIMIT * 2), "a") == TIME_LIMIT


def test_a_tree_keeps_the_binary_it_started_with(tmp_path: Path):
    first = tmp_path / "first"
    first.write_text("build 1")
    out = tmp_path / "out"
    pinned = pin_binary(str(first), out)
    first.write_text("build 2")
    assert Path(pinned).read_text() == "build 1"
    with pytest.raises(ValueError, match="another binary"):
        pin_binary(str(first), out)
    assert pin_binary(pinned, out) == pinned


def run_args(out: Path, tmp_path: Path, *extra: str):
    binary = tmp_path / "highs"
    binary.write_text("build")
    return build_parser().parse_args(
        ["run", "--output", str(out), "--binary", str(binary), *extra]
    )


def log_path(out: Path, instance: str) -> Path:
    return out / "x" / CONFIG / "seed0" / f"{instance}.log"


OK_LOG = "  Status            Optimal\n"


def test_a_solve_that_left_no_log_fails_the_run(tmp_path: Path, monkeypatch):
    # run_benchmark exits 0 after a failed solve, so the exit code cannot tell.
    calls: list[str] = []

    def solve(command) -> int:
        calls.append(command[-1])
        return 0

    monkeypatch.setattr(cuopt_smoke.subprocess, "call", solve)
    out = tmp_path / "out"
    args = run_args(out, tmp_path)
    todo = plan(["a", "b"], [0], (Arm("x"),))
    assert run(todo, args) == 4
    # It stops there, and the failed solve stays recorded.
    assert len(calls) == 1
    assert cuopt_smoke.unfinished(out) == ["x--a--s0"]
    # A resume refuses.
    assert run(todo, args) == 4
    assert len(calls) == 1

    # Past it, the failed solve is not retried and stays failed.
    def solve_b(command) -> int:
        log = log_path(out, "b")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(OK_LOG)
        calls.append(command[-1])
        return 0

    monkeypatch.setattr(cuopt_smoke.subprocess, "call", solve_b)
    assert run(todo, run_args(out, tmp_path, "--past-failed")) == 0
    assert len(calls) == 2
    assert cuopt_smoke.unfinished(out) == ["x--a--s0"]


@pytest.mark.parametrize(
    "text",
    ["", "no report\n", OK_LOG + "TIMEOUT: process killed after 210s\n"],
    ids=["empty", "no-report", "killed"],
)
def test_a_solve_without_a_clean_log_stays_unfinished(
    tmp_path: Path, monkeypatch, text: str
):
    out = tmp_path / "out"

    def solve(_command) -> int:
        log_path(out, "a").parent.mkdir(parents=True)
        log_path(out, "a").write_text(text)
        return 0

    monkeypatch.setattr(cuopt_smoke.subprocess, "call", solve)
    args = run_args(out, tmp_path)
    assert run(plan(["a"], [0], (Arm("x"),)), args) == 4
    assert cuopt_smoke.unfinished(out) == ["x--a--s0"]


@pytest.mark.parametrize("code", [0, 1])
def test_a_clean_log_clears_the_marker_and_an_error_keeps_it(
    tmp_path: Path, monkeypatch, code: int
):
    out = tmp_path / "out"

    def solve(_command) -> int:
        log_path(out, "a").parent.mkdir(parents=True)
        log_path(out, "a").write_text(OK_LOG)
        return code

    monkeypatch.setattr(cuopt_smoke.subprocess, "call", solve)
    args = run_args(out, tmp_path)
    assert run(plan(["a"], [0], (Arm("x"),)), args) == code
    assert cuopt_smoke.unfinished(out) == (["x--a--s0"] if code else [])


N = 8
INSTANCES = [f"i{k}" for k in range(N)]


def optimal_at(value: float) -> SolveResult:
    r = solved(value)
    r.status, r.solve_time = "Optimal", 1.0
    return r


def wave(mean: float, spread: float) -> list[float]:
    """Factors of log mean `mean` and alternating log deviation `spread`."""
    return [math.exp(mean + spread * (-1) ** k) for k in range(N)]


def flat(factor: float) -> list[float]:
    return [factor] * N


def verdict_tree(f0: list[float], f1: list[float]):
    """Main at 4.0 and at 4.0 e^(0.2 +- 0.1): an off-centre floor whose centred
    bar is e^(+-0.0894); arm x at each seed's main times the seed's factors.
    """
    floor = wave(0.2, 0.1)
    main = {
        0: {i: optimal_at(4.0) for i in INSTANCES},
        1: {i: optimal_at(4.0 * f) for i, f in zip(INSTANCES, floor)},
    }
    x = {
        s: {
            i: optimal_at(main[s][i].incumbents[0].time * f)
            for i, f in zip(INSTANCES, factors)
        }
        for s, factors in ((0, f0), (1, f1))
    }
    return {BASELINE: main, "x": x}


def first_time(r: SolveResult, _instance: str) -> float:
    return r.incumbents[0].time if r.incumbents else TIME_LIMIT


def verdicts(results, failed=(), refs=None) -> list[str]:
    return cuopt_smoke.verdict_lines(
        results, [0, 1], INSTANCES, first_time, refs or {}, list(failed)
    )


@pytest.fixture
def no_shift(monkeypatch):
    monkeypatch.setattr(cuopt_smoke, "integral_shift", lambda: 0.0)


def test_the_bar_is_the_floor_interval_centred(no_shift):
    lines = verdicts(verdict_tree(flat(0.5), flat(0.5)))
    # Not the interval as it lies, [1.117, 1.336], nor its full width.
    assert lines[0].startswith("bar 0.915 to 1.093 ")
    assert lines[1] == "main: fatal: none"


@pytest.mark.parametrize(
    ("f0", "f1", "word"),
    [
        (flat(0.5), flat(0.5), "better"),
        (flat(2.0), flat(2.0), "worse"),
        # The ratio is inside the bar, the interval is not.
        (flat(0.95), flat(0.95), "within noise"),
        (flat(1.05), flat(1.05), "within noise"),
        # One seed on the other side.
        (flat(0.5), flat(1.05), "within noise"),
        (flat(2.0), flat(0.95), "within noise"),
        # The interval crosses 1.
        (wave(-0.3, 0.9), wave(-0.3, 0.9), "within noise"),
        (wave(0.3, 0.9), wave(0.3, 0.9), "within noise"),
    ],
)
def test_the_verdict_word_needs_every_condition(no_shift, f0, f1, word):
    line = verdicts(verdict_tree(f0, f1))[2]
    assert line.startswith(f"x: {word};")


def set_status(tree, arm: str, seed: int, names: list[str], status: str) -> None:
    for name in names:
        tree[arm][seed][name].status = status


@pytest.mark.parametrize(
    ("edits", "gate"),
    [
        # (arm, seed, instances) that end at the limit instead of optimal.
        ([("x", 0, ["i0", "i1"])], "optimal 14 vs 16 ok;"),
        ([("x", 0, ["i0", "i1", "i2"])], "optimal 13 vs 16 FAILED;"),
        ([("x", 0, ["i0"]), ("x", 1, ["i0"])], "optimal 14 vs 16 FAILED (lost i0);"),
        # Base optimal at one seed only: lost nowhere.
        (
            [("main", 1, ["i0"]), ("x", 0, ["i0"]), ("x", 1, ["i0"])],
            "optimal 14 vs 15 ok;",
        ),
    ],
)
def test_the_proof_gate(no_shift, edits, gate):
    tree = verdict_tree(flat(0.5), flat(0.5))
    for arm, seed, names in edits:
        set_status(tree, arm, seed, names, "Time limit reached")
    assert gate in verdicts(tree)[2]


@pytest.mark.parametrize(
    ("edits", "gate"),
    [
        ([("x", 0, ["i0"])], "feasible 15 vs 16 ok;"),
        ([("x", 0, ["i0", "i1"])], "feasible 14 vs 16 FAILED;"),
        # Nothing over the slack, but i0 lost and i1 gained.
        (
            [
                ("x", 0, ["i0"]),
                ("x", 1, ["i0"]),
                ("main", 0, ["i1"]),
                ("main", 1, ["i1"]),
            ],
            "feasible 14 vs 14 FAILED (lost i0);",
        ),
    ],
)
def test_the_feasible_gate(no_shift, edits, gate):
    tree = verdict_tree(flat(0.5), flat(0.5))
    for arm, seed, names in edits:
        for name in names:
            tree[arm][seed][name].incumbents = []
    assert gate in verdicts(tree)[2]


def test_a_fatal_event_shows_on_its_arms_line_only(no_shift):
    tree = verdict_tree(flat(0.5), flat(0.5))
    tree["y"] = verdict_tree(flat(0.5), flat(0.5))["x"]
    lines = verdicts(tree, failed=["x--i3--s1"])
    assert lines[2].endswith("fatal: unfinished x--i3--s1")
    assert lines[3].startswith("y: ") and lines[3].endswith("fatal: none")


def test_an_arm_that_cannot_be_compared_still_shows_its_fatal_events(no_shift):
    tree = verdict_tree(flat(0.5), flat(0.5))
    tree["x"] = {0: {}, 1: {}}
    line = verdicts(tree, failed=["x--i0--s0"])[2]
    assert line.startswith("x: not compared; fatal: unfinished x--i0--s0;")


def outcome(objective: float, status: str, dual: float = 0.0) -> SolveResult:
    r = SolveResult()
    r.status, r.solve_time = status, TIME_LIMIT
    r.incumbents = [Incumbent(1.0, objective, "J", 0, dual)]
    return r


def test_the_fatal_events_are_named_and_sense_aware():
    killed = outcome(1.0, "Killed")
    killed.killed = True
    last_is_worse = outcome(8.9, "Optimal", dual=1.0)
    last_is_worse.incumbents.append(Incumbent(2.0, 9.0, "J", 0, 1.0))
    runs = {
        "gone": killed,
        "inf": outcome(1.0, "Infeasible"),
        "none": outcome(1.0, ""),
        # A minimisation below its reference, then a maximisation above its own.
        "min": last_is_worse,
        "max": outcome(11.2, "Optimal", dual=20.0),
        # Differences inside the tolerance, then outside it at a large reference.
        "edge": outcome(9.9999, "Optimal", dual=1.0),
        "big": outcome(1e6 - 50.0, "Optimal", dual=1.0),
        "bigger": outcome(1e6 - 500.0, "Optimal", dual=1.0),
    }
    results = {"x": {0: dict(runs)}}
    refs = {"min": 9.0, "max": 11.0, "edge": 10.0, "big": 1e6, "bigger": 1e6}
    events = cuopt_smoke.fatal_events(
        results,
        "x",
        [0],
        [*runs, "absent"],
        refs,
        ["x--gone--s0", "xy--a--s0"],
    )
    assert events == [
        "unfinished x--gone--s0",
        "killed gone s0",
        "status Infeasible inf s0",
        "no solving report none s0",
        "beyond the reference by 0.1 min s0",
        "beyond the reference by 0.2 max s0",
        "beyond the reference by 500 bigger s0",
        "missing log absent s0",
    ]


def test_the_table_pairs_arms_on_their_seed_and_the_floor_on_the_noise_seed():
    instances = ["a", "b", "c"]
    results = {
        BASELINE: {
            0: {name: solved(3.0) for name in instances},
            noise_seed([0]): {name: solved(1.0) for name in instances},
        },
        "x": {0: {"a": solved(7.0), "b": solved(7.0), "c": solved(None)}},
    }

    def integral(r: SolveResult, _instance: str) -> float:
        return r.incumbents[0].time if r.incumbents else 2.0

    rows, notes = report_rows(results, [0], instances, integral)

    assert not notes
    assert len(rows) == 2
    floor, arm = rows
    assert floor.startswith("| noise floor (main seed 1 vs 0) | 3 | ")
    assert "3 vs 3" in floor
    # T1st: (1 + 1) / (3 + 1) on all three instances of the floor.
    assert " 0.500 | 0.500 | " in floor
    # The arm is against seed 0 only; c has no incumbent, so 2 runs of 3 found one.
    assert arm.startswith("| x | 3 | ")
    assert "2 vs 3" in arm


def score_by_first_incumbent(r: SolveResult, _instance: str) -> float:
    return r.incumbents[0].time


def test_several_seeds_floor_every_pair_of_mains_seeds():
    instances = ["a", "b"]
    results = {
        BASELINE: {
            seed: {name: solved(float(seed + 1)) for name in instances}
            for seed in (0, 1, 2)
        },
    }
    rows, notes = report_rows(results, [0, 1, 2], instances, score_by_first_incumbent)
    assert not notes
    assert [row.split(" | ")[0] for row in rows] == [
        "| noise floor (main seed 1 vs 0)",
        "| noise floor (main seed 2 vs 0)",
        "| noise floor (main seed 2 vs 1)",
    ]


def test_the_spread_is_per_seed_and_a_short_seed_says_so(monkeypatch):
    monkeypatch.setattr(cuopt_smoke, "integral_shift", lambda: 0.0)
    instances = ["a", "b"]
    main = {name: solved(2.0) for name in instances}
    results = {
        BASELINE: {0: main, 1: main, 2: main},
        "x": {
            0: {name: solved(1.0) for name in instances},
            1: {name: solved(3.0) for name in instances},
            2: {"a": solved(1.0)},
        },
    }
    lines = cuopt_smoke.seed_spread(
        results, [0, 1, 2], instances, score_by_first_incumbent
    )
    assert lines == ["x: seed 0 0.500, seed 1 1.500, seed 2 n/a (range 1.000)"]


def test_lp_persona_reads_against_fpr_lp(monkeypatch):
    monkeypatch.setattr(cuopt_smoke, "integral_shift", lambda: 0.0)
    instances = ["a", "b"]

    def at(t: float) -> dict:
        return {0: {name: solved(t) for name in instances}}

    results = {BASELINE: at(8.0), "fpr_lp": at(4.0), "lp_persona": at(2.0)}
    rows, _notes = report_rows(results, [0], instances, score_by_first_incumbent)
    labels = [row.split(" | ")[0] for row in rows]
    assert "| fpr_lp" in labels
    assert "| lp_persona vs fpr_lp" in labels
    lines = cuopt_smoke.seed_spread(results, [0], instances, score_by_first_incumbent)
    assert "fpr_lp: seed 0 0.500" in lines
    assert "lp_persona vs fpr_lp: seed 0 0.500" in lines
    # Without its base's runs the arm has no row.
    del results["fpr_lp"]
    rows, notes = report_rows(results, [0], instances, score_by_first_incumbent)
    assert not any("lp_persona" in row for row in rows)
    assert "lp_persona: no row, its base fpr_lp has no runs" in notes


def test_feasible_runs_count_only_the_list():
    runs = {"a": solved(1.0), "off-list": solved(1.0)}
    results = {BASELINE: {0: runs}, "x": {0: runs}}
    assert cuopt_smoke.feasible_counts(results, "x", BASELINE, ["a"]) == (1, 1)


def test_a_failed_seed_is_named_and_mains_noise_seed_is_not():
    instances = ["a", "b"]
    runs = {name: solved(1.0) for name in instances}
    results = {BASELINE: {0: runs, 1: runs, 2: runs}, "x": {0: runs, 1: runs}}
    _rows, notes = report_rows(results, [0, 1, 2], instances, score_by_first_incumbent)
    assert notes == ["x: fewer paired seeds on a, b"]

    results = {BASELINE: {0: runs, 1: runs}, "x": {0: runs}}
    _rows, notes = report_rows(results, [0], instances, score_by_first_incumbent)
    assert not notes


def test_a_lone_ratio_has_no_range_and_a_short_seed_shows_n(monkeypatch):
    monkeypatch.setattr(cuopt_smoke, "integral_shift", lambda: 0.0)
    instances = ["a", "b", "c"]
    main = {name: solved(2.0) for name in instances}
    results = {
        BASELINE: {0: main, 1: main},
        "x": {0: {"a": solved(1.0), "b": solved(1.0)}, 1: {"a": solved(1.0)}},
    }
    lines = cuopt_smoke.seed_spread(
        results, [0, 1], instances, score_by_first_incumbent
    )
    assert lines == ["x: seed 0 0.500 (n=2), seed 1 n/a"]


def test_a_pairing_too_small_to_compare_says_so():
    results = {BASELINE: {0: {"a": solved(1.0)}}, "x": {0: {"a": solved(1.0)}}}
    rows, _notes = report_rows(results, [0], ["a"], lambda r, i: 1.0)
    assert rows == [
        (
            "| x | 1 | n/a | n/a | n/a | n/a | 1 vs 1 | n/a | n/a | n/a | n/a "
            "| n/a | n/a | n/a | n/a |"
        )
    ]


def test_a_run_without_a_pair_is_named():
    results = {
        BASELINE: {0: {"a": solved(1.0), "b": solved(1.0)}},
        "ruin": {0: {"a": solved(1.0)}},
    }
    _rows, notes = report_rows(results, [0], ["a", "b"], lambda r, i: 1.0)
    assert notes == ["ruin: no paired run on b"]


def lane_find(lane: int, dispatch: int = 1, wall_ms: float = 1.0) -> HeurSolSample:
    return HeurSolSample("fj", dispatch, 0, 0, wall_ms, 1.0, True, lane=lane)


def test_the_lane_table_counts_runs_finds_and_first_finds_per_lane():
    # Lane 3 finds first in the dispatch, though logged after lane 6.
    early = solved(1.0)
    early.heursol_samples = [
        lane_find(6, wall_ms=2.0),
        lane_find(3, wall_ms=1.0),
        lane_find(3, wall_ms=3.0),
        HeurSolSample("fj", 1, 0, 0, 0.5, 1.0, False, lane=9),  # rejected
        HeurSolSample("fpr", 1, 0, 0, 0.1, 1.0, True),
    ]
    early.thread_count = 16
    later = solved(1.0)
    later.thread_count = 8
    later.heursol_samples = [lane_find(6, dispatch=2), lane_find(3, dispatch=3)]
    results = {
        BASELINE: {0: {"a": early, "b": later, "c": solved(1.0), "off": early}},
        "ruin": {0: {"a": early}},  # main's alone is counted
    }
    assert cuopt_smoke.fj_lane_rows(results, [0], ["a", "b", "c"]) == [
        "main: 3 runs, 2 with FJ finds; thread count 8-16 (1 runs without one)",
        "",
        "| lane | runs with finds | accepted finds | first FJ find |",
        "|---|---|---|---|",
        "| 3 | 2 | 3 | 1 |",
        "| 6 | 2 | 2 | 1 |",
    ]
    # Main without a run at the seed prints no empty table.
    assert cuopt_smoke.fj_lane_rows(results, [1], ["a", "b", "c"]) == []


def test_the_no_lanes_arm_turns_the_table_and_exchange_off():
    no_lanes = next(arm for arm in ARMS if arm.name == "no_lanes")
    assert no_lanes.base == BASELINE and not no_lanes.gpu
    assert set(no_lanes.options) == {
        "mip_heuristic_fj_personas=false",
        "mip_heuristic_fj_exchange=false",
    }


def test_a_gpu_arm_without_dev_logs_warns(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(cuopt_smoke.subprocess, "call", lambda _command: 0)
    binary = tmp_path / "highs"
    binary.write_text("build")
    args = build_parser().parse_args(
        ["run", "--output", str(tmp_path / "out"), "--binary", str(binary)]
    )
    gpu = next(arm for arm in ARMS if arm.name == "long_lived_gpu")
    main, no_lanes = (a for a in ARMS if a.name in (BASELINE, "no_lanes"))
    run(plan(["a"], [0], (Arm("x"), gpu)), args)
    assert "Warning: long_lived_gpu run without --dev-log" in capsys.readouterr().err
    # Main's lane table is no reason to warn: every tree has it.
    run(plan(["a"], [0], (main, no_lanes)), args)
    args.output = tmp_path / "dev-log"  # a tree pinned with dev logs
    run(plan(["a"], [0], (gpu,)), args, dev_log=True)
    assert "Warning" not in capsys.readouterr().err


def test_a_tree_keeps_its_log_level(tmp_path: Path):
    assert tree_dev_log(tmp_path, True) is True
    record_settings(tmp_path, True, None)
    record_settings(tmp_path, False, None)  # the first record stands
    assert tree_dev_log(tmp_path, None) is True
    with pytest.raises(ValueError, match="dev_log=True"):
        tree_dev_log(tmp_path, False)


def test_a_tree_from_before_the_record_ran_without_dev_logs(tmp_path: Path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "highs").write_text("build")
    assert tree_dev_log(tmp_path, None) is False
    with pytest.raises(ValueError, match="dev_log=False"):
        tree_dev_log(tmp_path, True)


@pytest.mark.parametrize("text", ["{}", "[]", "null", '"x"', "{"])
def test_a_bad_record_is_an_error_not_a_crash(tmp_path: Path, text: str):
    (tmp_path / "settings.json").write_text(text)
    with pytest.raises(ValueError):
        tree_dev_log(tmp_path, None)


def test_the_gpu_arms_run_only_when_named():
    default = build_parser().parse_args(["run"]).arms
    assert "long_lived" in default
    for gpu in ("scylla", "scylla_cuopt", "long_lived_gpu"):
        assert gpu not in default


def test_the_scylla_arms_pair_as_issue_292_asks():
    arms = {arm.name: arm for arm in ARMS}
    assert arms["scylla"].bases() == (BASELINE,)
    assert arms["scylla_cuopt"].bases() == ("scylla", BASELINE)
    assert set(arms["scylla"].options) < set(arms["scylla_cuopt"].options)
    assert any(
        o.startswith("mip_heuristic_scylla_effort=") for o in arms["scylla"].options
    )


def test_scylla_cuopt_reads_against_scylla_and_main(monkeypatch):
    monkeypatch.setattr(cuopt_smoke, "integral_shift", lambda: 0.0)
    instances = ["a", "b"]

    def at(t: float) -> dict:
        return {0: {name: solved(t) for name in instances}}

    results = {BASELINE: at(8.0), "scylla": at(4.0), "scylla_cuopt": at(2.0)}
    rows, notes = report_rows(results, [0], instances, score_by_first_incumbent)
    labels = [row.split(" | ")[0] for row in rows]
    assert labels[-3:] == ["| scylla", "| scylla_cuopt vs scylla", "| scylla_cuopt"]
    lines = cuopt_smoke.seed_spread(results, [0], instances, score_by_first_incumbent)
    assert "scylla_cuopt vs scylla: seed 0 0.500" in lines
    assert "scylla_cuopt: seed 0 0.250" in lines
    # Without Mexi's pump the variant still reads against main.
    del results["scylla"]
    rows, notes = report_rows(results, [0], instances, score_by_first_incumbent)
    assert [row.split(" | ")[0] for row in rows][-1] == "| scylla_cuopt"
    assert "scylla_cuopt: no row, its base scylla has no runs" in notes


def slot(
    name: str, reason: str, join_ms: float, gpu_steps: int | None = None
) -> HeuristicSample:
    return HeuristicSample(
        name,
        "longlived",
        0.0,
        1.0,
        1,
        1.0,
        1.0,
        True,
        stopped_by=reason,
        join_ms=join_ms,
        gpu_steps=gpu_steps,
    )


def test_the_long_lived_arms_pair_as_issue_341_asks():
    arms = {arm.name: arm for arm in ARMS}
    assert arms["long_lived"].bases() == (BASELINE,) and not arms["long_lived"].gpu
    assert arms["long_lived_gpu"].bases() == ("long_lived", BASELINE)
    assert arms["long_lived_gpu"].gpu
    assert set(arms["long_lived"].options) < set(arms["long_lived_gpu"].options)
    # The count of slots is the arm's, since the option's default starts none.
    assert "mip_heuristic_long_lived_threads=2" in arms["long_lived"].options


def test_long_lived_rows_count_the_modes_own_lines(monkeypatch):
    run_a = solved(1.0)
    run_a.solve_time, run_a.nodes = TIME_LIMIT, 110
    chain = HeuristicSample("fj", "presolve", 0.0, 1.0, 1, 1.0, 1.0, True)
    run_a.heuristic_samples = [
        chain,
        slot("fj", "restart", 2.0),
        slot("local_mip", "end", 8.0),
        slot("fj", "deadline", 4.0, gpu_steps=500),
        slot("fj", "done", 0.0),  # it ended by itself, with no join
    ]
    run_a.heuristic_samples[3].gpu_context = "pending"

    def find(name: str, index: int | None, accepted: bool = True) -> HeurSolSample:
        return HeurSolSample(name, 1, 0, 0, 1.0, 1.0, accepted, heur_index=index)

    run_a.heursol_samples = [
        find("fj", 0),  # the chain's
        find("fj", 1),
        find("local_mip", 2),
        find("local_mip", 2, accepted=False),
        find("fj", 3),  # the GPU race's
        find("fj", None),  # its line never came
    ]
    base = solved(1.0)
    base.solve_time, base.nodes = TIME_LIMIT, 50
    short = solved(1.0)  # a solve that ended early has no node count to compare
    short.solve_time, short.nodes, short.status = 1.0, 9999, "Optimal"
    monkeypatch.setattr(cuopt_smoke, "NODES_SHIFT", 0.0)
    results = {
        BASELINE: {0: {"a": base, "b": base, "c": short}},
        "long_lived": {0: {"a": run_a, "b": run_a, "c": short}},
        "ruin": {0: {"a": run_a}},  # not a long-lived arm
    }
    rows = cuopt_smoke.long_lived_rows(results, [0], ["a", "b", "c"])
    assert len(rows) == 1
    row = rows[0]
    assert row.startswith(
        "long_lived: 3 runs, 0 killed; long-lived finds "
        "(pool accepts, not incumbents) fj 2, gpu 2, "
    )
    assert "local_mip 2; " in row
    assert "2 slots ended by themselves (0 GPU)" in row
    assert "GPU steps 1000, 2 GPU slots without a context" in row
    assert "restart n=2 median 2.0 max 2.0 ms" in row
    assert "end n=2 median 8.0 max 8.0 ms" in row
    # A slot still running at the time limit is stopped by it, not by the end.
    assert "deadline n=2 median 4.0 max 4.0 ms" in row
    assert "B&B nodes vs main 2.200 (n=2)" in row
    assert "incumbents by source J 3 (main: J 3)" in row


def test_a_core_count_is_positive():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["size", "--cores", "0"])


def test_a_run_that_fails_to_pin_its_binary_records_nothing(tmp_path: Path):
    args = build_parser().parse_args(
        ["run", "--output", str(tmp_path), "--binary", str(tmp_path / "missing")]
    )
    with pytest.raises(OSError):
        run(plan(["a"], [0], (Arm("x"),)), args, dev_log=True)
    assert not (tmp_path / "settings.json").exists()


def test_a_dev_log_tree_passes_the_flag_on(tmp_path: Path):
    args = build_parser().parse_args(["run", "--output", str(tmp_path)])
    solve = plan(["a"], [0], (Arm("x"),))[0]
    assert "--dev-log" in solve_command(solve, args, dev_log=True)
    assert "--dev-log" not in solve_command(solve, args)


def test_a_thread_count_is_passed_on_only_when_given(tmp_path: Path):
    solve = plan(["a"], [0], (Arm("x", ("key=1",)),))[0]
    args = build_parser().parse_args(["run", "--output", str(tmp_path)])
    assert "--threads" not in solve_command(solve, args)
    args = build_parser().parse_args(
        ["run", "--output", str(tmp_path), "--threads", "6"]
    )
    command = solve_command(solve, args)
    assert command[command.index("--threads") + 1] == "6"
    assert command[-1] == "key=1"


def test_a_tree_keeps_its_thread_count(tmp_path: Path):
    assert tree_threads(tmp_path, 6) == 6
    record_settings(tmp_path, False, 6)
    record_settings(tmp_path, False, 8)  # the first record stands
    assert tree_threads(tmp_path, None) == 6
    assert tree_threads(tmp_path, 6) == 6
    with pytest.raises(ValueError, match="threads=6"):
        tree_threads(tmp_path, 8)


def test_a_tree_without_a_count_ran_at_highs_own(tmp_path: Path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "highs").write_text("build")
    assert tree_threads(tmp_path, None) is None
    with pytest.raises(ValueError, match="threads=None"):
        tree_threads(tmp_path, 6)
    (tmp_path / "settings.json").write_text('{"dev_log": true}')
    assert tree_threads(tmp_path, None) is None
    with pytest.raises(ValueError, match="threads=None"):
        tree_threads(tmp_path, 6)


@pytest.mark.parametrize("text", ["[]", '{"threads": 0}', '{"threads": true}', "{"])
def test_a_bad_thread_record_is_an_error(tmp_path: Path, text: str):
    (tmp_path / "settings.json").write_text(text)
    with pytest.raises(ValueError):
        tree_threads(tmp_path, None)


def test_a_run_records_its_thread_count(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(cuopt_smoke.subprocess, "call", lambda _command: 0)
    binary = tmp_path / "highs"
    binary.write_text("build")
    out = tmp_path / "out"
    args = build_parser().parse_args(
        ["run", "--output", str(out), "--binary", str(binary), "--threads", "6"]
    )
    run(plan(["a"], [0], (Arm("x"),)), args)
    assert tree_threads(out, None) == 6
    assert tree_dev_log(out, None) is False


def test_a_resume_without_the_flag_keeps_the_trees_count(tmp_path: Path, monkeypatch):
    calls: list[list[str]] = []

    def call(command: list[str]) -> int:
        calls.append(command)
        return 0

    monkeypatch.setattr(cuopt_smoke.subprocess, "call", call)
    binary = tmp_path / "highs"
    binary.write_text("build")
    instances = tmp_path / "list.txt"
    instances.write_text("a\n")
    out = tmp_path / "out"
    base = ["cuopt_smoke.py", "run", "--output", str(out), "--binary", str(binary)]
    base += ["--instances", str(instances), "--arms", BASELINE]
    monkeypatch.setattr("sys.argv", [*base, "--threads", "6"])
    cuopt_smoke.main()  # no log is written, so the solve stops as failed
    (out / "unfinished").rename(tmp_path / "cleared")
    monkeypatch.setattr("sys.argv", base)
    cuopt_smoke.main()
    assert len(calls) == 2
    assert calls[1][calls[1].index("--threads") + 1] == "6"
    monkeypatch.setattr("sys.argv", [*base, "--threads", "8"])
    assert cuopt_smoke.main() == 2
    assert len(calls) == 2
    report = ["cuopt_smoke.py", "report", "--output", str(out)]
    monkeypatch.setattr("sys.argv", [*report, "--threads", "8"])
    assert cuopt_smoke.main() == 2
    # The matching count and no flag pass the check: 1 is "no main runs".
    for flags in (["--threads", "6"], []):
        monkeypatch.setattr("sys.argv", [*report, *flags])
        assert cuopt_smoke.main() == 1
    (out / "settings.json").write_text('{"dev_log": false, "threads": false}')
    monkeypatch.setattr("sys.argv", report)
    assert cuopt_smoke.main() == 2
    (out / "settings.json").unlink()
    (out / "settings.json").mkdir()  # unreadable: an error, not a traceback
    assert cuopt_smoke.main() == 2
