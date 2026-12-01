# Options

The HiGHS options the patch adds or reads, the patience gates, the wall-clock deadline and the log lines; then every tunable `constexpr` in the code.

## HiGHS options added or touched by the patch

- `mip_heuristic_effort` — **vanilla semantics, vanilla default (0.05)**. This is upstream's B&B heuristic knob: `moreHeuristicsAllowed()` admits B&B-dive heuristics while `heuristic_lp_iterations < total_lp_iterations * mip_heuristic_effort` (plus an initial 10000-iteration offset). It gates RENS/RINS *and* `fpr_lp`: `fpr_lp::run` sizes each call to the remaining LP-iteration headroom of that envelope (converted at `nnz` effort-units per LP iteration, capped at `heuristic_effort_budget(nnz, mip_heuristic_effort)`) and charges all consumed work — reference-LP solves plus worker effort — back to `heuristic_lp_iterations`/`total_lp_iterations`, so fpr_lp competes with RENS/RINS for the same budget instead of drawing unaccounted work. **A patched binary at default options matches vanilla's B&B heuristic budget exactly.**
- `mip_heuristic_fj_effort` / `mip_heuristic_fpr_effort` / `mip_heuristic_local_mip_effort` / `mip_heuristic_scylla_effort` / `mip_heuristic_ruin_effort` / `mip_heuristic_recombine_effort` — one effort budget multiplier per **presolve** heuristic, each a double in `[0.0, 1e6]`; budget = `value * (nnz<<10)` — a multiple of vanilla HiGHS's own hardcoded single-thread FJ limit, so `effort = 1.0` means exactly one vanilla FJ budget and the patience option beside it is in the same unit. The ceiling of `1e6` exists so a calibration probe can hand a heuristic a budget that *cannot bind*, leaving the wall clock as the single stopping rule. Budget is derived in `run_sequential` from the model's `nnz`. They are **independent**: raising one heuristic's budget does not lower the others'.
  - **FJ's option sizes one worker's allowance**; the others size a whole dispatch, which `make_budget` divides by N. The `budget_is_per_worker` flag in `kChain` is the only place that distinction lives (spelled out because `per_worker` in that translation unit already means `HeuristicBudget::per_worker`, a size_t budget rather than a flag).
  - Defaults are **searched and held-out validated** — `B'-mix-cheapest`, `bench/ablation_search/`: fj `0.3317`, fpr `3.161`, local_mip `3.2865`, **scylla `0.0` — disabled**, because it produced zero accepted incumbents in ~380 runs while dispatching on every solve. The per-heuristic measurement in `bench/ablation_effort/` (fj `0.5665`, fpr `12.2559`, local_mip `13.9607`, scylla `3.068`) is the *search centre* those domains were built around, not a shipped vector: each is the median budget that reached a dispatch's last incumbent improvement over the 233-instance mipfeas list at 16 workers, taken over the dispatches that *finished* improving (a barren dispatch has no knee; a still-improving one is right-censored). `tests/test_smoke.cpp` pins the shipped defaults, because they live in `apply_patch.cmake` where nothing else checks them. Read the cross-build caveat under Patience before comparing any of them with a number measured on a different build.
  - Note: LocalMIP's reported effort folds in the cold-start construction sweep (Phase B greedy sweep from `local_mip_construction.cpp`, charged in coefficient-access units to match `WorkerCtx::effort`) on dispatches where pool and incumbent are both empty; the cheap Phase A column-write loop is excluded from the normal-path total for unit consistency, but a small `ncol` charge is still reported on the degenerate `nrow==0 || max_effort==0` early exit.
- `mip_heuristic_fpr_lp_effort` — the dive-time `fpr_lp`'s budget, a double in `[0.0, 1e6]`, default **`0.0`** — i.e. **`fpr_lp` ships off**. **Not in the unit of the six above**, and not a multiple of `nnz << 10`: `fpr_lp` draws from upstream's RENS/RINS LP-iteration envelope and charges back what it spends, so its budget is zero-sum against those two rather than an independent allowance, and the option is its **share of that envelope** (`fpr_lp::dive_budget`). `1.0` takes the whole slice. **The `0` is measured** (Ablation C, `bench/ablation_fprlp/`): `fpr_lp` is capable — alone with RENS/RINS off it fires on 79% of a 49-instance set and yields accepted incumbents on 20% — but in the shipped chain it produced **zero** accepted incumbents across 49 paired runs at the campaign limit, with nothing separating on the metric in either direction (0.955, CI [0.87, 1.05]). It is dominated by the two heuristics it draws the envelope from. No share fixes that shape, so Ablation C records a decision not to sweep; the lever is a gate, not a budget. `0` disables the heuristic from a return above every counter read. Under the default `parallel=choose` it runs only during B&B's single-worker ramp-up, since it skips while `parallelLockActive()`; `fpr_lp` experiments pin `parallel=off` (#269). One consequence for the harness: a config naming `fpr_lp` leaves it unzeroed but does not raise it off its shipped `0`, so such an arm additionally needs `--extra-options mip_heuristic_fpr_lp_effort=1.0`.
**Heuristic selection is the effort options, and nothing else.** There is no separate selector: `mip_heuristic_<name>_effort` at or below zero means that heuristic does not run, so every subset is expressible as the zero-pattern of those doubles — the form the tuning search uses. A zero budget declines every piece of work a heuristic does, down to `ProblemView`-sized setup.
  - **`heuristics::entry_enabled` in `src/mode_dispatch.cpp` is the single place an option becomes a decision.** `run_sequential` filters `kChain` through it, and returns before `make_problem` — the shared CSC transpose, the most expensive setup in that function — when it selects nothing. A skipped heuristic emits **no `[Sequential]` / `[Heur]` line at all**, which is what "skipped" has always meant here, so at the shipped defaults a solve's presolve trace is three lines (FJ, FPR, LocalMIP), not six. `fpr_lp` reads its own option in `fpr_lp::run`, because it is not a chain entry.
  - **`heuristics::any_enabled` (`src/mode_dispatch.h`) is the one export**, for the patched `printSolutionSourceKey`: it drops the group advertising our seven solution sources when none of them can appear, keeping the printed legend byte-identical to an unpatched binary's. That header is inserted into HiGHS's own `HighsMipSolver.cpp` and `HighsMipSolverData.cpp`, both compiled at `CMAKE_CXX_STANDARD 11`, so it declares nothing a C++11 compiler cannot parse — same constraint as `fpr_lp.h`. `heuristics::kFprLpName` lives there too, as the single spelling of `fpr_lp`'s `[Heur] name=` tag; the presolve names come from `kChain`'s own `name` field, so a name cannot drift from the trace it produces.
  - **Two gates, not one, and they are not redundant.** `entry_enabled` skips the chain entry at effort <= 0. `HeuristicBudget::disabled()` still guards what that cannot see: an effort small enough that `heuristic_effort_budget` floors the derived budget to zero while the option is above zero. `tests/test_effort_zero.cpp` covers both, the second through Scylla's `[ScyllaOverlap]` line at `effort = 1e-9`.
  - **Zeroing every effort is the "our heuristics disabled" ablation, and that is all it is. It is not a vanilla baseline and must never be used as one** — the baseline is always a separately built unpatched binary. It runs **no FeasibilityJump whatsoever**: upstream's standalone FJ call site never fires on a patched build, so FJ is ours or it is absent. With `mip_heuristic_run_feasibility_jump=false` beside it, it is the pure patch-overhead configuration `bench/check_vanilla_equivalence.py` compares against an unpatched binary.
  - The one configuration that asks for something and then takes it away — a positive `mip_heuristic_fj_effort` with `mip_heuristic_run_feasibility_jump=false` and nothing else enabled — warns, because it is heuristic-free while being spelled like an "FJ isolated" row. `bench/run_benchmark.py` greps for that string; `tests/test_smoke.cpp` pins it.
- `mip_heuristic_presolve_only` — bool, default `false`. After the presolve chain completes, exit the solve **before the root LP**, keeping the incumbent. Reports `HighsModelStatus::kSolutionLimit`, which is what HiGHS itself assigns for a user-configured search-size limit and — unlike `kNotset`/`kInfeasible` — is *not* rewritten by `cleanupSolve`, which would otherwise stamp `kOptimal` on a solve that never computed a dual bound. So a presolve-only run reports `Dual bound -inf`, `Gap inf`, `Nodes 0`, `LP iterations 0`, CLI exit **1** (`HighsStatus::kWarning`), and a finite `Primal bound` with real incumbent display rows when the chain produced something. `run_benchmark.py` accepts exit 1, so these land in a normal `.log`. It is ~25x cheaper than a full solve and the only way to measure the chain without B&B diluting it.
- `mip_heuristic_fj_patience` / `mip_heuristic_fpr_patience` / `mip_heuristic_local_mip_patience` / `mip_heuristic_scylla_patience` / `mip_heuristic_ruin_patience` / `mip_heuristic_recombine_patience` — **a double in the same unit as that heuristic's effort option**, defaults **0.0 / 0.3372 / 3.1943 / 0.0 / 0.0 / 0.0** — **searched** (`B'-mix-cheapest`), so they bear **no fixed relation** to the effort beside them, and they land in three different regimes: FJ's gate is **off** (0 means no gate at all), FPR's is live at 0.107x its effort, LocalMIP's sampled *above* its clamp so `patience_threshold` applies `effort/4` = 0.8216 (a degeneracy of the searched domain, not a measured value), and Scylla's, ruin's and recombine's are moot because those heuristics ship off. Nothing may assume `patience == effort / 4`. See the patience section below for scope and for what `0` means.
- `mip_heuristic_skip_submip_chain` — bool, default `false`. When true, `heuristics::run_presolve` returns first thing in a sub-MIP (`mipsolver.submip`), so the RINS/RENS sub-MIPs — which copy their parent's options — run no presolve chain (#178). The default runs it there, as before the option; turning it on waits for a primal-integral benchmark. The skip is also implied while the solve runs long-lived slots (`mip_heuristic_long_lived_threads`, #337).
- `mip_heuristic_fj_restart` / `mip_heuristic_local_mip_restart` — int `0..2`, default `0`: the `RestartPoint` (`0` default, `1` best, `2` hybrid) a rebuilt FJ or LocalMIP worker of the presolve chain takes, mapped onto `HeuristicBudget::restart` through `kChain`'s `restart` member. `mip_heuristic_local_mip_restart_weights` — bool, default `false`: `HeuristicBudget::randomize_restart_weights`. Defaults are today's behaviour draw for draw; #201 measured LocalMIP's arms (presolve-only, 90 instances, 2-3 seeds) and found no gap difference outside noise, so every default stands; FJ's restart was not measured: at FJ's shipped patience of 0 a presolve FJ worker is never rebuilt on a stall, only when FJ's own search ends with no move left (rare).
- `mip_heuristic_fj_personas` — bool, default `false`: `HeuristicBudget::fj_personas`, through `kChain`'s `personas` member (#206, #365, #369, #370, #371, #383), in the chain and in a long-lived slot alike. FJ's lane table: slot `s` is cuOpt's lane `s % 16`, and its first worker starts as that lane does — cuOpt's seeding rule (with a point, odd lanes and lane 0 keep it, even lanes drop it) and the lane's structural start where the model supports it (greedy covering on lanes 3 and 10; exact-k then covering on lane 8, then the precedence start when nine rows in ten are lower-only (#370); cuOpt's affine equality start on lanes 2 and 4 when the model has an equality row on an unfixed column (#371); on lanes 1, 9, 11, 12 and 15, on any model, cuOpt's structural completion — lock-weighted bounds, exact-k, covering, anchor repair — with covering around it and the affine equality start after them on lane 11, ambiguous-lock bounds and covering before it on lane 12, the ordinal midpoint after it on lane 15; and on every lane but 0 and 8, after those and before the affine start, cuOpt's fixed-charge network start when the model certifies as a fixed-charge flow network (#383), whose kept tree lanes 3, 5, 10 and 13 pivot on once feasible, cuOpt's fundamental-cycle pivot (#384)); every worker of the slot also searches with its lane's weight policy (#366) and move policy (#367), infeasible kicks (#380), checkpoint restores and randomized restarts (#381), the feasible-stall perturbation (#382), the pair lift (#398), the tight-row exchange (#400) and, on lanes 3, 5 and 11, the compound repair (#399) included; lanes 2, 4, 6, 8, 12 and 14 propagate their bounds after their construction and precedence starts, on a lane-local copy every worker of the slot searches, never the shared model (#386); `docs/options.md` (FJ Personas, FJ Lane Weight Policy, FJ Lane Move Policy) has the rules and deviations. Off is today's behaviour draw for draw.
- `mip_heuristic_fj_lp_persona` — bool, default `false`: read by `fpr_lp::run` (#217). With `fpr_lp` on and two or more workers, its last slot runs FJ from cuOpt's random rounding of the dive's LP point instead of an LP-FPR arm, on models of about `488 x workers` nonzeros and up at the default `fpr_lp` share (smaller dispatches cannot hold FJ's callback period) and none above `kPersonaNnzLimit`; `docs/options.md` (FJ Personas) has the rules and deviations. Off is today's behaviour draw for draw.
- `mip_heuristic_scylla_cuopt_pump` — bool, default `false`: read by `scylla::run` and `ScyllaWorker` when Scylla runs (#290). On, the PDLP LP carries one auxiliary distance column per general integer and the pump projects the cuOpt way (`pump::cuopt`; `docs/method.md`, scylla). Off is today's Scylla byte for byte.
- `mip_heuristic_scylla_pdlp_per_worker` — bool, default `false`: read by `scylla::run` when Scylla runs (#410). On, in a CPU PDLP build, each worker gets its own `ContestedPdlp`, so it never rounds a peer's snapshot (`[ScyllaOverlap] stale=0`, whose `pdlps=<k>` field counts the instances) and is charged its PDLP effort in full, and each instance's PDLP iteration cap is sized from the budget's `1/N` share (`docs/options.md`). A GPU PDLP build (`CUPDLP_GPU`) ignores it. Off is today's shared instance, the same draws; the line's `pdlps=1` field is the only difference in the log.
- `mip_heuristic_scylla_objective_cut` — bool, default `false`: read by `scylla::build_setup` when Scylla runs (#412). On, each projection LP carries cuOpt's objective cut row, relaxed until the pool has an incumbent and then at `obj - max(|1e-3 obj|, 1e-7)` with `obj` the best less the offset (`docs/options.md`), moved down as the best improves; the pump's FJ runs (#413) and its rounding step (#415) carry it as a row at the same level; a chain whose LP is infeasible under it stops, and once a zero-cost re-solve confirms it, every slot on that PDLP stops. `log_dev_level=3` logs `[ScyllaCut] pdlp=<i> level=<L>` per move and `[ScyllaCut] moves=<n> improvements=<k> infeasible_at=<L|none>` after the dispatch. Off, the LP and the draws are unchanged; the solve that ends a chain is charged either way (CHANGELOG, Changed).
- `mip_heuristic_pool_radius` — int `0` / `1` / `2`, default **`0`** (#313): the mode (`RadiusMode`) of the pool every `IncumbentSink` and the long-lived owner build, sub-MIP chains and `fpr_lp` dives included. Off, a pool admits as `docs/method.md` (`solution_pool`) says and holds 10. On, it holds 32 and admits by a similarity radius (distance = integer columns that differ after rounding): a point that does not beat the worst of a full pool is refused, a twin no better than its match is refused on a 64-bit hash, the best member within the radius of the offer must be beaten by the pool's margin, and the offer then evicts every member within it. A new incumbent, i.e. a point that moves the pool's watermark or one the owner feeds from HiGHS, is admitted whatever is near it, unless the pool already holds it, and the best member is evicted only by a better point. `1` keeps cuOpt's radius, 1 to 10 columns by integer count; `2` adapts it from the offers and what HiGHS makes of the crowded ones, so it is still deterministic at `threads=1` (`docs/options.md`, `kRadius*`). A point the radius alone refused, and that beats HiGHS's bound by the pool's margin, is *crowded* (#432): the pool judges by its own best, which may be a point `trySolution` refused, so the sink still hands a crowded point to `trySolution`, and admits it, whatever is near it, once the bound has fallen. At most `kMaxCrowdedTries` crowded points in a row may fail before none is tried until the bound falls or the next dispatch. In long-lived mode the queue holds only the best crowded point apart from its entries, and the drain tries it after them, under the same cap, until the bound falls or a new epoch; HiGHS then displays it under the finder's source, and the pool member carries the finder's tag, but the slot that found it writes no `[HeurSol]` line and may book `found=0`. A refusal of a full pool, a hash twin and a non-finite point are never crowded, and with the option at `0` none of this runs. Each pool starts over: one per presolve chain, one per dive, one per epoch in long-lived mode.
- `mip_heuristic_fj_exchange` — bool, default `false`: `HeuristicBudget::fj_exchange`, through `kChain`'s `exchange` member (#218), in the chain and in a long-lived slot alike. FJ's workers on cuOpt's exchange lanes (slots 1, 7, 11, 15 modulo 16) may also exchange two binaries of an exact-k row in one move, cuOpt's cardinality exchange patched into HiGHS's FJ; `docs/options.md` (FJ Exchange) has the rules and deviations. Independent of the personas; off is today's behaviour draw for draw.
- `mip_heuristic_fj_gpu` — bool, default `false`: `HeuristicBudget::fj_gpu`, through `kChain`'s `gpu` member (#265). Races GPU FJ climbers against the CPU workers in a `MIP_HEURISTICS_CUDA` build (`fj::race`, #283; docs/method.md, fj). There the CUDA context is created once per process on a thread of its own, started before presolve (#289, blocking-sync scheduling); the race never waits for it, so on a model whose CPU FJ ends before the context exists (often on a process's first solve) the GPU does not race at all. The solve waits for the creation only at its end, so a solve shorter than the creation (about 0.1–0.9 s) ends when the creation does. A failed creation is not retried within the process. A GPU setup or CUDA failure warns the same string below and leaves FJ to the CPU; the GPU races the main MIP's first dispatch only, so that warning too comes at most once per solve. A build without the GPU FJ runs FJ on the CPU only and, when FJ runs at all, warns once per solve (not again on a root restart), `FeasibilityJump runs on the CPU only`, a bench-contract string in `CONFIG_IGNORED_WARNINGS` like `no heuristic will run`; a sub-MIP, which inherits the option, does not repeat it. **In long-lived mode** (`mip_heuristic_long_lived` on, main MIP) with FJ's chain entry enabled and `mip_heuristic_presolve_only` off, the option instead runs the whole-solve GPU race (#340): one `gpu_fj::GridClimber` (`src/gpu/grid_climber.h`) in feasibility mode, one climber, on an owner thread from right after `runSetup` to the time limit or the end, paused at each restart and started again over the new model, whatever `mip_heuristic_long_lived_threads` says; the chain's FJ then runs on the CPU only and no Scylla slot is dealt (#429), so no other FJ race or slot takes the device; the chain's PDLP still uses it, and a sub-MIP's when no slot runs. Its warnings are the two strings above, logged on the solving thread when the race is booked (`LongLivedOwner::charge_slots`): the bench-contract one when it failed before its climbers were seeded, the stopped-mid-race one after.
- `mip_heuristic_fj_gpu_grid` — bool, default `false`, registered in every tree (#317). **Not yet functional: nothing reads it, so setting it changes no run.** It is reserved to make `mip_heuristic_fj_gpu` race one grid climber (`gpu_fj::GridClimber`, `src/gpu/grid_climber.h`; epic #315) in place of today's batch; its design is on #315.
- `mip_heuristic_early_fj_effort` — double in `[0.0, 1e6]`, default **`0.0` (off)**: FeasibilityJump on the **original, unpresolved model** on a thread of its own while HiGHS presolves it (#205, `heuristics::EarlyFj` in `src/early_heuristics.h`). Budget in the unit of the presolve options above, `value * (nnz<<10)` of the original model, one worker; patience and restart point are FJ's own (`mip_heuristic_fj_patience`, `mip_heuristic_fj_restart`). With `mip_heuristic_fj_personas` on, the chain's FJ on (`mip_heuristic_fj_effort > 0` and `mip_heuristic_run_feasibility_jump`) and at least 7 HiGHS threads, so that the chain has a slot 6, a second worker on a thread of its own runs FJ slot 6, lane 6 of the lane table with its unit-commitment start, on the same view and with a budget of the same size, so the booked effort can reach twice the one worker's (#406; `docs/options.md`, the unit-commitment start). Both offer into one sink, a rebuilt worker of either restarts from the other's points too, and the rest of this entry is about their best point. Slot 6's structure pass (`detect_structure`, at most `kPersonaNnzLimit` nonzeros) does not poll the stop flag, so `finish()` can wait for it after presolve returns. It stops when presolve returns, on its budget or on the time limit, whichever is first, and never runs in a sub-MIP. Each improving point that passes `solutionFeasible` on the original model is logged when found, at default level, from the worker thread: `Early FeasibilityJump on the original model: objective <O> found at <T>s` (#240), to the log file and the console. A log callback gets them on the solving thread when presolve returns, ahead of the hand-over's lines (#309), since presolve logs to it meanwhile and a callback need not be thread-safe; each line still carries the time it was found. The improving-solution callback waits for the handover, where `runSetup` fires it. The last point logged, if better than a held one (a user's MIP start), goes into `HighsMipSolver::solution_`, the slot a MIP start occupies: `runSetup` crushes it into the presolved space as the incumbent (which seeds the chain's pool) and takes the crushed point's objective as the upper bound, and it stays the reported answer if B&B finds nothing better. **Guaranteed (#306):** when `runSetup` follows, the point is handed over only if its crushed image is feasible on the presolved model too, by the same `solutionFeasible` test, so its cutoff is one a presolved point attains. The crush only applies duplicate-column and linear transforms and drops removed columns, so a point that a reduction (a dual one, say) needs another column to compensate for fails it; such a point is dropped, not repaired, with `Early FeasibilityJump on the original model: objective <O> at <T>s, dropped: infeasible in the presolved model`, and is not the answer of a run whose search finds nothing (`bench/parse_highs_log.py` withdraws its `found at` incumbents). **Guaranteed (#343):** the reported primal bound and the reported vector's objective agree. `runSetup` takes `solution_objective_` and the bound from the crushed point's objective but keeps `solution_`, so where presolve gives the crushed point another objective (beyond `checkAddSolution`'s relative `mip_feasibility_tolerance`; a dominated column fixed at the bound the point does not take, say), the crushed point is postsolved (`undoPrimal`, as every presolved incumbent is) and that image is handed over instead, logged as `objective <O> postsolved from its presolved image to objective <O'>` before the `passed on` line, which carries `<O'>`; if the image is infeasible on the original model, or its own crushed image is infeasible or has another objective, the point is dropped with `dropped: the presolved model gives it another objective and no feasible point attains it`. There is no repair LP, unlike upstream's postsolve of an incumbent. **Not guaranteed:** a user's MIP start takes upstream's path, which has neither check; and the check covers the first `runSetup` only — a root restart re-crushes `solution_` through the longer postsolve stack unchecked, as upstream does any start or incumbent, and seeds the restarted chain's pool from it, while the cutoff stays the first setup's. After a presolve verdict (optimal, infeasible, unbounded) nothing is installed; after a presolve time-out nothing searches, so the point goes in unchecked in the presolved space, the upper bound is set to its own original-space objective and the solution reported as improving too. Booked as one `[Heur] name=early_fj` line, `found=1` only when the point was handed over; no HiGHS counter is charged. **Not reproducible**, even at `threads=1`: what it finds depends on how long presolve takes (`docs/results.md`). Not in the heuristic-selection zero-pattern below: it is not a chain entry.
- `mip_heuristic_run_feasibility_jump` — upstream's own FJ switch, and the one pre-existing option the patch still reads. `false` disables FeasibilityJump, the same thing `mip_heuristic_fj_effort = 0` does; it is ANDed on in `entry_enabled` through `HeuristicConfig::enable_switch`, the one entry that names one. It is kept live rather than retired with the native call site so it does not become a dead option on a patched binary. Every effort zeroed plus this set to false is the pure patch-overhead configuration.
- `mip_heuristic_long_lived` — bool, default **`false` (off)** (#332, part of #311): give the main MIP's solve one `heuristics::LongLivedOwner` (`src/long_lived_owner.h`), from just after setup to the start of `cleanupSolve`, for heuristics that run on threads of their own beside B&B. They push solutions to its bounded queue (`kLongLivedQueueCapacity`, best entries kept), filtered against a copy of HiGHS's bound as `IncumbentSink` filters (nothing filtered while the MIP solution callback is active); only the solving thread drains it into `trySolution`, best first under each entry's source tag, at the top of `queryExternalSolution` — which all seven of HiGHS's external-solution poll points call, before every B&B node batch among them — and once more in `cleanupSolve` after every owner thread is joined. An entry from before a restart is dropped: `x` is in the presolved space, which a restart replaces. The owner also keeps one solution pool per epoch (#333), seeded from the chain's, carried over a restart (#362, below) and fed HiGHS's incumbent at each drain where the bound moved; it changes no default run. Heuristics run long-lived only through `mip_heuristic_long_lived_threads`; with it at `0` an option-on run does what a default run does. Off, nothing is allocated and no thread starts; never in a sub-MIP.
- `mip_heuristic_long_lived_threads` — int, default **`0`** (#356, part of #334): with `mip_heuristic_long_lived` on, start that many *slots*, one thread each, at the end of the pre-root-node heuristics (`start_long_lived`), dealt round-robin to the chain heuristics with a run-until-stopped entry point — FJ, LocalMIP, Scylla (the pump slot, #414), ruin, recombine, in chain order — among those whose `mip_heuristic_<name>_effort` is above zero (`long_lived_slot_specs`). In a `MIP_HEURISTICS_CUDA` build no Scylla slot is dealt while the whole-solve GPU race is requested (`long_lived_pump_withheld`, #429): PDLP is then CUDA only and the race has the device for the whole solve, so the solve warns once and the other slots take the threads; the chain's Scylla still runs. Each slot runs one worker at N = 1 with that heuristic's attempt cap, patience and restart options (Scylla's attempt at least two PDLP solves of `kMinPdlpIterCap` iterations, and its patience at least two attempts, so a worker reaches its rounding: `scylla::until_stopped_rounding_budget`), seeded from the owner's pool by its slot policy (`kMixed` for FJ, LocalMIP and Scylla, `kBestOnly` for ruin and recombine), and offers through a `LongLivedSink`. A **restart pauses** the slots (`restart_long_lived`, the first line of `performRestart`, before the space changes) and they **resume** over the new presolved model once its `runSetup` has run, while the solve goes on (`resume_long_lived`, #361), each on a sink, pool and restart source of the new epoch; the new epoch's pool starts from the old one's members that are feasible in the new presolved space, and the incumbent (#362). While slots or the GPU race will run, the restart also queues a carried member for HiGHS when the new space made it cheaper and it beats HiGHS's bound, both by `kImprovementObjMargin`. They stop at the time limit or at `cleanupSolve`. Each pause and the end book one `[Heur] phase=longlived` line per slot. While slots run, a RINS/RENS sub-MIP, which copies these options, runs no presolve chain, as `mip_heuristic_skip_submip_chain` would make it (#337): the slots already search the whole model, and the chain would take scheduler workers from B&B beside them. The test is `long_lived_slots_requested`: the mode on, a positive thread count and a heuristic a slot can run, so with only FPR enabled the sub-MIP chain still runs, and Scylla alone counts as a running slot (#414). A ruin or recombine slot counts even while it waits for the pool's first feasible point (two for recombine), so with FJ and LocalMIP off a sub-MIP can skip its chain while no slot searches yet. The dive-time `fpr_lp` is unchanged; its finds reach the owner's pool through HiGHS's incumbent at the next drain.

## Patience: absolute, and read off incumbent improvements

Every presolve heuristic stops early when improvement-free effort crosses a threshold, at two levels — a runner-level gate over the whole dispatch (`ContinuousLoopState::effort_since_improvement` against `HeuristicBudget::stale`) and a worker-level gate in `WorkerBudgetState`.

**The threshold is an option, not a fraction of the budget.** `mip_heuristic_<name>_patience`, read through `kChain`. A threshold derived from the budget cannot bound over-budgeting: doubling the budget doubles the tolerance, so the gate never fires relatively sooner. The six are **not comparable across heuristics**, because only each heuristic knows what its own effort counter counts. **`0` means no gate at all** — unbounded, returned ahead of the clamp — not "give up immediately"; that is what lets a probe measure a heuristic with nothing stopping it.

`patience_threshold(nnz, per_base, budget)` in `heuristic_common.h` applies one, **clamped to `budget / kPatienceCeilingDivisor`, a quarter, not to `budget`**: a patience at or above the ceiling fires exactly at exhaustion, which is behaviourally identical to no gate and reported nowhere — and that is the *common* case for an honestly measured value, since the measured p95 exceeded the ceiling on three of the four heuristics measured (FJ, FPR, LocalMIP, Scylla). A quarter is FJ's own shape; of the shipped patience defaults only LocalMIP's sits there, clamped (above). `run_sequential` sizes the runner-level gate (multiplying by the worker count for FJ, whose option's scope is per-worker like its effort option) and `make_budget` divides it by N into `worker_stale`. **Scylla is the one documented deviation**: it takes the dispatch-level `stale` as its worker threshold, because its per-worker counter is charged the PDLP cost already divided by N.

**The improvement signal is an incumbent improvement, not a pool acceptance.** The pool keeps a top-K, so a heuristic that merely beats its own worst entry would reset staleness forever — measured over 233 instances at 16 workers, FPR earns ~3.3M pool acceptances against 590 incumbent improvements, and a patience calibrated on improvements cannot be spent against a gate that resets on acceptances. So `offer` returns **two** facts (`SolutionSink::OfferResult{accepted, improved_incumbent}`, `[[nodiscard]]`): gates read `improved_incumbent`, decided inside `SolutionPool`'s own lock against the best objective the pool has ever accepted — the only race-free place, since a worker may not read a solver field — and a **monotone watermark** rather than `entries_.front()`, which the diversity-replacement path can evict, degrading the pool's best where the solve's never degrades. `accepted()`, `[Heur] found` and `[HeurSol] accepted` keep their pool-acceptance meaning, because `bench/parse_highs_log.py` and external tooling depend on it. **Returning a struct rather than repurposing the bool is deliberate**: it makes every gate site name which fact it reads.

**`CMakeLists.txt` puts `-Werror=unused-result` on every library and test target of ours**, without which a re-drop of that result is only a warning — nothing here passes `-Werror` and the clang-tidy gate cannot see `clang-diagnostic-*`, since `.clang-tidy` opens with `-*`. Keep that flag on our targets and off HiGHS's. The two deliberate discards (`fpr_lp`, LocalMIP's cold-start publish) are spelled `static_cast<void>` with a reason.

**Only the gate's operand is the incumbent notion** — LocalMIP's `best_objective_`/`steps_since_improvement_` and FJ's internal `effortSinceLastImprovement` are the local search's own bookkeeping and still use the local notion. **FJ's worker-level gate is the one exception**: it reads FJ's own `effortSinceLastImprovement` alone (#191), since before a first solution the incumbent notion retires FJ however fast its violations fall; FJ's runner-level gate reads `improved_incumbent` like the others'.

**Scylla has a granularity floor no constant can cross**: one attempt charges a whole PDLP solve (`iters x nnz`), several times the ceiling, and `attempt_cap` does not govern a solve once started. Do **not** try to fix that by clamping `attempt_cap` — measurably ineffective.

**Caveat when comparing effort numbers across builds.** The four searched effort defaults (FJ, FPR, LocalMIP, Scylla) and both patience columns are quantiles on *charged effort* and on *incumbent improvements*. Landed changes have moved how much effort a unit of real work charges (the in-tree repair's per-refuted-node scan, on FPR / Scylla / `fpr_lp` alike; the uncapped Phase 3; the epsilon route's cheaper pump iteration; `presolve=off` on the shared PDLP instance) and how a heuristic searches at all (FJ's two corrections, RepairSearch's jump and disjunction, the pump advancing on a failed rounding). **Any number quoted from a run older than the code in front of you is on a different axis** — re-measure rather than reconcile.

## The wall-clock deadline

**The deadline is bounded by a polling interval, not by an attempt.** `ExecutionContext` exposes two predicates, and which one a caller may use is a thread-safety fact, not a preference:

- **`past_deadline()`** is `deadline.expired()` — in the HiGHS adapter the solver's own clock against `time_limit` — or'd with the caller's `ExecutionContext::stop` flag, which the adapter leaves null and `run_until_stopped` callers set (#171). `HighsTimer::read()` is `const` and writes nothing for the solve clock, and the flag is a relaxed load, so **any worker thread may call it** — that is what lets every heuristic poll the deadline, and a caller's stop, from inside its own inner loop.
- **`terminated()`** first calls the context's `terminator` callable, which `make_exec` binds to `terminatorTerminated()` — and that *writes* `mipsolver.termination_status_` when a terminator is attached — so it is **seat-holder-only** via `ContinuousLoopState`. `run_sequential` also calls it between heuristics, where every parallel region has joined. **There is no exception to this rule.**

Cadences: FJ per upstream callback (`CALLBACK_EFFORT` = 500000 effort units); LocalMIP every `kTermCheckWork` counted units of `WorkerCtx::effort` — **work, not steps**, because a feasible-mode step calls `WorkerCtx::full_recheck` every `kFeasibleRecheckPeriod` steps and that charges one `nnz`, so the wall time a fixed step count buys scales with the model; FPR per inner attempt, every `kDeadlinePollNodes` DFS nodes, every RepairSearch node, every `repair_walk` step, *and* every `kPropagateDeadlinePollWork` counted units inside a propagation fixpoint; Scylla per pump iteration. The runner polls unconditionally on every iteration too (`ContinuousLoopState::should_stop`), which stops a worker that ended its attempt *on* the deadline from spinning on empty attempts.

`Deadline` (`src/deadline.h`) is the poll in the form a *sub-algorithm* takes it — a `const HighsTimer*` and a limit, null when the limit is infinite — for the layers below a runner that have no `ExecutionContext` (`fpr_core` is reached from `FprWorker`, `ScyllaWorker` and `fpr_lp`). **`deadline_of(mipsolver)` is the only way to build one from the solver, and `make_exec` builds `ExecutionContext::deadline` with it**, so a sub-algorithm cannot stop against a different clock or limit than its runner. Two callers need the *scalar* remaining time to hand a sub-solver rather than the predicate, and both read it off a `Deadline`: `ContestedPdlp` inside its mutex, and `fpr_lp`'s reference LP solves through `Deadline::remaining()`. **Don't inline `time_limit - timer_.read()` as a second spelling** — the same clock read in a file whose caller then cannot tell an expiry from a failed solve.

**The sequential dispatch setup is deadline-gated too**, and its cost is independent of every option: `fpr::precompute_var_orders` (8 orders), `ContestedPdlp` construction plus `scylla::precompute_config_var_orders` (5 orders), and `fpr_lp`'s `build_setup` (10 orders + 2 reference LP solves) all run before any worker exists and can each take tens of seconds on a large model. Each checks the deadline between orders and returns with an incomplete table rather than finishing the list, reporting `abandoned_setup=1`.

Two things this does **not** do: it does not un-truncate the chain — a heuristic that legitimately spends the whole limit still leaves its successors nothing, since `run_sequential` skips a heuristic once `exec.terminated()` — and it does not remove Scylla's floor of one whole PDLP solve. It also narrows reproducibility: a run whose deadline binds is wall-clock dependent even at `threads=1`, so a high-effort measurement run needs a limit its chain does not reach.

**Residual floors** (all in `docs/options.md`, "What bounds the deadline's tightness"): one LocalMIP local-search step plus `kTermCheckWork` counted units; `kPropagateDeadlinePollWork` counted units plus one row inside a propagation fixpoint; one `repair_walk` step — O(row degree x column degree) plus an O(`nrow`) rescan on a soft restart, which on a model with a dense row exceeds a propagation poll and makes it FPR's coarsest unit; one `compute_var_order`, the largest of them, scaling with the model into seconds on a large instance; one PDLP solve including the wrapped `Highs::run`'s own LP setup, plus `ContestedPdlp`'s own LP build, which is ahead of the first deadline check; and FJ's worker construction.

## Threads outside HiGHS's `threads`

Every chain worker and every `fpr_lp` worker is a task on HiGHS's own executor (`highs::parallel::for_each`), so `threads` bounds them. Four opt-in pieces start a `std::thread` of their own instead, outside that count:

- **Early FJ** (`mip_heuristic_early_fj_effort > 0`, main MIP only): one thread, two with `mip_heuristic_fj_personas` and the chain's FJ on at 7 threads or more (#406), busy until presolve returns, its budget runs out or the time limit hits; presolve is serial on the solving thread meanwhile. Joined by `EarlyFj::finish()` when presolve returns, or by its destructor.
- **CUDA warm-up** (GPU tree, `mip_heuristic_fj_gpu` on and FJ enabled, main MIP only): one thread per process, started before presolve, that creates the CUDA context; it mostly blocks in the driver. The solve that started it waits for it at its end (`fj::wait_gpu_warmup`).
- **Long-lived owner** (`mip_heuristic_long_lived` on, main MIP only): one thread per slot, `mip_heuristic_long_lived_threads` of them, from the end of the pre-root-node heuristics to the time limit or the start of `cleanupSolve`, whichever is first, joined at the top of each restart's `performRestart` and started again after its `runSetup`, so after a B&B restart they also run beside the rerun presolve chain and its workers. They never call `terminatorTerminated()`, which writes; they see the owner's stop flag and the deadline, both through `ExecutionContext::stop` and through `Deadline::stop`, so a sub-algorithm that polls only a `Deadline` (recombine's bound propagation, FPR's DFS) stops too. A stop is bounded by one poll interval of the slot's heuristic (above), which the slot's `join_ms` reports; a Scylla slot also waits out the PDLP solve in flight, of at most `until_stopped_pdlp_iter_cap` iterations, plus one for each other slot queued on the same instance (a CUDA build shares one) and a second for each solve that has a cut's infeasibility to confirm (src/scylla.h). Its thread starts HiGHS's scheduler with one worker, itself, so its PDLP starts no further thread.
- **GPU race** (GPU tree, `mip_heuristic_fj_gpu` on): one thread for the main MIP's first FJ dispatch, beside FJ's N CPU workers. It builds the host model and the related-variable table on the CPU, so for that setup the dispatch runs N + 1 busy threads; then it waits on the device with blocking-sync scheduling, not spinning. Joined when `fj::run` returns (`docs/method.md`, fj, for what the join can wait on).
- **Long-lived GPU race** (GPU tree, long-lived mode, `mip_heuristic_fj_gpu` on and FJ enabled, main MIP only; #340): one owner thread in place of the chain's GPU race, from right after `runSetup`, before the presolve chain, to the time limit or the start of `cleanupSolve`, joined and started again around each restart as the slots are. It waits for the CUDA warm-up, builds the grid model (host model and related-variable table) on the CPU, then mostly sleeps between `poll`s, `kGridPollInterval` apart. A stop reaches the device at the next poll and halts it within two replays (`GridClimber::request_stop`), which its `join_ms` reports.

So a run with the first three on adds at most two threads at any moment, `threads + 2` in all (early FJ is joined before the chain starts); the long-lived owner adds `mip_heuristic_long_lived_threads` beside B&B, and beside the chain a B&B restart reruns. Nothing else of ours creates a thread.

**The slots are on top of `threads`, not out of it** (#335). B&B keeps all of `getMaxNumWorkers()`, so its search does not change with the slot count, and a gain from the slots is a gain *with* K more threads, not at equal resources. HiGHS's default `threads=0` is one worker per **physical core** (`available_core_count`; `(hardware_concurrency() + 1) / 2` only where the topology cannot be read). So on an SMT machine at the default the slots take the sibling hardware threads, while on a machine without SMT — the 8-core Mac — every core is already a scheduler worker and every slot oversubscribes. A solve whose `threads + K` exceeds the hardware threads the process may run on — its CPU affinity set on Linux, which `taskset`, a container's cpuset or `hooks.localCiCpus` narrows but a CPU quota (`docker --cpus`) does not, and `std::thread::hardware_concurrency()` elsewhere (`LongLivedOwner::hardware_threads`) — logs one warning at the first slot start (`long_lived_oversubscribes`) and runs anyway. Slots are dealt to heuristics round-robin in chain order, FJ first (K = 1 is FJ alone, K = 2 FJ and LocalMIP), with no time-slicing; they run until stopped, with no back-off when idle (#335's ruling, which also keeps the pre-root chain as it is).

## Observability

At `log_dev_level=3` `EffortLedger::book` (`src/effort_ledger.cpp`) emits one line per presolve-chain heuristic per solve, plus one per `fpr_lp` dive dispatch and one per long-lived slot. `bench/parse_highs_log.py` parses all of them.

- `[Sequential] heur=<name> effort=<N> wall_ms=<X> effort_per_ms=<R>` — **positional**, because external tooling reads it. Keep it alongside `[Heur]`. Not emitted for a long-lived slot: it carries no phase, and a slot's whole-solve rate would read as a chain dispatch's.
- `[Heur] name=<n> phase=<presolve|dive|longlived> start_s=<S> end_s=<E> effort=<N> wall_ms=<X> effort_per_ms=<R> found=<0|1> nnz=<Z> abandoned_setup=<0|1> stopped_by=<reason> [gpu_steps=<N>] [dispatch=<i>] [join_ms=<J>] [gpu_context=pending]` — **key=value**, same emission site. It carries what `[Sequential]` cannot: *when* the heuristic ran on the solver clock, which side of the patch boundary it ran on, whether it produced anything, whether it ran at all, and what stopped it. This is the line a per-heuristic budget calibration reads.
  - `nnz` comes from `mipdata->ARindex_.size()` — the post-presolve MIP matrix the effort and patience options are denominated in. It exists because **`log_dev_level=3` suppresses the model header a parser would otherwise read**: the one-line `MIP <name> has ... nonzeros;` form is absent from every level-3 log. The level-3 `Rows/Cols/Nonzeros` block is *not* a substitute — it is the pre-presolve model.
  - `abandoned_setup` distinguishes a heuristic that searched and produced nothing from one that **never searched**. **Three log shapes must stay distinguishable**: no `[Heur]` line at all is a killed run, `abandoned_setup=1` is a setup bail, and the field absent or `0` is a dispatch that ran. It is emitted unconditionally on **both** the `charge_presolve` and `charge_dive` paths, so an *absent* field means one thing only — a log written before the field existed — and `HeuristicSample.abandoned_setup` is `None` there rather than `False`, since the distinction is unobservable on such a log rather than known-absent.
  - `stopped_by` (#303) is what ended the dispatch, recorded by the runner where it happened rather than inferred afterwards: `deadline` (the clock, including the last attempt returning nothing with the clock past; also a setup bail), `interrupt` (the solver's terminator), `budget`, `patience`, or `done` (every worker slot retired on its own, or nothing ran). `ContinuousLoopState::request_stop` keeps the **first** reason, since every later one is the stop flag's consequence. It is appended after `abandoned_setup` so positional readers of the older shape still parse; it is absent on logs before #303 and on the `early_fj` line, which runs through `fj::run_until_stopped` — a contract consumed outside this repository that returns effort alone. A test asking "did the clock stop this?" asserts this field, which is one-sided, rather than comparing two runs' effort, which is not.
  - `gpu_steps` (#305) is how many times FJ's GPU race launched its climbers. It is on `name=fj`'s line only when that race ran, last on the line. **`gpu_steps=0` is a race that ended before any climber stepped**, so the run says nothing about the GPU: `found` and `effort` cannot show this, because the CPU workers fill both. Read this field before attributing any effect to `mip_heuristic_fj_gpu`. It counts launches, not steps, and a launch can take none: `init` charges `2 x cells` of effort and the callback test comes before the first step, so on a model of more than about 250k cells the first launch returns at once; nor does a race that ended while the CUDA context was still being created say so. Both are #307's to fix; until then a small `gpu_steps` proves nothing either. On the long-lived race's line (`name=fj phase=longlived` with `gpu_steps`, #340) it is the steps its climbers took, `GridClimber::Stats::steps` summed over every seed, so it does count steps; and a race that ended while the CUDA context was still being created ends that line with `gpu_context=pending` (and `gpu_steps=0`), warning about nothing.
  - `dispatch` (#356, on chain lines since #361) is the line's sink's `[HeurSol]` dispatch id, on a chain entry's and a long-lived slot's line, after `gpu_steps`. Slots of one name run at once, and after a B&B restart beside the rerun chain, whose entries share their names, so the parser binds a line carrying it to that dispatch's offers alone, not to every pending offer of the name. It is absent on `dive` and `early_fj` lines, whose names no concurrent dispatch shares, and on chain lines of older logs; those bind by name.
  - `phase=longlived` (#356) is one long-lived slot, booked on the solving thread once it is joined (`LongLivedOwner::charge_slots`), so its effort lands in `heuristic_effort_used` as a chain heuristic's does. Its `stopped_by` is `restart`, `deadline` (the time limit came first), `end` (`cleanupSolve`) or `done` (it returned before any of them); `found` is whether the owner's pool accepted any of its points. Last on the line come `dispatch` (above) and `join_ms`, how long the slot ran past the earlier of the stop and the time limit, the measured side of the one-poll-interval bound. The long-lived GPU race (#340) books one line of its own after the slots' at each pause and at the end, `name=fj` (its `[HeurSol]` lines' name, from the FJ source tag, so the parser binds them by name and dispatch) and told from a CPU FJ slot's line by its `gpu_steps`, before `dispatch` and, when the context was pending, `gpu_context=pending` last; its `effort` is upstream FJ's, as the climbers count it.
  - **One channel carries both fields from the runner to the ledger: `DispatchOutcome`** (`heuristic_context.h`). The presolve heuristics return it and `run_sequential` books it; `fpr_lp` books its own dispatch and hands `charge_dive` the whole outcome — `DispatchOutcome::abandoned()` at the bail, the runner's at the end. `DispatchOutcome`'s members carry defaults (`done`, not abandoned), so a caller building one by hand spells both out.
  - **Never infer the bail from `effort == 0` plus an expired deadline**, in a log or in process: a dispatch entered with a millisecond left constructs its workers and exits at zero effort without ever bailing in setup. Only the bail site knows, which is why the flag is returned rather than reconstructed.
- `[HeurSol] name=<n> dispatch=<i> worker=<w> lane=<l> effort_at=<E> wall_ms=<X> obj=<O> accepted=<0|1>` — **key=value**, one per **accepted** `SolutionSink::offer`, at `log_dev_level=3` only. The first-dispatch GPU race's finds are held and released later (`offer_held`, #409), so their `wall_ms` is the release's, not the find's. `lane` is FJ's lane-table lane (`worker % 16`, #365) with `mip_heuristic_fj_personas` on, else `-1`. FJ's `effort_at` includes its slot's lane start but not the structure pass, which is booked to the dispatch (or a long-lived slot's total) outside every slot's trace; logs from before it lack the key, and the bench parser reads it as `-1` there. It gives the intra-dispatch view `[Heur]` cannot: productive effort (charged effort at the last accepted offer), stale effort, and the inter-acceptance gap distribution that calibrates a patience. It is narrowed to acceptances because the raw offer rate reaches ~11k/s on a small model — tens of MB per run for lines no consumer reads. The `accepted` field stays in the format (the parser requires it, and older logs carry both values); anything wanting a raw offer rate wants a counter in `[Heur]`, not a line per offer.
  - `dispatch` is a **process-global** counter — unique per dispatch, never dense or zero-based per solve — so group on `(name, dispatch)` and bind to the closing `[Heur]` line via `HeurSolSample.heur_index`, which is **the supported binding**; re-deriving it is how three of the then four heuristics silently vanished. `effort_at` is monotone only within a `(name, dispatch, worker)` triple, and is that heuristic's own unit.
- `[Pool] at=<recombine|end> submip=<0|1> members=<n> best=<O> origins=<codes> ints=<I> radius=<r> widened=<w> narrowed=<k> mean_dist=<d> cap=<c> mode=<m>` — at `log_dev_level=3`, in every chain: the dispatch pool when recombine starts (its parents) and when the chain ends (#313). `origins` is the members' display-line codes, best first; `ints` the integer columns; `radius` the similarity radius, `0` with `mip_heuristic_pool_radius` at `0`; `widened` and `narrowed` count its changes; `mean_dist` is the mean pairwise distance in integer columns; `cap` the capacity; `mode` the radius mode the pool runs, `0` whatever the option says on a model with no integer column. Without a radius, measuring `mean_dist` reads every pair of members, only at that log level.
- `[LongLivedPool] epoch=<e> members=<n> best=<O> origins=<codes> ints=<I> radius=<r> widened=<w> narrowed=<k> mean_dist=<d> cap=<c> mode=<m>` (the last seven as in `[Pool]`) — at `log_dev_level=3`, once per solve with `mip_heuristic_long_lived` on, after `stop_long_lived`'s final drain: the shared pool (#333), its members' origins best first as HiGHS's display-line source codes. `H` is any incumbent the pool took from HiGHS rather than from a sink (B&B, its own heuristics, sub-MIPs, `fpr_lp` dives, a MIP start, the early-FJ hand-over): HiGHS keeps no source for an incumbent; a member carried across a restart keeps its tag (#362). `J` is both upstream's FeasibilityJump and ours, as on HiGHS's display line.
- `[LongLivedCarry] epoch=<e> carried=<n> kept=<k> dropped=<d>` — at `log_dev_level=3`, once per restart whose solve goes on, with `mip_heuristic_long_lived` on (#362): the pool members postsolved before the restart, and how many of them are feasible in epoch `e`'s presolved space. A kept twin of another is one member of the new pool.
- `[FjPersonas] partitioning=<n> packing=<n> covering=<n> cardinality=<n> precedence=<n> flow=<n> exact_k=<n> slots_covering=<n> slots_exact_k=<n> slots_exchange=<n> slots_completion=<n> slots_covering_completion=<n> slots_ambiguous_lock=<n> slots_ordinal_midpoint=<n> slots_precedence=<n> slots_affine=<n> affine_rows=<n> slots_boundprop=<n>` — at `log_dev_level=3`, from `fj::run` on the dispatching thread, once per FJ dispatch that ran the structure pass: `mip_heuristic_fj_personas` with a slot on any lane but 0 modulo 16 (a persona lane, 1, 2, 3, 4, 8, 9, 10, 11, 12 or 15, or one whose network start reads the pass, #383), or `mip_heuristic_fj_exchange` with one on an exchange lane, at most `kPersonaNnzLimit` nonzeros. The row counts are `detect_structure`'s; the slot counts are how many FJ slots took each start persona (a `slots_precedence` slot also ran lane 8's exact-k and covering starts where the rows support them, and is not in `slots_exact_k` or `slots_covering`) and how many are exchange lanes (0 when the model has no exact-k row); `slots_affine` counts lanes 2 and 4, and lane 11, which ends with the affine start when `affine_rows` is above 0, counts in `slots_covering_completion`; `slots_boundprop` counts the slots that propagate their bounds (lanes 2, 4, 6, 8, 12 and 14, #386). A dispatch without the pass prints nothing, so an absent line means no slot has a structural start (the seeding rule still holds, and so does bound propagation, which needs no pass). A long-lived slot plans its own lane and prints no such line.
- `[FjPersonas] slot=<n> boundprop_passes=<n> bounds_tightened=<n>` — at `log_dev_level=3`, from the slot's own thread as it builds its first worker, once per slot that propagates its bounds (#386), in the chain, in a long-lived slot and in early FJ's slot 6 (#406) alike, whatever the model's size: the passes `bound_propagation` made and the columns whose bounds it moved.
- `[FjPersonas] slot=<n> unit_commitment=<outcome> step=<step> objective=<obj>` — at `log_dev_level=3`, right after that slot's `boundprop_passes=` line, once per slot whose persona is the unit-commitment start (lane 6 with `mip_heuristic_fj_personas`, at most `kPersonaNnzLimit` nonzeros, #402): the step it ended at (`binaries`, then the recognition passes `columns`, `groups`, `products`, `periods`, `couplings`, `order`, then `search`) and how it ended there: `declined` (that step's test failed), `cap` (`unit_commitment_effort_cap` stopped it), `deadline`, `no_point` (no point passed the search's audit) or `kept`. `not_run` for both means the deadline passed before the start began; `cap` at `binaries` includes a lane whose effort left it a cap of 0, so the start never counted them. `objective` is the kept point's costs, without the offset, and `inf` otherwise. The recognition reads the model HiGHS's presolve hands over, so the power-of-two row and column scaling at the end of HiGHS's MIP presolve (`HPresolve::scaleMIP`, which runs with `presolve=off` too) can take away the unit coefficients it looks for (#402), and the reductions take away more; so early FJ also logs this line for its slot 6, which reads the original model (#406). Early FJ's slot-6 lines come before the `[Heur] name=early_fj` line and the chain's after it, so a log can hold a `kept` for the original model and a `declined` for the presolved one.
- `[FjPersonas] slot=<n> substitution pivots=<n> columns=<n> rows=<n> nonzeros=<n>` — at `log_dev_level=3`, right after that slot's `boundprop_passes=` line, once per slot on lane 4, 8 or 12 whose equality substitution eliminated a column (#387): the columns eliminated, and the size of the reduced model its workers search. A substituting slot with no such line searches its own model.
- **Early FJ's lines are at the default log level**, not level 3 (`mip_heuristic_early_fj_effort`, above, has the rules): `Early FeasibilityJump on the original model: objective <O> found at <T>s` per improving point; then at the hand-over at most one of (no `passed on` line when a held start is at least as good; `dropped` is decided before that comparison) `objective <O> at <T>s, passed on as the MIP start` (the point became the MIP start; `<T>` is when HiGHS could first use it), `objective <O> postsolved from its presolved image to objective <O'>`, followed by a `passed on` line carrying `<O'>` unless the image then loses to a held start, or `objective <O> at <T>s, dropped: ...`, which withdraws the `found at` incumbents (`bench/parse_highs_log.py`). Its `[Heur] name=early_fj` line is level 3 like the rest, `found=1` only on `passed on`.
- The ledger times against HiGHS's own solver clock, so `[Heur]` windows share an origin with HiGHS's display-line time column. That clock is **not** monotonic — `HighsTimer` bottoms out in `high_resolution_clock`, which libstdc++ aliases to `system_clock` — so a wall-clock step can produce a negative `wall_ms`. The bench regex accepts the sign so such a sample surfaces instead of silently vanishing.

**`effort_per_ms` measures *charged* effort, not useful work**, so it is **not a valid before/after metric** for a change that alters how much effort a unit of real work charges — only for comparing heuristics against each other at fixed code. Removing redundant work usually *lowers* it: an incremental-structures build can report a 2.8x rate loss on a 10x throughput gain, because the naive path charged a full `nnz` recheck it did not need. **Measure real work units** (LocalMIP steps, FPR DFS nodes per ms) when A/B-ing a hot-path change. Keep the six presolve-chain heuristics and `fpr_lp` apart when comparing rates: they draw from different budgets. `effort_per_ms` is also a throughput, and Scylla scales sublinearly in workers (PDLP mutex) where FPR/LocalMIP scale near-linearly, so the worker-count factor does not cancel in cross-heuristic ratios — state the worker count with any such ratio.

**The presolve chain is ~4% of a solve, and that number is what retires a performance issue.** At shipped defaults the whole chain (FJ, FPR and LocalMIP; the other three ship off) costs ~1.07 s on `50v-10` and ~1.73 s on `roll3000`, against a 43.6 s optimal solve of the latter — ~0.25% at a 600 s campaign limit — and it is *budget*-bound there rather than clock-bound, so a faster implementation does not search more, it hands the difference back to B&B. One FPR presolve dispatch is ~98 ms. One hotspot larger than anything on the retired perf list is deliberately unfixed, recorded so the next profile does not re-derive it: ~15% is `clock_gettime` from deadline polling. `SolutionPool`'s diversity scan iterates the integer index list with the rounding inlined and stops at the first entry too close (#195); re-profile before quoting its share. (Shares from a sampling profiler at 500 Hz, `perf` being blocked by `perf_event_paranoid` here; read them to one significant figure.) **Before filing or accepting the next micro-optimization, price it against the 4%**: the bar is not "is this redundant work" but "is this worth more than the re-baseline and the verification it forces".


## Tunable constants

This document lists every `constexpr` in the codebase that a researcher
might want to tune. Parameters are organized by heuristic/subsystem.
File paths are relative to the repository root.

Entries name **symbols, not line numbers**. `bench/check_docs_refs.py` runs as
the `docs_parameter_references` ctest test and fails the suite when a
documented constant or file no longer exists — and rejects a `**File**:`
reference that carries a line number, because those drifted on essentially
every refactor. Renaming a constant here means updating its entry in the same
commit.

For the runtime options a user actually sets (the eight
`mip_heuristic_<name>_effort` budgets, the six
`mip_heuristic_<name>_patience` gates, `mip_heuristic_presolve_only`,
`mip_heuristic_skip_submip_chain`, the three rebuild restart options, FJ's
switches, `mip_heuristic_scylla_cuopt_pump` and upstream's own
`mip_heuristic_effort`),
see the closing section of this file
and `README.md`. **Heuristic selection is those effort options and nothing
else**: a value at or below zero means the heuristic does not run. For what is and is not reproducible when
you change these, see `docs/results.md`.

---

## FPR (Fix, Propagate, and Repair)

### `repair_iterations` — RepairSearch DFS node limit

- **File**: `src/fpr_core.h` (field of `FprConfig`)
- **Default**: `50`
- **Meaning**: Maximum number of DFS nodes expanded by `repair_search`
  (paper Fig. 5). The paper gives **no** node count for RepairSearch —
  §5.1 says only that it runs "with very strict limits anyway". (The 200
  quoted elsewhere in the paper is RepairWalk's step limit, documented
  below as `walksat_iterations`; this entry previously described 50 as a
  reduction of that number, which was a misattribution.) 50 is ours,
  chosen because RepairSearch runs two full PropEngine fixpoints per
  node, which dominates cost on tight instances (~760k coefficient
  accesses on 9k-nnz LPs). 200 nodes can burn ~1.4 s.
- **It is RepairSearch's effort governor, and the only one.** The call
  takes no effort cap at all (issue #156): a node is two propagation
  fixpoints, each already valved at `kPropagateBudgetPerNnz * nnz`, plus
  one `walksat_select_move` (≤ row degree + `nnz`) and one move
  application (≤ column degree), so this node limit bounds the call by
  construction. A search-level valve on top would be a third cap on
  already-valved work with no derivable value — anything large enough not
  to bind is dead code, anything smaller silently recalibrates the
  `kRepairSearch` arm without a measurement. The caller-supplied cap this
  used to take beside it was derived from `FprConfig::max_effort`, which
  does not bound `PropEngine::effort()` under the lifecycle API, so past
  the crossing it arrived as `0` and the node loop never ran.
- **Suggested range**: 10–200. Raise on fast instances or when
  RepairSearch quality matters; lower on dense LPs where each node is
  expensive.

---

### `walksat_iterations` — WalkSAT step limit

- **File**: `src/fpr_core.h` (field of `FprConfig`)
- **Default**: `200`
- **Meaning**: Maximum number of WalkSAT repair steps, per call. Kept at
  the paper's own value ("as we call the repair function very frequently,
  we use a small iteration limit of 200 for each call") because each step
  is cheap (O(row degree) coefficient accesses) and the RepairSearch
  blow-up rationale does not apply.
- **Bounds two call sites since #124**: the leaf-time `walksat_repair` on
  a complete assignment, and `repair_walk` on the *partial* assignment at
  every DFS node propagation refutes (paper Fig. 1 lines 7-8). The paper's
  200 is the in-tree one's limit; the leaf-time walk inherited it.
- **Setting it to `0` disables both**, which is how a test isolates Fig.
  1's branching half (an unrepaired node in a non-backtracking mode must
  still dive on) from its repair half.
- **Each site has its own per-nnz valve underneath it** —
  `kRepairWalkBudgetPerNnz` in the tree, `kWalkSatBudgetPerNnz` at the
  leaf (next entry) — because one step is O(row degree × column degree)
  and a dense row makes that arbitrarily large. Neither takes an effort
  cap from its caller.
- **Suggested range**: 50–1000. Increasing helps on highly infeasible
  starting points; decreasing speeds up fast-feasible instances.

---

### `kWalkSatBudgetPerNnz` — per-call effort valve

- **File**: `src/walksat.cpp` (anonymous namespace)
- **Default**: `100` (coefficient accesses per model nonzero)
- **Meaning**: The safety valve underneath `walksat_iterations` for the
  *leaf-time* walk, the exact twin of `kRepairWalkBudgetPerNnz` for the
  in-tree one (issue #156) — same value, same shape, and same rationale,
  because the two walks have the same step shape: pick a violated row,
  score its columns, apply one move. One step is O(row degree × column
  degree), which a dense row makes arbitrarily large, so this bounds a
  single call the way `kPropagateBudgetPerNnz` bounds a single
  propagation fixpoint, and is deliberately independent of both.
- **Measured against the delta, not the absolute.** `walksat_repair`'s
  `effort` parameter is in-out — a caller's running total — so the budget
  gates what *this call* charges. That is what keeps it per call whatever
  a caller hands in.
- **Why it is not a caller argument**: the same reasoning as
  `kRepairWalkBudgetPerNnz`, one call site later. The two effort numbers
  `fpr_core.cpp` could pass are both wrong. The per-call DFS slice is
  already spent by the time the attempt reaches a leaf, and
  `FprConfig::max_effort` is not an upper bound on `PropEngine::effort()`
  — the DFS gate is the slice and an attempt spans calls — so past the
  crossing the subtraction `cfg.max_effort - total_prop_work` arrived as
  `0` and the leaf repair became a no-op that still paid its entry scan,
  on precisely the long attempts on hard models it exists for. #124 had
  already removed exactly this cap from the in-tree walk; Phase 3 was left
  on the old pattern until #156.
- **Scope of the behaviour change**: every `mode_repairs` leaf walk — FPR,
  two of Scylla's four chains, six of `fpr_lp`'s ten arms — is now bounded by
  `walksat_iterations` steps and this valve rather than by whatever
  remained of the pump or attempt budget. That is a #113 input change on
  the FPR, Scylla and `fpr_lp` arms.
- **Suggested range**: 10–1000. The step limit usually binds first.

---

### `repair_noise` — WalkSAT random-walk probability

- **File**: `src/fpr_core.h` (field of `FprConfig`)
- **Default**: `0.75`
- **Meaning**: Probability of taking a random move rather than a greedy
  (minimum-damage) move, in `walksat_select_move` on a complete
  assignment and in `repair_walk` on a partial one. Paper default is 0.75
  ("the noise parameter is set to p = 0.75 in our implementation").
  Greedy probability = 1 − `repair_noise`. Neither site consults it when
  a zero-damage move exists — the paper takes those greedily.
- **Deviation on the violation measure both sites score with.** Damage,
  and the best-state comparison the soft restart and the end-of-walk
  restore target, sum violation **magnitudes**. §5 says of the
  complete-assignment WalkSAT it generalizes, "In our implementation, we
  use violation count as a measure", in explicit contrast to cumulative
  violation ("for linear constraints the two measures are different") —
  and then defines the partial-assignment case as a magnitude ("we can
  detect whether a constraint is currently violated and *by how much* ...
  the violation of a given constraint is the distance between the
  interval [m_i, M_i] and b_i") and asks for "the increases in violation"
  to be summed. The paper states both, so this is a reading, not a gap:
  we take the magnitude, for the gradient it gives a walk choosing among
  moves none of which satisfies its row outright, and because
  `walksat_select_move` had already made that choice at the leaf. A
  count-based variant would change which move is picked and where the
  walk restarts to.
- **Suggested range**: 0.5–0.95. Lower values (more greedy) can work
  better on structured instances; higher values add diversification on
  hard instances.

---

### `kBox` — artificial bounding box for infinite bounds

- **File**: `src/fpr_core.cpp` (anonymous namespace)
- **Default**: `1e5`
- **Meaning**: When a variable has an unbounded side (lb = −∞ or ub =
  +∞), `boxed_domain` replaces its domain by a box of width `kBox`
  anchored at the finite bound (or `[−kBox, +kBox]` if both sides are
  infinite). Paper specifies `[−100000, +100000]`; anchoring at a finite
  bound is our reading, so a bound beyond 1e5 cannot cross the box.
  Every value FPR picks goes through it: integer value selection, the
  DFS alternative branch and Phase 1's trivially-roundable fixings as
  well as the continuous fill (#174). A domain with both bounds finite
  is untouched.
- **Suggested range**: 1e3–1e6. Smaller values keep the DFS closer to
  the feasible region on unbounded models; larger values allow more
  diverse initial points.

---

### `kPropagateBudgetPerNnz` — per-call matrix-access budget for `PropEngine::propagate`

- **File**: `src/prop_engine.cpp` (anonymous namespace)
- **Default**: `100`
- **Unit**: what `prop_work` (the counter this budget gates) actually
  counts is narrower than "matrix coefficient accesses": once per row
  popped from the worklist, the row's length (`ar_start[i+1] -
  ar_start[i]`), added once. It does **not** count Pass 2's rescan of
  that same range, `update_activities`' per-changed-column scan, or
  `seed_worklist`'s per-changed-column row scan — all real coefficient
  accesses the call makes. The exception is the sorted row
  (`PropEngine::set_sorted_row`, #415), which has no Pass 1: it counts 1
  at the pop and each entry Pass 2 reads. Real accesses per call therefore run roughly
  2-3x the counted `prop_work`, so a `propagate()` call's *counted*
  budget is `kPropagateBudgetPerNnz * nnz` (`nnz` = `ar_start[nrow]` for
  the `PropEngine` instance) but its *actual* matrix-access ceiling is
  higher by that same factor.
- **Scope**: **per call** to `propagate()`, not whole-run. The paper
  (Sect. 6) imposes "a number of matrix accesses of at most 100 times
  the number of nonzeros in the presolved model" as a whole-run
  deterministic stopping rule for the heuristic. That whole-run scope is
  already covered elsewhere — the per-call DFS slice every caller sizes
  from its effort option and the wall-clock `Deadline` (#117) both bound
  the DFS across every `propagate()` call it makes (**not**
  `FprConfig::max_effort`, which is the one-shot `fpr_attempt` wrapper's
  gate and bounds nothing under the lifecycle API — issue #156) — so mapping
  the paper's constant onto a per-call cap is deliberate narrowing, not
  a literal reproduction: this is a safety valve against a single AC-3
  fixpoint pass pathologically failing to converge (see the
  geometric-decay construction in
  `tests/test_prop_engine.cpp`, "budget exhaustion is sound but
  incomplete"). `kPropagateBudgetPerNnz` **borrows** the paper's own
  multiplier as a starting scale, not a literal accounting (see Unit
  above for why the two diverge) — the goal is that one call cannot
  itself consume an entire attempt's budget before any outer gate is
  polled, which a factor-of-2-3 undercount does not threaten.
- Raising this constant **no longer** raises the worst-case indivisible
  unit of work between two wall-clock deadline polls (issue #151). It
  did between #127 and #151 — the 10x raise from `10 * nnz` to
  `100 * nnz` multiplied that unit by the same 10x, because a fixpoint
  could only be stopped by this budget. The fixpoint now polls the clock
  itself on a cadence of its own (`kPropagateDeadlinePollWork`, next
  entry), so the two constants are independent: this one sizes how much
  work a slow fixpoint may do, that one sizes how far past the deadline
  it may run.
- **Meaning on exhaustion** (issue #127): `propagate()` returns
  `PropResult::kBudgetExhausted`, distinct from `kInfeasible` and from
  `kDeadlineExpired`. Every caller must **not** treat exhaustion as a
  pruning verdict — the
  partial fixpoint reached so far is sound (every tightening applied is
  a valid deduction), just incomplete. It used to be folded into a
  single `bool` return that every caller read as "infeasible, prune this
  node", silently discarding feasible subtrees whenever a fixpoint pass
  ran long; it was also `10 * nnz`, not `100 * nnz`, with no comment
  explaining scope or value.
- **Suggested range**: not intended to be tuned down — lowering it
  raises the frequency of `kBudgetExhausted` returns (each one leaves
  the DFS with weaker deductions, not fewer nodes) without changing
  correctness. Raising it moves the safety valve further from the
  attempt/deadline gates that already bound total work.

---

### `kPropagateDeadlinePollWork` — wall-clock poll cadence inside `PropEngine::propagate`

- **File**: `src/prop_engine.cpp` (anonymous namespace)
- **Default**: `256`
- **Unit**: counted `prop_work` — the same counter and the same
  undercount `kPropagateBudgetPerNnz` is denominated in (see its **Unit**
  above: real coefficient accesses run roughly 2-3x the counted figure).
  It is deliberately an **absolute** constant, not a multiple of `nnz`
  and not a fraction of the work budget.
- **Meaning** (issue #151): a fixpoint reads the wall clock once every
  `kPropagateDeadlinePollWork` counted units and returns
  `PropResult::kDeadlineExpired` when the deadline has passed. The poll
  sits at the same point in the loop as the work-budget check — after a
  row's length has been counted (1 for the sorted row, whose entries are
  counted as they are read), before that row is processed — so the
  two truncating exits leave identical engine state, and the soundness
  argument for one is the argument for the other. There is deliberately
  **no poll on entry**: it would put a clock read on every DFS node
  however small its fixpoint, and would let `propagate()` return having
  charged nothing, which is the premise `fpr.cpp`'s no-progress guard
  reasons from.
- **The bound it buys.** One fixpoint cannot run more than
  `kPropagateDeadlinePollWork` plus one row's length in counted units
  past the deadline — roughly 2-3x that in real coefficient accesses —
  **independent of `kPropagateBudgetPerNnz`, and of `nnz` up to that one
  row**. The row term is not slack that could be tuned away: `prop_work`
  grows a whole row at a time and Pass 1/2 treat a row as indivisible,
  so on a model carrying a dense 100k-entry row the residual is ~100k
  counted units, not the few microseconds the constant alone suggests.
  Before #151 the whole figure was one entire `propagate()` call,
  `kPropagateBudgetPerNnz * nnz`, which #127 had just multiplied by ten.
- **Non-pruning, like `kBudgetExhausted`.** Neither truncation is a
  verdict; only `kInfeasible` is. Each caller decides separately what an
  expiry means *there*: the FPR DFS breaks out of the node loop
  immediately (pushing the node back, so the paused stack matches the
  pre-node deadline break), while `sync_changes` and `apply_branch_to_r`
  in `repair_search.cpp` deliberately do not signal it outward — their
  `bool` can only say "prune", and the RepairSearch loop already polls
  the same deadline once per node.
- **Suggested range**: the trade is poll frequency against clock-read
  overhead. **The figures here are estimates, not measurements** — unlike
  the timings elsewhere in this file, nothing in #151 was profiled: a
  clock read is on the order of 20-30 ns against a few microseconds of
  work per 256 counted units, so low single digits of percent on an armed
  fixpoint and exactly nothing on an un-armed one (a null `Deadline` sets
  the cadence counter to `SIZE_MAX`, so no clock is ever read). Lower it
  only if a measured overrun demands it; raise it only with that overhead
  measured.

---

### `kInitialFprConfigs` — curated (strategy, mode) rotation

- **File**: `src/fpr.cpp` (anonymous namespace)
- **Default**: 8 entries — `{BadobjclDfs, Locks2Dfs, Locks2Dive,
  LocksDfsrep, BadobjclDfsrep, RandomDiveprop, LocksRepairSearch,
  DomsizeDfs}`
- **Meaning**: Paper Section 6.3 Class 1 LP-free configs. Each
  `FprWorker` cycles through this list keyed on
  `(worker_idx + attempt_idx) % kNumInitialFprConfigs`. Adding or
  reordering entries changes which strategies are explored first and
  how they interleave across workers.
- **Note**: The full 8×5 (strategy × mode) grid is not used because
  `(kStratDomsize, kRepairSearch)` exposes a latent activity-undo gap
  in `repair_search`'s secondary backtrack (see comment in
  `fpr.cpp:select_config_for_current_attempt`). Widening the rotation
  requires that gap to be fixed first.

---

### `kMaxAttemptsPerCall` — multi-attempt fill cap per call

- **File**: `src/fpr.cpp` (`FprWorker::run_attempt`)
- **Default**: `32`
- **Meaning**: Maximum number of new FPR attempts started within a
  single `run_attempt` call. Guards against degenerate models where
  attempts verdict near-instantly (e.g. `infeasible-mip0`), which
  would otherwise fill the attempt budget purely with
  `fpr_attempt_begin` setup overhead.
- **Suggested range**: 8–64. Larger values let fast workers fill the
  attempt budget completely; smaller values reduce setup churn on
  degenerate models.

---

### `kNumInitialFprConfigs` — size of the curated rotation

- **File**: `src/fpr.cpp`
- **Default**: `8` (derived from `std::size(kInitialFprConfigs)`)
- **Meaning**: Number of distinct (strategy, mode) pairs in the
  `kInitialFprConfigs` rotation. Changing the array changes this
  automatically.

---

### `kCliqueTightnessTol` — Fig. 3 clique-tightness tolerance

- **File**: `src/clique_cover.h`
- **Default**: `1e-6`
- **Meaning**: How far the sum of a clique's literal values in the
  reference LP solution may sit from 1 and still count as tight, in the
  `cliques2` variable ranking (paper Fig. 3 line 24, which tests exact
  equality). A clique that is not tight contributes nothing to the
  order; its members reach it through the formulation-order tail.
- **Two-sided on purpose**: a one-sided `sum >= 1 - tol` is equivalent
  only on cliques that are rows of the model, where LP feasibility caps
  the literal sum at 1. This pass iterates the whole clique table,
  which also holds merged and lifted cliques bounded by no single row,
  and those can exceed 1 at a given LP point.
- **Suggested range**: 1e-9–1e-4, and it should track the LP solver's
  own feasibility tolerance rather than move independently.

---

## FPR-LP (`fpr_lp`)

### `kHardRandomizationLimit` — per-worker hard attempt restart cap

- **File**: `src/fpr_lp.cpp` (`LpFprWorker`)
- **Default**: `50`
- **Meaning**: After this many *soft randomizations* — not attempts — the
  worker **retires** (`finished_ = true`) and stops taking attempts at
  all. The counter it reads is `randomizations_without_improvement_`,
  bumped once per `kStaleAttemptThreshold` trigger and never reset, which
  is why it is the *hard* cap sitting above the soft one: the soft
  threshold clears `attempts_without_improvement_` on every trigger, so
  without a second counter the worker could switch arms forever. It does
  not force a new seed, and it is not a per-attempt count; the entry said
  both until this was corrected.
- **Suggested range**: 20–200.

---

### `kStaleAttemptThreshold` — staleness trigger for randomization

- **File**: `src/fpr_lp.cpp` (`LpFprWorker`)
- **Default**: `3`
- **Meaning**: Number of consecutive stale attempts before incrementing
  the randomization counter. Lower values trigger diversification
  sooner.
- **Suggested range**: 1–10.
- **The coupling with the FPR leaf rule was examined and accepted** (#157).
  Six of the ten arms are `dive` or `diveprop`, and whether an attempt
  reports feasibility is decided by `fpr_attempt_finish`'s point re-check
  over every row — so an attempt that never reached a complete assignment
  (`!found_complete`, which skips Phase 3) has strictly fewer chances to
  come back feasible than one that did. That asymmetry is real, and it runs
  *toward* the dive arms rather than away from them: a dive fixes one column
  per node and reaches its leaf inside the `ncol + 1` node limit, where a
  backtracking arm's normal ending is the node limit or the one-shot effort
  gate. It is also mostly older than #124, whose contribution here is the
  `diveprop` half alone — a refuted `diveprop` used to end the attempt
  outright and so reached Phase 3 never, and letting it finish the dive is
  Fig. 1's own behaviour. Three things make the coupling benign rather than
  a defect in the signal. (1) No path is left where a leaf rule discards an
  attempt that searched: since #155 every failure return carries an integral
  point, and the verdict on it is that same row re-check for all ten arms.
  (2) This counter is **per worker, not per arm**, and the trigger re-rolls
  `arm_idx_` uniformly over the whole pool — it retires no arm, and it may
  re-draw the arm it just left — so a lower feasibility rate on some arms
  cannot compound into arm starvation; all ten stay reachable for the life
  of the dispatch, and only `kHardRandomizationLimit` retires anything, that
  being the worker. (3) For the same reason "retirement counts per arm", the
  measurement the issue asked for, is not a quantity this code produces:
  after the first re-roll the counter mixes attempts taken under different
  arms, and it is cleared on every trigger. None was taken. If this gate is
  ever revisited, the thing to make per-arm first is the counter.

---

### `kNumLpArms` — total LP-dependent FPR arms

- **File**: `src/fpr_lp.cpp`
- **Default**: `10`, derived from `kLpArmTable`'s size — 4 Class 2 arms
  (zero-obj analytic center), 3 Class 3a arms (zero-obj simplex vertex:
  `zerolp` x2 plus `cliques2`, moved here from Class 3b by issue #128 to
  match the paper's Sect. 4.1 definition), 3 Class 3b arms (full-obj LP:
  `lp` x3).
- **Meaning**: Total number of LP-arm configs across Classes 2, 3a, 3b.
  Workers are assigned `w % kNumLpArms`; excess workers wrap around
  with distinct seeds. Each arm's `(strategy, mode)` pair and its required
  reference class (`LpRefClass`) travel together in one `LpArmInfo` record
  in `kLpArmTable`, so the arm-to-class assignment cannot drift from the
  strategy it names — `tests/test_fpr_lp.cpp` ("fpr_lp: every LP arm's
  reference class matches what its strategy needs") asserts that mapping.
  A second mapping, `ref_class` to the actual pointer (`select_ref` in
  `src/fpr_lp.cpp`, declared in `src/fpr_lp_arms.h`), is tested
  separately ("fpr_lp: select_ref returns the pointer its LpRefClass
  names") and has no `default` case, so `-Werror=switch`
  (`CMakeLists.txt`) fails the build if a future `LpRefClass` enumerator
  is added without a case for it. A cold review of the first version of
  this fix found that a single test over `kLpArmTable` alone left the
  class-to-pointer mapping unguarded — both mappings now need their own
  test for the whole binding to hold.

---

## LocalMIP

### `kScoreTol` — score-comparison epsilon for candidate scoring

- **File**: `src/local_mip_caches.h`
- **Default**: `5e-7`
- **Meaning**: Tolerance for comparing two accumulated candidate
  *scores* (Defs 5-10: sums of per-row integer constraint weights, an
  objective-improvement flag, a bonus) for a numerically meaningful
  difference — floating-point summation noise, not a feasibility
  question, and not a violation-magnitude question either (that is
  `kViolDeltaTol`, immediately below — a score has no relationship to a
  row's activity or bounds). **Not** used to decide whether a row is
  violated: that question — set membership in `violated`/`satisfied`,
  the worker's submission gate, `WorkerCtx::is_violated`, and the
  branch `compute_tight_delta` rounds on — is answered everywhere in
  LocalMIP by HiGHS's own runtime `feastol`
  (`mipsolver.mipdata_->feastol`, not a tunable in this file). Until
  issue #148, this constant (then named `kViolTol`) answered *both*
  the violation and the score-comparison question at once, at a value
  (5e-7) tighter than HiGHS's default `feastol` (1e-6) — a row violated
  by an amount in between landed in the `violated` set but was scored
  by the tight-move operator as already satisfied, so it never got a
  repairing candidate, and the worker's submission gate refused
  solutions HiGHS's own `trySolution` would accept. See the comment at
  this constant's definition for the full account.
- **Suggested range**: 1e-9–1e-5. Too large risks discarding real score
  differences as noise; too small risks treating floating-point summation
  noise as a real difference. This range is specific to score units —
  do not carry a tuned value over to `kViolDeltaTol`, which lives in
  row-activity units instead.

---

### `kViolDeltaTol` — violation-magnitude noise floor for scoring

- **File**: `src/local_mip_caches.h`
- **Default**: `5e-7`
- **Meaning**: Given two violation *magnitudes* for the same
  already-violated row (before and after a candidate move, both from
  `row_violation`/`compute_violation`), the tolerance for deciding
  whether the magnitude changed by more than floating-point summation
  noise — i.e. whether the move meaningfully reduced or worsened the
  violation (`compute_candidate_scores`'s Def 6 still-violated branch,
  `local_mip_search.cpp`). A row-activity quantity, in the same units
  as `feastol`, but answering "did this change" rather than "is this
  violated" (that question stays `feastol`'s alone) — so it is kept
  separate from both `feastol` and `kScoreTol` (issue #148 follow-up:
  this constant used to be `kScoreTol` here too, which read correctly
  only because the two questions happen to share a value today; tuning
  `kScoreTol` toward its own suggested range without a matching change
  here would have silently moved this threshold as a side effect).
- **Suggested range**: 1e-8–1e-6, and generally at or below `feastol`
  — this constant only fires on rows already known violated, so a value
  approaching `feastol` starts treating real sub-feastol progress as
  noise.

---

### `kRestartInterval` — steps between weight-based restarts

- **File**: `src/local_mip_caches.h`
- **Default**: `200000`
- **Meaning**: Every `kRestartInterval` steps (measured in search
  iterations) the worker restarts, alternating between re-initialising
  from the best known solution and from a random assignment, and clearing
  both tabu arrays. It does **not** reset the constraint weights — an
  earlier version of this entry said it did. Higher values allow more
  exploration before restarting.
- **Suggested range**: 50000–500000.

---

### `kTermCheckWork` — termination check cadence

- **File**: `src/local_mip_caches.h`
- **Default**: `65536`
- **Meaning**: Counted units of `WorkerCtx::effort` between checks of the
  solve's wall-clock deadline (`ExecutionContext::past_deadline()`) in
  `LocalMipWorker::run_attempt`'s search loop. Finer values add a
  `clock_gettime` per interval but bound the overshoot more tightly.
- **Suggested range**: 4096–1048576.
- **Note**: until #114 this cadence was defined, documented here, and
  referenced nowhere — LocalMIP had no sub-attempt deadline check at all,
  and the `docs_parameter_references` gate passed because it verifies that
  a documented symbol *exists*, not that anything uses it. The cadence is
  the reason the check is affordable: a clock read per inner iteration was
  measured at ~3% of total instruction refs on small instances, which is
  why the check was originally declined.
- **Note**: it was `kTermCheckInterval`, **1000 local-search steps**, until
  #162, and that spelling is what made it not a bound. A step is not a unit
  of bounded size: in feasible mode every `kFeasibleRecheckPeriod`-th step
  calls `WorkerCtx::full_recheck`, which charges one `nnz`, so the wall
  time a fixed step count buys grows with the model while the constant does
  not. Measured on `savsched1` (1.4M nonzeros), a presolve-only LocalMIP
  dispatch overran a 15 s limit by **46.1 s** and a 30 s limit by **46.4 s**
  — the same residual at both, which is the signature of a bound the limit
  cannot shorten — while polling 49 times, every poll landing before the
  deadline and the batch between the last two spanning it. On the work
  cadence the same runs end 0.11 s and 0.14 s past their limits. This is
  the argument #151 made about `PropEngine::propagate` one heuristic over,
  and it has the same answer: pace the poll on charged work, so a cheap
  step on a small model still polls rarely while an expensive one polls
  after essentially every step, and the residual is one step plus this
  constant whatever the model looks like. Pinned by "deadline: LocalMIP
  polls the clock on a work cadence, not a step count" in
  `tests/test_deadline.cpp`, which asserts that no attempt charges
  `kTermCheckWork` plus one loop pass or more between two polls (or after
  its last one), `max_gap < kTermCheckWork + max_iteration`, off the
  `local_mip::deadline_poll_counters()` seam. It is not
  `polls * kTermCheckWork >= effort`: each gap overshoots the constant by
  up to one pass, and the overshoots add up (#173). The case reads **no
  clock**, and its fixture runs with no time limit — the overrun it
  prevents is wall-clock, but a timing assertion on a bundled instance
  could neither see the defect (all of them are three orders of magnitude
  too small) nor survive `ctest -j$(nproc)`.

---

### `kActivityPeriod` — weight smoothing period

- **File**: `src/local_mip_caches.h`
- **Default**: `100000`
- **Meaning**: Interval (in steps) at which the worker rebuilds its
  incrementally-maintained search state from the current solution, as a
  guard against accumulated floating-point drift. It has nothing to do
  with weight smoothing — an earlier version of this entry described it
  as the PAWS smoothing period; smoothing is driven by `kSmoothProb` and
  is evaluated at every local optimum, not on this interval.
- **Suggested range**: 10000–500000.

---

### `kSmoothProb` — PAWS smoothing probability

- **File**: `src/local_mip_caches.h`
- **Default**: `3e-4`
- **Meaning**: Probability applied each step of choosing to smooth
  (weaken) constraint weights rather than strengthen them (paper §4.1
  PAWS update). With probability `1 - kSmoothProb` the algorithm
  strengthens weights on violated constraints; with `kSmoothProb` it
  weakens weights on satisfied constraints.
- **Suggested range**: 1e-5–1e-2.

---

### `kBmsConstraints` — BMS sample size (violated constraints)

- **File**: `src/local_mip_caches.h`
- **Default**: `12`
- **Meaning**: Number of violated constraints selected as the "best"
  (by weight) from a preliminary sample of `kBmsConstraints * 3`
  candidates. Determines the scope of the move search.
- **Provenance**: BMS (Best from Multiple Selections) appears **nowhere
  in the paper** — Algorithm 2 enumerates all violated constraints. It
  does appear in the authors' published implementation
  (<https://github.com/shaowei-cai-group/Local-MIP>), which samples
  constraints and operations exactly this way. An earlier version of this
  entry credited "the paper's BMS operator"; the sampling is
  reference-faithful, not paper-faithful.
- **Suggested range**: 4–32.

---

### `kBmsBudget` — BMS candidate variable budget

- **File**: `src/local_mip_caches.h`
- **Default**: `2250`
- **Meaning**: Maximum number of variable–move candidates evaluated per
  infeasible step from the BMS violated-constraint sample. Caps the
  inner candidate-generation loop.
- **Suggested range**: 500–10000. Higher values improve move quality at
  the cost of more coefficient accesses per step.

---

### `kBmsSatCon` — satisfied-constraint BMS sample count

- **File**: `src/local_mip_caches.h`
- **Default**: `1`
- **Meaning**: Number of randomly sampled satisfied constraints used in
  Phase 2 of `infeasible_step` (paper Algorithm 2, lines 7–8). Raises
  move diversity at the cost of more coefficient access.
- **Suggested range**: 1–5.

---

### `kBmsSatBudget` — satisfied-constraint variable budget

- **File**: `src/local_mip_caches.h`
- **Default**: `80`
- **Meaning**: Maximum variable–move candidates generated from the
  satisfied-constraint sample per step (Phase 2 cap).
- **Suggested range**: 20–500.

---

### `kBoolFlipBudget` — Boolean flip scan budget

- **File**: `src/local_mip_caches.h`
- **Default**: `5000`
- **Meaning**: Maximum number of binary variables scanned for flipping
  in Phase 3 of `infeasible_step` (paper Algorithm 2, lines 9–11).
  When there are fewer than `kBoolFlipBudget` binary variables all are
  scanned; otherwise a random-offset window of this size is used.
- **Suggested range**: 500–20000.

---

### `kEasyBudget` — random easy-move fallback count

- **File**: `src/local_mip_caches.h`
- **Default**: `5`
- **Meaning**: Number of randomly chosen variables tried in the Phase 6
  "easy moves" fallback (engineering extension to Algorithm 2). Provides
  a last-resort candidate when all earlier phases fail.
- **Suggested range**: 1–20.

---

### `kTabuBase` — base tabu tenure

- **File**: `src/local_mip_caches.h`
- **Default**: `3`
- **Meaning**: Minimum number of steps a variable's move direction is
  forbidden after being flipped (tabu tenure base). Actual tenure is
  `kTabuBase + uniform(0, kTabuVar)`.
- **Suggested range**: 1–20.

---

### `kTabuVar` — tabu tenure random variation

- **File**: `src/local_mip_caches.h`
- **Default**: `10`
- **Meaning**: Range of randomness added to the tabu tenure:
  `tabu_len = kTabuBase + rng() % kTabuVar`. Higher values make tenure
  more variable, diversifying the search.
- **Suggested range**: 0–50.

---

### `kFeasibleRecheckPeriod` — feasibility recheck interval

- **File**: `src/local_mip_caches.h`
- **Default**: `100`
- **Meaning**: Number of feasible-mode steps between full LHS rechecks
  (`full_recheck`). Incremental updates keep the LHS cache consistent
  between rechecks; full rechecks guard against accumulated floating-
  point drift. Lower values are safer; higher values reduce overhead.
- **Suggested range**: 10–1000.

---

### `kFeasiblePlateau` — feasible-mode plateau detection threshold

- **File**: `src/local_mip_caches.h`
- **Default**: `5000`
- **Meaning**: Number of feasible-mode steps without an improving move
  before triggering a random-walk perturbation (engineering extension to
  paper §4.1). After `kFeasiblePlateau` plateau steps the worker
  perturbs its solution and resets weights to escape the local optimum.
  A "step" here means an iteration in which a candidate move was
  actually applied (issue #129): a failed lift that falls through to
  Algorithm 2's candidate search and finds nothing at all does not
  advance this counter, so it no longer inflates on a true no-op.
- **Suggested range**: 1000–20000.

---

### `kFeasibleMaxRandomWalks` — perturbation cap per worker

- **File**: `src/local_mip_caches.h`
- **Default**: `20`
- **Meaning**: Maximum number of random-walk perturbations a single
  worker may attempt before declaring itself finished. Prevents infinite
  looping on pathological instances where perturbation cannot break the
  plateau.
- **Suggested range**: 5–100.

---

### `kEpsZero` — numerical zero threshold

- **File**: `src/local_mip_caches.h`
- **Default**: `1e-15`
- **Meaning**: Values with absolute magnitude below `kEpsZero` are
  treated as zero throughout LocalMIP (objective coefficients, move
  deltas). Changing this can affect which variables are considered
  cost-free.

---

### `kPerturbBinaryFraction` — binary perturbation probability

- **File**: `src/local_mip_worker.h`
- **Default**: `0.2`
- **Meaning**: Probability that any given integer variable is perturbed
  during a random-walk perturbation step. For binary variables: flip
  with this probability. For general integers: shift by a random amount
  within the domain with this probability. Applies to both LocalMIP's
  `perturb_solution` and Scylla's `pump::perturb`.
- **Suggested range**: 0.05–0.5.

---

### `kConstructionEffortFraction` — cold-start construction budget fraction

- **File**: `src/local_mip_construction.h`
- **Default**: `0.10`
- **Meaning**: Fraction of the total worker effort budget allocated to
  the Phase B greedy construction sweep (cold-start, when neither FJ
  nor FPR has produced an incumbent). 10% leaves the bulk of the budget
  for the search loop. Phase A (zero-start) is always performed before
  this.
- **Suggested range**: 0.05–0.20. Raise if the greedy sweep reliably
  produces a tighter starting point worth the cost; lower if
  construction rarely helps on your instance set.

---

### `kMaxTightPerVar` — tight-delta candidate limit per variable

- **File**: `src/local_mip_construction.cpp` (anonymous namespace)
- **Default**: `4`
- **Meaning**: Maximum number of currently-violated rows from which a
  "tight delta" candidate is derived for each variable during the
  construction sweep. Caps the per-variable candidate-generation cost
  at O(col_nnz) coefficient accesses.
- **Suggested range**: 2–10.

---

## Scylla (Feasibility Pump)

### `kAlpha` — objective blending decay factor

- **File**: `src/pump_common.h`
- **Default**: `0.9`
- **Meaning**: Per-iteration multiplicative decay applied to `α_K` in
  the modified objective `α_K * c + (1 - α_K) * rounding_term` (Mexi
  et al. 2023 Algorithm 1.1). Smaller values decay the original
  objective faster, biasing the pump toward pure integrality rounding.
- **Suggested range**: 0.8–0.99.

---

### What `ε` actually controls

`kEpsilonInit` / `kBeta` / `kEpsilonFloor` are one schedule over one
quantity: the pump's PDLP stopping error `ε`, which Mexi et al. Sect. 2.2
describes as "a maximum error `ε` on the primal and dual feasibilities".

`ContestedPdlp::solve_locked` writes that value, on **every** solve, to
exactly one HiGHS option — `kkt_tolerance` — and cuPDLP-C resolves it into
**all three** parameters its termination check reads:

| cuPDLP-C parameter | quantity | normally from |
|---|---|---|
| `D_PRIMAL_TOL` | primal residual | `primal_feasibility_tolerance` |
| `D_DUAL_TOL` | dual residual | `dual_feasibility_tolerance` |
| `D_GAP_TOL` | duality gap | `pdlp_optimality_tolerance` |

All three, because cuPDLP-C terminates on their conjunction — relaxing a
subset relaxes nothing. Until #140 only `pdlp_optimality_tolerance` was
written, so the two tolerances the paper names sat at the HiGHS default
`kDefaultKktTolerance` (1e-7) on every solve and the schedule bought only
the gap term.

**LP presolve is off on the shared instance** (#153), so the paragraphs
below describe the evidence that produced the `kkt_tolerance` route rather
than a live description of the code path. `ContestedPdlp`'s constructor
writes `presolve` = `off`; see "Why the shared PDLP instance never
presolves" at the end of this section for the reason, which is the pump's
warm start and not the cost of presolving.

**Why the `kkt_tolerance` route and not the three options directly.** The
two feasibility options are not private to the PDLP solve. When this
evidence was gathered, `Highs::run` presolved the wrapped instance on every
solve, and `HPresolve` reads both options verbatim in roughly a hundred
places. At `ε = 0.01` that changes what presolve *does* —
`weaklyDominatedCol` fixes every column whose dual bound falls in the
widened band to a bound — so writing them solved a different LP rather than
the same LP loosely. Measured presolve dimensions, `highs --solver=pdlp`:

| instance | default | `primal=dual=1e-2` | `kkt_tolerance=1e-2` |
|---|---|---|---|
| `afiro` | 7 / 10 / 28 | 8 / 11 / 30 | 7 / 10 / 28 |
| `25fv47` | 666 / 1434 / 9659 | 663 / 1427 / 9623 | 666 / 1434 / 9659 |

`kkt_tolerance` is resolved into the feasibility thresholds only as
function-local variables inside HiGHS's KKT checks; nothing writes it back
into the option fields `HPresolve` reads. So it reaches cuPDLP-C's three
parameters and left LP presolve bit-identical.

**Two of the route's three reasons survive presolve being off, and they are
enough.** The "writing those two options presolves a different LP" argument
is now moot — presolve does not run. What stands is (1) KKT-consistency,
the paragraph two below: HiGHS's own KKT accounting resolves five of its
thresholds from `kkt_tolerance`, so writing that one constant keeps the
accounting consistent with the solve, and three explicit writes would give
that up for nothing; and (2) detectability, immediately below. The route is
kept on those, not re-derived from presolve.

The cost of the route is that it depends on an upstream "if changed from
its default" branch, which is the cross-version fragility the HiGHS-bump
guidance warns about. That is why `tests/test_contested_pdlp.cpp` asserts
the *effect* (a looser `ε` takes strictly fewer PDLP iterations) and not
just the option name: a removed or re-conditioned branch fails the suite
instead of silently reverting the pump to fixed tolerances. Its recorded
flugpl iteration counts moved when presolve went off — loose / tight /
untouched are 200 / 840 / 760 where they were 80 / 1160 / 840 on the
reduced LP — because the LP being solved is now the unreduced one. The
ordering is what that case asserts; the magnitudes are recorded beside it
so a future move is read as a change of LP and not as a regression.

One consequence to know: HiGHS's own KKT accounting also resolves five of
its thresholds from `kkt_tolerance`, and it demotes `kOptimal` to
`kUnknown` on excessive relative violation. This route keeps that check
*consistent with the solve*, since both read the same constant — a second
reason to prefer it. Measured at 1e-2, the three-option route demotes to
`Unknown` on both `afiro` and `25fv47`; the `kkt_tolerance` route reports
`Optimal`, exactly as the untouched default does. It remains
`ε`-dependent in principle and `SolveResult::model_status` is a public
field, so a future caller testing `== kOptimal` should account for it,
though it is benign either way: `ScyllaWorker::absorb_fresh_solve` retires
a chain on `kError` and `kInfeasible` alone.

`kkt_tolerance`'s domain is `[1e-10, kHighsInf]`, so every value the
schedule produces is in range and nothing is clamped.

### Why the shared PDLP instance never presolves

`ContestedPdlp`'s constructor writes `presolve` = `off` (#153). The reason
is **the pump's warm start**, not the cost of presolving.

`Highs::optimizeModel` cannot take its presolve-skip branch under
`solver=pdlp` — the branch is `(unconstrained_lp || has_basis ||
without_presolve) && solver_will_use_basis`, and `solver_will_use_basis` is
false for anything but `simplex` and `choose` — so at default options every
one of the thousands of solves a dispatch performs ran `runPresolve`. On
`kReduced` HiGHS then calls `solveLp(reduced_lp, ...)`, which builds its
solver object around the **full-model** solution object; `solveLpCupdlp`
resizes that solution to the *reduced* LP's dimensions
(`col_value.resize(lp.num_col_)`, `row_dual.resize(lp.num_row_)`) and passes
`value_valid` / `dual_valid` through unchanged, and `PDHG_PreSolve` reads the
truncated prefix as its hot start. A reduced LP's column *k* is original
column *≥ k*, so the previous iterate we hand `setSolution` — the whole
point of a pump chain — landed on the wrong columns and rows. Upstream's
own hot-start tests (`check/TestPdlp.cpp`, `pdlp-restart-lp` and
`pdlp-restart-add-row`) all set `presolve=off`, so the combination we were
in is untested there.

The reduction is real on our models. Measured with `--solver=pdlp
--solve_relaxation=true presolve=on`:

| instance | production pump LP (relaxation of the MIP-presolved model) | test-fixture pump LP (raw relaxation) |
|---|---|---|
| `flugpl` | Not reduced | reduced (14 cols, −4) |
| `lseu` | Not reduced | reduced |
| `gt2` | Not reduced | reduced |
| `egout` | reduced (26 cols, −16) | reduced |
| `bell5` | reduced (82 cols, −16) | reduced (85, −19) |
| `p0548` | reduced (380 cols, −5; nnz −89) | reduced (538, −10) |

So the defect was live on half the A/B set in production and on every
bundled instance in the suite — which is why the two new cases in
`tests/test_contested_pdlp.cpp` can pin it at all: `build_bare_mipsolver`
turns HiGHS presolve off, so the LP the fixture wraps is the raw relaxation.
"the shared instance never presolves" reads the status back through
`ContestedPdlp::presolve_status_for_test()`, and "a warm start at the
previous optimum reaches cuPDLP-C intact" pins the effect — a start already
inside `ε` terminates at `nIter == 0`, where with presolve on the same
fixture takes 120 warm iterations against 80 cold, i.e. the warm start costs
*more* than a cold one.

Turning it off is well defined here: `runPresolve` returns `kNotPresolved`
immediately, `optimizeModel` solves the model directly, there is no
postsolve step, and `getSolution()` is the solver's output in the full
column space — which is what `absorb_fresh_solve` already stores and what
`ScyllaWorker` already asserts on.

Three things to carry forward.

- The issue behind this framed the LP as having a structure that never
  changes between solves. That is not quite true: `weaklyDominatedCol` and
  friends read the objective, and the pump rewrites the costs every round,
  so the *reduced* LP could differ from round to round even with the matrix
  fixed. It only strengthens the case.
- **Throughput and time-to-first-incumbent were never measured, and issue
  #161 was closed unmeasured.** Presolve may well have been earning its cost
  by shrinking what the projection iterates over, but the comparison needed a
  second build whose warm start is truncated into the reduced column space —
  the defect this change removes — so the number it produced would have
  described an LP nothing can go back to solving, not a throughput target.
  Nothing branches on it: the decision here rests on fidelity, and the #113
  Scylla arm is calibrated on the shipped binary either way. What *has* been
  measured is a different quantity, and must not be read as an answer to this
  one: charged effort over a whole clock-bound dispatch, roughly 2x on
  `gesa2` (see `bench/ablation_effort/README.md`). Charged Scylla effort per
  round is `pdlp_iters * nnz`, and both inputs moved — the warm start now
  works, and the LP being iterated over is no longer the smaller one — so the
  #113 Scylla arm moves on its unit axis again, in a direction that is
  recorded per dispatch and unmeasured per round.
- **The surviving design option is not "put presolve back".** If the pump's
  LP cost ever needs recovering, the shape that keeps the warm start intact
  is to presolve *once* in the wrapper and keep the pump in the reduced space
  for the life of the instance, mapping the iterate ourselves — and that
  would be measured against the shipped binary, not against the truncated
  arm #161 asked for.
- The truncation lives in upstream `solveLpCupdlp`. A future HiGHS that maps
  a user solution into the reduced space would make presolve safe here
  again, but the decision should still rest on the argument above unless it
  is re-measured.

---

### `kEpsilonInit` — initial PDLP tolerance

- **File**: `src/pump_common.h`
- **Default**: `0.01`
- **Meaning**: Starting value of the PDLP stopping error `ε` (all three
  cuPDLP-C parameters above, via `kkt_tolerance`). Each iteration it decays by `kBeta` until it reaches
  `kEpsilonFloor`. Larger initial values allow faster but less accurate
  early solves — the returned `x_bar` is a rounding guide for
  fix-and-propagate, not a solution that is submitted, so a loose early
  iterate is cheap rather than wrong.
- **Suggested range**: 1e-4–0.1.

---

### `kBeta` — PDLP tolerance decay factor

- **File**: `src/pump_common.h`
- **Default**: `0.98`
- **Meaning**: Per-iteration multiplicative decay applied to the PDLP
  stopping error `ε`. The sequence is `ε_{K+1} = max(kBeta * ε_K,
  kEpsilonFloor)`. Closer to 1.0 means slower tightening.
- **Suggested range**: 0.9–0.999.

---

### `kEpsilonFloor` — minimum PDLP tolerance

- **File**: `src/pump_common.h`
- **Default**: `1e-8`
- **Meaning**: Floor value for the PDLP stopping error `ε`. Once `ε` decays
  to this level it stays there for the remainder of the pump. It is one
  order of magnitude below HiGHS's own default tolerance
  (`kDefaultKktTolerance` = 1e-7), so a converged pump solves *more*
  accurately than a stock PDLP call, not less.
- **Suggested range**: 1e-10–1e-6.

---

### `mip_heuristic_scylla_cuopt_pump` — the cuOpt pump variant

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `false` — ships off. #302 measured it against Mexi's pump at
  a primal-integral ratio of 0.984 [0.949, 1.020] (25 instances, 60 s, 3
  seeds, GPU build): indistinguishable, and neither pump produced an
  improving incumbent in any of those solves. Scylla itself ships off,
  and turning it on was about 2.1x worse than main on the same list.
- **Meaning**: Read by `scylla::run` and `ScyllaWorker`, so it does nothing
  unless `mip_heuristic_scylla_effort` is above zero. On, the pump projects
  cuOpt's way (L1 distance, the tolerance schedule, the rounded warm start)
  and handles cycles and failed roundings cuOpt's way (#290-#298); the
  constants below apply only then. Off is Mexi's pump byte for byte.
  `docs/method.md`, scylla, has the deviations.

---

### `mip_heuristic_scylla_pdlp_per_worker` — one PDLP per Scylla worker

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `false`. It is not measured yet; the before/after timing is
  #410's.
- **Meaning**: Read by `scylla::run`, so it does nothing unless
  `mip_heuristic_scylla_effort` is above zero. On, each worker gets its own
  `ContestedPdlp`, built on the dispatching thread with the rest of the
  setup. No worker then waits on another's solve or rounds a peer's
  snapshot, and its own counters are charged its PDLP effort in full rather
  than `÷ N`. Each instance's PDLP iteration cap is `compute_pdlp_iter_cap`
  of the budget's `1/N` share, since N solves now run at once and none is
  stopped mid-way by the budget. The cap's floor of 100 iterations still
  wins over a small share (effort 1 at 16 workers gives 16), and N capped
  solves can then spend more than the dispatch's budget. Each instance holds its own copy of the LP
  and its iterates, and builds it itself, so the uncharged setup is N times
  the shared one's.
  At `threads=1` there is one worker either way, so on and off run the same
  draws. A build with the GPU PDLP (`CUPDLP_GPU`) ignores the option and
  keeps one shared instance.
- **Recorded reading**: the stall ceiling stays the dispatch's
  `budget.stale` (#111), so a worker with its own instance retires after
  that much unproductive PDLP effort of its own: N times fewer rounds than
  under the shared `÷ N` charge. Dividing the ceiling by N as well would
  retire a chain after about one pump round.

---

### `kAlphaInit` / `kAlphaDecay` — cuOpt projection's objective weight

- **File**: `src/pump_common.h` (namespace `pump::cuopt`)
- **Default**: `0.99` / `0.9`
- **Meaning**: Only with `mip_heuristic_scylla_cuopt_pump` (#290). The
  projection's cost is `(1-a)/‖dist‖₂·dist + a/‖c‖₂·c`; `a` starts at
  `kAlphaInit`, is multiplied by `kAlphaDecay` before every projection,
  and goes back to `kAlphaInit` when the worker's own offer improves the
  incumbent. Taken from cuOpt's feasibility pump; replaces `kAlpha` in the
  variant.
- **Suggested range**: `kAlphaInit` 0.9–1.0, `kAlphaDecay` 0.8–0.99.

---

### `kIntegralFracLoose` / `kIntegralFracMid` / `kIntegralFracTight`, `kTolLoose` / `kTolMid` / `kTolTight` / `kTolFirst` — cuOpt projection's PDLP tolerance

- **File**: `src/pump_common.h` (namespace `pump::cuopt`)
- **Default**: thresholds `0.80` / `0.93` / `0.97`; tolerances `0.1` /
  `0.01` / `1e-3`; `kTolFirst` = `kTolLoose`
- **Meaning**: Only with `mip_heuristic_scylla_cuopt_pump` (#290). The next
  solve's `ε` (the same `kkt_tolerance` write as the Mexi schedule) is
  read from the fraction of the last LP point's integer columns that are
  integral within the MIP feasibility tolerance: below `kIntegralFracLoose`
  → `kTolLoose`, below `kIntegralFracMid` → `kTolMid`, below
  `kIntegralFracTight` → `kTolTight`, else `kEpsilonFloor` (where cuOpt
  uses its absolute tolerance). The first solve has no point and uses
  `kTolFirst`. Replaces `kEpsilonInit` / `kBeta` in the variant.
- **Suggested range**: thresholds in (0, 1), increasing; tolerances
  decreasing.

---

### `kAssignmentRing` / `kAssignmentCheckStep` — cuOpt variant's assignment cycle

- **File**: `src/pump_common.h` (namespace `pump::cuopt`)
- **Default**: `30` / `0.005`
- **Meaning**: Only with `mip_heuristic_scylla_cuopt_pump` (#295). Every
  infeasible rounding of a fresh round enters a ring of the last
  `kAssignmentRing` roundings (stored as hashes of their integer columns);
  once alpha has nearly stopped moving, `a/kAlphaDecay - a <
  kAssignmentCheckStep` (`a` below about 0.045), a rounding already in the
  ring is a cycle and is perturbed. Both from cuOpt's feasibility pump
  (`cycle_detection_length`, the alpha-difference gate); the gate keeps the
  check off while the objective still moves enough between rounds to leave
  a repeated rounding.
- **Suggested range**: ring 10–100; step 0.001–0.05.

---

### `kDistanceWindow` / `kDistanceCycleRatio` — cuOpt variant's distance cycle

- **File**: `src/pump_common.h` (namespace `pump::cuopt`)
- **Default**: `70` / `0.1`
- **Meaning**: Only with `mip_heuristic_scylla_cuopt_pump` (#295). Each
  fresh round records the L1 distance over the integer columns from the
  new LP point to the rounding its projection was pulled toward. Once the
  last `kDistanceWindow` are recorded, a round whose distance `cur` has
  `avg - cur < kDistanceCycleRatio * avg` (`avg` over the previous ones)
  has stopped closing in: a cycle, which perturbs the rounding if it is in
  the assignment ring and clears the distances. cuOpt's `first_stage_kk`
  and `cycle_distance_reduction_ration`.
- **Suggested range**: window 20–200; ratio 0.01–0.3.

---

### `kPerturbProbability` — cuOpt variant's perturbation rate

- **File**: `src/pump_common.h` (namespace `pump::cuopt`)
- **Default**: `0.1`
- **Meaning**: Only with `mip_heuristic_scylla_cuopt_pump` (#295). On a
  cycle each integer column is redrawn, with this probability, to a
  uniform integer in its bounds (a window of `kInfBoundShiftWindow` around
  its value when a bound is infinite or huge). cuOpt's `perturbate`
  `change_ratio`; replaces `kPerturbFraction` in the variant.
- **Suggested range**: 0.02–0.3.

---

### `kFjEscapeSeconds` — cuOpt variant's FJ cycle escape limit

- **File**: `src/pump_common.h` (namespace `pump::cuopt`)
- **Default**: `3.0`
- **Meaning**: Only with `mip_heuristic_scylla_cuopt_pump` (#297). On a
  cycle, FJ runs from the rounding for `kFjEscapeSeconds *
  ruin_repair::kRepairEffortPerSecond` effort, capped by what is left of
  the attempt and of the worker's budget, before any perturbation. cuOpt's
  `run_fj_cycle_escape` gives FJ 3 s; converted at FJ's laptop-measured
  rate, as ruin-and-repair converts its own cuOpt seconds, so the escape is
  reproducible. FJ is held to that budget (#309, `FjWorker::hold_to_budget`):
  it searches that much past its setup (two passes over FJ's nonzeros) and
  stops within one FJ step of it.
- **Suggested range**: 0.5–5.

---

### `kFailedRoundingFjRatio` — cuOpt variant's FJ share on a failed rounding

- **File**: `src/pump_common.h` (namespace `pump::cuopt`)
- **Default**: `0.2`
- **Meaning**: Only with `mip_heuristic_scylla_cuopt_pump` (#298). Each
  failed fresh round adds this fraction of its projection (PDLP) and
  rounding effort to an FJ credit; once the credit reaches
  `kFjCallbackEffort`, FJ runs from that round's rounding and spends it.
  cuOpt's `test_fj_feasible` gives FJ 0.2 of every failed round's time; the
  credit keeps that share in aggregate, since this FJ run keeps upstream's
  callback period (#309) and cannot stop sooner than it.
- **Suggested range**: 0.05–0.5.

---

### `kCutRelativeMargin`, `kCutAbsoluteMargin` — the objective cut's margin

- **File**: `src/pump_common.h` (namespace `pump::cuopt`)
- **Default**: `1e-3` and `1e-7`
- **Meaning**: Only with `mip_heuristic_scylla_objective_cut` (#412). Once
  an incumbent exists, the projection LP's cut row is
  `c.x <= obj - max(|kCutRelativeMargin * obj|, kCutAbsoluteMargin)` with
  `obj = best - offset`, the solver objective without its constant term, as
  cuOpt's `save_solution_and_add_cutting_plane` sets it (its
  `OBJECTIVE_EPSILON` is 1e-7). A larger relative margin asks each pump for
  a bigger improvement and proves the cut infeasible sooner.
- **Suggested range**: relative 1e-4–1e-2; absolute at the objective's
  feasibility tolerance.

---

### `mip_heuristic_scylla_objective_cut` — cuOpt's objective cut in the pump

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `false`. Not measured yet.
- **Meaning**: Read by `scylla::build_setup`, so it does nothing unless
  `mip_heuristic_scylla_effort` is above zero. On, each `ContestedPdlp` is
  built with one more row, `sum c_j x_j`, over the columns with a cost
  (none for a model without one), relaxed until the pool has an
  incumbent. Each pump round then reads the pool's best and solves under
  the cut at `kCutRelativeMargin`/`kCutAbsoluteMargin` below it; an
  instance keeps the lowest level it was given. A solve that ends
  infeasible (or, from cuPDLP-C, infeasible-or-unbounded) under a cut stops
  its chain; it records the level as proven only if the same LP under a
  zero cost, which is bounded, also ends that way. A chain whose next cut
  is at or below a proven level stops before solving, so a rebuilt worker
  retires its slot: the proof reaches every slot on that instance. The
  pump's FJ (cycle escape, failed-rounding FJ) runs with the cut as its
  cutoff row (#413). It
  claims nothing to HiGHS. Off, the LP and the draws are today's; the
  charging of a chain's last solve (#412, CHANGELOG) applies either way.

---

### `kCycleWindow` — cycling detection history depth

- **File**: `src/pump_common.h`
- **Default**: `3`
- **Meaning**: Number of past rounded solutions kept in the cycle-
  detection history. A new rounded solution that matches any of the
  last `kCycleWindow` solutions triggers perturbation (Mexi et al.
  Algorithm 1.1, line 13).
- **Suggested range**: 2–10. Larger values catch slower cycles but
  increase memory use and comparison cost.

---

### `kPerturbFraction` — cycling perturbation rate

- **File**: `src/pump_common.h`
- **Default**: `0.2`
- **Meaning**: Fraction of integer variables perturbed when cycling is
  detected (Algorithm 1.1 line 14). Each integer variable is perturbed
  independently with probability `kPerturbFraction`.
  Also used by LocalMIP's perturbation (`kPerturbBinaryFraction` in
  `src/local_mip_worker.h` is the corresponding constant for LocalMIP
  and is set to the same value, 0.2).
- **Suggested range**: 0.05–0.5.

---

### `kCycleTol` — cycling detection tolerance

- **File**: `src/pump_common.h`
- **Default**: `0.5`
- **Meaning**: Maximum allowed difference in any integer variable's
  value between the current rounded solution and a historical solution
  for the two to be considered identical. Since integer variables differ
  by at least 1.0, `0.5` is the correct binary threshold.
- **Note**: Changing this value would affect which solutions are
  considered cycles. It should remain at 0.5 for correct binary-integer
  semantics.

---

### `kMaxPdlpStalls` — PDLP zero-iteration stall limit

- **File**: `src/pump_common.h`
- **Default**: `3`
- **Meaning**: Number of consecutive PDLP solve calls that return 0
  iterations before the ScyllaWorker declares itself finished. Guards
  against infinite stalling when the LP solver converges immediately
  (e.g., trivially feasible LP).
- **Suggested range**: 1–10.

---

### `kMinPdlpIterCap` — floor on the shared PDLP instance's iteration limit

- **File**: `src/contested_pdlp.h`
- **Default**: `100`
- **Meaning**: `ContestedPdlp`'s constructor writes
  `pdlp_iteration_limit` as `max(pdlp_iter_cap, kMinPdlpIterCap)`, so a
  caller-derived cap can never starve a solve into returning nothing
  useful. Scylla's two cap derivations floor at it too:
  `compute_pdlp_iter_cap` (the chain's) and `until_stopped_pdlp_iter_cap`
  (a `run_until_stopped` slot's, half an attempt's worth of iterations, #411).
  A pump slot's attempt holds at least two solves at this floor, charged at
  the LP's nonzeros, and its patience two such attempts (`until_stopped_rounding_budget`, #414). It interacts with `kMaxPdlpStalls`: a solve that returns zero
  PDLP iterations three times in a row retires the chain, and this floor is
  what keeps a small derived cap from manufacturing that retirement.
- **Suggested range**: 50–500. Raising it makes a contended pump round
  more expensive without making it more accurate — `epsilon` is the
  accuracy knob (see "What `ε` actually controls").

---

### `kMaxStaleRoundsDefault` — default stale-snapshot cap per worker

- **File**: `src/scylla_worker.h`
- **Default**: `4`
- **Meaning**: Default number of consecutive stale-snapshot rounds a
  ScyllaWorker may take before it must force a fresh blocking PDLP
  solve. A stale round rounds against a peer's cached LP solution
  without solving; too many stale rounds in a row risks stagnation on
  a degenerate snapshot. Scaled up by `compute_max_stale_rounds` for
  large LPs (see `kNnzPerExtraStaleRound`). `kMaxStaleRounds`, in the same
  header, is a compatibility alias at this value, kept for callers without
  `nnz_lp_` in scope — but **no such caller exists any more**: every
  surviving mention of it in `src/` and `tests/` is inside a comment, so it
  is dead but for the definition.
- **Suggested range**: 2–8 (as base; effective cap may be higher for
  large LPs).

---

### `kMaxStaleRoundsMin` — minimum stale-snapshot cap

- **File**: `src/scylla_worker.h`
- **Default**: `2`
- **Meaning**: Floor applied by `compute_max_stale_rounds`. Even on very
  small LPs, each worker is allowed at least 2 stale rounds before
  forcing a fresh solve.

---

### `kMaxStaleRoundsMax` — maximum stale-snapshot cap

- **File**: `src/scylla_worker.h`
- **Default**: `16`
- **Meaning**: Ceiling applied by `compute_max_stale_rounds`. On very
  large LPs (PDLP solve may take seconds), workers are allowed up to 16
  stale rounds before being forced to block.
- **Suggested range**: 8–32 for very large instances.

---

### `kNnzPerExtraStaleRound` — nnz-per-extra stale round scale factor

- **File**: `src/scylla_worker.h`
- **Default**: `83000`
- **Meaning**: For every `kNnzPerExtraStaleRound` nnz in the LP,
  `compute_max_stale_rounds` adds 1 extra allowed stale round above the
  default. Calibrated so a 1M-nnz LP reaches approximately the
  `kMaxStaleRoundsMax` ceiling (= 4 + 1M / 83000 ≈ 16).
- **Suggested range**: Decrease to force more frequent fresh solves on
  medium LPs; increase if PDLP solves on large LPs are dominating
  wall-clock time.

---

### `kNumFprConfigs` — number of distinct FPR rounding configs for Scylla

- **File**: `src/scylla_worker.h`
- **Default**: `4`
- **Meaning**: Number of entries in `kFprConfigs` (the per-worker static
  FPR rounding strategy assignment). Workers `0..kNumFprConfigs-1` are
  assigned deterministically; additional workers draw pseudo-randomly.

---

## Ruin-and-Repair LNS (`ruin_repair`, #207)

After cuOpt's CPU LNS worker (`run_cpufj_lns_ruin_repair`): ruin some
integer columns of the best point, repair with FeasibilityJump under an
objective cutoff. The schedule constants are cuOpt's; the repair is bounded
by FJ effort rather than seconds, so it converts cuOpt's seconds at a
measured rate.

### `kObjectiveEpsilon` — what counts as a better population point

- **File**: `src/ruin_repair.h`
- **Default**: `1e-7` (cuOpt's `OBJECTIVE_EPSILON`)
- **Meaning**: A population point is adopted only if it beats the
  worker's own best by more than this; a repair's result is kept only if
  it does.

---

### `kCutoffMarginFeastols` — the cutoff row's margin below the best

- **File**: `src/ruin_repair.h`
- **Default**: `2.0`
- **Meaning**: The repair's objective row is `cost . x <= best - 2 *
  feastol`. FJ counts a row satisfied within `feastol`, so one feastol
  would let it report a point equal to the best; two make every point it
  reports better by at least one feastol. Once `|best| * DBL_EPSILON`
  exceeds `feastol` (|best| above about 4.5e9 at `feastol = 1e-6`) the unit
  is that instead, since an absolute margin below the objective's ulp would
  round away.

---

### `kRuinBaseDivisor`, `kRuinBaseMin`, `kRuinBaseMax`, `kRuinGrowthPeriod`, `kRuinGrowthMax` — the ruin size

- **File**: `src/ruin_repair.h`
- **Default**: `200`, `6`, `40`, `6`, `6` (cuOpt's)
- **Meaning**: `ruin_size` = `clamp(|I| / 200, 6, 40) * (1 + min(no_improve
  / 6, 6))`, at most `|I|`, where `I` is the non-fixed integer columns and
  `no_improve` the worker's failed repairs in a row.

---

### `kRepairSecondsBase`, `kRepairSecondsPerRuined`, `kRepairSecondsMax`, `kRepairEffortPerSecond` — the repair budget

- **File**: `src/ruin_repair.h`
- **Default**: `0.15`, `0.02`, `2.0` (cuOpt's seconds), `2.0e8`
- **Meaning**: `repair_budget` = `min(2, 0.15 + 0.02 * ruined) * 2e8` FJ
  effort units, further capped by the runner's per-attempt cap. FJ's setup
  (building its start) is paid on top by `FjWorker::hold_to_budget` (#309).
- **Derivation of `kRepairEffortPerSecond`**: FJ alone (`threads=1`,
  `mip_heuristic_fj_effort=1`, presolve only), `[Sequential] heur=fj
  effort_per_ms` on eight instances of `bench/instances_small.txt` (mas76,
  neos5, timtab1, swath3, pk1, mzzv11, n5-3, tr12-30), laptop, 2026-11-02:
  geomean 2.0e5 per ms, range 1.25e5–2.77e5. Laptop timings are noisy;
  the constant converts cuOpt's schedule, it does not have to be exact.

---

### `kWaitForSeedMs` — a caller's slot waiting for a seed

- **File**: `src/ruin_repair.h`
- **Default**: `1`
- **Meaning**: `run_until_stopped` sleeps this long between polls while
  neither its source nor the pool gives a feasible point, as cuOpt's
  worker does.

---

## Recombination (`recombine`, #209)

After cuOpt's bound-prop recombiner (`bound_prop_recombiner_t`, with its
`bp_recombiner_config_t`): two pool points are recombined by fixing what
they agree on and leaving at most a limited number of the columns where
they differ free for FPR to complete.

### `kBpInitialVarsFromOther`, `kBpMinVarsFromOther`, `kBpMaxVarsFromOther`, `kBpVarsIncreaseFactor`, `kBpVarsDecreaseFactor` — the limit on free columns

- **File**: `src/recombine.h`
- **Default**: `200`, `20`, `10000`, `1.1`, `0.99` (cuOpt's)
- **Meaning**: Of the integer columns where the parents differ, at most
  `max_vars_from_other` stay free; the rest are fixed at the guiding
  parent's value. The limit starts at 200 and adapts only after a
  recombination whose parents differed on more columns than it allowed:
  an offspring equal to a parent on the integer columns grows it to
  `min(ceil(m * 1.1), 10000)`, any other shrinks it to `max(floor(m *
  0.99), 20)` (`next_max_vars_from_other`). One limit per recombiner,
  so per worker.

### `kBanditAlpha`, `kBanditInitialQ`, `kBanditTieTolerance` — the recombiner bandit

- **File**: `src/recombine.h`
- **Default**: `0.05`, `0.5`, `1e-9` (cuOpt's `mab_t`)
- **Meaning**: `RecombinerBandit` chooses among the bound-prop recombiner
  and the pool's two crossovers by UCB with exponential recency
  weighting: each arm is pulled once first, in index order, then the arm
  of largest `q + sqrt(2 ln t / n)` is chosen, arms within `1e-9` of the
  largest tying and the tie broken at random. Every arm's `q` starts at
  `0.5` and each reward `r` moves it by `0.05 (r - q)`. One bandit per
  worker, so a worker's arm sequence replays from its seed.

### `kRewardBeatsBest`, `kRewardNearBest`, `kRewardWorkCeiling`, `kRewardWorkFloor`, `kRewardNominalEffort`, `kRewardMarginAbs`, `kRewardMarginRel` — the recombiner reward

- **File**: `src/recombine.h`
- **Default**: `8`, `0.2`, `4`, `0.1`, `4e8`, `1e-6`, `1e-4`
- **Meaning**: cuOpt's recombiner reward (`recombination_reward`). An
  offspring better than the best known by more than `max(1e-6, 1e-4
  |best|)` earns 8. One better than the better parent by that margin and
  within 20% of the best (`|off - best| / (|best| + 1) < 0.2`) earns
  `max(0.1, 4 - effort / 4e8)`; anything else, a failed recombination
  included, earns 0.
- **Deviation**: cuOpt normalises by wall clock, `max(0.1, 4 - ms /
  2000)` ("normal recombiners take 2000 ms"), timing the recombiner
  alone, not the local search after it. Here it is by the recombiner's
  effort, since a clock would break the same-seed replay: `4e8` is 2 s at
  FJ's laptop rate (`kRepairEffortPerSecond`), standing in for 2 s of any
  recombiner, as FPR's rate (the bound-prop arm's unit) is not measured.

### `kLsSecondsFeasible`, `kLsSecondsInfeasible` — the local search after a recombination

- **File**: `src/recombine.h`
- **Default**: `1.0`, `0.5`
- **Meaning**: `local_search_budget` = `seconds * kRepairEffortPerSecond`
  past FJ's setup (`FjWorker::hold_to_budget`, #309):
  cuOpt's limit on FJ in `local_search_t::run_local_search`, 1 s from a
  feasible offspring and 0.5 s from an infeasible one with a feasible parent,
  which every pair here has. At most the attempt cap, as is the recombiner's
  `kRewardNominalEffort`, which stands in for cuOpt's
  `bounds_prop_time_limit` of 2 s.

---

## Solution Pool and Parallel Runner

### `kPoolCapacity` — solution pool size

- **File**: `src/solution_pool.h`
- **Default**: `10`
- **Meaning**: Maximum number of distinct solutions stored in the shared
  `SolutionPool`. With an integer mask set, an offer whose rounded
  integer columns match an entry's (a *twin*) replaces that entry if it
  is better by more than `kImprovementObjMargin`, and is refused
  otherwise, full pool or not (#204), so copies of one integer assignment
  cannot fill the slots. When full, any other solution replaces the worst
  entry (if better) or, if within `kDiversityObjTolerance` of the best and
  sufficiently diverse, the most similar entry **other than the best**,
  which is never evicted.
- **Suggested range**: 5–50. Larger pools provide more restart
  diversity but increase lock contention and crossover cost.

---

### `kRadiusPoolCapacity` — pool size with a similarity radius

- **File**: `src/solution_pool.h`
- **Default**: `32`
- **Meaning**: Members a pool holds with `mip_heuristic_pool_radius` above
  0 (#313): cuOpt's `population_size`. Each member costs `8 B * ncol`, plus
  a distance table of `capacity^2` ints.

---

### `kRadiusStep`, `kRadiusWidenFill`, `kRadiusKeepMin` — adapting the radius

- **File**: `src/solution_pool.h`
- **Defaults**: `2`, `0.75`, `4`
- **Meaning**: With `mip_heuristic_pool_radius` at 2 (#313), after an
  admission that leaves more than `kRadiusWidenFill` of the capacity the
  radius is multiplied by `kRadiusStep` (at most half the integer columns),
  and members the wider radius calls similar to a better one are dropped,
  the just-admitted incumbent kept; unless fewer than
  `max(kRadiusKeepMin, capacity / 4)` would survive, when nothing changes.
  When an admission's evictions leave fewer than that, the radius is divided
  by `kRadiusStep`, down to its start value: 1 below 50 integer columns, 2
  below 80, 4 below 200, 8 below 1000, else 10, cuOpt's. The update rule is
  ours: cuOpt (f3fe1a5) runs its start value throughout, as mode 1 does, and
  calls its own update functions from nowhere. No clock and no draw, so at
  `threads=1` the radius is a function of the offers and of what HiGHS made
  of the crowded ones.

---

### `kMaxCrowdedTries` — crowded offers HiGHS may refuse in a row

- **File**: `src/incumbent_sink.h`
- **Default**: `4`
- **Meaning**: With `mip_heuristic_pool_radius` above 0 (#432), a sink
  hands HiGHS a point the pool's radius refused but that improves on
  HiGHS's bound. After this many such points HiGHS did not take, no more
  are tried until the bound falls or the next dispatch (in long-lived mode,
  the next epoch). It bounds the `trySolution` calls a region HiGHS keeps
  refusing can cost. A judgement, not measured.

---

### `kLongLivedQueueCapacity` — long-lived mode's solution queue size

- **File**: `src/long_lived_owner.h`
- **Default**: `16`
- **Meaning**: Most solutions `SolutionQueue` holds between two drains of
  the solving thread (`mip_heuristic_long_lived`, #332). A drain runs at
  every external-solution poll point, one before each B&B node batch, so
  the queue only bridges one batch. When full, a point replaces the worst
  entry if it ranks better (a NaN objective ranks last), else it is
  refused, so a producer that outruns the drain loses its worst points.
- **Suggested range**: 4–64. Smaller loses more of a burst; larger holds
  more `x` copies, each O(n), under the queue's lock.

---

### `kImprovementObjMargin` — what counts as moving the pool's best

- **File**: `src/solution_pool.h`
- **Default**: `1e-9` (relative, with an absolute floor of the same size)
- **Meaning**: The margin an offer must clear for
  `SolutionSink::OfferResult::improved_incumbent` to be true — the fact
  every patience gate but FJ's worker-level one (#191) reads, decided inside `SolutionPool`'s own lock
  against a monotone watermark of the best objective the pool has ever
  accepted. **Deliberately not a re-use of `kDiversityObjTolerance`**,
  which is an *admission* band: reading that one as an improvement test
  would call a 9%-worse solution an improvement.
- **It is also the twin margin** (#204): an offer whose integer part
  matches a pool entry's replaces that entry only if it is better by more
  than this, so an ulp-lower copy is refused.
- **And the queueing margin at a restart** (#362): `LongLivedOwner::resume`
  queues a carried member for HiGHS only if the new presolved space made
  it cheaper, and it beats HiGHS's bound, both by more than this.
- **It is the definition the shipped patience defaults were measured
  under.** `bench/analyze_presolve_probe.py`'s `improving_offers`
  reconstructs its improvement trajectory with the same margin on purpose,
  so a gate resetting on a different one is not the gate those p95
  inter-improvement gaps calibrate. Moving this invalidates the four
  patience defaults rather than merely re-tuning them.
- **Suggested range**: `1e-12`–`1e-6`. Below the solver's own feasibility
  tolerance it starts counting numerical noise as progress, which resets
  the patience gate forever — the failure #116 closed.

---

### `kDiversityObjTolerance` — diversity insertion objective tolerance

- **File**: `src/solution_pool.h`
- **Default**: `0.10`
- **Meaning**: Maximum relative degradation in objective value that a
  diverse solution can have relative to the pool's current best and
  still be admitted (10%). A solution within 10% of the best objective
  may replace the most similar existing entry if its Hamming distance
  is at least `kDiversityMinHammingFrac`.

  The band exists because the pool is a restart and crossover reservoir,
  not an incumbent store: HiGHS's own `addIncumbent` takes a solution
  only when it strictly improves the upper bound, and every accepted
  offer goes there too, so this tolerance never loosens what the solve
  reports. What it buys is *diverse parents*. An improving-only pool is a
  chain of near-identical vectors — successive improvements differ in a
  handful of variables — so the crossover strategies in `get_restart`
  have almost nothing to disagree on.

  Admission is narrower than the 10% alone suggests, and conjunctive: the
  pool must be full, the offer must fail to beat the worst entry, sit
  within the band, and be at least `kDiversityMinHammingFrac` away from
  *every* entry. It then replaces its own nearest neighbour — never the
  best entry, which this path may not evict, since it only ever runs on
  an offer the pool already considers dominated. Diversity is still
  measured against the best; only eviction skips it.
- **Suggested range**: 0.0–0.5.

---

### `kDiversityMinHammingFrac` — minimum Hamming distance for diversity

- **File**: `src/solution_pool.h`
- **Default**: `0.05`
- **Meaning**: A solution is considered structurally diverse if its
  Hamming distance (fraction of integer variables that differ) from all
  existing pool entries is at least this threshold. Used to qualify
  solutions for the diversity-aware insertion path.
- **Suggested range**: 0.01–0.20.

---

## Per-Heuristic Effort Budgets (mode_dispatch)

Each presolve heuristic has its own effort-budget multiplier option, read
in `run_sequential` and turned into that heuristic's budget by
`heuristic_effort_budget(nnz, value)`: `value` multiples of `nnz << 10`,
vanilla HiGHS's own hardcoded single-thread FeasibilityJump limit, so a
budget scales with model size and `value = 1.0` means exactly one vanilla
FJ budget (#116 — the earlier `nnz << 12` scaled by `value / 0.05` is
retired; `vanilla_effort_budget` is where that anchor survives, for
upstream's own `mip_heuristic_effort`). The options are registered by
`third_party/highs_patch/apply_patch.cmake` — which nothing compiles, so
`tests/test_smoke.cpp` pins every effort and patience default — and are documented for users in the closing section of this
file.

They are independent by construction: there is no shared envelope, so
raising one heuristic's budget does not lower another's.

### The defaults approximate the retired scheme — they do not reproduce it

The four defaults below are the closest *scalar* approximation to the
scheme they replaced, and no scalar can be exact. The old envelope handed
a heuristic `budget x max(1 - N/(80e), 1/4) x w/sum(w over enabled)`,
which depends on two runtime facts a constant cannot see: the worker
count `N`, and which *other* heuristics were enabled. These
reproduce the every-heuristic-on share with the worker-count term dropped, so
they are exact at neither end:

| configuration | budget vs the retired scheme |
|---|---|
| every heuristic on, N=1 | 1.04x |
| every heuristic on, N=6 | 1.33x |
| every heuristic on, N=12 | 2x |
| every heuristic on, N>=18 | 4x — the old quarter-floor capped the FJ deduction there |
| `fpr` alone | 0.29x |
| `local_mip` alone | 0.61x |
| `scylla` alone | 0.10x |

`mip_heuristic_fj_effort` is the one exact case, at every `N` and every
selection.

**The single-heuristic rows are the ones a per-heuristic calibration has
to know about.** The retired allocation divided by the weight sum over
the *enabled* heuristics only, so a selection naming one heuristic handed it
the entire post-FJ envelope. A sweep that runs one heuristic alone —
which is exactly how a per-heuristic budget is measured — therefore
starts at 0.29x / 0.61x / 0.10x of what that configuration used to spend,
not at parity. Those are budget ratios; charged effort tracks them for
FPR and LocalMIP but not for Scylla, which overshoots its budget by up to
a whole PDLP solve (measured 0.25x rather than 0.10x on p0548 at N=6).

The anchor is a choice, not a constraint: the deviation is smallest at
the low worker counts the test suite actually runs at (1–2 on CI,
one per physical core locally), and erring high is the cheap
direction once patience is absolute (#111) — an over-large
budget is truncated by a gate that fires, an under-large one is a hard
cap nothing recovers. Treat all four as the starting point of a
calibration, not the result of one.

`bench/run_benchmark.py --extra-options mip_heuristic_<name>_effort=<V>`
moves one heuristic's budget off its default for a run; the calibration
itself is driven by a tracked target runner rather than by config names.

### `kBudgetBaseShift` — the base every effort and patience option multiplies

- **File**: `src/heuristic_common.h`
- **Default**: `10`, i.e. a base of `nnz << 10`
- **Meaning**: The single base `heuristic_effort_budget` and
  `patience_threshold` are both multipliers of. `nnz << 10` is vanilla
  HiGHS's hardcoded single-thread FeasibilityJump limit
  (`HighsFeasibilityJump.cpp`) — the only figure in this arithmetic that
  upstream itself picked, which is what makes `effort = 1.0` mean "one
  vanilla FJ budget" rather than a number that needs decoding.
- **It is what makes `patience < effort` legible** (#116). The retired
  scheme multiplied `nnz << 12` by `value / 0.05`, so comparing an effort
  option against a patience threshold meant knowing that `(1 << 12) / 0.05`
  is 81,920. Both constants were historical: the 4096 existed only so FJ's
  default came out at `nnz << 10` anyway, and the 0.05 was upstream's own
  `mip_heuristic_effort` default used as an anchor. That anchor survives in
  exactly one place, `vanilla_effort_budget`, which rescales upstream's own
  knob by `(1 << 2) / 0.05` so its meaning is unchanged.
- **Do not tune this.** Moving it rescales **eight** options at once — the
  four presolve effort budgets and the four patience gates — and invalidates
  every measured default. `mip_heuristic_fpr_lp_effort` is *not* among them:
  it is a share of upstream's RENS/RINS LP-iteration envelope, not a multiple
  of this base. Upstream's own `mip_heuristic_effort` moves too, indirectly,
  because `vanilla_effort_budget`'s `kBaseRatio = 4.0` is exactly
  `(1 << 12) / (1 << 10)` and is tied to this shift. It is documented so the
  unit is readable, not because it is a knob.

---

### `mip_heuristic_fj_effort` — FeasibilityJump budget

- **File**: `src/mode_dispatch.cpp` (`kChain`)
- **Default**: `0.3317` (selected, #107's `B'-mix-cheapest`, held-out validated; #113's per-heuristic measurement of `0.5665` is the previous default and is retained in `bench/ablation_effort/`; was `2.84` from the
  2026-08-27 run, whose FJ knee rested on 1 finished dispatch of 220 before
  #163 — see `bench/ablation_effort/README.md`)
- **Meaning**: Sizes one *worker's* allowance rather than the whole
  dispatch — the only entry that does, flagged `per_worker` in `kChain`.
  At the default it is exactly `nnz << 10` steps per worker, which is
  vanilla HiGHS's hardcoded single-thread FJ limit
  (`HighsFeasibilityJump.cpp`), so each of the N parallel workers
  searches at least as deep as vanilla does on one thread and the
  dispatch total scales with the pool.
- **Granularity, and a dead zone at the bottom**: FJ's budget is only
  ever *checked* inside upstream's progress callback, which
  `feasibilityjump.hh` fires every `CALLBACK_EFFORT = 500000` effort
  units (`src/fj_worker.cpp`, `run_attempt`). Charged effort therefore
  moves in 500k steps, and this option is a **no-op whenever
  `nnz x value < 6.1`** — the whole budget is consumed before the first
  check. That is `nnz < 489` at the default and `nnz < 2035` at the low
  end of the range below, so on toy models the option looks flat: measured
  at `threads=1`, p0548 moves 500k -> 24.0M across 0.0125 -> 1.00 while
  flugpl sits at 500,009 until 1.00. Real MIPLIB instances (nnz 10^4-10^6)
  are clear of it, but a budget sweep that includes small instances will
  read as noise at the bottom of the range. The other bound is the
  patience gate (`stale_budget`, from `mip_heuristic_fj_patience`), which
  ends a worker early on models where FJ converges.
- **Suggested range**: 0.25–8 (a quarter to eight times vanilla's
  per-thread depth), subject to the dead zone above. The record's ceiling
  is `1e6`; see "A budget that cannot bind" below.

---

### `mip_heuristic_fpr_effort` — FPR budget

- **File**: `src/mode_dispatch.cpp` (`kChain`)
- **Default**: `3.161` (selected, #107's `B'-mix-cheapest`, held-out validated; #113's per-heuristic measurement of `12.2559` is the previous default and is retained in `bench/ablation_effort/`)
- **Meaning**: Whole-dispatch budget for the presolve FPR chain, divided
  across the workers by `make_budget`. The default is `0.30 x 2.99/10.15`
  — FPR's 29.5% share of the retired shared envelope at its 0.30 default.
- **Suggested range**: 0.01–1.0. The record's ceiling is `1e6`; see
  "A budget that cannot bind" below.

---

### `mip_heuristic_local_mip_effort` — LocalMIP budget

- **File**: `src/mode_dispatch.cpp` (`kChain`)
- **Default**: `3.2865` (selected, #107's `B'-mix-cheapest`, held-out validated; #113's per-heuristic measurement of `13.9607` is the previous default and is retained in `bench/ablation_effort/`; was `29.232`,
  halved once #162 stopped LocalMIP overrunning its wall-clock limit)
- **Meaning**: Whole-dispatch budget for LocalMIP. The default is
  `0.30 x 6.16/10.15`, its 60.7% share of the retired envelope — the
  largest of the three because the retired weights were proportional to
  `effort_per_ms` and LocalMIP has the highest coefficient-access rate.
  Its effort counter includes the cold-start construction sweep.
- **Suggested range**: 0.01–1.0. The record's ceiling is `1e6`; see
  "A budget that cannot bind" below.

---

### `mip_heuristic_scylla_effort` — Scylla budget

- **File**: `src/mode_dispatch.cpp` (`kChain`)
- **Default**: `0.0` — **Scylla ships disabled** (#107: zero accepted incumbents in ~380 runs while dispatching on every solve, and absent from all 14 search survivors). #113's per-heuristic measurement was `3.068`; was `1.136`, tripled
  once #152 stopped Scylla retiring at half its limit)
- **Meaning**: Whole-dispatch budget for Scylla. The default is
  `0.30 x 1.00/10.15`, its 9.9% share of the retired envelope. Scylla's
  effort is measured in PDLP iters x nnz, a different unit from the other
  heuristics' coefficient accesses, and it saturates: PDLP stalls and
  stale rounds usually bound a Scylla dispatch before the budget does.
- **Suggested range**: 0.01–1.0. The record's ceiling is `1e6`; see
  "A budget that cannot bind" below.

---

### `mip_heuristic_recombine_effort` — recombination budget

- **File**: `src/mode_dispatch.cpp` (`kChain`)
- **Default**: `0.0` — ships off: #244 measured it at a primal-integral
  ratio of 1.037 [1.004, 1.071] against main (15 unsolved instances, 60 s,
  3 seeds), active on 4-8 instances with no gain.
- **Meaning**: Whole-dispatch budget for recombination, the last chain entry
  (#229). Its effort sums two units, FPR's coefficient accesses in the
  bound-prop arm and FJ's effort in the local search, equated by
  `kRewardNominalEffort`. Divided across the workers like FPR's. A dispatch
  whose pool holds fewer than two points ends at once and charges nothing.
  Every local search is a fresh FJ search, on the one model each worker
  builds and resets (#316), held to its budget (#309,
  `FjWorker::hold_to_budget`): it searches that much past FJ's setup (two
  passes over FJ's nonzeros) and stops within one FJ step of it, so a
  dispatch overshoots this budget by about one setup per local search. The
  ledger charges what was spent.
- **Suggested range**: 0.1–3.

---

### `mip_heuristic_ruin_effort` — ruin-and-repair LNS budget

- **File**: `src/mode_dispatch.cpp` (`kChain`)
- **Default**: `0.0` — ships off (#207): #244 measured it at a
  primal-integral ratio of 1.005 [0.972, 1.041] against main (15 unsolved
  instances, 60 s, 3 seeds), active on 5-8 instances with no gain.
- **Meaning**: Whole-dispatch budget for the ruin-and-repair LNS, the chain
  entry after Scylla and before recombination, in FJ step units (each repair is a fresh FJ search). Divided across
  the workers like FPR's. A dispatch whose pool holds no feasible point
  ends at once, having charged at most one feasibility check (`nnz`) per
  worker. Every repair is a fresh FJ search, on the one model each worker
  builds and resets (#316), held to its budget (#309,
  `FjWorker::hold_to_budget`): it searches that much past FJ's setup (two
  passes over FJ's nonzeros) and stops within one FJ step of it, so a
  dispatch overshoots this budget by about one setup per repair. The ledger
  charges what was spent.
- **Suggested range**: 0.1–3.

---

### `mip_heuristic_early_fj_effort` — early FJ budget over presolve

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `0.0` — ships off (#205). #216 measured `1.0` against main
  at a primal-integral ratio of 2.19 [1.68, 2.86] in early FJ's favour, on 3
  slow-presolve instances (presolve 7.8–17.4 s), 60 s, 3 seeds; final bounds
  and statuses were unchanged, and the whole gain is in the window before
  the hand-over, credited by the `found at` lines (#240). Fast-presolve
  models were not measured.
- **Meaning**: One FJ worker's budget on the **original** model while
  presolve runs (`heuristics::EarlyFj`, not a chain entry), in the unit of
  the chain's options but on the original model's nnz: `value * (nnz << 10)`.
  Patience and restart point are FJ's own options. It also stops when
  presolve returns or on the time limit, and never runs in a sub-MIP. Rules,
  the hand-over and its checks (#306, #343): `docs/options.md`.
- **Suggested range**: 0.3–3. The record's ceiling is `1e6`.

---

### Where these defaults come from, and how to re-derive them

The four FJ, FPR, LocalMIP and Scylla effort defaults above (ruin,
recombination and early FJ ship at `0`) were **inherited**, not measured: FJ's is
vanilla HiGHS's hardcoded `nnz << 10` per-worker limit, and the other three
are `0.30 x w/Sw` for weights proportional to a geomean `effort_per_ms`
measured on a different instance set. #113's calibration probe measured them
for the first time, and `bench/derive_from_probe.sh` re-derives the whole
vector from a probe results tree in one command.

The rule, so a number in this file can always be traced to a measurement:

* **effort** = the p50 of the *yield knee* over dispatches that finished
  improving. Every `[HeurSol]` line stamps an accepted solution with the
  charged effort at which it arrived, so one clock-bound dispatch is a whole
  cumulative-yield curve; the knee is the budget that reached its last
  incumbent improvement. Barren dispatches have no knee and are excluded —
  they are a cost question, not a budget question — and a dispatch still
  improving when the cap fired is right-censored, its true knee being larger
  than what it was seen to spend.
* **patience** = `min(p95 of the inter-improvement gaps, 0.25 x effort)`.
  The p95 is a retention claim: at most 5 % of the improvements that would
  ever arrive are cut off. The clamp is a cost claim: a barren dispatch
  spends exactly the patience, on 30-46 % of dispatches depending on the
  heuristic. Both an *improvement* here and the improvement the shipped
  gate resets on are "moved the best objective known", which is the whole
  point of #116 — a patience measured on improvements and spent against a
  gate that reset on pool acceptances would be a number in one unit
  charged in another.

**A dispatch that abandoned setup is not a barren one** (#119). #117 made
the sequential setup abandon its work when the wall-clock deadline has
already passed — `fpr::precompute_var_orders` and
`scylla::precompute_config_var_orders` check the clock between variable
orders, and the entry point returns without searching. #118 added a third,
`fpr_lp`'s `build_setup`, which books its own dispatch and so hands
`charge_dive` a `DispatchOutcome::abandoned()` rather than returning one
through the shared runner contract. Such a dispatch
never ran, so it says nothing about how long this heuristic goes without
improving; its spend is a cost of setup. It used to book an `effort=0
found=0` line byte-identical to a barren dispatch's, which put it straight
into the barren rate both statements above rest on — and a setup bail is
only possible on the large, hard instances, so the mis-binning landed
exactly where the estimate is most sensitive. The `[Heur]` line now
carries `abandoned_setup=<0|1>`, and `bench/analyze_presolve_probe.py`
drops such a dispatch from the views entirely, reporting it as a
diagnostic rather than carrying it as a right-censored interval. The
classification reads the field: inferring the bail from zero effort plus
an expired deadline would mislabel a dispatch that was entered with a
millisecond left, constructed its workers and searched nothing.

A log written before #119 carries no such field, which the parser reads as
`None` — unobservable, not known-absent — and which every consumer that
only asks "did this dispatch search" treats as `False`. So a pre-#119 tree
classifies exactly as it did before, and that is checked rather than
assumed: re-deriving the artifacts from the #113 tree (932 logs, 857 carrying
`[Heur]`, none carrying the field) reproduces `defaults.json`,
`informative.txt` and `report.txt` — every name and every number identical.
Each one's `Regenerate with:` line is replayable as written, and is checked
that way rather than assumed. The numbers below therefore stand as measured — and stand as the *reason* the
probe re-run waits for this, since its tree will be the first that can
tell the two apart.

Measured over the 233-instance mipfeas list, presolve-only, 30 s, 16 workers,
the p50 knee lands within a factor of two of every shipped value and within
8 % for FPR — so the inherited numbers were roughly right, and now there is
evidence. The directional result is **double LocalMIP, halve Scylla, hold
FPR**; FJ's knee is not identified at that cap (8 of 220 dispatches finished
improving, 115 were still improving) and its quality argues against giving it
more.

Both are valid only at the worker count they were measured at. FJ's budget is
per worker while the others are per dispatch, so changing the count
**reallocates** budget between heuristics rather than rescaling it.

---

### One axis, a floor and a ceiling

The two options bound the *same* quantity — the effort one heuristic spends
in one dispatch — from below and from above, and since #116 they are
**multiples of the same base**, `nnz << 10`, vanilla HiGHS's hardcoded
single-thread FeasibilityJump limit and the one figure in this arithmetic
upstream itself picked:

```
ceiling = effort   x (nnz << 10)    the most this heuristic may spend
floor   = patience x (nnz << 10)    what it spends before giving up unimproved
```

A dispatch that never improves the incumbent spends exactly the floor and
stops; one that keeps improving spends up to the ceiling. So `effort = 1.0`
is exactly one vanilla FJ budget, and the constraint between the two —

```
0 < patience <= effort / 4          (0 means no gate at all)
```

— is legible without a conversion. **The upper half of that constraint is
enforced, not merely advised**: `patience_threshold` clamps to
`effort / kPatienceCeilingDivisor`, a quarter, because a patience at or
above the ceiling fires exactly at exhaustion and is then indistinguishable
from having no gate at all. That is not a corner case — the p95 #113
measured exceeds the ceiling on three of the four heuristics, FJ's by 4,400x
— so without the clamp an honestly derived value would silently mean "never
give up". A quarter is the shape FJ has always shipped (`nnz << 8` against
`nnz << 10`). Before that the effort option multiplied
`nnz << 12` scaled by `value / 0.05` while the threshold was already absolute
per nonzero, so comparing the pair meant knowing that `(1 << 12) / 0.05` is
81,920. Both constants were historical — the 4096 existed only so FJ's
default came out at `nnz << 10` anyway, and the 0.05 was upstream's own
`mip_heuristic_effort` default used as an anchor.

Two consequences worth knowing. `mip_heuristic_effort` — upstream's *own* B&B
knob, which `fpr_lp` caps itself against — is on the old scale and goes
through `vanilla_effort_budget`, which restores the anchor so its meaning is
unchanged. And **nothing may assume `patience == effort / 4`.** That held
for the *previous*, #113-derived vector, where every measured p95 sat above
the ceiling and the clamp therefore bound all four. #107's searched vector
does not: the four land in three different regimes, each reached by a
different branch of `patience_threshold` — FJ at `0` (returned ahead of the
clamp: no gate at all), FPR at `0.3372 / 3.161 = 0.107x` (live, well below
the clamp), LocalMIP at `0.972x` (*above* the clamp, so the applied
threshold is `effort / 4 = 0.8216`), and Scylla moot with the heuristic
disabled. `tests/test_smoke.cpp` pins exactly that, and deliberately does
not assert the quarter.

---

### A budget that cannot bind

All eight effort records are bounded at **`1e6`**, not at `1.0`. Nothing
ships or tunes above `1.0` — the suggested ranges above are the real
operating range — but one measurement needs a value outside it.

`WorkerBudgetState` retires a worker in exactly two places: `exhausted()`
(its total budget) and `stale()` (its staleness gate). Set the gate to `0`
and hand the heuristic a budget it cannot reach, and neither fires, so the
solver's wall clock becomes the *single* stopping rule — the same one for
every heuristic on every instance. That is what #113's calibration
probe runs at, and it is the difference between measuring a heuristic and
measuring the setting being derived from it: at any binding budget the
trace stops where the budget stops, and each heuristic's budget binds at a
different model size (at effort `1.0`, FJ exhausts its budget after 7.8 s
on a 41k-nonzero model while Scylla is already clock-bound there).

At `1e6` the budget is `1.0e9` effort units per matrix nonzero —
unreachable inside any per-run cap the campaign uses, and far enough below
`size_t` overflow on the largest MIPLIB model that
`heuristic_effort_budget` never has to saturate (it does anyway; a
`double -> size_t` conversion out of range is undefined, and the same
reasoning that gives `saturating_mul` its guard applies one level up).
"Cannot bind" is checked rather than assumed:
`bench/analyze_presolve_probe.py` reports charged effort against the
budget, so a run that did hit it is visible.

---

## Patience (issue #111; options since #106; named and clamped by #116)

Every presolve heuristic stops early when improvement-free effort crosses
a threshold, at two levels: a runner-level gate over the whole dispatch
(`ContinuousLoopState::effort_since_improvement` against
`HeuristicBudget::stale`) and a worker-level gate in `WorkerBudgetState`.

The four options below are that threshold. It is a **patience** — the
improvement-free effort a heuristic tolerates before giving up, and hence
a floor on what a dispatch spends — expressed as a multiple of
`nnz << 10`, the same unit as the effort option beside it. It is absolute
and instance-scaled, never a fraction of the heuristic's own budget: a
fraction cannot bound over-budgeting, because doubling the budget doubles
the tolerance, so the gate never fires relatively sooner and charged
effort tracks the effort option one-for-one. That is what makes the four
independent budgets of #110 composable — a heuristic that stops finding
things exits instead of spending an allowance that was tuned in isolation.
(They were spelled `mip_heuristic_<name>_stall` until #116, which renamed
them with no alias.)

A gate has two operands, and the other is the **improvement signal** that
resets the counter. It has been wrong twice. Each worker used to supply
its own — "I beat my own best" — which restarts at infinity on every
rebuild, so a rebuilt worker cleared the dispatch's staleness by
rediscovering a solution the pool already held; fixing the threshold alone
left FPR at 19.98x over a 20x sweep on `flugpl`, where it spent forty
ceilings' worth of effort for one accepted solution. #111 pointed both
gates at `SolutionSink::offer`'s verdict instead, and called pool
acceptance the project's definition of production. **#116 reverses that
for the gate**, on the probe's evidence: the pool keeps a top-K, so a
heuristic that merely beats its own worst entry resets staleness forever.
Over 233 instances, presolve-only, 30 s, 16 workers, FPR earns ~3.3 M pool
acceptances against 590 incumbent improvements, LocalMIP ~3.3 M against
24,598, Scylla 367,801 against 374, FJ 1,557 against 297. Five orders of
magnitude on FPR — so a patience calibrated on improvements (the only
thing it can honestly be calibrated on) cannot be spent against a gate
that resets on acceptances. Both gates now read
`SolutionSink::OfferResult::improved_incumbent`, decided inside
`SolutionPool`'s own lock against the best objective the pool has ever
accepted — a monotone watermark rather than its front entry, which is
belt and braces now that the diversity path may no longer evict the best
entry, and is kept because it is the definition
`bench/analyze_presolve_probe.py` measured the shipped defaults under —
while
`accepted()`, `[Heur] found` and `[HeurSol] accepted` keep reporting the
acceptance for the tooling that consumes them. `offer` is `[[nodiscard]]`
and returns both facts, so neither can be dropped or silently substituted
for the other. Each local search's own bookkeeping — FJ's
`effortSinceLastImprovement`, LocalMIP's `best_objective_` /
`steps_since_improvement_` — is untouched: those are the search's notion,
not the dispatch's. **FJ's worker-level gate is the one exception** (#191):
it reads FJ's own `effortSinceLastImprovement` and nothing else, because
before a first solution the incumbent notion grows however fast FJ's
violations fall; FJ's runner-level gate reads `improved_incumbent` like
the others'.

**Zero means no gate at all.** `patience_threshold` returns an unbounded
threshold when the multiplier is `0`, before the clamp below — not a
threshold of zero, which would retire every worker before it did any
work. That semantic is load-bearing rather than defensive: searching the
patience axis needs a point where the gate provably never fires, or "what
does this gate cost?" has no zero to measure against. `0` is the bottom
of every one of the four ranges, and the top is `1e6`.

**The clamp.** `patience_threshold` clamps to a quarter of the allowance,
so a live gate always fires strictly *before* budget exhaustion. Clamping
to the allowance itself — which is what it did until #116 — made a
too-large patience fire exactly at exhaustion, which is behaviourally
identical to no gate at all and reported nowhere. Since the measured p95
exceeds the ceiling on three of the four heuristics, that was the common
case for an honest value rather than a corner. Two consequences for a
search: any `patience >= effort / 4` gives the same gate, the loosest one
that can still fire; and a search that wants "no gate" must ask for `0`
explicitly, because the top of the range no longer means it.

`patience_threshold(nnz, per_base, budget)` in `src/heuristic_common.h`
applies one, clamped to `budget / kPatienceCeilingDivisor`, with the
product taken through `saturating_mul` — both factors are user-supplied,
and a wrapped product would hand the gate a *small* threshold, silently
reducing the heuristic to nothing at the top of the option's range. The runner-level
gate is sized in `run_sequential` (multiplied by the worker count for the
one option whose scope is per-worker, FJ's); the worker-level gate is
`HeuristicBudget::worker_stale`, that value divided by the worker count.
Scylla is the documented exception and takes the dispatch-level value,
because its per-worker counter is charged the PDLP cost already divided
by the worker count.

### These options do not mean the same thing at every worker count

- **File**: `src/mode_dispatch.cpp` (`kChain`, `budget_is_per_worker`, `make_budget`, `heuristic_effort_budget`, `patience_threshold`)

A tuned parameter vector is only valid at the worker count `N` it was
tuned at. Two distinct things vary with `N`, and they must not be
conflated: what a heuristic is **allowed** to spend, and what it
**actually** spends.

**What the budget arithmetic says.** Writing
`sized = heuristic_effort_budget(nnz, effort)`, `make_budget` yields:

| quantity | FJ (`budget_is_per_worker`) | FPR / LocalMIP / Scylla |
|---|---|---|
| dispatch `total` | `sized x N` — **scales with N** | `sized` — invariant |
| `per_worker` | `sized` — invariant | `sized / N` |
| runner gate `stale` | `N x min(patience x nnz << 10, sized / 4)` | `min(patience x nnz << 10, sized / 4)` — invariant |
| `worker_stale` | invariant | `stale / N` |
| `attempt_cap` | `sized / 10` — invariant | `sized / (10 N)` |

**The `stale` rows assume `patience > 0`.** At `patience = 0` the gate is
disabled and `patience_threshold` returns an unbounded threshold before any
clamp, in **both** columns — so the runner gate is `SIZE_MAX` rather than
`N x 0` or `0`, and `worker_stale` is `SIZE_MAX / N` everywhere. Read
literally the table would say zero, i.e. a gate retiring every worker
before it did any work, which is the exact misreading the `per_nnz == 0`
special case exists to prevent. The irace ranges include `0`, so this is
not a hypothetical corner.

So on **budget**, the three whole-dispatch heuristics are N-invariant in
both aggregates — total and runner gate — and only the per-worker slicing
moves. FJ is the mirror image: every per-worker quantity invariant, the
dispatch total growing with the pool.

**Charged spend is a different question, and Scylla answers it
differently from its budget.** Measured on `p0548` at the shipped
defaults, seed 0, charged presolve effort from `[Heur]`:

| heuristic | N=1 | N=8 | ratio |
|---|---|---|---|
| fj | 500,104 | 6,001,362 | 12.0x |
| fpr | 3,972,738 | 2,884,999 | 0.73x |
| local_mip | 16,889,772 | 18,316,837 | 1.08x |
| scylla | 684,860 | 5,478,908 | **8.0x** |

Scylla's budget is N-invariant exactly as the table above says, and its
spend still scales nearly linearly with the pool — 8.0x, reproducible to
the digit across repetitions at both counts. The cause is the granularity
floor documented under `mip_heuristic_scylla_patience`: one attempt charges
a whole PDLP solve (`iters x nnz`), and `attempt_cap` does not govern a
solve once started, so `N` workers each charge whole solves however small
the dispatch budget is. **"Budget is N-invariant" therefore does not
imply "spend is N-invariant", and Scylla is the counterexample** — tuning
`mip_heuristic_scylla_effort` at `N=1` and transferring to 16 workers
buys roughly 8–16x the spend the screen measured. FJ's 12x rather than
8x is its 500k callback granularity on an instance this small (see the
dead zone under `mip_heuristic_fj_effort`); FPR's 0.73x is the patience
gate firing on aggregate effort while each worker's share shrinks.

**The consequence is a shift in the balance *between* heuristics, not a
uniform rescale.** FJ's share against LocalMIP goes from 1:34 to 1:3 on
identical option values. A vector tuned at one worker count and deployed
at another allocates the chain differently, and nothing in a score
reveals it. **Record the worker count alongside any tuned vector**;
`bench/make_archive.py` already derives it per run from each log's
`Thread count` line into `workers_observed` and warns
when a tree mixes two values, so reuse that rather than inventing a
second channel.

One quantity *is* transferable: the clamp boundary
`patience >= effort / 4` is N-independent for all four, because the N
factors cancel in FJ's case and are absent in the other three's. "This
configuration's gate is at its ceiling" therefore means the same thing at
every worker count, even though the effort it is measured against does
not.

**All four defaults are measured** (#113, see "The defaults are measured"
above), and they are the reason the constants became options in the first
place: a 64x sweep of the LocalMIP effort
option moved median presolve wall time by under 4%, because the gate, not
the budget, is what stops the search, and a `constexpr` cannot be swept
without a rebuild per point.

A third bound now competes with those two at the top of the effort range:
since #114 the solve's own `time_limit` stops every presolve heuristic
within one polling interval, so a heuristic given more budget than it can
spend in the time available is **limit**-bound rather than budget-bound.
That is the intended behaviour — before it, FeasibilityJump at
`effort=1.0` ran 1.4-2.0x past a 60 s limit and twice to an external
SIGKILL — but it changes what a high-effort sweep point measures: at
`effort=1.0` on gesa2 the four heuristics need 1.5-8.5 s each to exhaust
their budgets, so any limit below that measures the machine and not the
option. Size a calibration run's limit above the budget-bound time, or
read the reported effort rather than assuming the option was spent. They are registered in
`third_party/highs_patch/apply_patch.cmake` and pinned by
`tests/test_smoke.cpp`, which nothing else checks.

### What bounds the deadline's tightness

- **File**: `src/deadline.h` (`Deadline`), `src/heuristic_context.h`
  (`ExecutionContext::past_deadline`), `src/highs_context.h` (`deadline_of`),
  `src/fpr_core.cpp`
  (`kDeadlinePollNodes`), `src/prop_engine.cpp`
  (`kPropagateDeadlinePollWork`), `src/fpr_lp.cpp` (`build_setup`)

The deadline is polled, never interrupted, so **it is only as tight as the
coarsest indivisible unit of work between two polls** — and until #117
nothing bounded that unit. #114 put a poll in each heuristic's own loop,
which is a bound only if one iteration of that loop is short; at the top
of the effort range it is not, because every per-attempt cap is derived
from the effort option (`HeuristicBudget::attempt_cap = total / (10N)`).

What each heuristic's coarsest unit is, after #117 and #118:

| heuristic | unit the deadline is polled between | bounded by |
|---|---|---|
| FJ | one upstream callback, `CALLBACK_EFFORT` = 500000 effort units | constant |
| LocalMIP | one local-search step, plus `kTermCheckWork` = 65536 counted units | one step's charge |
| FPR | one propagating DFS node, 16 non-propagating ones (`kDeadlinePollNodes`), one RepairSearch node, or one RepairWalk step | `kPropagateDeadlinePollWork` of propagation |
| FPR | one RepairWalk step is a row scan plus one column's damage evaluation, and every `kSoftRestartPeriod`-th step also a rescan of the columns undone since the best state | one row's degree x one column's degree |
| Scylla | one pump round: one PDLP solve, then one FPR rounding (which polls as above) | one PDLP solve |
| FPR, Scylla | one dispatch *setup* — see below | one `compute_var_order`, one shared-LP build |
| fpr_lp | one dispatch *setup*: one of ten arms' `compute_var_order`, or one reference LP solve | one `compute_var_order`, one reference LP solve |

The dive-time row is #118's, and it is the same defect as the presolve
setup with one thing on top: `fpr_lp` charges its work back to the shared
RENS/RINS LP-iteration envelope, so an abandoned setup that already paid
for a reference LP solve still owes that envelope. `build_setup` returns
what it spent (`SetupResult::lp_iterations`) alongside whether the clock
is what stopped it, and `fpr_lp::run` charges it through `charge_dive` on
a path disjoint from the normal one — a bail books once, a completed
setup books once, and nothing is cached across dives, so the next dive
re-pays only for what it redoes. The bail books an
`effort=0` `[Heur] name=fpr_lp phase=dive` line carrying
**`abandoned_setup=1`** (#119) — the field, not the zero effort, is what
`bench/parse_highs_log.py` and `analyze_presolve_probe.py` key on, because
a dispatch that searched and found nothing reports the same zero. The
model-shape and LP-status skips consume nothing and stay silent.

There is **no dive-time measurement** behind that row. Every number in
this section comes from presolve-only runs, which never reach `fpr_lp`;
the row is the same structure gated the same way, not an observed
overrun. The bundled test instances cannot supply one either — their
whole setup is microseconds — so what `tests/test_deadline.cpp` pins is
the entry gate and the bail-versus-skip distinction, and the per-arm poll
carries the same coverage gap #117's setup bail-outs do.

**The residual floors, none of which a constant can cross:**

- **Part of one propagation fixpoint** — and this is the one floor on
  this list that stopped scaling with the model. A DFS node is a `fix`
  plus an AC-3 fixpoint over the whole model, and until #151
  `PropEngine::propagate` had no *deadline* abort channel at all: its
  `kBudgetExhausted` return (#127) is a matrix-access budget, polled
  between rows against a cap of `kPropagateBudgetPerNnz * nnz`, not
  against the clock. So one fixpoint was indivisible, and #127's 10x
  raise of that cap (`10 * nnz` to `100 * nnz`) multiplied this floor by
  the same 10x — the worst case between two FPR DFS polls went from
  ~`160 * nnz` to ~`1600 * nnz` matrix accesses, and a RepairSearch node,
  which polls every node but does two fixpoints (`apply_branch_to_r` on
  R, `sync_changes` on E), from `20 * nnz` to `200 * nnz`. **#151 moved
  the poll inside the fixpoint**, on a cadence of its own
  (`kPropagateDeadlinePollWork` = 256 counted units, its own entry
  above), so the floor is now that cadence plus one row's length —
  independent of `kPropagateBudgetPerNnz`, and of `nnz` up to that one
  row, which on a model with a dense row is still the dominant term. The DFS breaks out on the expiry rather than finishing its
  `kDeadlinePollNodes` batch, so a propagating node is the unit there;
  `kDeadlinePollNodes` still governs the modes that do not propagate
  (`mode_propagates(cfg.mode) == false`), where a node is a `fix` plus a
  value choice and nothing bigger. The expiry travels as
  `PropResult::kDeadlineExpired`, which is **not** a pruning verdict —
  see `kPropagateDeadlinePollWork` for the per-caller decisions.
- **One `compute_var_order`.** All three of FPR, Scylla and `fpr_lp`
  precompute variable orders on the dispatching thread before any worker
  exists — eight orders for FPR, five for Scylla and ten for `fpr_lp`
  (one per LP arm), several of them a clique-cover pass over the whole
  model. **The 34.5 s below was measured against the retired
  `HighsCliqueTable::cliquePartition`** — a random shuffle plus a
  `partitionNeighbourhood` hash-tree walk per variable — which #141
  replaced with `clique_cover::build_clique_cover`, a single linear pass
  over the clique entries. The new pass is plausibly much cheaper, but it
  has not been measured at that scale and `rail02` is not bundled, so
  treat the figure as an upper bound of unknown tightness rather than a
  current measurement. This is
  checked *between* orders, so one order is the floor. It is also the
  largest floor in practice: on `rail02` (542k nonzeros, 16 workers,
  presolve-only) FPR's setup measured 34.5 s, and the tail of a single
  order left 2.2 s of overrun on a 20 s limit. **It scales with the
  model, and 2.2 s is not the worst case**: the same configuration on
  `bab6` (986k nonzeros, default worker count, a 32-thread host — so not
  directly comparable with the rows above) leaves an FPR dispatch running
  ~9 s past a 20 s limit on the single order that crossed it. Scylla's
  unit there is ~11 s and is `ContestedPdlp`'s LP build plus at most one
  order: it measured the same 11.2 s at two different limits, i.e. it
  does not shrink when more of the limit is left, and it cannot be split
  further from outside the dispatch. Budget the residual as a fraction of
  the model, not as a constant.
- **One PDLP solve.** `ContestedPdlp` hands cuPDLP-C the time left on the
  deadline, read *inside* its mutex — a value read before the wait is
  stale by the length of the peer solve the caller blocked behind — and
  cuPDLP-C checks its own clock every iteration. What the limit does not
  cover is the wrapped `Highs::run`'s own per-call LP setup, and the
  granularity is one PDLP iteration. **That limit reaches two consumers
  with different clock origins** (#152): cuPDLP-C measures from this
  solve's `PDHG_Solve` entry, while `Highs::runPresolve` budgets
  `options_.time_limit - timer_.read()` against the *wrapped instance's*
  run time, which accumulates across every solve of the dispatch. Until
  #152 the two met at `T/(1+alpha)` — 51.5-52.5% of the limit, measured
  constant from 0.5 s to 16 s — after which presolve returned a timeout
  and every solve came back with 0 PDLP iterations and `value_valid=0`,
  retiring the chain. `solve_locked` now calls `highs_.zeroAllClocks()`
  before each solve, inside the lock, so both consumers measure from this
  solve. This is not a floor and never was; it is listed here because it
  is what makes the floor above the *only* thing between a Scylla
  dispatch and its deadline. Consequence for full solves: a clock-bound
  Scylla dispatch now spends the whole remaining solve limit rather than
  half of it, so B&B after presolve gets less wall clock than in any run
  recorded before the fix. Nothing in the presolve chain is truncated —
  Scylla is last in `kChain`.
- **One reference LP solve**, `fpr_lp` only (#118). Its setup solves an
  analytic-center LP and a zero-objective vertex LP before the arms, and
  each is handed `min(30 s, Deadline::remaining())` — so unlike the
  variable orders beside them these were *already* bounded by the
  deadline, and remain the floor only at their own granularity, which is
  HiGHS's own clock check inside simplex/IPM. What was missing is that an
  expiry there was invisible: both return an empty vector, the setup read
  that as "LP failed, fall back to the full-obj solution" and built all
  ten orders anyway. The polls around the solves are what separate an
  expiry from a failure, and they are why the bounded half of that setup
  no longer hides the unbounded half.
- **FJ's per-worker solver construction**, unchanged from #114: the
  `addVar` / `addConstraint` / `init` sequence runs before the first
  callback can fire.

None of this un-truncates the chain: `run_sequential` skips a heuristic
once the deadline has passed, so a heuristic that legitimately spends the
whole limit still leaves its successors nothing.

Measured effect of #117, at an effort that cannot bind
(`mip_heuristic_<name>_effort=1e6`) with the patience gate off, presolve-only
at 16 workers:

| run | limit | dispatch ended (before) | (after) |
|---|---|---|---|
| fpr / `rail02` | 20 s | 38.1 s (1.91x) | 22.3 s (1.11x) |
| fpr / `tbfp-network` | 10 s | 16.4 s (1.64x) | 12.1 s (1.21x) |
| scylla / `rail02` | 20 s | 28.7 s (1.44x) | 20.9 s (1.05x) |

The before column is setup, in all three: those dispatches reported
`effort=0` and — for Scylla — `fresh=0 stale=0`, i.e. not one pump round
had run when the limit passed.

Independently re-measured on a different host (32 threads, HiGHS's own
default worker count, so the numbers are not the same experiment as the
table above), as `end_s` over the limit: `rail02` 1.03x (fpr) and 1.05x
(scylla), `tbfp-network` 1.30x / 1.09x, `rail01` 1.00x, `roi2alpha3n4`
1.04x / 1.04x, and — the worst of the named instances — `bab6` 1.45x
(fpr) and 1.24-1.73x (scylla), both setup-bound with `effort=0`. Scylla's
spread on `bab6` is the residual floor showing through: the setup unit is
a fixed ~11 s, so the overrun is whatever part of it the limit did not
already cover, and how much that is depends on when HiGHS's own presolve
handed the chain over. Nothing was killed.

The units differ per heuristic and the values are **not** comparable
across them: FJ counts step units, FPR and LocalMIP coefficient accesses,
Scylla PDLP iterations x nnz. Do not align them numerically; align the
semantics (the same quantile of each heuristic's own inter-acceptance
effort-gap distribution).

### `kPatienceCeilingDivisor` — the clamp on every patience option

- **File**: `src/heuristic_common.h`
- **Default**: `4`, i.e. patience is clamped to `budget / 4`
- **Meaning**: `patience_threshold` reduces any patience at or above a
  quarter of the heuristic's own budget down to that quarter, so a gate
  that exists can always fire strictly before exhaustion. Without it, an
  honestly derived value silently means "never give up" — which is the
  common case, since #113's measured p95 exceeds the ceiling on three of
  the four heuristics, FJ's by orders of magnitude, and is reported
  nowhere. (This file quotes two different multipliers for FJ — `4,400x`
  under "One axis, a floor and a ceiling" and `1,566x` under
  `mip_heuristic_fj_patience`. They disagree, neither reproduces from the
  shipped numbers, and both predate #107's vector. Re-measure rather than
  reconcile.)
- **`0` is not clamped.** It is returned ahead of the clamp and means no
  gate at all, which is what lets a calibration probe measure a heuristic
  with nothing stopping it.
- **The floor outranks it.** `max(budget / 4, 1)`: at `budget <= 2` the
  floor pins the threshold at 1 and the gate coincides with exhaustion or
  never fires; from `budget == 3` up it precedes exhaustion again.
- **Fixed rather than searched**: #107 tuned patience throughout
  `[0, effort/4]` and could not separate anything in it, so there is no
  evidence pointing at the range's edge. Raising the quarter to a half is
  the one knob here worth an ablation arm — it would let LocalMIP's
  measured value stand (see its entry below) and leave the others
  unaffected.

---

### `mip_heuristic_fj_patience` — FeasibilityJump patience

- **File**: `src/mode_dispatch.cpp` (`kChain`)
- **Default**: `0.0` — **no gate** (searched, #107; 13 of 19 survivors
  wanted FJ ungated). `0` is returned ahead of the clamp and means the gate
  is not armed at all, not "give up at once". #113's derived value was
  `0.1416` — itself the clamp to rounding, `0.25 x` the effort option beside
  it, rather than the raw p95 wait of `2.46`; before that, `0.71`.
- **Meaning**: Step units per worker without progress, as a multiple of
  `nnz << 10`. Scope is **per worker**, matching
  `mip_heuristic_fj_effort` — the only one of the four with that scope, so
  the runner-level gate is this times the worker count. The two levels read
  different progress: the runner-level gate counts effort since an
  incumbent improvement, as for the other three, but the worker-level gate
  reads only upstream FJ's own `effortSinceLastImprovement`, which restarts
  at a new fewest violated rows as well as at a better feasible objective
  (#191). Before a first feasible solution an incumbent notion grows however
  fast the violations fall, so it retired FJ before its first solution
  however its search was going. FJ's own counter is HiGHS's own FJ rule
  (`HighsFeasibilityJump.cpp`, `nnz << 8` since the last improvement); SCIP's
  feasjump differs, restarting only on a 10% relative drop, and for FJ
  HiGHS is the reference (#193).
- **Floor: one FJ callback.** The worker-level gate reads the counter only
  at upstream FJ's callback, every `CALLBACK_EFFORT` = 500000 effort units,
  so no worker stalls before 500000 effort units in, whatever the option
  says, and after that a stall is seen only at the next callback, so how
  far past the patience it is seen depends on where the last improvement
  fell. At SCIP's `128 x nnz` the floor binds on every model under ~3900
  nnz, which is why `fj_stall_ends_run` changed no root
  outcome on HiGHS's bundled MIPs (#194). Accepted rather than fixed:
  HiGHS's own FJ reads its patience at the same callback and has the same
  floor. `tests/test_core.cpp` pins it on a two-column model.
  The quarter-of-the-ceiling shape is FJ's own: `nnz << 8` against a
  `nnz << 10` budget is what it shipped before #107, it was the one heuristic already using an
  absolute threshold, and it is the model the other three were moved onto
  and the clamp was taken from.
- **Least trustworthy of the four.** The p50 knee behind its *effort*
  rests on 8 completed dispatches out of 220 (115 were still improving at
  the 30 s cap), and its measured p95 wait is 4,446 — 1,566x its own
  ceiling — so #113's value was entirely the clamp. Read the shipped `0` as
  "FJ improves too rarely for a patience to express", which is also how the
  search read it: 13 of 19 survivors left FJ ungated.
- **Suggested range**: 0.06–1.0, plus `0` for no gate. Values above
  `effort / 4` are clamped down to it.

---

### `mip_heuristic_fpr_patience` — FPR patience

- **File**: `src/mode_dispatch.cpp` (`kChain`)
- **Default**: `0.3372` (searched, #107's `B'-mix-cheapest`, held-out
  validated). **The only one of the four that is a live, unclamped gate**:
  `0.3372 / 3.161 = 0.107x` its effort, well below the `0.25 x` ceiling, so
  the registered value is the threshold the solver applies. #113's measured
  value was `3.064` (re-run 2026-09-06, itself the clamp against a raw p95
  wait of `5649.87`); before that, `1.918`.
- **Meaning**: Coefficient accesses without an incumbent improvement, as a
  multiple of `nnz << 10`, **whole dispatch**. FPR had no worker-level
  gate at all before #111 (`FprWorker::finished()` returned false
  unconditionally); it now has one at this value divided by the worker
  count, and a retired FPR worker stays retired rather than being rebuilt.
- **The heuristic the #116 signal change matters most for**: ~3.3 M pool
  acceptances against 590 incumbent improvements over the probe's 233
  instances. `egout` is the instance it shows up on in this repo's own
  suite — 19.98x charged-effort growth over a 20x budget sweep both before
  and after #111, bounded only once the gate stopped counting
  acceptances (`tests/test_patience_gate.cpp`).
- **Suggested range**: 0.2–8, plus `0` for no gate — the shipped `0.3372`
  sits near the bottom of it. Values above `effort / 4` are clamped down to
  it.

---

### `mip_heuristic_local_mip_patience` — LocalMIP patience

- **File**: `src/mode_dispatch.cpp` (`kChain`)
- **Default**: `3.1943` (searched, #107). It sampled *above* its own clamp
  (`0.972 x` its effort), so `patience_threshold` applies
  `effort / 4` = `0.8216` — the loosest live gate, and a known degeneracy of
  the searched domain rather than a measured value: any sampled patience at
  or above its own clamp is behaviourally identical to every other such
  value. #113's derived value was `3.4902` — the clamp, `0.25 x` effort,
  against a raw p95 wait of `4.93`, the only one of the four whose measured
  wait was near its own ceiling fraction; before that, `7.308`.
- **Meaning**: Coefficient accesses without an incumbent improvement, as a
  multiple of `nnz << 10`, **whole dispatch**. The only one of the four
  whose *measured* p95 (8.50) is within reach of its ceiling fraction
  (7.31), so it is the only one where the clamp is barely doing the work —
  and it is also the heuristic whose improvements most reliably close gap.
  Raising `kPatienceCeilingDivisor`'s quarter to a half would let that
  measurement stand and leave the other three clamped; that is the one
  knob here worth an ablation arm.
- **Residual**: LocalMIP is the least tightly bounded of the four, and
  unevenly so. With both halves of #111 in place, `p0548` at `threads=1`
  and effort 1.00 reaches the identical fifteen incumbents on 27.8M
  effort instead of 92.7M at seed 0 — but is unchanged at seeds 1–3 and
  halved at seed 4, giving 6.00x / 19.99x / 19.99x / 19.98x / 9.93x over
  a 20x sweep; `gt2` over the same five seeds gives 11.22x / 7.25x /
  6.50x / 13.36x / 5.73x. Quote a range, never one of these numbers on
  its own. The spread is not a bimodal flip — each solve is
  bit-reproducible at `threads=1`, and p0548 over seeds 0–9 is a
  continuous 20.7M–92.7M with three seeds at the ceiling — LocalMIP is
  legitimately earning acceptances wherever the ratio stays high. The
  residual is pool-fill and diversity accepts: offers were then
  admitted unconditionally
  while the pool filled (since #204 a copy of an entry's integer part
  is refused unless it improves on that entry), and structurally diverse near-best solutions
  afterwards, both of which used to reset the gate. **#116 closed exactly
  that**: the gate now resets only on an offer that moved the incumbent,
  so those acceptances no longer clear staleness. The numbers above were
  measured before that change and are kept as the record of what the
  acceptance-driven gate did; re-measure them rather than quoting them.
- **Cost**: not free. At effort 1.00, `threads=1`, seed 0, LocalMIP
  alone, the final presolve-phase incumbent is unchanged on `p0548`
  (28271, and the same fifteen incumbents on the way) and `flugpl`
  (1201500), but worse on `gt2` (42355 → 45855, **+8.3%**), `rgn`
  (112.8 → 134.0, **+18.8%**) and `dcmulti` (212709 → 219964,
  **+3.4%**) — all minimisations, so higher is worse. The effort saved
  on those same five is 3.33x (p0548), 1.78x (gt2), 2.63x (rgn), 4.00x
  (dcmulti) and 1.00x (flugpl), **geomean 2.29x**. A worker that keeps
  improving its own solution without beating the pool's worst-of-ten now
  retires and is rebuilt from a pool restart, so it is redirected rather
  than killed. Whether that trade wins is a #106 question.
- **Suggested range**: 1–16, plus `0` for no gate. Values above
  `effort / 4` are clamped down to it.
- **`HeuristicBudget::local_mip_stall_ends_run`** (#203; core
  `run_until_stopped` only, default off, never set by the presolve
  dispatch, so it moves nothing here): SCIP localsearch's rule, one run
  ended by effort without cutting the violated rows by 10% or improving the
  objective. The worker's counter is the same effort since the sink's best
  moved, also restarted when the violated-row count falls to at most 90% of
  **the count at the counter's last restart** — not of the fewest seen, so
  a worker's internal restart (`kRestartInterval`), which raises the count,
  must cut below that reference again. An incumbent move restarts it and
  takes the count then, which is 0, so from then on only the objective
  counts. Its patience is the caller's (`worker_stale`); a retired worker
  ends the run instead of being rebuilt, as `fj_stall_ends_run` does for FJ.

---

### `mip_heuristic_scylla_patience` — Scylla patience

- **File**: `src/mode_dispatch.cpp` (`kChain`)
- **Default**: `0.0` — Scylla ships disabled (`mip_heuristic_scylla_effort`
  is also `0`), so its gate is moot (#107). #113's derived value was `0.767`
  — the clamp, `0.25 x` effort, against a raw p95 wait of `18.96`; before
  that, `0.284`.
- **Meaning**: PDLP-iteration x nnz units without an incumbent
  improvement, as a multiple of `nnz << 10`, **whole dispatch**. Small in
  absolute terms because one PDLP solve charges `iters x nnz`, so this is
  a handful of unproductive pump rounds rather than hundreds of matrix
  sweeps.
- **Granularity floor**: Scylla cannot honour a threshold below the cost
  of one attempt, and one attempt charges a whole PDLP solve
  (`iters x nnz`), which exceeds `512 x nnz` by 2–7x on the bundled
  instances. Its effective floor is therefore `N x one PDLP solve`
  regardless of what this constant says, and lowering it buys nothing.
  The per-attempt cap does not help: on `dcmulti` at effort 0.05,
  `attempt_cap` is already 45,192 — 15x below the 678k ceiling — and each
  attempt still charges ~1.35M, because `run_cap` does not govern a PDLP
  solve once it has started. Fixing this means bounding the solve itself
  (a PDLP iteration cap derived from the remaining patience room), not
  bounding the attempt. **Flagged for #106.**
- **Suggested range**: 0.12–2, plus `0` for no gate — though on Scylla
  `0` and any value below one PDLP solve are observationally the same,
  for the reason above. Values above `effort / 4` are clamped down to it.

---

### `mip_heuristic_recombine_patience` — recombination patience

- **File**: `src/mode_dispatch.cpp` (`kChain`)
- **Default**: `0.0` — no gate; the heuristic itself ships off.
- **Meaning**: Effort without an incumbent improvement, as a multiple of
  `nnz << 10`, **whole dispatch**: the "no improvement within a work budget"
  that ends recombination (#229). cuOpt's `diversity_step` counts rounds and
  also resets on an offspring entering the top three of its population; here
  only an offer moving the best resets it, as every patience gate reads it
  (#116). One attempt is one step, whose FJ checks its budget only at its
  callback, so the gate fires in steps of at least that much on a small model.
- **Suggested range**: 0.1–1, plus `0` for no gate. Values above
  `effort / 4` are clamped down to it.

---

### `mip_heuristic_ruin_patience` — ruin-and-repair patience

- **File**: `src/mode_dispatch.cpp` (`kChain`)
- **Default**: `0.0` — no gate; the heuristic itself ships off.
- **Meaning**: FJ step units without an incumbent improvement, as a
  multiple of `nnz << 10`, **whole dispatch**. One attempt is one repair of
  at most `repair_budget`, capped by the attempt cap; FJ is held to it past
  its setup (#309), so one repair overshoots that cap by FJ's setup (two
  passes over its nonzeros) and one step.
- **Suggested range**: 0.1–1, plus `0` for no gate. Values above
  `effort / 4` are clamped down to it.

---

## Presolve-Only Exit (issue #106)

### `mip_heuristic_presolve_only` — stop after the presolve chain

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `false`
- **Meaning**: When true, the solve exits after the presolve heuristic
  chain and **before the root LP**, keeping whatever incumbent the chain
  produced. It is a measurement mode, not a solver mode: inside a full
  solve a presolve heuristic runs for ~2 s of a 60 s limit and B&B owns
  the rest, so a primal-integral score over the whole solve dilutes the
  thing being tuned into seed noise. A presolve-only run scores exactly
  the chain.
- **Reported status**: `kSolutionLimit`, which maps to
  `HighsStatus::kWarning`. That is what HiGHS itself assigns when a
  user-configured search-size limit stops the solve (`mip_max_nodes`,
  `mip_max_leaves`, `mip_max_improving_sols`), and presolve-only is that
  kind of limit. It is also the shape of status that survives
  `cleanupSolve`, which overwrites only `kNotset` and `kInfeasible` —
  either of those would be rewritten to `kOptimal` whenever the chain
  found anything, claiming optimality for a solve that never computed a
  dual bound. The solution is still extracted; `Highs::callSolveMip` keys
  that off `solution_objective_`, never off the model status. With no
  solution the run reports an infinite primal bound and solution status
  `-`.
- **Not** `mip_max_nodes = 0` (checked inside the B&B loop, so the root
  LP and the dive heuristics run first) and **not**
  `mip_root_presolve_only` (controls where presolve is applied, not when
  the solve stops). Both were tried.
- **Side effects**: no root LP means no dual bound (`mip_dual_bound` is
  `-inf`), no B&B nodes, no LP iterations, and no dive-time heuristics —
  `fpr_lp` never runs under this option, and neither do RENS/RINS.

---

## Rebuild Restart (issue #200)

What a FJ or LocalMIP worker restarts from when the runner rebuilds it — a
worker that retired by itself, stalled past its patience, or was asked to
restart by a `run_until_stopped` caller's `restart_now`. A slot's **first**
worker is not a restart, and starts as before under every value. The
defaults leave every trajectory unchanged, draw for draw; the arms exist so
the reference local searches' restarts can be measured (#201).

### `RestartPoint` — the restart point a rebuild takes

- **File**: `src/heuristic_context.h` (`HeuristicBudget::restart`, `rebuild_restart_point`, `hybrid_restart`)
- **Values**:
  - `kDefault` — before #200. LocalMIP takes the caller's `RestartSource`,
    else the pool's `kMixed` draw (a crossover or a biased copy), else the
    view's incumbent, else a fresh construction, and then perturbs it
    (`kPerturbBinaryFraction`). FJ takes the source, else the pool's best,
    else the incumbent.
  - `kBest` — the source's point, else the pool's best entry (drawing
    nothing), else the incumbent, **unperturbed**: Local-MIP v2's default
    `restart = best` and CP-SAT ViolationLS's restart. For FJ this is
    `kDefault` exactly, since FJ already restarts from the best as it is.
  - `kHybrid` — the same base, then Local-MIP v2's `hybrid_restart`
    ([`restart.cpp`](https://github.com/shaowei-cai-group/Local-MIP/blob/3bd2d61/src/local_search/restart/restart.cpp)):
    each column keeps the base's value or takes a random one, 50/50. The
    random value follows its `sample_random_value`: uniform over the
    column's integers when it is an integer column with both bounds finite
    (a binary is 0 or 1, a fixed column its bound), uniform over its
    interval when it is continuous with both bounds finite, and the base's
    value otherwise. No further perturbation.
- With no base point at all (no source, an empty pool, no incumbent) every
  value takes the `kDefault` path, as Local-MIP v2 falls back to a random
  start before its first feasible solution.
- **Deviation**: an integer column whose finite range exceeds
  `kSafeInt64DoubleRange` keeps the base's value, as an unbounded one does,
  rather than drawing over a range no `int64_t` holds.

### `mip_heuristic_fj_restart` — FJ's rebuild restart point

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `0`
- **Meaning**: `RestartPoint` for FJ's rebuilds in the presolve chain: `0`
  default, `1` best, `2` hybrid. `1` is `0` for FJ (see above).

### `mip_heuristic_local_mip_restart` — LocalMIP's rebuild restart point

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `0`
- **Meaning**: `RestartPoint` for LocalMIP's rebuilds in the presolve
  chain: `0` default, `1` best, `2` hybrid.

### `mip_heuristic_local_mip_restart_weights` — LocalMIP's restart weight draw

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `false`
- **Meaning**: `HeuristicBudget::randomize_restart_weights`. At a rebuild,
  with probability ½ every constraint weight and the objective weight start
  at a uniform draw from {1, 2} instead of 1 — CP-SAT's weight draw at a
  restart (`LsOptions::Randomize`, `ortools/sat/feasibility_jump.cc`),
  which starts them at Uniform(1, 2).
- **Deviation**: LocalMIP's weights are integers, bumped by +1 and smoothed
  by −1 down to 1, so a real-valued draw has no direct analogue; {1, 2} is
  the integer reading. Every draw sits behind the flag, so the default
  stream does not move. FJ has no weight arm: its weights live in
  upstream's `feasibilityjump.hh`.

---

## FJ Personas (issues #206, #365, #369, #370, #371, #386)

FJ's lane table, after cuOpt's CPU FJ portfolio
(`feasibility_jump/cpu/portfolio.cpp`, `apply_lane_diversification`;
starts in `cpu/starts/covering.cpp`, `cpu/starts/cardinality.cpp`,
`cpu/starts/affine.cpp`, `cpu/starts/chain.cpp` and `cpu/setup/bounds.cpp`). FJ slot `s` is
cuOpt's lane `s % kLanePeriod` (`lane_of`), in the presolve chain and in a
long-lived slot alike, and its first worker starts as that lane does. The
lanes' start personas are `kLanePersonas`: the covering start on lanes 3
and 10, when a covering, partitioning, `= k` or `>= k` row exists; the
exact-k start then the covering start on lane 8, when an exact-k row with
`k >= 1` exists, else the covering start alone if that is supported.

The precedence start (#370; cuOpt's `apply_precedence_completion_start`,
`precedence_completion_start`) follows lane 8's starts when at least
`kPrecedenceLowerNum / kPrecedenceLowerDen` of the rows have a finite lower
side and no upper one (`precedence_start_applies`); lane 8 then takes the
`kPrecedence` persona, and otherwise the choice above. cuOpt builds lane
8's exact-k and covering starts with the portfolio and runs the precedence
start first thing on the lane's own worker, so after them; that order is
kept. In up to `kPrecedencePasses` passes over the rows in order, each
lower-only row short by more than `feastol` whose one positive coefficient
on a continuous column belongs to its head raises the head by the deficit
over that coefficient, capped at the head's upper bound; the row
activities follow each raise. The best pass, by fewer violated rows then
less total violation, is kept only if it beats the start it was given by
that test. It stops at a pass that changes nothing, at a point with no
violated row, or at `kPrecedenceEffortCap`. cuOpt's lane 0 also takes it;
lane 0 is vanilla FJ here.

The affine equality start (#371; cuOpt's `apply_affine_equality_start`,
`affine_equality_start`) is lanes 2 and 4's persona (`kAffine`) when the
model has a row with exactly equal finite sides and a nonzero coefficient
on a column whose bounds differ (`RowStructure::affine_rows`,
`affine_start_applies`), and the last step of lane 11; cuOpt runs it on the
lane's own worker, after the portfolio's starts. Its block is the first
such rows in row order, at most `kAffineMaxRows` and
`kAffineBlockEntries / ncol`; each row is scaled to unit norm over the
unfixed columns (integer bounds rounded inwards), the rows' Gram matrix
plus `kAffineRidge` is factored by Cholesky, and every column's image is
whitened by the factor. Every column with a nonzero whitened image is set
to 0 clamped into its bounds; then each iteration takes the best
integer-rounded coordinate move on the whitened residual's squared norm,
else the best unit exchange from one of up to `kAffineDonorDraws` integer
donors to an integer receiver, else an augmented-Lagrangian multiplier
step (`kAffineMultiplierStep`, decayed by `kAffineMultiplierDecay` every
`kAffineDecayPeriod` stalls). Each new lowest residual is checked on the
whole model; the best, by fewer violated rows then less total violation,
is kept only if it beats the start it was given by that test, and a point
with no violated row within its domains is kept and ends the descent. It
also ends at a residual below `kAffineSolvedMetric` or at its cap
(`affine_effort_cap`), which keeps the best.

The fixed-charge network start (#383; cuOpt's
`apply_fixed_charge_network_start`, `fixed_charge_network_start` in
`src/fj_network_start.cpp`) runs on every lane but 0 and 8
(`lane_runs_network`, cuOpt's `use_fixed_charge_network_start`) after the
lane's other starts and before its affine start, when the model has a
precedence row (`network_start_applies`: a capacity row is one by shape)
and at most `kPersonaNnzLimit` nonzeros; a lane that keeps a point runs
none, as in cuOpt. It certifies a bijective fixed-charge flow network,
else leaves the start alone: every binary opens one arc through a
two-entry `<= 0` capacity row with one continuous flow column, and has
coefficient 1 in its other rows; every other column is fixed and in no
row; every other row is a group row (all arc binaries) or a node (a finite
equality, its side the demand). A shortest-path tree, arcs weighed by
their fixed plus unit cost jittered by `kNetworkJitter` (or
`kNetworkJitterBoth`), grows from the sources, else the root, to every
node with positive demand or a required parent; on at most
`kNetworkReparentNodes` nodes each node then takes the incoming arc that
cuts the tree's cost by more than `kNetworkReparentGain`, sweep after
sweep. The tree's flow, its arcs open, replaces the start only within the
domains with no row violated, and a kept tree skips the lane's affine
start, which in cuOpt returns once a start is feasible
(`feasible_found`). As in cuOpt's commit (`try_commit_start`), a tree
after a point the lane already kept, lane 5's p-median start or lane 6's
unit-commitment start, replaces it
only if its objective is lower by more than `kStartCommitGain`; a seeded
lane's start is replaced or left as it came. It reads the model's integrality, where
cuOpt's climber first promotes implied integers, which can fail a flow
column's capacity row there. On a propagating lane it reads the
propagated domains (#386).

The p-median start (#396; cuOpt's `apply_pmedian_start`, `pmedian_start`
in `src/fj_pmedian_start.cpp`) is lane 5's persona (`FjPersona::kPmedian`).
It runs before the network start, and a lane that keeps a point runs none.
It recognises a p-median or p-center model, else leaves the start alone.
Binaries are counted on the view's bounds, as cuOpt counts them on its
climber's. The model comes in one of two forms:
- **Epigraph**: every column binary but one continuous hub; one `sum x = 1`
  row per client, one `sum y = K` row, `x - y <= 0` per assignment, and
  `d x - c h <= 0` bounding the hub. A client's costs must be one weight
  times its distances, to `kPmedianWeightTolerance`.
- **Chain**: one equality closing `W - K` facilities, and every other row
  `a + b - z <= 1`, each client's facilities a chain of continuous columns.

Either form needs at least two clients and two open facilities, and at
most `kPmedianMaxEntries` client-facility pairs. The search runs random
restarts until its cap (`pmedian_effort_cap`), each a best-swap descent
from a random `K`-subset, a swap taken for a gain above
`kPmedianSwapGain`. The best set's point replaces the start only within
the domains with no row violated, as `try_commit_start` does. A kept
point skips the lane's affine start and sets the objective the network
start must beat.

**Reading taken**: the chain form's cost table charges a client served at
position `p` of its chain the weights of its first `p` chain columns, one
more than the model's recurrence sets to 1 there. It is kept as written:
the table only ranks open sets, and the committed point is built from the
recurrence. The restarts shuffle with an `Rng` of the slot's seed and
`kPmedianStream`, not cuOpt's PCG. The commit reads `feastol` where
cuOpt's tests the bounds exactly and the rows to its absolute tolerance.
Sums are plain where cuOpt's are compensated.

The unit-commitment start (#397; cuOpt's `apply_unit_commitment_start`,
`unit_commitment_start` in `src/fj_unit_commitment_start.cpp`) is lane 6's
persona (`FjPersona::kUnitCommitment`). It runs after bound propagation,
on the lane's domains, and before the network start; a lane that keeps a
point runs none. It needs at least `kUnitCommitmentMinGroups` binaries,
counted on those domains, and not every column binary. It proves from the
matrix that the model is a unit-commitment schedule, else leaves the start
alone:
- **Mode groups**: zero-rhs equalities `-a u + a m_1 + … + a m_k = 0`, all
  binary, at least `kUnitCommitmentMinGroups` of them before the
  production rows add single-mode ones.
- **Products**: continuous columns bounded by one commitment from below
  and from above by two-entry zero-rhs rows, at least
  `kUnitCommitmentMinProducts` of them. Two commitments on one product
  decline the start.
- **Periods**: exactly `kUnitCommitmentHorizon` balance rows summing
  products at +1, each product and unit-period in one of them, and a
  reserve row per period summing them at -1.
- **Couplings**: at least one startup/shutdown pair (a `+a/-a` continuous
  pair against a commitment difference in an equality), and at least one
  duration row of three or more commitments. Units are the connected
  components of the commitments under rows of commitments and repair
  slacks alone.

Units are ordered by merit (each product's cost times its capacity plus
its mode's cost, over the unit's capacity, an epigraph model's cheapest
cost-line slope standing in for a product with no cost). The search
sweeps the committed capacity in `kUnitCommitmentSweepSteps` steps, then
flips units, most expensive first, in `kUnitCommitmentFlipPasses` passes.
Each candidate set is dispatched period by period in merit order, with
mode swaps and repair slacks raised, scored with
`kUnitCommitmentPenalty`, and audited to `kUnitCommitmentTolerance`; the
lowest-objective point that passes, and lies within the domains with no
row violated, replaces the start. A kept point sets the objective the
network start must beat.

**Readings taken**: the unit order is a stable sort, where cuOpt's
`std::sort` leaves ties to its library; sums are plain where cuOpt's are
compensated; the commit's re-check reads `feastol`. cuOpt publishes each
better point as it finds it; this keeps the best and returns it when the
search ends, which gives the same start. **Deviation**: no start runs above
`kPersonaNnzLimit`, since lane 6 is then seeded with no persona, where
cuOpt's `start_nnz_limit` gates only its covering, cardinality and bound
propagation starts and still runs this one, on unpropagated bounds (the
p-median and network starts inherit the same gate).

**Which model it reads** (#406): cuOpt runs this start in its early CPU
FJ, on the original model, before its scaling and Papilo; the chain's lane
6 reads the model HiGHS's presolve hands over, whose row and column
scaling (`HPresolve::scaleMIP`, on with `presolve=off` too) and reductions
take away the structure, so it declines MIPLIB's uccase family. Early FJ
(`mip_heuristic_early_fj_effort`) therefore runs slot 6 on the original
model as well, with `mip_heuristic_fj_personas` and the chain's FJ on and
at least 7 HiGHS threads (the chain then has a slot 6), on a second
thread and a budget
the size of its slot 0's, where the start sees the unscaled rows.
**Deviation**: cuOpt's early FJ runs more lanes; early FJ runs slot 0,
plain FJ, and this one.

Bound propagation (#386; cuOpt's `apply_bound_propagation`,
`bound_propagation`) runs on lanes 2, 4, 6, 8, 12 and 14
(`lane_propagates`: cuOpt's even lanes, but lane 10, which cuOpt turns off
for its LP start, and lane 0, vanilla FJ here), whatever the model and
the persona, after the lane's construction and precedence starts and
before its network and affine starts, cuOpt's `cpufj_solve` order. On a
lane-local copy of the column bounds
(`LaneDomains`), up to `kBoundPropRounds` passes over the rows while a
pass changes a bound: each row with a finite side takes its minimum and
maximum activity over the domains, each a compensated sum and only if
every term is finite, and each of its columns the limit the rest of the
row leaves it, rounded for an integer column, committed only if it moves
the bound by more than `kBoundPropCommitScale` × `feastol` and does not
cross the other bound. A row's activities are not refreshed as its own
columns narrow, as in cuOpt's. The start is then clamped into the
domains, and every worker of the slot, rebuilds included, searches them
(`with_domains`); the shared view and HiGHS's state are never written.
Charged one unit per entry read; a `[FjPersonas] slot= boundprop_passes=
bounds_tightened=` verbose line gives each slot's result, and the chain's
`[FjPersonas]` line its `slots_boundprop=`.

Lanes 3, 5, 10 and 13 (`lane_pivots`, cuOpt's
`use_fundamental_cycle_pivot`) also keep that tree (#384): its arcs, the
tree arcs, each node's arcs (inert and forbidden ones left out) and the
closed arcs, the non-tree ones with both ends in one tree component. Once
the first worker's search has been feasible and no row is violated, each
FJ step first tries cuOpt's fundamental-cycle pivot
(`FeasibilityJumpSolver::setNetworkBasis`): the next closed arc, round
robin, enters at 0 or its capacity, the flow goes round its tree cycle as
far as the tightest arc allows, binaries open or close with their flows,
and the first path arc driven to a bound leaves. It is taken on a lower
objective, or by annealing on lanes 5 and 13
(`kPivotTemperatureLane5`, `kPivotTemperatureLane13`), and applied, as
that step's move, only if every touched column stays in its domain and
every touched row is satisfied. A rebuilt worker has no tree, as cuOpt's
new climber has none. **Reading taken**: cuOpt's iteration count is FJ's
steps before this one, its absolute tolerance FJ's `feastol`, and a row is
satisfied as FJ counts it, its activity recomputed in long double as
cuOpt's is.

Equality substitution (#387; cuOpt's `use_equality_substitution`,
`make_equality_reduced_climber` and `try_equality_substituted_solve`) runs
on lanes 4, 8 and 12 (`lane_substitutes`: cuOpt's `lane % 4 == 0`, but
lane 0), after the lane's start and bound propagation, on the propagated
view (`reduce_equalities`, `src/fj_substitution.cpp`), unless the start is
already feasible (cuOpt's `feasible_found`: the network start kept its tree
or the affine start found a point with no violated row). Each exact
equality, shortest first, eliminates one column: never a binary (integer on
[0, 1] at the propagated domains, as cuOpt rebuilds its binary index after
propagation) or a fixed one, a
coefficient of ±1, or for an integer column one equal to the gcd of an
all-integer row and its side, so every lifted value stays integral; of the
admissible columns, the one whose rewrite touches the fewest entries. Every
other row holding it is rewritten, and the equality is kept as a row
bounding the rest by the pivot's domain. A pivot is rejected when a
rewritten entry is not finite or past `kSubstitutionMaxCoef`, a rewritten
side is not finite (cuOpt caps no side's magnitude), or
the rows would pass the fill limit (`kSubstitutionFill`, or
`kSubstitutionChainFill` on a cumulative-chain scheduling model). When a
column was eliminated, the start is projected onto the reduced model, which
is propagated again (cuOpt's child keeps `use_bound_prop`), and every worker
of the slot, rebuilds included, searches it. The slot's first start re-runs
the lane's on-worker starts on the reduced model (#392;
`apply_reduced_lane_start`, as cuOpt's child copies the lane's policy into
`cpufj_solve`), over the reduced model's own `detect_structure` (one unit
per nonzero, skipped above `kPersonaNnzLimit` or once the start budget has
seen the deadline pass), in cuOpt's order: lane 8's
precedence start where `precedence_start_applies` on the reduced rows, then
the propagation, then the network start on lanes 4 and 12 and the affine
start on lane 4, each gated on the reduced model, all charged to the slot's
start budget; the portfolio's construction steps are not re-run, as cuOpt
builds them on the parent only. The reduction also builds the reduced
rows column-wise, which those starts read, one unit per reduced nonzero
past the substitution's cap. Each find is lifted
(`lift_solution`: the substitutions backwards, compensated, each pivot
clamped and rounded) and checked against the slot's columns and every row
of the model within `feastol` before it reaches the sink, at the model's
objective. A `[FjPersonas] slot= substitution pivots= columns= rows=
nonzeros=` verbose line gives each slot's result. **Deviations**: the
budget is effort and the deadline (`kSubstitutionEffortCap`); a rejected
lift retires the worker, and the slot goes on in its own model if none of
its workers had offered a lifted find (cuOpt's fallback), else in the
reduced model, where cuOpt's lane ends; and a rebuilt worker of the slot
starts from its pool point projected onto the reduced model, running none
of the lane's starts again, as the lane's own rebuilt workers run none.

The structural completion (#369; cuOpt's
`apply_structural_completion_start`) is the lock-weighted start
(`lock_weighted_start`), the exact-k start, the covering start, then the
anchor repair (`anchor_repair`). Lanes 1 and 9 run it; lane 11 runs the
covering start, the completion, the covering start again, then the affine
start (#371); lane 12
runs the ambiguous-lock start (`ambiguous_lock_start`), the covering
start, then the completion; lane 15 runs the completion, then the ordinal
midpoint (`ordinal_midpoint_start`). These lanes take their persona
whatever the rows, since the lock-weighted step always writes the start.
**Reading taken**: on lane 12 the completion's lock-weighted step then
resets every column the ambiguous-lock coins set, from the same bounds;
only what the covering step moved on a column with an infinite bound
survives, so on a bounded model lane 12 starts as lane 1 does. cuOpt's
code does the same, and it is kept.
Lane 4's construction start runs in cuOpt only without an LP start, which
its lane 4 always sets, so its only start here is the affine one (#377
owns the LP lanes). cuOpt's lane 10 turns the affine start off, which it
never set there; a lane that keeps a point runs no start, the affine one
included, as in cuOpt. The other
lanes' starts are #312's later sub-issues, and those lanes stay seeded
but for the network start; lane 0 is vanilla FJ.

The seeding rule is cuOpt's (`early_cpufj.cu:start`,
`root_heuristics.hpp:start_persistent_lanes`): with a point to start from
(the restart source's, the pool's best, else the incumbent snapshot), odd
lanes and lane 0 start from it with their persona off, and even lanes drop
it and start as with none (`lane_ignores_point`). Without a point, a lane
applies its persona to FJ's bound start. **Reading taken**: cuOpt's even
lanes start from "zero"; here that is FJ's no-point start, each column's
lower bound else its upper else 0 (`fj_bound_start`), what a lane does
without an incumbent, not a clamped zero. The seeding rule ignores
`kPersonaNnzLimit`; only the persona starts are gated by size.

Only a slot's first worker takes its lane start; rebuilds restart from the
pool as before (cuOpt's lanes never return to their start). The covering,
exact-k and anchor-repair steps keep their result only if it leaves fewer
violated rows than they found, so a feasible start passes them unchanged;
the lock-weighted, ambiguous-lock and ordinal-midpoint steps overwrite the
start unconditionally, as cuOpt's do. The starts are charged to FJ's
effort (#326): the detection pass, one read of every nonzero, runs only
when a slot has a persona lane (or, with `mip_heuristic_fj_exchange`, an
exchange lane), and comes out of the dispatch's total; each persona start —
its passes over the rows, O(passes · nnz log width), gated by
`kPersonaNnzLimit` — is added to its slot's first attempt and taken off
that worker's own budget (`StartBudget`). Every step of a lane start, bound
propagation included, reads the integer domains capped at
`kIntegerDomainLimit` (cuOpt's `cap_integer_domains`), and a start the lane
table builds ends with every column, continuous ones too, clamped to
`kStartMagnitudeLimit` (cuOpt's `clamp_start_magnitude`, #379), unless it
is a feasible kept point (a network, p-median or unit-commitment point, or
an affine one with no violated row within its domains, checked only when
the clamp would move it), which cuOpt reports before its clamp and nothing
here offers first. A long-lived slot plans its lane,
builds its first worker and books both in its first attempt. **Reading
taken**: a long-lived slot resumed after a root restart starts as its lane
again in the new presolved space, seeding rule included, as the chain's FJ
dispatch on that space does; cuOpt has no restart of this kind to follow. A start polls the solve's deadline and
stops there, keeping the last step that finished; the detection pass is
skipped past the deadline. With the option on, a `[FjPersonas]` verbose
line gives the chain's row counts and slot assignment, and each FJ
`[HeurSol]` line its slot's `lane=`.

**Deviations** (beside the code in `src/fj_personas.cpp`): no wall-clock
start budget of its own (cuOpt: 0.4 s covering, 0.5 s exact-k, 0.1 s
anchor repair), so the start is reproducible unless the solve's deadline
ends it; stable sorts; `feastol` where cuOpt hard-codes `1e-6`; a plain
rather than compensated row sum. The ambiguous-lock coins are an `Rng` of
the slot's seed and `kAmbiguousLockStream`, not cuOpt's PCG. The
ordinal-midpoint groups are `detect_structure`'s exact-k rows, not cuOpt's
cardinality index. A step the deadline cuts keeps its input, where cuOpt's
clock cut of the anchor repair keeps a partial repair that helps. Above
`kPersonaNnzLimit` every lane is seeded, where cuOpt gates only its lock,
covering and exact-k steps by size and still runs its anchor repair,
ordinal midpoint and precedence start. The integer cap and the start clamp
(#379) hold a start the lane table builds; a lane that keeps its point, a
seeded lane that neither propagates nor keeps a network start, and lane 0
start unclamped, where cuOpt clamps every lane's start, and so does a
feasible kept point, which cuOpt reports before clamping it. Only a
propagating lane's workers search the capped domains. Lane 0's workers do
not hold their moves to `kStartMagnitudeLimit`, where cuOpt's climber holds
every lane's (#405). The precedence start
stops at `kPrecedenceEffortCap` units of its own charge, read at every
row, where cuOpt reads a 0.05 s clock every 512 rows; its gate reads
`detect_structure`'s row count, and a model with no rows, which cuOpt's
gate passes, stays seeded on lane 8. cuOpt's `low_latency` mode, which
turns it off, has no counterpart here. It reads `feastol` where cuOpt
reads `row_tolerance`, 0.9 of its absolute tolerance, for a row's deficit
and for its violated-row count. The affine start stops at its effort cap
(`affine_effort_cap`), read between iterations, where cuOpt reads a clock;
it reads `feastol` for its violated-row count and its bound and
integrality check where cuOpt reads its row and variable tolerances; its
exchange draws are an `Rng` of the slot's seed and `kAffineStream`, not
cuOpt's PCG; it follows the network start (#383). The p-median start
(#396) runs on lane 5 and the unit-commitment start (#397) on lane 6,
neither of which has an affine start. Bound propagation reads `feastol`
where cuOpt reads its integrality tolerance, to round a limit, and its
absolute tolerance, for the commit threshold, as `FjWorker` rounds an
integer column's bounds with `feastol`; it takes a row's two activities in
one read, the same sums; lane 0 does not run it; a deadline cut keeps the
bounds it proved, each step being valid on its own; and no binary index is
rebuilt after it, as cuOpt's is, since its two readers after it read the
propagated domains themselves: the unit-commitment start, which needs
cuOpt's rebuilt count, counts binaries on the lane's domains
(`count_binaries`), and the equality substitution classifies binaries from
them.

### `mip_heuristic_fj_personas` — FJ's lane table

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `false`
- **Meaning**: `HeuristicBudget::fj_personas`, read by `fj::run` and
  `fj::run_until_stopped`: each FJ slot's first worker starts as its lane
  (`lane_persona`, `apply_lane_start`), and every worker of the slot
  searches with its lane's weight policy (`lane_weight_policy`, #366) and
  move policy (`lane_move_policy`, #367).

### `kLanePersonas`

- **File**: `src/fj_personas.h`
- **Default**: covering on lanes 3 and 10; exact-k (then covering), then
  the precedence start, on lane 8; the completion on lanes 1 and 9; covering, completion, covering on
  lane 11; ambiguous lock, covering, completion on lane 12; completion,
  ordinal midpoint on lane 15; the affine start on lanes 2 and 4; the
  p-median start on lane 5 (#396); the unit-commitment start on lane 6
  (#397); seeded elsewhere
- **Meaning**: each lane's start persona, cuOpt's
  `apply_lane_diversification` start switch over the starts this repo has
  (`lane_persona` narrows the covering and exact-k lanes to what the rows
  support). Lanes whose cuOpt start is not ported yet stay seeded; lane 4's
  runs in cuOpt only without an LP start, which its lane 4 always sets, so
  it has none.

### `kLanePeriod`

- **File**: `src/fj_personas.h`
- **Default**: `16`
- **Meaning**: cuOpt's lane count. A slot is lane `slot % kLanePeriod`
  (`lane_of`), so slots 0, 16, … are all lane 0, vanilla FJ. The lane
  table (`kLanePersonas`), the seeding rule (`lane_ignores_point`) and the
  exchange lanes (`is_exchange_slot`) all read it.

### `kPersonaNnzLimit`

- **File**: `src/fj_personas.h`
- **Default**: `8'000'000`
- **Meaning**: cuOpt's `start_nnz_limit`: above it every slot is seeded and
  none exchanges (#218), and the detection pass does not run.

### `kIntegerDomainLimit`

- **File**: `src/fj_personas.h`
- **Default**: `1e7`
- **Meaning**: cuOpt's `integer_domain_limit` (`cap_integer_domains`,
  #379): a lane start's steps, bound propagation included, read every
  integer column's domain cut to `±1e7`, unless that range is empty (a
  domain wholly past it keeps its bounds); a propagating lane's workers
  search the capped domains. The model's bounds are untouched.

### `kStartMagnitudeLimit`

- **File**: `src/fj_personas.h`
- **Default**: `1e7`
- **Meaning**: cuOpt's `start_magnitude_limit` (`clamp_start_magnitude`,
  #379): a start the lane table builds ends with every column, continuous
  ones too, clamped into its lane domain cut to `±1e7`, unless that range
  is empty. On every lane but 0, each FJ move is held to the column's
  bounds cut to `±1e7` too, unless that range is empty (cuOpt's
  `apply_move`, #405; `MovePolicy::magnitudeLimit`). The directed kick is
  not held, as cuOpt's is not; random redraws already draw inside `±1e7`
  (`kKickValueCap`).

### `kCoveringPasses`

- **File**: `src/fj_personas.h`
- **Default**: `2`
- **Meaning**: cuOpt's `max_passes` of the greedy covering start: passes
  over the rows, shortest first.

### `kAnchorRepairViolatedShare`

- **File**: `src/fj_personas.h`
- **Default**: `5`
- **Meaning**: cuOpt's `anchor_repair_violated_share`: the anchor repair
  runs only when more than `nrow / kAnchorRepairViolatedShare` rows
  (integer division) are violated, so a fifth.

### `kAmbiguousLockGap`

- **File**: `src/fj_personas.h`
- **Default**: `1`
- **Meaning**: the ambiguous-lock start sends a column whose up and down
  lock counts differ by at most this to a random bound (cuOpt's literal
  `std::abs(up - down) <= 1`), unless its up locks are fewer, when it goes
  up.

### `kAmbiguousLockStream`

- **File**: `src/fj_personas.h`
- **Default**: `1`
- **Meaning**: cuOpt's `fj_ambiguous_lock_rng_stream`: the ambiguous-lock
  coins are this stream of the slot's seed (`ambiguous_lock_rng`), apart
  from the worker's own draws.

### `kOrdinalMinWidth`, `kOrdinalMinGroups`, `kOrdinalCoverNum`, `kOrdinalCoverDen`

- **File**: `src/fj_personas.h`
- **Default**: `3`, `16`, `3`, `4`
- **Meaning**: the ordinal-midpoint start's gate (cuOpt's literals): exact-k
  rows of at least `kOrdinalMinWidth` members that share no column and have
  one member at 1, at least `kOrdinalMinGroups` of them, holding at least
  `kOrdinalCoverNum / kOrdinalCoverDen` of the binary columns.

### `kPrecedenceLowerNum`, `kPrecedenceLowerDen`

- **File**: `src/fj_personas.h`
- **Default**: `9`, `10`
- **Meaning**: cuOpt's `precedence_lower_num` / `precedence_lower_den`: the
  precedence start runs when `den * lower_only_rows >= num * rows`, in
  integer arithmetic, on a model with rows.

### `kPrecedencePasses`

- **File**: `src/fj_personas.h`
- **Default**: `24`
- **Meaning**: cuOpt's `precedence_passes`: passes of the precedence start
  over the rows.

### `kPrecedenceEffortCap`

- **File**: `src/fj_personas.h`
- **Default**: `20'000'000`
- **Meaning**: the precedence start's own cap, in effort units of its own
  charge, in place of cuOpt's `precedence_budget_s` of 0.05 s. **Reading
  taken**: about a 0.05 s sweep of a row-wise matrix at some 4e8 entries a
  second, an estimate rather than a measurement; an effort cap keeps the
  start reproducible. Reaching it ends the pass in progress and keeps the
  best pass, as cuOpt's clock does; the solve's deadline still cuts it as
  any step (#326), and then it keeps its input.

### `kAffineMaxRows`, `kAffineBlockEntries`

- **File**: `src/fj_personas.h`
- **Default**: `64`, `4 << 20`
- **Meaning**: cuOpt's literals in `apply_affine_equality_start`: the
  affine start's block takes at most `kAffineMaxRows` equality rows, and at
  most `kAffineBlockEntries / ncol`, so the block's dense columns stay that
  many entries.

### `kAffineCacheRows`, `kAffineCacheEntries`

- **File**: `src/fj_personas.h`
- **Default**: `256`, `2 << 20`
- **Meaning**: cuOpt's Gram-row cache: at most `kAffineCacheRows` rows of
  the whitened Gram matrix, and at most `kAffineCacheEntries / ncol` (at
  least one), least recently used out.

### `kAffineRidge`

- **File**: `src/fj_personas.h`
- **Default**: `1e-9`
- **Meaning**: cuOpt's ridge, added to the Gram matrix's diagonal before
  its Cholesky factor.

### `kAffineRefreshPeriod`

- **File**: `src/fj_personas.h`
- **Default**: `256`
- **Meaning**: cuOpt's refresh period: every that many iterations the
  descent recomputes its residual and gradients from the model, so the
  incremental updates do not drift.

### `kAffineMinGain`

- **File**: `src/fj_personas.h`
- **Default**: `1e-12`
- **Meaning**: cuOpt's threshold: a coordinate or exchange move is taken
  only if it lowers the residual's squared norm by more than this.

### `kAffineDonorDraws`

- **File**: `src/fj_personas.h`
- **Default**: `12`
- **Meaning**: cuOpt's donor draws: at most that many donor columns are
  tried per exchange, drawn without replacement.

### `kAffineMultiplierStep`, `kAffineMultiplierDecay`, `kAffineDecayPeriod`

- **File**: `src/fj_personas.h`
- **Default**: `0.1`, `0.5`, `100`
- **Meaning**: cuOpt's augmented-Lagrangian step: at a stall the
  multiplier moves by `kAffineMultiplierStep` times the whitened residual,
  and every `kAffineDecayPeriod` stalls it is multiplied by
  `kAffineMultiplierDecay`.

### `kAffineSolvedMetric`

- **File**: `src/fj_personas.h`
- **Default**: `1e-26`
- **Meaning**: cuOpt's stop: a whitened residual's squared norm below it
  ends the descent.

### `kAffineEffortCap`, `kAffineLaneShareNum`, `kAffineLaneShareDen`

- **File**: `src/fj_personas.h`
- **Default**: `1'200'000'000`, `3`, `10`
- **Meaning**: the affine start's cap (`affine_effort_cap`), in effort
  units of its own charge, in place of cuOpt's `min(3 s, 0.3 × (time_limit
  − elapsed))`: `kAffineEffortCap`, or `kAffineLaneShareNum /
  kAffineLaneShareDen` of what the worker's effort has left past the
  starts before it (`StartBudget::lane_left`), whichever is less. **Reading
  taken**: cuOpt's lane time is the worker's effort here (`fj::run`'s
  `per_worker`) and its elapsed time the charge so far; 3 s is about
  `kAffineEffortCap` at the precedence start's estimate of 4e8 units a
  second, an estimate rather than a measurement. Reaching the cap keeps
  the best point, as cuOpt's clock does; the solve's deadline still cuts it
  as any step (#326), and then it keeps its input.

### `kAffineStream`

- **File**: `src/fj_personas.h`
- **Default**: `2`
- **Meaning**: the affine start's exchange draws are an `Rng` of the slot's
  seed in this stream (`affine_rng`), apart from the worker's own draws
  and the ambiguous-lock coins (`kAmbiguousLockStream`).

### `kAffineCheckColumns`

- **File**: `src/fj_personas.h`
- **Default**: `256`
- **Meaning**: cuOpt's setup checks its clock every 256 columns; the
  affine start's setup sweeps (row scaling, the Gram matrix, the
  whitening) charge the next that many columns' work and read the cap and
  the deadline there, so neither runs a whole sweep past them.

### `kNetworkJitter`, `kNetworkJitterBoth`

- **File**: `src/fj_personas.h`
- **Default**: `0.15`, `0.30`
- **Meaning**: cuOpt's arc-weight jitter: each arc's weight, its fixed
  plus unit cost, is scaled by one uniform draw in `[1 - r, 1 + r]`, `r`
  being `kNetworkJitterBoth` when every arc has both costs above zero, else
  `kNetworkJitter`.

### `kNetworkReparentNodes`, `kNetworkReparentGain`

- **File**: `src/fj_personas.h`
- **Default**: `1024`, `1e-9`
- **Meaning**: cuOpt's reparenting runs only on a network of at most
  `kNetworkReparentNodes` nodes, and moves a node to another parent only
  for a tree-cost gain above `kNetworkReparentGain`.

### `kNetworkCheckPeriod`

- **File**: `src/fj_personas.h`
- **Default**: `1024`
- **Meaning**: cuOpt's network start reads its clock every 1024 columns
  or arcs; here the cap and the deadline are read there, and at each tree
  pop and reparented node.

### `kNetworkEffortCap`, `kNetworkLaneShareDen`

- **File**: `src/fj_personas.h`
- **Default**: `200'000'000`, `10`
- **Meaning**: the network start's cap (`network_effort_cap`), in effort
  units of its own charge, in place of cuOpt's `min(0.5 s, 0.1 × the
  lane's time left)`: `kNetworkEffortCap`, or `1 / kNetworkLaneShareDen` of
  what the worker's effort has left past the starts before it, whichever
  is less. **Reading taken**: as for `kAffineEffortCap`, 0.5 s at the
  precedence start's estimate of 4e8 units a second. A cap reached while
  reparenting keeps the tree so far, as cuOpt's clock does; reached
  earlier, or at the deadline, nothing is kept.

### `kNetworkStream`

- **File**: `src/fj_personas.h`
- **Default**: `3`
- **Meaning**: the network start's jitter is an `Rng` of the slot's seed
  in this stream (`network_rng`), apart from the affine start's
  (`kAffineStream`) and the ambiguous-lock coins.

### `kStartCommitGain`

- **File**: `src/fj_personas.h`
- **Default**: `1e-4`
- **Meaning**: cuOpt's `breakthrough_move_epsilon`, as its
  `try_commit_start` reads it (#396). A start after one that the lane
  already kept replaces that point only if its objective is lower by more
  than this. Today that is the network start after lane 5's p-median start
  or lane 6's unit-commitment start. The p-median start takes the
  objective to beat too, though no lane runs both.

### `kPmedianMaxEntries`, `kPmedianWeightTolerance`, `kPmedianSwapGain`

- **File**: `src/fj_personas.h`
- **Default**: `1 << 20`, `1e-10`, `1e-8`
- **Meaning**: cuOpt's literals in `apply_pmedian_start` (#396). A
  recognised model has at most `kPmedianMaxEntries` client-facility pairs.
  An epigraph client's cost-to-distance ratios agree to
  `kPmedianWeightTolerance` times the larger of 1 and the first ratio. The
  descent takes a swap only for a gain above `kPmedianSwapGain`.

### `kPmedianEffortCap`, `kPmedianLaneShareDen`

- **File**: `src/fj_personas.h`
- **Default**: `200'000'000`, `10`
- **Meaning**: the p-median start's cap (`pmedian_effort_cap`), in effort
  units of its own charge, in place of cuOpt's `min(0.5 s, 0.1 × the lane's
  time left)`. The cap is `kPmedianEffortCap` or `1 / kPmedianLaneShareDen`
  of what the worker's effort has left, whichever is less. **Reading
  taken**: as for `kNetworkEffortCap`, 0.5 s at 4e8 units a second. The
  search runs until the cap, as cuOpt's `while (!expired())` does, and the
  start then keeps the best set. The cap is read at each restart, each
  descent step and each facility a swap removes. At the deadline nothing
  is kept.

### `kPmedianStream`

- **File**: `src/fj_personas.h`
- **Default**: `4`
- **Meaning**: the p-median start's restarts shuffle with an `Rng` of the
  slot's seed in this stream (`pmedian_rng`), apart from the network
  start's (`kNetworkStream`).

### `kUnitCommitmentTolerance`, `kUnitCommitmentPenalty`, `kUnitCommitmentMinGroups`, `kUnitCommitmentMinProducts`, `kUnitCommitmentHorizon`

- **File**: `src/fj_personas.h`
- **Default**: `1e-7`, `1e6`, `1000`, `1000`, `168`
- **Meaning**: cuOpt's literals in `apply_unit_commitment_start` (#397).
  Coefficients match, and the audit passes, to `kUnitCommitmentTolerance`.
  Unserved demand, overgeneration, a reserve shortfall and an audit
  violation score `kUnitCommitmentPenalty` a unit. The start needs at least
  `kUnitCommitmentMinGroups` binaries and mode groups,
  `kUnitCommitmentMinProducts` products, and exactly
  `kUnitCommitmentHorizon` periods (one week of hours).

### `kUnitCommitmentAliasPasses`, `kUnitCommitmentSwapPasses`, `kUnitCommitmentSlackPasses`, `kUnitCommitmentSweepSteps`, `kUnitCommitmentFlipPasses`, `kUnitCommitmentCheckPeriod`

- **File**: `src/fj_personas.h`
- **Default**: `3`, `2`, `3`, `16`, `2`, `256`
- **Meaning**: cuOpt's loop counts in `apply_unit_commitment_start`
  (#397): alias pairs settled in `kUnitCommitmentAliasPasses` passes, a
  period's modes swapped in `kUnitCommitmentSwapPasses`, repair slacks
  raised in `kUnitCommitmentSlackPasses`; the committed capacity swept in
  `kUnitCommitmentSweepSteps` steps (from all units down to none), then
  units flipped in `kUnitCommitmentFlipPasses` passes. The recognition
  reads its cap and the deadline every `kUnitCommitmentCheckPeriod` rows or
  columns, where cuOpt reads its clock.

### `kUnitCommitmentEffortCap`, `kUnitCommitmentLaneShareNum`, `kUnitCommitmentLaneShareDen`

- **File**: `src/fj_personas.h`
- **Default**: `300'000'000`, `15`, `100`
- **Meaning**: the unit-commitment start's cap
  (`unit_commitment_effort_cap`), in effort units of its own charge, in
  place of cuOpt's `min(0.75 s, 0.15 × the lane's time left)`. The cap is
  `kUnitCommitmentEffortCap` or `kUnitCommitmentLaneShareNum /
  kUnitCommitmentLaneShareDen` of what the worker's effort has left,
  whichever is less. **Reading taken**: as for `kNetworkEffortCap`, 0.75 s
  at 4e8 units a second. A cap reached in the search keeps the best point
  found, as cuOpt's clock does; one reached in the recognition, or the
  deadline, keeps nothing.

### `kBoundPropRounds`

- **File**: `src/fj_personas.h`
- **Default**: `10`
- **Meaning**: cuOpt's `bound_prop_rounds` (#386): bound propagation makes
  at most this many passes over the rows, fewer if a pass changes no
  bound.

### `kBoundPropCommitScale`

- **File**: `src/fj_personas.h`
- **Default**: `1e3`
- **Meaning**: cuOpt's `bound_prop_commit_scale` (#386): a propagated
  limit replaces a bound only if it moves it by more than this times
  `feastol` (cuOpt: times its absolute tolerance), so a pass does not
  creep a continuous bound by a rounding error.

### `kPivotTemperatureLane5`, `kPivotTemperatureLane13`

- **File**: `src/fj_personas.h`
- **Default**: `0.05`, `0.2`
- **Meaning**: cuOpt's `network_temperature` on the pivoting lanes 5 and
  13 (`lane_pivot_temperature`); lanes 3 and 10 pivot at 0, improving
  pivots only. A non-improving pivot of objective change `d` is taken when
  a uniform draw is below `exp(-d / T)`, `T` this times `max(1, fix + unit
  × augmentation)` of the entering arc times
  `exp(-(sweep % kPivotSweepPeriod) / kPivotSweepDecay)`.

### `kPivotToleranceFloor`, `kPivotSweepPeriod`, `kPivotSweepDecay`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `1e-9`, `16`, `4.0`
- **Meaning**: cuOpt's pivot tolerance floor (an entering arc must sit at
  0 or its capacity within `max(1e-9, feastol)`, and the augmentation
  exceed it), and its annealing schedule: the sweep is the steps so far
  over the closed arcs, and the temperature decays over 16 sweeps by
  `exp(-sweep / 4)`, then starts again; members of the patched
  `FeasibilityJumpSolver`.

### `kSubstitutionEffortCap`, `kSubstitutionLaneShareNum`, `kSubstitutionLaneShareDen`

- **File**: `src/fj_substitution.h`
- **Default**: `300'000'000`, `15`, `100`
- **Meaning**: the equality substitution's cap (#387;
  `substitution_effort_cap`), in effort units of its own charge, one per
  entry read or merged, in place of cuOpt's `min(0.75 s, 0.15 × the lane's
  time)`: `kSubstitutionEffortCap`, or `kSubstitutionLaneShareNum /
  kSubstitutionLaneShareDen` of what the worker's effort has left past the
  starts before it, whichever is less. **Reading taken**: 0.75 s at the
  precedence start's estimate of 4e8 units a second. Reached, or at the
  deadline, the pivots made so far are kept and the pivot being staged is
  dropped, as cuOpt's clock does.

### `kSubstitutionFill`, `kSubstitutionChainFill`

- **File**: `src/fj_substitution.h`
- **Default**: `2`, `8`
- **Meaning**: cuOpt's fill limit (#387): the reduced rows hold at most
  this many times the model's nonzeros; the wider one on a cumulative-chain
  scheduling model (`kChainMaxDegree`).

### `kSubstitutionMaxCoef`

- **File**: `src/fj_substitution.h`
- **Default**: `1e12`
- **Meaning**: cuOpt's literal (#387): a rewritten coefficient past this
  magnitude rejects the pivot, and an equality whose side or a coefficient
  is past it is not an integer row.

### `kChainMaxDegree`, `kChainEqualityShare`, `kChainMinRows`

- **File**: `src/fj_substitution.h`
- **Default**: `4`, `0.75`, `16`
- **Meaning**: cuOpt's cumulative-chain test (#387), which picks
  `kSubstitutionChainFill`: more than half the columns binary, no column in
  more than `kChainMaxDegree` rows, more than `kChainEqualityShare` of the
  rows equalities, and at least `kChainMinRows` zero-sided equalities whose
  non-binary part is two unit, costless, bounded columns of opposite sign,
  each in at most two rows, covering half the non-binary columns.

### `kStartPollEffort`

- **File**: `src/fj_personas.h`
- **Default**: `100'000`
- **Meaning**: how often a persona start polls the deadline
  (`StartBudget`, #326): at its first charge, then every this many units of
  it, a fifth of FJ's own callback period (`kFjCallbackEffort`).

### `kExactKTol`, `kCountTol`, `kExactKMaxWidth`

- **File**: `src/structure.h`
- **Default**: `1e-6`, `1e-4`, `20000`
- **Meaning**: cuOpt's `exact_k_tol` (equality and uniform-coefficient
  agreement), its integrality tolerance on a count side `s / a`, and its
  `exact_k_max_width`. Row classification (`detect_structure`) uses the
  same tests, so a partitioning row is an exact-k row with `k = 1`.

### `mip_heuristic_fj_lp_persona` — FJ's LP start persona (issue #217)

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `false`
- **Meaning**: cuOpt's LP start (`cpu/setup/lp.cpp`
  `apply_lp_rounded_start`; at its default `lp_pump_projections = 1` the
  pump in `cpu/search/fp.cpp` runs projection 0 only). Read by
  `fpr_lp::run` only, so it needs `mip_heuristic_fpr_lp_effort` above 0: FJ
  runs in the presolve chain, before any LP point exists, and `fpr_lp`
  already holds an LP point. With two or more workers, the last
  `fpr_lp` slot runs `FjWorker` instead of an LP-FPR arm, from
  `lp_rounded_start`: each column of that LP solution clamped into its
  bounds, an integer column rounded up with probability equal to its
  fractional part, else down. Every FJ worker the slot builds, its
  replacements included, rounds afresh, its seed and coins successive draws
  of the slot's one random stream; a rounding that
  gives up (a non-finite value, an integer column with no integral value in
  its bounds) falls back to FJ's usual start, the pool's best, else the
  incumbent snapshot. Its effort is part of `fpr_lp`'s, charged to the
  RENS/RINS envelope. No persona above `kPersonaNnzLimit`, which is also
  cuOpt's `lp_start_nnz_limit`, and none unless the slot's stale budget
  (`worker_stale`) is above one FJ callback period, `kFjCallbackEffort`
  (upstream FJ's `CALLBACK_EFFORT`, 500000): FJ reads its budgets only at
  that callback, so a smaller dispatch could not hold FJ to its share. On
  small models (below roughly `488 x workers` nonzeros at the default
  `mip_heuristic_fpr_lp_effort`) the lane therefore stays off.
- **Deviations**: this is cuOpt's model-objective LP lane (lane 14) only.
  Its zero-objective LP lanes (4, 10, 11), the deep pump (lane 4: up to 100
  distance-LP projections and an LP repair of the continuous columns) and
  the floor rounding of nonnegative integer equality systems are not here.
  cuOpt solves its own LP, the root relaxation, inside a time budget; this
  lane reads the LP solution `fpr_lp`'s arms read (`lp_ptr`), so no LP is
  solved for it — the root's at the first dive, a dive node's at later
  ones.

## FJ Lane Weight Policy (issue #366)

With `mip_heuristic_fj_personas` on, every worker of an FJ slot searches
with its lane's weight dynamics, cuOpt's `apply_lane_diversification`
(`feasibility_jump/cpu/portfolio.cpp`; `search/score.hpp`
`update_weights`, `smooth_weights`, `donate_row_weight`;
`search/update.hpp`'s incumbent gate). `lane_weight_policy` builds the
lane's `FjWeightPolicy`; `FjWorker::set_weight_policy` hands it to the
patched `FeasibilityJumpSolver::setWeightPolicy` at each build and reset.
Lane 0 is vanilla FJ, and a default policy draws nothing and computes
exactly what upstream does. The policy has four parts:

- **Smoothing**: at a local minimum, with the lane's probability
  (`kLaneSmoothing`), the weight update is a smoothing instead: every
  satisfied row's weight down by one unit to no less than 0, and the
  objective weight down by one unit to no less than the floor while the
  incumbent is no better than the search's best.
- **SAPS** (lane 6): a violated row's weight becomes
  `round(max(w + 1, kSapsMultiplier · w))`, capped at `kSapsWeightCap`, and
  smoothing (probability `kSapsSmoothingProbability`) pulls a satisfied
  row toward 1 by `kSapsSmoothing`.
- **Donation** (lanes 5, 13, 14): before the search's first feasible point,
  each violated row's bump is taken from the heaviest satisfied row among
  `kDonorSamples` sampled through its columns that keeps `kDonationFloor`.
- **Objective floor** (every lane but 0): at each improving feasible point
  the objective weight becomes `max(w, floor)` plus `kObjectiveWeightBump`,
  at most `kObjectiveWeightCap` (cuOpt's incumbent gate); a feasible start,
  the point `init` set before any move, gets the floor alone. The floor is 32, 8, 16 and 8 on lanes 1, 4, 5 and
  15, else `kLaneObjectiveFloor`. On a model whose objective is continuous
  (`continuous_objective_model`: some cost is nonzero, at least 90% of those
  columns are continuous, and they are at least 10% of the columns), lanes 3,
  9 and 15 start the objective weight at 4, 8 and 16 instead of 0. That test
  is one read of the costs, charged to the dispatch's total, and runs only
  when a slot is one of those lanes (`lane_reads_objective`), skipped past
  the deadline.

**Mapping notes**: cuOpt's weights count its +1 bump, which here is
`weightUpdateIncrement`: 1 at the decay of 1 every caller of this repo uses,
and rescaled with the weights, so every constant counts increments. The
objective weight's (floor, bump, cap, initial value, smoothing's decay)
count increments per cuOpt's `obj_magnitude`, the mean |cost| over the
columns with one: cuOpt's objective term is the weight times
`|Δobj| / obj_magnitude`, HiGHS's the weight times `Δobj`, so the patch
divides the policy's objective weights by that mean (`objectiveMagnitude`,
read once by `setWeightPolicy`). A local minimum is HiGHS FJ's empty
good-move set (cuOpt: no improving sampled move). Donation's "first
feasible point" and the gate's "improving" are the search's own best:
`resetSearch` re-arms them, so a rebuilt or reset worker donates and
crosses the gate again. The gate fires where upstream records a new best,
past its relative-improvement filter (`kMinRelativeObjectiveImprovement`),
where cuOpt's fires on any strict improvement past
`breakthrough_move_epsilon`.

**Deviations** (beside the code in the patch's #366 block): smoothing
replaces the whole update, the increment's decay included (cuOpt's bump has
no decay to skip); `kSapsWeightCap` applies on the SAPS lane only (cuOpt
caps every lane's weights, and its weight escalation is not ported); SAPS's
rounding is kept although HiGHS's scores are not integral, so the
trajectory is cuOpt's; cuOpt clamps a move's `|Δobj| / obj_magnitude` to
`[0.25, 4]` where the move changes a row's feasibility, and takes the
weight alone where it does not, and HiGHS's linear objective term keeps
neither; lane 0 is vanilla FJ, the lane table's convention (#365), where
cuOpt's lane 0 takes smoothing `0.0003` and floor 2.

### `kLaneSmoothing`

- **File**: `src/fj_personas.h`
- **Default**: `{0.0003, 0, 0.001, 0.003, 0.0001, 0.0006, 0.002, 0.0003}`
- **Meaning**: cuOpt's `weight_smoothing_probability` per local minimum, by
  `lane % 8`. 0 draws nothing.

### `kSapsMultiplier`, `kSapsSmoothingProbability`

- **File**: `src/fj_personas.h`
- **Default**: `1.3`, `0.01`
- **Meaning**: cuOpt's lane 6: `saps_multiplier`, and the lane's own
  smoothing probability in place of `kLaneSmoothing`.

### `kLaneObjectiveFloor`

- **File**: `src/fj_personas.h`
- **Default**: `{2, 8, 32, 1}`
- **Meaning**: cuOpt's `objective_weight_floor` by `lane % 4`, where no
  lane-specific floor (lanes 1, 4, 5, 15) applies.

### `kSapsSmoothing`, `kSapsWeightCap`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `0.8`, `1e5`
- **Meaning**: SAPS's smoothing factor toward 1 and cuOpt's `weight_cap`,
  members of the patched `FeasibilityJumpSolver`.

### `kDonorSamples`, `kDonationFloor`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `4`, `1`
- **Meaning**: cuOpt's `weight_donor_samples` and `weight_donation_floor`:
  rows sampled for a donor, and the weight a donor keeps after giving.

### `kObjectiveWeightBump`, `kObjectiveWeightCap`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `4`, `64`
- **Meaning**: cuOpt's `obj_weight_incumbent_bump` and
  `obj_weight_incumbent_cap`, applied at each improving feasible point.

## FJ Lane Move Policy (issue #367)

With `mip_heuristic_fj_personas` on, every worker of an FJ slot also moves
by its lane's tabu and sampling, cuOpt's `apply_lane_diversification`
(`feasibility_jump/cpu/portfolio.cpp`; `search/update.hpp`'s tabu update,
`search/moves.hpp` `find_mtm_move`, `search/loop.cpp`).
`lane_move_policy` builds the lane's `FjMovePolicy`;
`FjWorker::set_move_policy` hands it to the patched
`FeasibilityJumpSolver::setMovePolicy` at each build and reset, which
clears the marks and the step clock. Lane 0 is vanilla FJ, and the default
policy draws nothing and searches exactly as upstream does. The parts:

- **Tabu** (every lane but 0): each applied move draws a tenure in
  `[kLaneTabuMin, kLaneTabuMax)` by `lane % 8`; an increase forbids
  decreasing for the tenure and increasing again for half of it, a decrease
  the reverse. A good-column step skips a forbidden move; at a local
  minimum, and for the exchange's two members (#218), only the reverse of
  the previous step's move is forbidden (cuOpt's relaxed check). The clock
  is cuOpt's `iterations`, one tick per step of the solve loop.
- **Sample sizes**: the good-column sample is the violated size while a row
  is violated and the satisfied size while none is, in place of upstream's
  25. Every lane draws both, the nnz cap and the perturbation interval, in
  that order, from an `Rng` seeded by (`base_seed`, lane)
  (`kLaneViolatedSamples`, `kLaneSatisfiedSamples`, `kLaneNnzSamples`,
  `kLanePerturbInterval`); lanes 11 and 12 then redraw the two sizes
  (`kLane11*`, `kLane12*`), lanes 7 and 8 take `kWideSampling`, and lane 9
  of an extreme hub `kHubSampling`. The perturbation interval is the
  feasible-stall perturbation's (#382, below).
- **Row-scan cap**: the local-minimum scan of a violated row visits at most
  `nnz_samples` entries from a random one, each kept with probability
  `nnz_samples / (entries x mean column degree)` when that is below 1, and
  takes the best move whatever its score; one that keeps nothing takes a
  random column of the row.
- **Degree balance** (lane 5, and lane 9 of an extreme hub): in the sample
  and the row scan, a column of degree above
  `max(kDegreeCapFloor, ceil(kDegreeCapPerMean x mean degree))` is skipped
  with probability `1 - cap / degree`. The extreme-hub test
  (`extreme_hub_model`) is one read of every nonzero, charged to the
  dispatch's total, and runs only when a slot is lane 9 (`lane_reads_hub`),
  skipped past the deadline.
- **Infeasible kicks** (#380; cuOpt's `search/escape.cpp`
  `infeasible_kick`, called from `track_infeasible_checkpoint`): at every
  local minimum, after the weights move, the patched solver's
  `trackInfeasibleProgress` sums the violated rows' unweighted violation;
  a sum below the best so far restarts the count of local minima since the
  last improvement, and a point with no row violated clears both. Before
  the search's first feasible point, a local minimum that does not improve
  kicks when the count before it is a positive multiple of the lane's
  `kLaneKickInterval` (so with interval k, the (k+1)-th, (2k+1)-th, ...
  such minimum, as cuOpt tests the count before raising it). A directed kick (lanes 2, 8, 11, 12,
  and lane 9 of an extreme hub) moves the column of a random violated row
  whose value, set to meet the row (rounded away from its value for an
  integer, clamped to its bounds), moves the LHS toward the RHS by more
  than the violation tolerance and leaves the least gap; a random kick, or
  a directed one that finds no such column, sets `kKickVarsBase + lane % 3`
  columns, each a random column of a random violated row, uniformly in its
  bounds clamped to `kKickValueCap`, all drawn before any is applied. A
  reset clears the count, the best and the kicks with the tabu marks.
- **Checkpoint restore and randomized restart** (#381; cuOpt's
  `track_infeasible_checkpoint`, every lane but 0): the same tracking
  snapshots the point when its total violation improves on the best and is
  below the checkpoint's by `kCheckpointRefresh`, and an improvement also
  clears the restore count. A local minimum that does not improve raises the
  count; once it reaches the lane's `kLaneRestoreWindow` and the violation is
  above the best times `kLaneRestoreDegrade`, the checkpoint is restored
  (the count back to 0), at most `kRestoreMaxStreak` times per improvement.
  Before the first feasible point, a lane with its restores exhausted whose
  count reaches `kRestartMultiple x window x min(kRestartScaleMax, 1 + nnz /
  kRestartNnzScale)` randomizes: on an even FJ seed, from the checkpoint with
  each column redrawn with probability `kSoftRestartFraction`; on an odd
  one, or with no checkpoint, every column; the checkpoint and restore count
  then reset. A restore or restart writes the point wholesale and rebuilds
  the LHSs, moves and good set; the weights, tabu marks and objective weight
  stay, as cuOpt's do. The kick check runs before the restart check, both
  on the count before this minimum raises it. The restore is not gated on a
  feasible point, as cuOpt's is not. A point with no row violated clears the
  checkpoint; the next infeasible minimum then improves on the cleared best
  and so clears the restore count too.
- **Feasible-stall perturbation** (#382; cuOpt's `search/escape.cpp`
  `perturb` and `loop.cpp` `should_perturb`, every lane but 0): a step
  that selects at a point with no row violated, more than the lane's
  `kLanePerturbInterval` draw of steps after the step that found the
  search's best (FJ's own gate: a feasible point improving on it by more
  than its relative tolerance) or after the last perturbation, is a local
  minimum: the weights move and the checkpoint resets, then the point goes
  back to the best and `min(kPerturbEscalateCap, kPerturbVars + streak)`
  distinct random columns with a cost are redrawn in their bounds as a
  random kick draws them; the LHSs, moves and good set are rebuilt, and the
  step makes its local-minimum move (no exchange). The streak counts
  perturbations since the best. cuOpt counts steps, not local minima. The
  best point is copied at each new best only when a perturbation interval
  is set.
- **Pair lift** (#398; cuOpt's `search/moves.hpp` `find_lift_2opt_move`,
  every lane but 0): at a step with no row violated whose scalar pick
  breaks a row, or that has no pick (before the local minimum, and not on a
  perturbation step), `min(objective columns, kPairLiftCandidates)` columns
  with a cost are drawn with repeats. A draw is kept if it is binary, not
  tabu, its flip lowers the objective and breaks exactly one row; its
  partner is a binary of that row, not tabu, whose flip with it lowers the
  objective and leaves no row of either column violated. The largest gain
  wins, the first found on a tie, as cuOpt's code has it (the issue's
  objective and age tie-breaks belong to `two_opt_move_t`, which
  `find_lift_2opt_move` never compares), and the pair is the step's move.
  HiGHS's FJ has no single lift, so a pick that breaks no row is taken as it
  is (cuOpt tries its single lift first). Our reading: cuOpt's single lift
  scans every objective column, ours is the pick alone, so a lift column the
  sample passed over can lose its step to a pair. A flip lands on 0 or 1
  exactly. Charged to FJ's effort per row entry read.
- **Compound repair** (#399; cuOpt's `search/moves.hpp`
  `find_compound_repair`, lanes 3, 5 and 11): at a local minimum with a row
  violated, after the weights move and the exchange when no exchange
  applied, and not on a perturbation step, as cuOpt's `loop.cpp` orders
  them. From `min(kCompoundRepairRows, violated)` consecutive violated rows
  from a random one, `min(kCompoundRepairPrimaries, width)` cyclic entries
  of each from a random one are primaries. A primary moves to close its
  row: a binary flips (landing on 0 or 1 exactly), any other column moves
  by `(rhs - lhs) / a`, cuOpt's `slack / a`, an integer one rounded away
  from its value, then clamped to its bounds. Its blocker is its other row
  worst violated after that move, an already-violated row included, as
  cuOpt's; with none it is skipped. `min(kCompoundRepairHelpers, width)`
  cyclic entries of the blocker from a random one are helpers, each moved
  the same way to close the blocker's gap after the primary's move. A zero
  entry, a non-finite target, a move below the row tolerance or one barred
  by cuOpt's relaxed tabu skips the column. A pair is scored as an exchange
  is (the weighted violation change over both columns' rows, less the
  objective term); the best wins, ties to the older pair (the later of its
  columns' last moves, a never-moved column at 0), then the smaller
  primary, then helper, as `two_opt_move_t::operator>`; it is the step's
  move only if its score is above 0. Our reading: `operator>`'s objective
  tie-break, which the issue names, is absent, as `find_compound_repair`
  never sets `objective_delta`. Charged per entry read and per pair's
  entries scored.
- **Tight-row exchange** (#400; cuOpt's `search/moves.hpp`
  `find_tight_row_exchange`, every lane but 0, as no flag gates it in
  cuOpt): at a local minimum with no row violated and the objective weight
  above 0, after the exchange and the compound repair when neither applied,
  and not on a perturbation step, as cuOpt's `loop.cpp` orders them. Of
  `kTightRowRows` consecutive model rows from a random one, cyclic (a model
  with fewer rows sees one twice, as cuOpt's), a row is used if
  `|rhs - lhs|` is within the row tolerance for either of its halves and it
  has two entries or more. FJ gets an equality or ranged row as a `>=` and a
  `<=` over the same entries, one after the other (`FjWorker::add_rows`);
  the draw takes such a pair as the one model row it is, as cuOpt's draws
  over model rows, and the objective cutoff row, when FJ carries one, as a
  row like any other. `min(kTightRowPrimaries, width)` cyclic entries of it
  from a random one are primaries: an integer column with a cost, stepped
  by -1 if the cost is positive and +1 if not, within its bounds up to the
  row tolerance and not barred by cuOpt's relaxed tabu.
  `min(kTightRowHelpers, width)` cyclic entries of the same row from a
  random one are each primary's helpers: entry `b` of column `h`
  goes to `h - a * delta / b`, which keeps the row's activity, an integer
  one rounded away from its value, then clamped to its bounds. A zero
  entry, the primary itself, a non-finite target, a move below the row
  tolerance or one the relaxed tabu bars skips the helper. A pair is scored
  as the compound repair's; the best wins, ties to the smaller objective
  change, then the older pair, then the smaller primary, then helper, as
  `two_opt_move_t::operator>`; it is the step's move only if its score is
  above 0. Our reading: cuOpt's bounds check allows its integrality
  tolerance; the row tolerance here is HiGHS's `mip_feasibility_tolerance`,
  which HiGHS uses as its integrality tolerance too. Charged per entry read
  and per pair's entries scored; the list of model rows is built once per
  model, uncharged.

**Mapping notes**: cuOpt samples rows (`mtm_viol_samples` violated rows,
`mtm_sat_samples` satisfied ones) and scores the columns in them; HiGHS's FJ
keeps a good-column set, so the sizes count columns sampled from it. A
local minimum is HiGHS's empty good set, or a sample the policy filtered to
nothing (cuOpt: no improving sampled move). A move to the current value
counts as an increase in the check and as a decrease in the update, as
cuOpt's delta 0 does. The lane stream is this repo's `Rng`, seeded
`(base_seed << 4) | lane`, not cuOpt's `pcgenerator_t(base_seed, lane)`,
so the draws follow cuOpt's order, not its values.

**Deviations** (beside the code in the patch's #367 block): upstream's
random walk (`randomVarProbability`) stays, which cuOpt has none of, and a
pick the tabu forbids goes on to the sample; lane 0 is vanilla FJ (cuOpt's
draws its own sizes); cuOpt's breakthrough moves, move batching and its
zero move to column 0 when a scan keeps nothing are not here. A sample the
filters empty is a local minimum even at a feasible point, and with no row
violated it takes upstream's random-column fallback, where cuOpt runs its
satisfied-row sample under the relaxed tabu and applies nothing if that
finds no move; upstream's random cell pick (`randomCellProbability`) skips
the row scan's filters. A kicked column records no tabu mark, as cuOpt's
kick records none; the kicks draw from upstream's FJ `rng` (`rng() %` for a
row or a column, `uniform_real_distribution` for a value), not cuOpt's
lane generator, and so do the restarts. cuOpt raises the count only after
its exhausted-restores return, and a restore zeroes it, so its count is
stuck at 0 after the last restore and its randomized restart can never
fire; here the count goes up before that return (cuOpt's evident intent,
and its order until the restores run out), rather than a second count only
the restart reads. cuOpt's soft restart reads the parity of a seed it
draws per lane; here the FJ worker's solver seed, so a slot's first worker
(`random_seed + slot`) restarts soft on every other slot and a rebuilt
worker on its drawn seed's parity. The restart window's nonzeros are the
solver's, a cutoff row's included, as the mean column degree's are. cuOpt
finds a perturbation step's move and then drops it; here it is not
searched for, which changes only the draws the step takes and the effort
that search would charge. cuOpt shuffles
every column with a cost and takes the first ones; here a partial
Fisher-Yates draws the same uniform sample, from upstream's FJ `rng`. Left
out of the perturbation: cuOpt's shared-incumbent adoption (no shared
incumbent inside the solver; #376 is related), the LP polish of the
feasible point that cuOpt's polish lanes (3, 5, 8 to 14) run before they
perturb (`apply_lp_polish`; HiGHS's FJ has no LP), and its continuous and
categorical variants, which it turns on only for an all-continuous
objective over certified big-M geometry.

### `kLaneTabuMin`, `kLaneTabuMax`

- **File**: `src/fj_personas.h`
- **Default**: `{3, 1, 5, 3, 2, 6, 4, 3}`, `{13, 7, 21, 13, 10, 25, 17, 13}`
- **Meaning**: cuOpt's `tabu_tenure_min` and `tabu_tenure_max` by
  `lane % 8`; the tenure is drawn half-open from them.

### `kLaneViolatedSamples`, `kLaneSatisfiedSamples`, `kLaneNnzSamples`, `kLanePerturbInterval`

- **File**: `src/fj_personas.h`
- **Default**: `[10, 81)`, `[5, 51)`, `[1000, 20001)`, `[10, 2001)`
- **Meaning**: every lane's draws of `mtm_viol_samples`, `mtm_sat_samples`,
  `nnz_samples` and `perturb_interval`, in that order.

### `kLane11ViolatedSamples`, `kLane11SatisfiedSamples`, `kLane12ViolatedSamples`, `kLane12SatisfiedSamples`

- **File**: `src/fj_personas.h`
- **Default**: `[30, 101)`, `[15, 51)`, `[50, 121)`, `[25, 71)`
- **Meaning**: lanes 11 and 12's redraws of the two sample sizes.

### `kWideSampling`, `kHubSampling`

- **File**: `src/fj_personas.h`
- **Default**: `192 / 64 / 100000`, `8 / 3 / 2000` (violated, satisfied,
  nnz cap)
- **Meaning**: cuOpt's fixed sizes on lanes 7 and 8, and on lane 9 of an
  extreme hub.

### `kHubDegreeFloor`, `kHubDegreePerMean`

- **File**: `src/fj_personas.h`
- **Default**: `512`, `64`
- **Meaning**: cuOpt's extreme hub: the largest column degree is above the
  floor and above this many times the mean.

### `kDegreeCapFloor`, `kDegreeCapPerMean`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `512`, `32`
- **Meaning**: `degree_balance_mtm`'s cap, `max(512, ceil(32 x mean
  degree))`, members of the patched `FeasibilityJumpSolver`.

### `kLaneKickInterval`, `kKickVarsBase`

- **File**: `src/fj_personas.h`
- **Default**: `{15, 40, 35, 0, 0, 60, 0, 0, 25, 80, 150, 40, 20, 120, 200,
  90}` by lane, `3`
- **Meaning**: cuOpt's `infeasible_kick_interval` after its overrides
  (lanes 0, 2, 8, 11 and 12 set theirs, 6 and 7 are forced to 0; the rest
  take `{40, 80, 150, 25, 60, 120, 200, 90}` by `lane % 8` on lanes 8 and
  up, halved on lanes 1 and 5, and 0 on the other lanes below 8), 0 for no
  kick; and `infeasible_kick_vars`,
  `3 + lane % 3`. Lane 0's entry is cuOpt's and unused: lane 0 is vanilla
  FJ.

### `kKickValueCap`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `1e7`
- **Meaning**: cuOpt's `randomize_variable` clamp: a random kick draws a
  value in `[max(lb, -1e7), min(ub, 1e7)]`, then clamps it to the bounds; a
  member of the patched `FeasibilityJumpSolver`. A randomized restart draws
  its values the same way.

### `kLaneRestoreWindow`, `kLaneRestoreDegrade`

- **File**: `src/fj_personas.h`
- **Default**: `{250, 130, 400, 250, 130, 500, 350, 250}`, `{1.12, 1.04,
  1.20, 1.12, 1.06, 1.25, 1.15, 1.12}`
- **Meaning**: cuOpt's `infeasible_restart_window` and
  `infeasible_restart_degrade_ratio` by `lane % 8`: the local minima
  without improvement before a restore, and how much worse than the best the
  violation must be. Lane 0 is vanilla FJ.

### `kRestoreMaxStreak`, `kCheckpointRefresh`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `20`, `0.99`
- **Meaning**: cuOpt's `infeasible_restart_max_streak` (restores per
  improvement) and `infeasible_checkpoint_refresh_ratio` (an improvement
  snapshots only below the checkpoint's violation times this); members of
  the patched `FeasibilityJumpSolver`.

### `kRestartMultiple`, `kRestartScaleMax`, `kRestartNnzScale`, `kSoftRestartFraction`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `4`, `4`, `80000`, `0.3`
- **Meaning**: cuOpt's `restart_window_multiple`,
  `restart_window_scale_max` and `restart_window_nnz_scale` (the randomized
  restart waits `4 x window x min(4, 1 + nnz / 80000)` local minima, integer
  division), and the soft restart's per-column redraw probability; members
  of the patched `FeasibilityJumpSolver`.

### `kPerturbVars`, `kPerturbEscalateCap`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `2`, `24`
- **Meaning**: cuOpt's `perturb_vars` and `perturb_escalate_cap` (#382): a
  feasible-stall perturbation redraws `min(24, 2 + streak)` columns with a
  cost, the streak counting perturbations since the search's best; members
  of the patched `FeasibilityJumpSolver`. The interval is the lane's
  `kLanePerturbInterval` draw.

### `kPairLiftCandidates`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `32`
- **Meaning**: cuOpt's `two_opt_candidates` (#398): the most columns with a
  cost one pair-lift search draws; a member of the patched
  `FeasibilityJumpSolver`.

### `kCompoundRepairRows`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `4`
- **Meaning**: cuOpt's `row_samples` in `find_compound_repair` (#399): the
  most violated rows one compound-repair search reads; a member of the
  patched `FeasibilityJumpSolver`.

### `kCompoundRepairPrimaries`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `12`
- **Meaning**: cuOpt's `primary_samples` (#399): the most entries of each
  violated row a compound-repair search tries as its first column.

### `kCompoundRepairHelpers`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `16`
- **Meaning**: cuOpt's `helper_samples` (#399): the most entries of a
  primary's blocker row a compound-repair search tries as its second
  column.

### `kTightRowRows`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `4`
- **Meaning**: cuOpt's `row_samples` in `find_tight_row_exchange` (#400):
  the rows one tight-row-exchange search reads, consecutive and cyclic from
  a random one; a member of the patched `FeasibilityJumpSolver`.

### `kTightRowPrimaries`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `12`
- **Meaning**: cuOpt's `primary_samples` (#400): the most entries of each
  tight row a tight-row-exchange search tries as its stepped column.

### `kTightRowHelpers`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `16`
- **Meaning**: cuOpt's `helper_samples` (#400): the most entries of the
  same row a tight-row-exchange search tries as each primary's partner.

## FJ Exchange (issue #218)

cuOpt's cardinality exchange (`feasibility_jump/cpu/loop.cpp`,
`find_cardinality_exchange` and `two_opt_compute_pair_score`), patched into
HiGHS's `FeasibilityJumpSolver`: one binary of an exact-k row from 1 to 0
and another of the same row from 0 to 1, as one move. The groups are the
exact-k rows `detect_structure` finds (the same pass the personas read),
less those with `k = 0` or `k` equal to their width, which have no pair; only
the slots cuOpt's lanes name search with them, and every worker of such a
slot does, rebuilds included. An exchange is tried every
`kExchangePeriod` steps while the worker has no feasible point, taken if it
scores above 0 and above the scalar move FJ chose, and at every local
minimum after the weights move, taken if it scores above 0; one step runs at
most one search. A search stops reading a group once its members at 1 and
at 0 make the pairs it has left. Its score is the weighted
violation change over the union of both columns' rows, a shared row's two
deltas summed first, less the objective term as a scalar move's. A search
reads each drawn group once for its members at 1 and at 0, then scores
pairs; it is charged to FJ's effort per row entry and member read. Off, the solver is upstream's
draw for draw. The `[FjPersonas]` line's `slots_exchange=` counts the slots.

**Deviations** (beside the code in `apply_patch.cmake`): cuOpt's relaxed
tabu filters the members only under a tabu lane move policy (#367), and its
age and objective tie-breaks are gone, so the first best pair wins; scores are FJ's real-valued ones, not cuOpt's
integer-weighted ones; a column moves only within its FJ bounds, so a
column fixed in or out of its row is never exchanged.

### `mip_heuristic_fj_exchange` — FJ's cardinality exchange

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `false`
- **Meaning**: `HeuristicBudget::fj_exchange`, read by `fj::run` and
  `fj::run_until_stopped`. It needs an exact-k row, a slot on an exchange
  lane and `nnz <= kPersonaNnzLimit`, and is independent of
  `mip_heuristic_fj_personas`. `is_exchange_slot` exchanges on lanes 1, 7,
  11 and 15 (`kLanePeriod`), cuOpt's `use_cardinality_exchange` lanes (our
  reading of the lane table, slot 0 being vanilla FJ).

### `kExchangePeriod`, `kExchangeDraws`, `kExchangeViolatedRows`, `kExchangeRowScan`, `kExchangeMaxPairs`

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `32`, `4`, `4`, `128`, `256`
- **Meaning**: cuOpt's `exchange_period`; the groups drawn per search
  (`max(4, two_opt_max_rows)`); the consecutive violated rows, from a random
  one, whose groups are drawn first, and the entries read of each; and
  `two_opt_max_pairs`, the pairs scored per search.

---

## GPU FJ (`src/gpu/`, #210)

A batch of FJ climbers on the GPU, one persistent thread block each
(`gpu_fj::Climber`, `-DMIP_HEURISTICS_CUDA=ON` only). Upstream's FJ
constants that the step loop copies (`kMaxMovesToEvaluate`,
`kRandomVarProbability`, `kRandomCellProbability`,
`kMinRelativeObjectiveImprovement`, `kWeightUpdateDecay`, `kRescaleAbove`,
`kRescaleBy`, `kCallbackEffort`) are upstream's values, not tunables, and
must move with them on a HiGHS bump.

### `mip_heuristic_fj_gpu` — race GPU climbers against CPU FJ

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `false` — ships off. In #305's 25 race runs (5 instances,
  presolve-only, RTX 5070 Ti) no climber stepped (`gpu_steps=0`) and
  nothing was found; on swath3 with the related-variable table dropped so
  that climbers did step, FJ took 1.53x its wall time for no better outcome.
- **Meaning**: `HeuristicBudget::fj_gpu`, through `kChain`'s `gpu` member
  (#265). In a `MIP_HEURISTICS_CUDA` build FJ's chain entry becomes
  `fj::race` for the main MIP's first FJ dispatch only (not a sub-MIP, not
  after a restart): a batch of climbers on the GPU beside FJ's CPU workers,
  offering through the same sink. The CUDA context is created on a thread
  of its own from before presolve (#289). In long-lived mode the chain's FJ
  stays on the CPU and the option runs one grid climber for the whole solve
  instead (#340). Any other build warns once per
  solve and runs FJ on the CPU only. `docs/method.md`, fj, has the
  race and its threading; `docs/options.md`, the warnings and `gpu_steps`.

### `mip_heuristic_fj_gpu_grid` — the grid climber (not yet functional)

- **File**: `third_party/highs_patch/apply_patch.cmake`
- **Default**: `false` — registered in every tree, off, and **read by
  nothing yet** (#317): setting it changes no run.
- **Meaning**: Reserved to make `mip_heuristic_fj_gpu` race one cuOpt-style
  grid climber (`gpu_fj::GridClimber`, `src/gpu/grid_climber.h`, epic
  #315) in place of today's batch, once the race drives it (#311, #340). Its
  design note, memory formula, effort unit and threshold are on #315.

### `tabu`, `tabu_tenure_min`, `tabu_tenure_max`, `small_move_tabu_threshold`, `small_move_tabu_tenure` — the grid climber's move memory

- **File**: `src/gpu/grid_climber.h` (fields of `GridClimber::Options`, read through `GridTabuRule`)
- **Default**: `tabu = false`; tenure `[3, 13)` steps; small move below
  `1e-6` of the column's range; small-move tenure `4` steps — cuOpt's code
  defaults (v26.08.00).
- **Meaning**: with `tabu` (#403, off until a measurement turns it on) a
  column that moved up is not moved down within that move's tenure, drawn
  per move from `[tabu_tenure_min, tabu_tenure_max)` (`tabu_tenure_min`
  when they are equal), nor the reverse; the scan skips a move smaller
  than `small_move_tabu_threshold` of the column's range (truncated, at
  least 1; an infinite range is never small) within
  `small_move_tabu_tenure` steps of the climber's last small move; a local
  minimum's escape forbids only reversing the step before's move (the weak
  tabu). Off, admission is the score alone and the escape forbids reversing
  the last applied move. `GridClimber::create` refuses a negative tenure or
  threshold, or `tabu_tenure_max < tabu_tenure_min`.

### `kStepThreads` — threads per climber block

- **File**: `src/gpu/climber.cu`
- **Default**: `256`
- **Meaning**: the block size of `step_kernel`, one block per climber. The
  moved variable's (constraint, cell) work and the neighbours' score
  updates are spread over it; thread 0 takes every decision that draws
  from the random stream. Also the `cub::BlockScan` width.

### `kThreads` — threads per block in the setup kernels

- **File**: `src/gpu/climber.cu`
- **Default**: `256`
- **Meaning**: the block size of `init`'s and `reset_moves`' one-thread-per-
  constraint or per-column kernels.

### `kClimbersPerSm` — the default batch's climbers per multiprocessor

- **File**: `src/gpu/climber.h`
- **Default**: `1`
- **Meaning**: `default_climbers` is the device's multiprocessor count
  times this. A starting point, to be calibrated (#266).

### `kContextPoll` — how often the race looks at a context still being created

- **File**: `src/fj_race.cpp`
- **Default**: `1 ms`
- **Meaning**: while `fj::warm_gpu`'s thread is still creating the CUDA
  context (#289), the race's GPU thread sleeps this long between looks at
  it, its stop flag and the deadline. The most a race's end waits on that
  sleep; it moves no search.

### `kMemoryReserve` — free device memory a batch leaves alone

- **File**: `src/gpu/device_internal.cuh`
- **Default**: `64 MiB`
- **Meaning**: `DeviceModel::upload` and `Climber::create` estimate their
  bytes and refuse, before allocating, when they do not fit in
  `cudaMemGetInfo`'s free memory less this: room for the CUDA runtime's own
  later allocations and `cudaMalloc`'s rounding.  `GridClimber::create`
  checks its climbers against it too, not against `kGridMemoryMargin`:
  `GridModel::build` already left that margin past the climbers' bytes
  when it sized the related table, so taking it again would refuse the
  climbers whenever the table fills its cap.

### `kRelatedMaxCells` — the related-variable table's cell cap

- **File**: `src/gpu/device_model.h`
- **Default**: `2^24` cells (at most four `int32` per cell, so 256 MiB)
- **Meaning**: `DeviceModel::upload` builds the related-variable table
  (#277) only when it holds at most this many cells. Its size is known up
  front: a row of length `len` with `cons` constraints gives
  `cons * len * (len - 1)` cells, so a model with long rows passes the cap
  and a step scans each neighbour's whole column against the touched
  constraints instead. A table under the cap that does not fit beside the
  model in device memory is dropped the same way. Both paths take the same
  steps bit for bit, so the cap moves only speed and memory. A starting
  point, to be calibrated (#266, #278).

### `kRelatedPollCells` — cells between the table build's stop checks

- **File**: `src/gpu/device_model.h`
- **Default**: `4096` cells
- **Meaning**: `build_related` looks at `DeviceModel::upload`'s stop
  predicate between the rows of a column's gather and before its sort, once
  this many cells have been gathered since the last look, and before the
  first column's first row. The FJ race's join waits for the build to notice
  the race's end (#304), so this sets how often it looks; one column's sort
  runs without a look. It moves no result, since a stopped upload is
  discarded.

### `kGridMemoryMargin` — free device memory a grid model leaves alone

- **File**: `src/gpu/grid_model.h`
- **Default**: `256 MiB`
- **Meaning**: `GridModel::build` (#389) refuses, before allocating
  anything, a model whose bytes plus its climbers'
  (`GridClimber::device_bytes`) plus this margin exceed `cudaMemGetInfo`'s
  free memory: the design note's fit order (#315, section 3), room for the
  CUDA runtime, `cudaMalloc`'s rounding and whatever else shares the
  device. What is left past it bounds the related table. Read by the
  long-lived race (#340), which builds its model through `build`.

### `kStepBlocks` — blocks per climber in a grid step's grid-wide kernels

- **File**: `src/gpu/grid_climber.cu`
- **Default**: `64`
- **Meaning**: the grid climber's selection scan (`select_block`), its
  related-column marking (`mark_related`), a local minimum's weight change
  (`minimum_weights`), its escapes' scoring (`escape_block`, and with
  `objective_moves` `escape_break_block` and `escape_sat_block`, #418) and
  the lift and breakthrough moves' substitution (`substitute_moves`, #417)
  each run this many blocks of 256 threads per climber, grid-striding over
  the scanned admissible columns, the moved column's related cells, the
  rows, the escape row's columns, the objective columns, or the admissible
  columns; `select_reduce` and the escapes' reduces (`escape_reduce`,
  `escape_break_reduce`, `escape_sat_reduce`) then reduce the blocks' best
  keys in one block, so it is at most 256. Moves no
  result: each argmax ties to the larger column (or later cell), a total
  order any reduction finds. A starting point for #322's load balancing.

### `kSatisfiedRowSample` — rows a satisfied-row escape samples per column

- **File**: `src/gpu/grid_climber.cu`
- **Default**: `20`
- **Meaning**: a local minimum's satisfied-row escape (`escape_sat_block`,
  `objective_moves`, #418) takes each satisfied row of an objective column
  with probability `min(1, 20 / rows)`, `rows` the column's row count, so
  about this many per column: cuOpt's literal (`feasibility_jump_kernels.cu`,
  its satisfied-mode MTM). Each cell's draw is its own (`GridDraw::kSatRow`).
  Larger weighs more rows per escape, at more cells scanned.

### `kEffortSample` — a grid step's sample in its effort

- **File**: `src/gpu/grid_climber.cu`
- **Default**: `25`
- **Meaning**: a grid step whose move is the scan's own pick (not a random
  pick, not a local minimum's escape) charges `min(25, A)` effort beside the
  move's cells, `A` the admissible count: upstream `selectScalarVariable`'s
  sample of its good set, so the effort stays upstream-equivalent (design
  note on #315, section 9). Not a tuning knob: it moves no search, only the
  effort count, and changing it breaks the equivalence.

### `kRefreshBlocks` — blocks per climber in a grid step's candidate refresh

- **File**: `src/gpu/grid_climber.cu`
- **Default**: `1024`
- **Meaning**: a step's `refresh_candidates` runs this many blocks per
  climber, each taking one listed column at a time from the refresh list
  the move's related columns filled. Fixed because the list's length is
  known only on the device. It also caps the grids of the periodic LHS
  recompute (`recompute_lhs`, a warp per row) and its full
  `refresh_candidates`, which every step launches and the device skips
  unless due: most steps' blocks only return, and both kernels stride; and
  the grid of the lift and breakthrough moves' kernel (`objective_moves`,
  #417, a block per objective column at a time). The load-balanced refresh (`GridClimber::Options::load_balance`, #322, off by
  default) runs its warp-per-column and warp-per-slice kernels (`lb_gather`,
  `lb_slice`, `lb_finish`) on this many blocks per climber too, 8 warps each,
  striding over the listed columns or the work items. Moves no result,
  since each column's refresh and each row's sum is independent, and a
  load-balanced score is an exact integer sum in any order.

### `kGridLoadBalanceMinDegree` — the longest column from which the grid refresh is load-balanced

- **File**: `src/gpu/grid_climber.h` (the default of
  `GridClimber::Options::load_balance_min_degree`)
- **Default**: `4096` nonzeros
- **Meaning**: with `Options::load_balance` (#322, off by default),
  `GridClimber::create` takes the load-balanced refresh only on a model whose
  longest column (`GridModel::max_degree`) has at least this many nonzeros,
  else the block per column. Measured on the RTX 5070 Ti over #278's six
  instances (steps/s, three 5 s repeats): the balanced refresh lost 3-25%
  up to a longest column of 1114 (atlanta-ip, -8%) and gained 1.51x at 12288
  (chromaticindex1024-7). The value sits between the two, a range no
  instance tested; its fixed cost is mostly launches, so a cheaper periodic
  refresh would move it down. Moves no result: both paths take the same
  steps bit for bit.

### `kReplaysInFlight` — CUDA graph replays a grid launch keeps queued

- **File**: `src/gpu/grid_climber.cu`
- **Default**: `2`
- **Meaning**: `GridClimber::launch` enqueues at most this many replays of
  its `steps_per_replay`-step graph, each followed by its report copy and
  an event, and `poll` tops the stream up as they complete: one running
  and one queued, so the device does not idle between two polls while
  the race polls at least once a replay. It bounds
  what a stop waits on: the rest of the replay the stop lands in and the
  queued one, halted steps past the step that reads it (each still a
  compaction pass over the columns), and the race's stop latency grows by
  a replay per extra slot. Moves no result: a launch
  takes the steps `run` takes, bit for bit.

### `kGridRelatedSliceCells` — gathered cells per slice of the grid table build

- **File**: `src/gpu/grid_model.h`
- **Default**: `2^22` cells
- **Meaning**: `GridModel::build` builds the related-variable table in
  slices of whole columns, each gathering at most this many cells (a
  column's cells summed over its rows' lengths; a lone column past it is its
  own slice), sorting each slice on the device and counting its distinct
  entries. It sets the build's sort scratch (about 8 bytes a cell, plus
  CUB's sort storage) and how often the build looks at its stop predicate:
  once before every slice of both passes, each slice waited for before the
  next look. It moves no result: the table is the same for any slice size.

### `kGridRelatedMaxWork` — gathered cells a grid table build may sort

- **File**: `src/gpu/grid_model.h`
- **Default**: `2^33` cells: 2048 slices if every slice were full, and
  fewer than 4096, since two slices in a row hold more than
  `kGridRelatedSliceCells` together (a lone column past it is one slice)
- **Meaning**: `GridModel::build` sums, before its first slice, the cells
  a pass of the related table's build gathers (the sum over rows of their
  length squared), and builds no table when that passes this, as it does
  for a table past its byte cap. It bounds the build's time, which the
  byte cap does not: square47 presolved gathers 4.7e10 cells a pass, about
  11,800 slices, which takes about 230 s a pass on an RTX 3060 Laptop
  (#421). The nine other models of #391's timing run gathered at most 1878
  slices and keep their tables. Past it, the grid climber runs without the
  table: a step's refresh marks the moved column's rows' columns by
  walking those rows instead of reading the table.

### `kGridPollInterval` — the long-lived race's sleep between two polls

- **File**: `src/fj_race.h`
- **Default**: `1 ms`
- **Meaning**: long-lived mode's GPU race (#340) sleeps this long between
  two `GridClimber::poll`s of a launch, and between two looks at a CUDA
  context still being created. A stop or the deadline reaches the device
  (`request_stop`) at the next poll, so it adds to what a join waits on,
  beside `kReplaysInFlight`'s replays. Shorter polls wake the host thread
  more often for nothing, since `launch` keeps a replay queued. It moves no
  search.

### `kGridLaunchReplays` — replays one long-lived launch asks for

- **File**: `src/fj_race.h`
- **Default**: `4`
- **Meaning**: each `GridClimber::launch` of the long-lived race (#340)
  takes at most this many `steps_per_replay` replays, after which the host
  reads each climber's stats, offers its improvement, seeds a finished one
  again and re-aims the climbers below the pool's best. So it sets how often
  the race looks at its finds and the pool, and how stale a climber's target
  can be: a few, as `grid_climber.h` asks. A stop does not wait for it,
  since `request_stop` halts the launch. A starting point, untuned.

---

## Repair Walk (`repair_walk`)

The in-tree repair of paper Fig. 1 lines 7-8, on the partial assignment
the current domain encodes (issue #124). Its step limit and noise are
`walksat_iterations` and `repair_noise` above; the three constants below
are the paper's two "simple tricks" on top of the basic walk, plus this
project's own effort valve.

**Cost note, because it is new and it is not free.** A refuted DFS node
used to cost O(1) — a `continue`. It now costs one O(`nrow`) scan to find
the violated rows the walk starts from, plus the walk itself, at every
refuted node of the dive; a soft restart pays that scan again, so a
200-step walk can pay it up to `1 + 200 / kSoftRestartPeriod` times.
Nothing upstream maintains a violated-row set, so the scan is not
avoidable without giving `PropEngine` one; within the walk the set is
maintained incrementally. All of it is charged to
`PropEngine::effort()`, so every gate sees it — which is exactly why a
fixed effort budget now buys fewer DFS nodes than it did before #124, and
why the four `mip_heuristic_<name>_effort` defaults (quantiles on that
axis) are stale for FPR, Scylla and `fpr_lp` until #113's probe is
re-run.  **FJ's arm is stale too, for its own reason** (#139): the two
upstream FeasibilityJump defects that fix corrects are in the jump value
and in the sign of the move score's objective term, so FJ now evaluates
different jumps per unit of charged effort and its post-feasibility
improving mode runs toward better objectives instead of away from them —
and an incumbent improvement is exactly the event both the effort and the
patience quantiles are defined on.  So all four arms are stale, and FJ is
the one none of the earlier input changes had touched.

**The magnitude is larger than it looks, because a violation persists.**
A refuted node went from O(column degree) to O(`nrow` + walk). Worse, in
a non-backtracking mode a violation the walk fails to repair stays in the
state, so **every later node incident to that row is itself a refuted
node** and re-runs the whole walk from scratch — the tabu list starts
empty each call and `restore_best` returns to that call's own starting
point, so nothing carries over except the domains. The per-attempt bound
is `ncol × (kRepairWalkBudgetPerNnz × nnz + nrow)`. That can dwarf the
0.13–0.60x #140 moved Scylla's axis by. That was the argument for
re-measuring, and it has now been acted on: the #113 re-run of 2026-09-06
was taken on a binary carrying all of these changes, and `fpr_effort` moved
`7.672` -> `12.2559` accordingly — a *rise*, which is the direction a higher
charge per unit of real work predicts. The shipped number is calibrated
against today's kernel; it is the pre-re-run value that no longer describes
anything.

### `kRepairWalkBudgetPerNnz` — per-call effort valve

- **File**: `src/repair_walk.cpp` (anonymous namespace)
- **Default**: `100` (coefficient accesses per model nonzero)
- **Meaning**: The safety valve underneath the paper's step limit. One
  walk step is O(row degree × column degree), which a dense row makes
  arbitrarily large, so this bounds a single call the way
  `kPropagateBudgetPerNnz` bounds a single propagation fixpoint — same
  scale, same rationale, and deliberately independent of it.
- **Why it is not a caller argument**: the two effort numbers
  `fpr_core.cpp` could pass are both wrong. The per-call DFS slice is
  already spent by the time propagation has refuted the node, and
  `FprConfig::max_effort` is not an upper bound on `PropEngine::effort()`
  — the DFS gate is the slice and an attempt spans calls — so an
  attempt-budget cap silently turns every repair after the crossing into
  a no-op that still pays its entry scan, on precisely the long attempts
  repair exists for. The leaf-time walk was left on that old pattern until
  #156, which gave it the identical valve — see `kWalkSatBudgetPerNnz`.
- **Suggested range**: 10–1000. The step limit usually binds first.

---

### `kTabuLength` — short tabu list of recent shifts

- **File**: `src/repair_walk.cpp` (anonymous namespace)
- **Default**: `3`
- **Meaning**: A column shifted within the last `kTabuLength` moves is
  skipped as a candidate. Paper Sect. 5: "we maintain a short tabu list
  of the last 3 shifts in order to avoid short cycles (whose probability
  is quite large when there are very few violated constraints)".
- **Suggested range**: 0–10. `0` disables the tabu entirely.

---

### `kSoftRestartPeriod` — soft restart cadence

- **File**: `src/repair_walk.cpp` (anonymous namespace)
- **Default**: `10`
- **Meaning**: Every `kSoftRestartPeriod` applied shifts, the walk returns
  to the least-violated state it has seen if it has since drifted away
  from it. Paper Sect. 5: "we soft restart from the best state every 10
  shifts (this is to avoid the repair process to diverge to states from
  which it is very time consuming to recover)". The restore is a
  `PropEngine::backtrack_to` on a recorded undo mark, so it costs the
  shifts it undoes and not a domain copy.
- **Whether the tabu list should survive a restart is not stated by the
  paper**; ours does — the list is read as a rolling window over the last
  three shifts, full stop.
- **The value itself is not pinned by a test, deliberately.** "a long
  drifting walk is restored to the state it started in" (`DriftModel`,
  `tests/test_repair_walk.cpp`) does apply far more than ten shifts, so
  the restart path executes — but raising this constant to disable the
  restart outright leaves the suite green, because the end-of-walk
  restore targets the same best state and therefore masks every
  observable difference a mid-walk restart makes. Distinguishing them
  needs a walk that succeeds *only* because it restarted, which is a
  probabilistic property of a randomized walk rather than something a
  fixed seed can pin honestly. What the tests do cover is the machinery
  both callers share: `restore_best`'s undo (deleting it fails
  `DriftModel`) and the rescan it uses, which is the same lambda the
  covered entry scan uses.
- **Suggested range**: 5–50. A large value approximates never restarting.

---

## Repair Search (`repair_search`)

### `kRepairProgressThreshold` — no-progress trigger for best-open jump

- **File**: `src/repair_search.h`
- **Default**: `10`
- **Meaning**: Number of consecutive RepairSearch DFS nodes without an
  improvement to the best total violation before the search abandons the
  current subtree and jumps to the lowest-violation open node — paper
  Fig. 5 lines 18-19, Sect. 5.1: "if we detect that we are not making
  enough progress in the current subtree, we backtrack directly to the
  most promising open node". It is **not** Fig. 5 line 27, which is the
  post-loop backtrack; the old entry here said line 27 and named the
  mechanism "best-first steering", which is what the defect looked like
  rather than what the paper asks for.
- **Renamed and moved in #130**, from `kProgressThreshold` in
  `repair_search.cpp`'s anonymous namespace. `repair_search` now takes it
  as the trailing `progress_threshold` parameter, *defaulted* to this
  constant, so a test can vary the axis while `fpr_core.cpp` names no
  value at all and the one production value lives in one place. There is
  no option behind it.
- **The jump runs after the node's children are pushed**, not where
  Fig. 5's lines 18-19 sit: `Q` is a LIFO stack, so a promotion made
  before the pushes is buried under them until their subtree is
  exhausted, which is the failure mode Sect. 5.1 says the jump exists to
  avoid.
- **This axis was inert until #130.** A second, ungated
  `BacktrackBestOpen` ran at the foot of every node-loop iteration, so
  the search already sat on the lowest-violation open node at every step
  and the gate had no subtree left to abandon. With that call gone the
  gate is the loop's only steering, and the two ends of the range are two
  different searches — `tests/test_repair_search.cpp`'s "the progress
  threshold decides the search" finds a feasible repair at `1` and
  exhausts its node budget without one at `10^6`, on the same model and
  the same RNG stream (seed 52 since #158; it was 42 before).
- **A jump discards the open nodes beneath it** (#158). Each node
  restores its parent state by replaying an undo trail down to a mark,
  so the marks along `Q` must stay non-decreasing front-to-back for a
  pop to unwind downward. `backtrack_best_open` therefore drops every
  open node whose marks are strictly deeper than the promoted node's in
  any of the seven components, keeping only the ones whose marks *equal*
  it — the alt/pref pair pushed beside it at the same parent state.
  That is the price Sect. 5.1 names for the jump, "at the cost of giving
  up on completeness"; the plain permutation it replaces cost no
  completeness and instead stranded deeper nodes above a trail the search
  had since rewritten, corrupting engine state when one was popped.
  Raising this threshold therefore also lowers how much of the tree the
  search gives up — a second effect of the same knob, though far below
  the steering effect in magnitude.
- **Suggested range**: 5–30. `0` is not special-cased and is **not**
  "no gate": the test is `nodes_without_progress >= threshold`, so `0`
  promotes the best open node after *every* expansion, improving ones
  included, which is the per-node best-first search #130 removed. `1`
  fires on the first node that fails to improve; any value above
  `repair_iterations` can never fire.

---

## Shared infrastructure (`heuristic_common.h`)

### `kInfBoundShiftWindow` — perturbation window at a non-finite bound

- **File**: `src/heuristic_common.h`
- **Default**: `64.0`
- **Meaning**: When a column's bounds are non-finite (`kHighsInf`) or
  finite-but-huge, both perturbation paths —
  `local_mip_detail::perturb_solution` and `pump::perturb` — clamp the
  integer shift range to ±64 around the current value. Shared on purpose,
  so LocalMIP's and Scylla's perturbations stay in lock-step. Wide enough
  to actually move the variable, narrow enough that the
  `static_cast<int64_t>(hi - lo)` driving `uniform_int_distribution` cannot
  overflow.
- **Suggested range**: 16–1024. Larger windows diversify more per
  perturbation and land further from anything propagation has implied.

---

### `kSafeInt64DoubleRange` — when a finite range counts as unbounded

- **File**: `src/heuristic_common.h`
- **Default**: `1e18`
- **Meaning**: `int64_t::max()` is ~9.2e18, so a model with bounds at
  `±1e18` produces a `static_cast<int64_t>(hi - lo)` at or past that limit
  — undefined behaviour even though `std::isfinite` is true. A range
  *strictly above* this threshold takes the `kInfBoundShiftWindow` path
  instead; both call sites spell it `hi - lo > kSafeInt64DoubleRange`
  (`src/local_mip_worker.cpp`, `src/pump_common.h`), so a range of exactly
  `1e18` still goes the normal way.
- **Do not tune this.** It is a correctness guard on a cast, not a search
  parameter; the only sane edits are toward a *smaller* value.

---

### `kBaseSeedOffset`, `kSeedStride` — deterministic per-worker seeding

- **File**: `src/heuristic_common.h`
- **Defaults**: `42` and `997`
- **Meaning**: `heuristic_base_seed(random_seed)` is the user's
  `random_seed` plus `kBaseSeedOffset`, which keeps the base non-zero when
  the option is left at its default of 0. `kSeedStride` is a large prime
  spacing adjacent workers' seeds apart in the SplitMix64 expansion so
  their draws do not immediately correlate. Every heuristic derives its
  per-worker seeds from these, which is what makes changing `random_seed`
  observably change heuristic behaviour — pinned by
  `tests/test_execution_modes.cpp`.
- **Do not tune these.** Changing either reshuffles every RNG stream in the
  build, so every measured number moves and nothing is comparable across
  the change. See `docs/results.md`.

---

## FJ Option Note

`mip_heuristic_run_feasibility_jump` is a **native HiGHS option**
(registered by HiGHS itself, default: `true`). It is **not** one of the
custom patch-added options. It keeps its meaning — `false` disables FeasibilityJump — and what it
gates is our parallel FJ, at every configuration. It is ANDed onto the
effort option in `heuristics::entry_enabled`, through the one
`HeuristicConfig::enable_switch` a chain entry names, so `false` and
`mip_heuristic_fj_effort = 0` do the same thing by two routes.

Upstream's own standalone single-threaded FJ call site never fires on a
patched build: a patched binary runs our FJ or none. Keeping that call
site alive would mean "our heuristics disabled" ran a *different* FJ from
every other configuration: upstream's single thread on its own budget, not
our workers. (The two FeasibilityJump defects the patch once corrected,
#139, are fixed upstream since HiGHS v1.16.0; the patch now only checks
that upstream's fixes are still there.)

So an options file carrying every effort option at `0` (the six chain
entries', `mip_heuristic_fpr_lp_effort` and `mip_heuristic_early_fj_effort`)
plus

    mip_heuristic_run_feasibility_jump = false

is the pure patch-overhead configuration: no heuristics of any kind.
(The switch is redundant beside `mip_heuristic_fj_effort = 0`; it is set
because the *unpatched* side of that comparison has only the switch.)
Neither is a command-line flag — HiGHS's CLI accepts only its own fixed
flag set and rejects an unknown `--mip_heuristic_...` *without solving*,
so custom options are reachable only through `--options_file`.

`mip_heuristic_effort` is likewise **native to HiGHS**, not patch-added.
It is upstream's B&B heuristic knob: `moreHeuristicsAllowed()` admits
B&B-dive heuristics while `heuristic_lp_iterations < total_lp_iterations
* mip_heuristic_effort` (plus an initial 10000-iteration offset). The
patch keeps its vanilla default of `0.05` and its vanilla meaning, so a
patched binary at default options matches vanilla's B&B heuristic budget
exactly; it gates RENS/RINS and `fpr_lp` together. It was briefly raised
to `0.30` and overloaded as the presolve budget — that overload was split
out into a presolve-only option, which in turn became the per-heuristic
options below (four then, six chain entries now).

The custom patch-added options, all registered in `apply_patch.cmake`:

- the effort budgets below: the six chain entries', `fpr_lp`'s and early
  FJ's (`mip_heuristic_early_fj_effort`);
- the six `mip_heuristic_<name>_patience` gates documented above;
- the rebuild restart options: `mip_heuristic_fj_restart`,
  `mip_heuristic_local_mip_restart`, `mip_heuristic_local_mip_restart_weights`;
- FJ's switches: `mip_heuristic_fj_personas`, `mip_heuristic_fj_lp_persona`
  (read by `fpr_lp`), `mip_heuristic_fj_exchange`, `mip_heuristic_fj_gpu`,
  `mip_heuristic_fj_gpu_grid` (not yet functional);
- `mip_heuristic_scylla_cuopt_pump`, `mip_heuristic_scylla_pdlp_per_worker`
  and `mip_heuristic_scylla_objective_cut`;
- `mip_heuristic_pool_radius`, the solution pool's similarity radius;
- `mip_heuristic_presolve_only` and `mip_heuristic_skip_submip_chain`.

Every one defaults to what a default run did before it existed, except the
searched effort and patience defaults and `mip_heuristic_fpr_lp_effort`,
whose `0` is measured (below). There is no selection option —
heuristic selection is the zero-pattern of the effort options.

`mip_heuristic_skip_submip_chain` (bool, default `false`) makes
`heuristics::run_presolve` return before anything else in a sub-MIP
(`mipsolver.submip`), so the RINS/RENS sub-MIPs, which copy every option of
their parent, run no presolve heuristic. The default keeps the chain running
there, as before the option (#178, which measured the chain at 9–33% of
sub-MIP solve time on four MIPLIB instances); whether to turn it on is an
open benchmark question, not a measured default. The skip is also implied
while the solve runs long-lived slots (`mip_heuristic_long_lived_threads`,
#337).

- `mip_heuristic_fj_effort` (default `0.3317`),
  `mip_heuristic_fpr_effort` (`3.161`),
  `mip_heuristic_local_mip_effort` (`3.2865`),
  `mip_heuristic_scylla_effort` (`0.0`, i.e. disabled),
  `mip_heuristic_ruin_effort` (`0.0`),
  `mip_heuristic_recombine_effort` (`0.0`) — one effort budget multiplier
  per presolve-chain heuristic, each a double in `[0.0, 1e6]`. See
  "Per-Heuristic Effort Budgets" above for what each one sizes; FJ's is
  per worker, the others are per dispatch.
- `mip_heuristic_early_fj_effort` (default `0.0`) — early FJ's one worker
  over presolve, in the same unit on the original model's nnz; not a chain
  entry (its entry above).
- `mip_heuristic_fpr_lp_effort` (default `0.0`, i.e. `fpr_lp` ships **off**) — the dive-time `fpr_lp`'s
  budget, a double in `[0.0, 1e6]` and **not in the same unit as the seven
  above** (#164). `fpr_lp` draws from upstream's RENS/RINS LP-iteration
  envelope and charges back what it spends, so its budget is zero-sum
  against those two heuristics rather than an independent allowance; the
  option is therefore its **share of that envelope**, not a multiple of
  `nnz << 10`. `fpr_lp::dive_budget` sizes a call at
  `share x min(headroom_units, cap_units)`, where the cap is the unchanged
  `vanilla_effort_budget(nnz, mip_heuristic_effort)`. A share of `1.0`
  takes that whole slice — exactly what the call took before the option
  existed, which is what kept a default-options binary unmoved by #164, and
  was checked instance by instance against the previous build.

  **The shipped `0` is measured, not cautious** (#165, Ablation C, derived in
  `bench/ablation_fprlp/`). Given every advantage — alone, RENS/RINS disabled
  so it owns the envelope, a per-call budget that cannot bind — `fpr_lp`
  reaches dive nodes on 79% of a 49-instance set and produces accepted
  incumbents on 20% of it, so it is capable. In the shipped chain it produced
  **zero accepted incumbents across ~100 paired runs**, on two different
  presolve backgrounds — which is what the verdict rests on, because the
  campaign metric cannot settle it: paired against the same configuration
  without `fpr_lp`, the effect is 0.955 with CI [0.87, 1.05], and resolving the
  observed 4.5% would need n=403 against a 49-instance set. The null control —
  instances where the dive never fires — sits at 0.996, CI [0.99, 1.00], which
  is what says those are real nulls rather than a measurement too noisy to see
  anything.

  The contrast is measured against the configuration that **ships**, not
  against an earlier one: an earlier reading on a heavier presolve chain — 3259
  ms of median presolve wall clock against 438 ms — reached a different
  conclusion about the cost, though the yield was zero there too. The mechanism
  argument said the verdict could not depend on the presolve chain, since
  `fpr_lp` draws from upstream's dive-time envelope; it was wrong, which is why
  the contrast is re-measured whenever the background moves. The mechanism is that `fpr_lp` is
  **dominated by RENS/RINS inside the shared envelope** — it finds solutions
  when nothing competes for the LP iterations and none when they do, while
  spending wall clock either way. That is also why no share fixes it, and why
  Ablation C records a decision not to sweep rather than a deferral; the lever
  the data points at is a *gate* (do not dispatch where it will not yield),
  which is a code change and not this option. `0` disables `fpr_lp`, and
  does so above every read and write of `heuristic_lp_iterations` /
  `total_lp_iterations`, the counters `moreHeuristicsAllowed()` reads to
  decide whether RENS and RINS run — a disable that charged even one
  iteration back would move those two heuristics, and an `fpr_lp` ablation
  would then be measuring them as well.

  **The share multiplies the whole `min`, not the headroom term inside it**,
  and that is the one place this deviates from #164's body, which writes
  `min(headroom x share, cap)`. That spelling shipped first and leaves the
  per-call cap binding however large the share is, so the option could not
  express a budget that never binds — the property the `1e6` ceiling exists
  for on all eight effort options, and the one thing this option was added to
  make possible. Scaling the `min` is identical at `share == 1.0`, grows
  without bound above it, and below it throttles both terms proportionally,
  which is a truer reading of "share" than throttling one. Overdrawing the
  envelope at a large share is self-correcting rather than a leak: the
  charge-back depletes the same counters the headroom is computed from, so
  the next call sees no headroom and skips — a share above `1.0` buys a
  deeper dive-time call, paid for out of later ones.

  The arithmetic lives in `fpr_lp::dive_budget` rather than inline in
  `fpr_lp::run`, and has its own test, for the reason `select_ref` does: no
  assertion on a whole solve separates "the share scaled the budget" from
  "the budget happened to land there". A cold review of #164 deleted the
  `* share` from the inline expression and the entire suite stayed green.
  `tests/test_fpr_lp.cpp` now fails on that mutation on both sides of the
  `min`, and a second case pins that a real dispatch still reads the option
  — a pure function nothing called would pass either way.
**There is no separate selector option.** A heuristic runs iff its own
`mip_heuristic_<name>_effort` is above zero, so all 128 subsets of the
seven (the six chain entries and `fpr_lp`) are expressible as the
zero-pattern of seven doubles, and early FJ's option switches it the same
way outside the chain — the
encoding the tuning search uses, and the reason a mistyped selection is an
exit-255 refusal rather than a plausible-looking results tree: HiGHS
name-checks and range-checks a double, where it would not validate a
free-form string.

The single place an option becomes a decision is
`heuristics::entry_enabled` in `src/mode_dispatch.cpp`. `run_sequential`
filters the chain table through it and returns before `make_problem` when
nothing is selected, so a fully zeroed configuration does not even build
the shared CSC transpose. A skipped heuristic emits **no `[Sequential]` /
`[Heur]` line**, which is why a solve at the shipped defaults traces three
presolve heuristics rather than six. `heuristics::any_enabled` is the one
export, for the patched `printSolutionSourceKey`.

**`fpr_lp` has its own option**, read in `fpr_lp::run`. **A configuration
running presolve FPR does not imply `fpr_lp`**: the two are sized and
switched independently, which is what makes "presolve FPR with the
dive-time variant off" expressible and the contribution of either half
measurable on the shipped binary; the
coupling it replaces meant a per-heuristic attribution run of `fpr` left a
second FPR variant running at dive time that no option of that run sized.
A dive-time result measured with only LocalMIP or only Scylla enabled
still says nothing about `fpr_lp`, and neither does one measured with only
presolve FPR.
