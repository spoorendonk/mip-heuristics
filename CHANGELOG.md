# Changelog

Notable changes to options and behaviour. Measurements live in the issues
linked from each entry.

## Unreleased

### Added

- **`mip_heuristic_long_lived_min_nnz`** (int, default `1000`; #467): no
  long-lived slot (`mip_heuristic_long_lived_threads`) starts on a presolved
  model with fewer nonzeros, tested again after each restart; `0` starts
  them at any size. The GPU race does not read it. A CPU default run is
  unchanged (it starts no slot). A `MIP_HEURISTICS_CUDA` default run where
  CUDA finds a device no longer starts its two slots on such a model, and
  its RINS/RENS sub-MIPs then run the presolve chain again.

### Changed

- **The sub-MIP chain skip** (#467, #337) now follows whether the parent
  solve really started long-lived slots, which a sub-MIP inherits from it,
  rather than whether the copied options ask for them: below the floor, or
  when no slot starts, a sub-MIP runs its presolve chain.
- **LocalMIP's effort** (#473) now counts the lift-cache upkeep of a move in
  feasible mode, one unit per entry of each row the moved column is in. A
  default run's LocalMIP spends its `mip_heuristic_local_mip_effort` budget,
  and reaches its `mip_heuristic_local_mip_patience`, in fewer steps on
  models whose moved columns sit in long rows, and reads the clock sooner
  there.

## v0.1.13 (2026-12-08)

On HiGHS v1.16.1. This entry also covers v0.1.12 (2026-11-29), a tag cut
for a downstream pin with no entry of its own, so part of what is listed
here shipped in v0.1.12 already.

### Added

- **`mip_heuristic_fj_native_equal`** (bool, default `true`; #462, #464):
  every CPU FeasibilityJump worker gets an equality row as one equality
  constraint, with one weight, instead of a `>=` and a `<=` over the same
  entries. Ranged rows keep the two; the GPU climber's model is unchanged.
  A start weight from the GPU climber is the larger of the row's two. A
  default run now does this; `false` gives the split.

- **`mip_heuristic_scylla_objective_cut`** (bool, default `false`; #412,
  part of #338): Scylla's pump keeps going after the first incumbent, as
  cuOpt's does. Its projection LP carries the row
  `c.x <= obj - max(0.1% of |obj|, 1e-7)`, `obj` the incumbent's objective
  less its constant term, relaxed until an incumbent exists and moved down
  as the incumbent improves. A chain whose LP is infeasible under the cut
  stops; once a zero-cost re-solve confirms it, every chain on that LP does.
  The cuOpt pump's FJ escape and failed-rounding FJ run under the cut as
  their cutoff (#413), so what they offer meets it. The pump's rounding
  carries the cut as a row too (#415), so a rounding the cut excludes fails
  and the pump moves on. `log_dev_level=3` logs each level
  and a summary as `[ScyllaCut]` lines. A default run is unchanged.

- **`mip_heuristic_scylla_pdlp_per_worker`** (bool, default `false`; #410,
  part of #338): in a CPU PDLP build, each Scylla worker gets a PDLP of its
  own instead of sharing one behind a mutex, so no worker rounds a peer's
  stale LP point. Each instance's PDLP iteration cap is sized from its
  `1/N` share of the budget. It costs one LP copy per worker. A GPU PDLP
  build ignores it. A default run is unchanged, apart from a `pdlps=1`
  field on the `log_dev_level=3` `[ScyllaOverlap]` line.

- **Long-lived mode races the GPU for the whole solve** (#407, part of
  #340): in a `MIP_HEURISTICS_CUDA` build with `mip_heuristic_long_lived`
  and `mip_heuristic_fj_gpu` on, one grid climber (`gpu_fj::GridClimber`,
  feasibility mode) runs on an owner thread from right after setup to the
  end. It pauses at each restart and starts again on the new model. Its
  finds reach HiGHS through the long-lived queue. It books a
  `[Heur] name=fj phase=longlived` line with its `gpu_steps` (real
  steps), and `gpu_context=pending` when the CUDA context never came. The
  chain's FJ runs on the CPU only. With `mip_heuristic_presolve_only` on
  there is no race. A default run is unchanged where both options are off:
  in a CPU build, and in a CUDA build that finds no device (#457, below).

- **FJ's lane 5 tries cuOpt's p-median start** (#396, part of #373): with
  `mip_heuristic_fj_personas` on, lane 5's first worker recognises a
  p-median or p-center model (epigraph or chain form) and runs a
  random-restart swap search over its open facilities, up to a tenth of the
  worker's effort. It starts from the best point if that point is feasible.
  The network start after it keeps a tree only if the tree beats that
  point. A default run is unchanged.

- **FJ's lane 6 tries cuOpt's unit-commitment start** (#397, part of
  #373): with `mip_heuristic_fj_personas` on, lane 6's first worker
  recognises a 168-period unit-commitment model from its rows, sweeps the
  committed capacity in merit order and flips units, dispatching each
  period, up to 15% of the worker's effort. It starts from the best
  schedule that passes a full feasibility check. The network start after
  it keeps a tree only if the tree beats that schedule. A default run is
  unchanged. HiGHS's presolve scaling hides the structure from the chain's
  lane 6, so early FJ also runs slot 6 on the original model, as cuOpt's
  early FJ does (#406): with `mip_heuristic_early_fj_effort` above zero,
  `mip_heuristic_fj_personas` and FJ on and at least 7 threads, a second early
  thread runs lane 6 beside plain FJ, on a budget of its own.

- **A Python package** (#364): `pip install
  git+https://github.com/spoorendonk/mip-heuristics` builds highspy against
  the patched HiGHS and installs it as `mip_heuristics`, beside any upstream
  `highspy`; `mip_heuristics.options.heuristic_options()` lists the
  `mip_heuristic_*` options and their defaults. A default run is unchanged.

- **`mip_heuristic_long_lived`** (bool, default `false`; #332, part of
  #311): the skeleton of long-lived mode. With it on, the main MIP's solve
  keeps an owner from setup to `cleanupSolve` whose threads queue
  solutions, and only HiGHS's solving thread installs them, at the
  external-solution poll points and once more at the end. No heuristic runs
  long-lived unless `mip_heuristic_long_lived_threads` asks for it; a
  default run allocates nothing and starts no thread. The owner also keeps
  one solution pool per epoch for its producers (#333): seeded from the
  presolve chain's final pool, and given HiGHS's latest incumbent at each
  drain where the bound moved. A restart carries the pool over (#362): its
  members are postsolved to the original space, and those still feasible in
  the new presolved space seed the new epoch's pool. While slots or the GPU
  race will run, one that the new space made cheaper, and better than
  HiGHS's bound, is also queued for HiGHS.
- **`mip_heuristic_long_lived_threads`** (int, default `0`; #356, part of
  #334): with `mip_heuristic_long_lived` on, that many threads run
  FeasibilityJump, LocalMIP, Scylla (#414), ruin-and-repair and recombine
  (dealt round-robin over those whose effort is above zero) beside B&B, from the
  end of the presolve heuristics to the time limit or the end of the
  solve, each seeded from the owner's pool and queueing what it finds. A
  restart pauses them and they resume over the new presolved model once
  its setup has run (#361), each on a sink and pool of the new epoch. Each
  slot books one `[Heur] phase=longlived` line per pause and at the end,
  with `stopped_by`, its `dispatch` and `join_ms`. While slots run,
  RINS/RENS sub-MIPs run no presolve chain, as
  `mip_heuristic_skip_submip_chain` would make them (#337). The slots run
  on top of `threads`, not out of it, and a solve whose `threads` plus
  slots exceed the hardware threads the process may use (its CPU affinity
  set on Linux) warns once (#335). Scylla's slot runs the pump on PDLP
  copies of its own, with `mip_heuristic_scylla_objective_cut` following
  B&B's incumbents (#414); in a `MIP_HEURISTICS_CUDA` build it is left out,
  with one warning, while the whole-solve GPU race is on (#429). With only
  Scylla's effort above zero a slot now runs, and sub-MIPs then skip their
  chain. A default run is unchanged where the default is `0`, which starts
  none: in a CPU build, and in a CUDA build that finds no device (#457,
  below).
- **`mip_heuristic_fj_gpu`** (bool, default `false`; #265, #282, #340,
  #423): in a `MIP_HEURISTICS_CUDA` build in long-lived mode, an option-on
  run races one GPU grid climber for the whole solve (the entry above), and
  is not reproducible, even at `threads=1`. Where no race can run (any other
  build, `mip_heuristic_long_lived` off, or `mip_heuristic_presolve_only`
  on), a run that runs FJ warns once per solve and runs FJ on the CPU only,
  as a GPU build does when its device setup fails. The CUDA context is
  created on a thread of its own from before presolve, with blocking-sync
  scheduling, and no dispatch waits for it; only the solve's end waits for a
  creation still running (#289). A default run is unchanged where the
  default is `false`: in a CPU build, and in a CUDA build that finds no
  device (#457, below).
- **`mip_heuristic_scylla_cuopt_pump`** (bool, default `false`; #290, part of
  #211): Scylla's pump projects with cuOpt's technique instead of Mexi et
  al.'s: an exact L1 distance (auxiliary columns for general integers), an
  objective weight that decays every projection and resets on an
  improvement, a PDLP tolerance read off how integral the last LP point is,
  a warm start from the last rounding, and FPR with repair on every chain.
  Two cycle detectors, a ring of recent infeasible roundings and a window
  of L1 distances, replace Mexi's three-deep window (#295); on a cycle the
  pump runs FJ from the rounding before it perturbs (#297), and each
  rounding FPR cannot repair earns FJ 0.2 of the round's projection and
  rounding effort as a credit, spent on one FJ run from a failed rounding
  once the credit reaches FJ's callback period (#298). #302 measured it level with Mexi's pump (primal
  integral 0.984 [0.949, 1.020], 25 instances); with Scylla on it was
  2.092 [1.538, 2.844] against main (Mexi's pump: 2.125), and neither pump
  found an improving incumbent. A default run, and a Scylla run without the
  option, are unchanged.
- **`[Heur] gpu_steps=`** (#305, #340): the long-lived GPU race's `[Heur]`
  line carries the steps its climbers took; `0` is a race in which no
  climber stepped. A default run is unchanged.
- **`[Heur] stopped_by=`** (#303): every presolve-chain and `fpr_lp`
  `[Heur]` line ends with what stopped the dispatch — `deadline`,
  `interrupt`, `budget`, `patience` or `done` — appended after
  `abandoned_setup`, so older parsers still read the line. The `early_fj`
  line carries none. A default run's search is unchanged.

### Changed

- **HiGHS v1.16.0 → v1.16.1** (#461). A default run changes with upstream:
  its MIP presolve and solver fixes for wrong "infeasible" and "optimal"
  results, and cuPDLP-C's false-infeasibility fix, which Scylla's PDLP
  solves go through (they never reach HiPDLP). Upstream's
  new `mip_find_analytic_centre` (default `true`) keeps the analytic centre
  as before. Upstream's MIP start now takes its bound from the start's own
  objective and drops an infeasible one; early FJ's hand-over checks are
  unchanged. The heuristics' search, the solution pool and the long-lived
  drain are unchanged; upstream's user-solution callback fix touches only
  solutions a caller passes in a callback. No `mip_heuristic_*` option was
  added, removed or changed its default.

- **Long-lived mode with the GPU race is the default where CUDA finds a
  device** (#457, from #456): in a `MIP_HEURISTICS_CUDA` build that finds a
  device when the options are created, `mip_heuristic_long_lived` and
  `mip_heuristic_fj_gpu` default to `true` and
  `mip_heuristic_long_lived_threads` to `2`, so a default run there races
  the GPU beside an FJ and a LocalMIP slot. A CPU build, or a CUDA build
  with no device (or `CUDA_VISIBLE_DEVICES` empty), keeps `false`, `0`,
  `false`, and its default run is unchanged. A value set always wins. Where
  `mip_heuristic_fj_gpu` is on by default, a run that turns long-lived mode
  off or runs presolve-only no longer warns that FJ runs on the CPU only.
  This release's other entries on long-lived mode, its slots, the GPU race
  and `mip_heuristic_fj_gpu`, above and below, say a default run is
  unchanged or starts no thread: that holds in a CPU build and in a CUDA
  build that finds no device, and was before this change in one that finds
  a device.

- **The GPU race captures its graph only while no PDLP solve runs** (#458):
  with long-lived mode's GPU race on and `mip_heuristic_scylla_effort` above
  0, a race ready to capture while the chain's Scylla solves its GPU PDLP
  waits until no PDLP solve runs, at most until Scylla's presolve phase
  ends. A PDLP solve syncs the device every
  iteration, which failed both the capture and the solve, and such a run
  could crash. A default run is unchanged: Scylla's effort is 0.

- **CPU FJ raced against the GPU climber starts from its weights** (#376,
  part of #312): with `mip_heuristic_long_lived` and `mip_heuristic_fj_gpu`
  on in a `MIP_HEURISTICS_CUDA` build, every FJ worker the presolve chain
  or a long-lived slot builds or resets takes the climber's constraint
  weights, as of its last completed launch, and its objective weight in
  place of the lane's initial one, as cuOpt's CPU climbers beside its GPU
  FJ do. A default run is unchanged: both options are off.
- **A hopeless pool offer costs nothing** (#328): an offer the solution pool
  refuses on its objective alone no longer copies or allocates. What the pool
  holds is unchanged.
- **`mip_heuristic_fj_personas` and `mip_heuristic_fj_exchange` are on by
  default** (#312, from #206 and #218): a default run's FeasibilityJump runs
  cuOpt's 16-lane table, slot `s` being lane `s % 16` with its own start,
  weights and moves, and the cardinality exchange on lanes 1, 7, 11 and 15.
  Lane 0 stays vanilla FJ, so a default run on one thread is unchanged. A
  default run has as many lanes as it has threads, up to 16. Setting both options to
  `false` gives the previous default. This release's other entries on FJ's
  lanes, above and below, say a default run is unchanged: that was before
  this change. The long-lived slots and early FJ (both off by default; early
  FJ's second worker on lane 6 needs at least 7 threads) follow the same
  defaults.

- **Scylla charges the PDLP solve that ends a chain** (#412): a solve that
  errs, is infeasible or hands back no usable point used to stop the chain
  uncharged; its iterations now count toward the dispatch's effort, as
  every other solve's do. A default run reaches those paths rarely.

- **FJ's lane starts take cuOpt's integer cap and magnitude clamp** (#379,
  part of #312): with `mip_heuristic_fj_personas` on, the starts a lane
  builds read each integer column's domain cut to
  `[-kIntegerDomainLimit, kIntegerDomainLimit]` (1e7) where that leaves it
  nonempty, a propagating lane's workers search those capped domains, and
  the finished start has every column, continuous ones too, clamped into
  its domain cut to `[-kStartMagnitudeLimit, kStartMagnitudeLimit]` (1e7)
  where that is nonempty. Lane 0, a lane that keeps its point, a seeded
  lane that neither propagates nor keeps a network start, and a feasible
  kept point stay unclamped. A default run is unchanged: the option stays
  off.
- **`mip_heuristic_fj_personas` is FJ's lane table** (#365, part of #312):
  FJ slot `s` is cuOpt's lane `s % 16`, and its first worker starts as
  that lane does. The structural starts move to cuOpt's lanes (covering on
  3 and 10, exact-k then covering on 8; lanes 11 and 12 as in #369's entry
  below) from slots 1 and 2, and
  cuOpt's seeding rule applies: with a point to start from, lane 0 and odd
  lanes keep it, persona off, and even lanes drop it for FJ's bound start
  and their persona. The option and `mip_heuristic_fj_exchange` now reach
  long-lived FJ slots too, each slot its own lane. `[HeurSol]` gains
  `lane=` (`-1` with the table off). A default run is unchanged: both
  options stay off.
- **FJ's lanes carry cuOpt's per-lane weight policy** (#366, part of #312):
  with `mip_heuristic_fj_personas` on, every worker of a slot searches with
  its lane's weight dynamics — smoothing at a local minimum, SAPS on lane
  6, weight donation on lanes 5, 13 and 14 before the first feasible
  point, and an objective-weight floor and bump at each improving feasible
  point, with a raised
  initial objective weight on lanes 3, 9 and 15 of continuous-objective
  models. Lane 0 stays vanilla FJ. A default run is unchanged: the option
  stays off.
- **FJ's lane table gains cuOpt's completion starts** (#369, part of #312):
  with `mip_heuristic_fj_personas` on, lanes 1 and 9 start from cuOpt's
  structural completion (lock-weighted bounds, the exact-k start, the
  covering start, then a greedy anchor repair when more than a fifth of the
  rows are violated), lane 11 from covering, the completion and covering
  again, lane 12 from ambiguous-lock bounds and covering before the
  completion, and lane 15 from the completion then the ordinal midpoint of
  its one-hot groups. These lanes take their start on any model, so the
  row-structure pass now runs whenever a slot reaches lane 1, and
  `[FjPersonas]` gains `slots_completion=`, `slots_covering_completion=`,
  `slots_ambiguous_lock=` and `slots_ordinal_midpoint=`. A default run is
  unchanged: the option stays off.
- **FJ's lanes carry cuOpt's per-lane tabu and move sampling** (#367, part
  of #312): with `mip_heuristic_fj_personas` on, every worker of a slot but
  lane 0's moves under a tabu with its lane's tenure range, samples its
  lane's number of good columns per step (fixed on lanes 7 and 8, small on
  lane 9 of an extreme-hub model), caps the local-minimum row scan, and on
  lane 5 (and lane 9 of an extreme hub) skips very high-degree columns at
  random. The exchange's members (`mip_heuristic_fj_exchange`) respect the
  tabu on those lanes. A default run is unchanged: the option stays off.
- **FJ's lane 8 gains cuOpt's precedence completion start** (#370, part of
  #312): with `mip_heuristic_fj_personas` on and at least nine rows in ten
  bounded from below only, lane 8 follows its exact-k and covering starts
  with up to 24 passes that raise each violated row's one positive
  continuous column, kept only if fewer rows (then less violation) remain;
  capped by effort (`kPrecedenceEffortCap`), not cuOpt's 0.05 s clock.
  `[FjPersonas]` gains `slots_precedence=`. A default run is unchanged: the
  option stays off.
- **FJ's lanes kick out of infeasible stalls** (#380, part of #368): with
  `mip_heuristic_fj_personas` on, a worker on a lane with cuOpt's kick
  interval (lanes 1, 2, 5, 8 to 15), before its search's first feasible
  point, kicks at a local minimum that does not lower the total violation
  when an interval's worth of such minima came before it since the last
  that did: on lanes 2, 8, 11, 12 (and 9 of an extreme hub) the column
  of a random violated row that best meets it, elsewhere a few random
  columns of violated rows set at random in their bounds. A default run is
  unchanged: the option stays off.
- **FJ's lanes 2, 4 and 11 gain cuOpt's affine equality start** (#371,
  part of #312): with `mip_heuristic_fj_personas` on and an equality row on
  an unfixed column, lanes 2 and 4 start from, and lane 11 ends its starts
  with, an integer-rounded descent on a Cholesky-whitened block of up to 64
  equality rows, with unit exchanges and a multiplier step at a stall, kept
  only if fewer rows (then less violation) remain; capped by effort
  (`kAffineEffortCap`, or 3/10 of what the worker's effort has left), not
  cuOpt's `min(3 s, 0.3 × the time left)`. `[FjPersonas]` gains
  `slots_affine=` and `affine_rows=`. A default run is unchanged: the option
  stays off.
- **FJ's lanes restore their best infeasible point, and restart** (#381,
  part of #368): with `mip_heuristic_fj_personas` on, a worker on any lane
  but 0 keeps a checkpoint of its least-violated point and, after cuOpt's
  window of local minima without improvement at a clearly worse violation,
  goes back to it, at most 20 times per improvement. Before its first
  feasible point, a worker that used them all and waited four windows more
  (longer on a large model) restarts at random: from the checkpoint with
  30% of its columns redrawn on an even seed, from scratch on an odd one.
  cuOpt's restart can never fire as written; this follows its evident
  intent, recorded as a deviation in `dev/options.md`. A default run is
  unchanged: the option stays off.
- **FJ's lanes perturb a stalled feasible search** (#382, part of #368):
  with `mip_heuristic_fj_personas` on, a worker on any lane but 0 that sits
  at a feasible point more than its lane's interval (cuOpt's draw, 10 to
  2000 steps) after its best goes back to that best and redraws a few
  random columns with a cost, more on each perturbation since the best, up
  to 24. A default run is unchanged: the option stays off.
- **FJ's lanes try cuOpt's pair lift at a feasible point** (#398, part of
  #375): with `mip_heuristic_fj_personas` on, a worker on any lane but 0,
  at a feasible point whose next single move would break a row or that has
  none, flips two binary columns of one row together when that lowers the
  objective and keeps every row feasible. A default run is unchanged: the
  option stays off.
- **FJ's lanes 3, 5 and 11 try cuOpt's compound repair at a local minimum**
  (#399, part of #375): with `mip_heuristic_fj_personas` on, a worker on
  one of those lanes, stuck with a row violated, moves a column to close a
  violated row and a second column to close the worst other row the first
  move leaves violated, when the pair scores above 0 (the weighted
  violation drop, less the objective term). A default run is unchanged: the
  option stays off.
- **FJ's lanes try cuOpt's tight-row exchange at a feasible local minimum**
  (#400, part of #375): with `mip_heuristic_fj_personas` on, a worker on
  any lane but 0, stuck at a feasible point with its objective weight above
  0, steps an integer column with a cost in a tight row by 1 in its
  improving direction and moves a second column of that row by what keeps
  the row's activity, rounded for an integer column, when the pair scores
  above 0. A default run is unchanged: the option stays off.
- **FJ's lanes hold every move to cuOpt's start magnitude limit** (#405,
  part of #312): with `mip_heuristic_fj_personas` on, a worker on any lane
  but 0 clamps each move's value, integer and continuous columns alike,
  into the column's bounds cut to `±1e7` (`kStartMagnitudeLimit`), unless
  that range is empty, as cuOpt's climber does. A default run is
  unchanged: the option stays off.
- **FJ's lanes gain cuOpt's fixed-charge network start** (#383, part of
  #372): with `mip_heuristic_fj_personas` on, every lane but 0 and 8 whose
  first worker starts without a kept point, on a model that certifies as a
  fixed-charge flow network (each binary opening one arc through a `<= 0`
  capacity row with its flow column, every other row a node's flow balance
  or a group of arc binaries), ends its lane's starts, ahead of the affine
  start, with a jittered shortest-path tree from the sources to every node
  with demand, its nodes reparented to cut its cost, kept only if feasible;
  capped by effort (`kNetworkEffortCap`, or 1/10 of what the worker's effort
  has left), not cuOpt's `min(0.5 s, 0.1 × the lane's time left)`. A default
  run is unchanged: the option stays off.
- **FJ's even lanes propagate their bounds** (#386, part of #374): with
  `mip_heuristic_fj_personas` on, lanes 2, 4, 6, 8, 12 and 14 run up to 10
  passes of cuOpt's activity-based bound tightening on a lane-local copy of
  the column bounds after their construction and precedence starts, clamp
  the start into the tightened domains, and search them with every worker
  of the slot; the network and affine starts that follow read them. The
  shared model and HiGHS's state are untouched. `[FjPersonas]` gains
  `slots_boundprop=`, and a per-slot line `boundprop_passes=` and
  `bounds_tightened=`. A default run is unchanged: the option stays off.
- **FJ's lanes gain cuOpt's fundamental-cycle pivot** (#384, part of
  #372): with `mip_heuristic_fj_personas` on, lanes 3, 5, 10 and 13 keep
  the tree their network start kept, and once their first worker's search
  has been feasible with no row violated, each FJ step first tries a
  network-simplex pivot on it: the next closed arc enters, the flow goes
  round its tree cycle, binaries open or close with their flows, and the
  pivot replaces the step's move if it lowers the objective (or, on lanes 5
  and 13, by annealing at temperatures 0.05 and 0.2) and keeps every
  touched column and row feasible. A rebuilt worker has no tree. A default
  run is unchanged: the option stays off.
- **FJ's lanes 4, 8 and 12 search an equality-reduced model** (#387, part
  of #374): with `mip_heuristic_fj_personas` on, after their start and
  bound propagation, unless that start is already feasible, they eliminate
  columns through the model's exact
  equalities (cuOpt's `make_equality_reduced_climber`: unit or gcd pivots,
  fill capped at twice the nonzeros), and every worker of the slot searches
  the reduced model on a lane-local copy, its first start re-running the
  lane's precedence (lane 8), network (lanes 4 and 12) and affine (lane 4)
  starts on the reduced model's own structure (#392); each find is lifted
  back and checked against every row of the model before it reaches the
  pool. A per-slot `[FjPersonas]` line gives `substitution pivots=
  columns= rows= nonzeros=`. A default run is unchanged: the option stays
  off.
- **No `cudaDeviceReset()` after a GPU PDLP solve** (#299): in a
  `MIP_HEURISTICS_CUDA` build, a Scylla run no longer crashes when RINS
  sub-MIPs run PDLP on several threads at once. Upstream's cuPDLP-C wrapper
  reset the device after every solve, destroying the CUDA context under the
  other threads. A default run, and every CPU build, are unchanged.
- **A device failure in cuPDLP-C no longer ends the process** (#430): in a
  `MIP_HEURISTICS_CUDA` build, a failed CUDA, cuBLAS or cuSPARSE call of a
  PDLP solve makes that solve return an error, so Scylla's chain retires
  and the MIP solve goes on. Upstream's cuPDLP-C could exit, crash or
  report a wrong model status instead. In every build, a set-up
  failure that `problem_alloc` or `PDHG_Alloc` reports, such as a failed
  host allocation in `PDHG_Alloc`, returns that error too. A run without a
  device or host allocation failure is unchanged.
- **Early FJ checks its point in the presolved space** (#306): with
  `mip_heuristic_early_fj_effort` on, the point handed to HiGHS as the MIP
  start must also be feasible once crushed into the presolved model, since
  `runSetup` takes the upper bound from the crushed point's objective. One
  that is not is dropped, with a `dropped: infeasible in the presolved
  model` log line, rather than setting a cutoff no presolved point reaches.
  A dropped point is no longer the answer of a run whose search finds
  nothing, and the benchmark parser withdraws its `found at` incumbents.
  A default run is unchanged.
- **Early FJ's reported bound and vector agree** (#343): with
  `mip_heuristic_early_fj_effort` on, a point whose crushed image has
  another objective (presolve fixed a column it sets otherwise, say) is
  handed over as that image's postsolve, logged as `postsolved from its
  presolved image`, so the primal bound `runSetup` takes from the crushed
  point is the reported vector's objective. If the postsolved point does
  not attain it, the point is dropped. A default run is unchanged.
- **Early FJ calls log callbacks on the solving thread only** (#309): its
  `found at` lines still go to the console and the log file as found, and
  reach a user log callback after the worker is joined, ahead of the
  hand-over's lines. A default run is unchanged.
- **One-shot FJ runs hold to their budget** (#309): ruin's repair,
  recombination's local search and the cuOpt pump's cycle escape stop
  within one FJ step past FJ's setup plus their budget, where they could
  overshoot a budget below FJ's 500000-effort callback period (patch
  version 47). All three are off by default; a default run is unchanged.
- **FJ's persona starts are charged and stop at the deadline** (#326): with
  `mip_heuristic_fj_personas` or `mip_heuristic_fj_exchange` on, the row
  structure pass counts against FJ's effort, and with personas on each
  persona start is charged to its slot's first attempt and stops at the
  solve's deadline. Solves with either option on may differ at fixed seeds,
  since FJ's budget now runs out sooner. Both are off by default; a default
  run is unchanged.

### Removed

- **`mip_heuristic_pool_radius`** (#451; added by #313, in no release): the
  similarity radius of the heuristics' shared solution pool, fixed (`1`) or
  adapted (`2`), and the retry of points it refused (#432). HiGHS now rejects
  the name as unknown. The `[Pool]` lines at `log_dev_level=3` go with it, and
  `[LongLivedPool]` is back to its members, best objective and origins. A
  default run is unchanged: the option was 0.
- **The GPU FJ batch race** (#423): with `mip_heuristic_fj_gpu` on, v0.1.12
  raced a batch of upstream-FJ climbers in the main MIP's first FJ presolve
  dispatch, without long-lived mode. The option now races the grid climber
  in long-lived mode only, and warns where no race can run. The option
  `mip_heuristic_fj_gpu_grid` goes with it: nothing read it, and HiGHS now
  rejects the name as unknown. A default run is unchanged: both options
  were off.

## v0.1.11 (2026-11-12)

No option was added, removed or changed its default, and a default run is
unchanged.

### Changed

- **Linux build and test fixes for HiGHS v1.16.0** (#274, #275): the core
  boundary is checked by `core_boundary` alone, the stripped-archive link
  that v1.16 broke is gone, and the dive-time `fpr_lp` tests set up their
  own LP-iteration envelope.
- **GPU FJ step loop** (#263, GPU build only): a GPU climber takes
  upstream FJ's `solve` steps. Nothing calls it yet.

## v0.1.10 (2026-11-12)

### Changed

- **HiGHS v1.15.1 → v1.16.0** (#267). A default run changes with upstream:
  its presolve, B&B and `trySolution` changed, and B&B now searches with
  up to `threads` workers at the default `parallel=choose` (v1.15.1 ran one
  unless `parallel=on`). `fpr_lp` (off by default) skips every dive while
  B&B has more than one worker, so with it on, a multi-core run gets it only
  during the single-worker ramp-up; `parallel=off` restores every dive.
  FeasibilityJump is now
  upstream's own: v1.16.0 carries both #139 fixes, so the patch no longer
  makes them, and upstream's version of the negative-coefficient fix also
  drops the empty-interval skip and the equality row's `(rhs, rhs)`
  interval. No option was added, removed or changed its default.
- **`MIP_HEURISTICS_CUDA` also builds the GPU FeasibilityJump** (#210,
  #261, #262): besides HiGHS's cuPDLP backend, a GPU tree compiles the
  `mip_heuristics_gpu` device code into `highs`, its targets set by the
  new `MIP_HEURISTICS_CUDA_ARCHITECTURES` (default `native`), with `[gpu]`
  tests. Nothing calls it in this release; CPU builds are unchanged.

## v0.1.9 (2026-11-11)

### Added

All off by default, so default runs are unchanged.

- **Recombination** (#209, #227, #229, #234, #235): a presolve chain stage
  after ruin-and-repair that recombines pool solutions, enabled by
  `mip_heuristic_recombine_effort` above zero, with
  `mip_heuristic_recombine_patience` (both default 0). Its finds carry the
  solution-source letter `O`. #244 later measured it slightly worse than
  main (primal integral 1.037 [1.004, 1.071], 15 instances).
- **FJ's LP start persona** (#217): `mip_heuristic_fj_lp_persona` (default
  `false`); with `fpr_lp` on, its last worker runs FJ from the dive's LP
  solution, randomly rounded.
- **FJ's cardinality exchange** (#218): `mip_heuristic_fj_exchange` (default
  `false`), a compound move on uniform binary equality rows. #249
  measured no gain (1.008 [0.995, 1.022] with personas on too, against
  main, 7 instances).

### Removed

- **Line-segment search** (#213, #246, #247; removed in #254): the
  recombiner's line-segment arm and `fpr_lp`'s line-segment lane, together
  with the option `mip_heuristic_line_segment`. It was off by default, and
  #252 measured no significant gain. Added and removed since v0.1.8, so no
  tagged release accepts the option name.
- **Objective cut** (#208, #222-#225, #231-#233; removed in #255): the
  presolve heuristics' search under `objective <= best - max(rel*|best|, abs)`
  once the pool held a solution, in FJ, LocalMIP, FPR, Scylla's rounding and
  its PDLP LP, together with the options `mip_heuristic_objective_cut`,
  `mip_heuristic_objective_cut_rel` and `mip_heuristic_objective_cut_abs`.
  It was off by default and measured worse on every seed (primal integral
  1.091). Default runs are unchanged; HiGHS now rejects the
  three option names as unknown. Ruin-and-repair's own cutoff row is kept.
- **CDCL lane** (#236, #237; removed in #257): the CDCL SAT solver and
  row encoder for pure-binary models, run as FJ's last presolve worker's
  first attempt while no feasible point was known, together with the
  option `mip_heuristic_fj_cdcl`. It was off by default, and #212
  measured no significant gain (primal integral 0.986 [0.969, 1.003]).
  Added and removed since v0.1.8, so no tagged release accepts the option
  name.

## v0.1.8 (2026-11-11)

### Added

All off by default, so default runs are unchanged by these.

- **Early FeasibilityJump** (#205, #215): `mip_heuristic_early_fj_effort`
  (double, default 0) runs one FJ worker on the original model while
  HiGHS presolves it, and hands its best feasible point to HiGHS as the
  MIP start when presolve returns. It is not part of the chain. #216 later
  measured it 2.19x better on the primal integral [1.68, 2.86] on 3
  slow-presolve instances, as logged by its `found at` lines (#240); HiGHS
  gets the point only when presolve ends, about when main finds its
  first, and final bounds were unchanged.
- **FJ personas** (#206): `mip_heuristic_fj_personas` (default `false`)
  starts FJ's presolve workers 1 and 2 from a greedy covering start and an
  exact-k start where the model has rows they can act on. #206 measured
  about 1% better on the 11 of 25 instances where a persona fires (not
  significant, p = 0.15), and #249 1.004 [0.991, 1.018] on 7 exact-k
  instances.
- **Ruin-and-repair** (#207, #219): a presolve chain stage after Scylla,
  enabled by `mip_heuristic_ruin_effort` above zero, with
  `mip_heuristic_ruin_patience` (both default 0). It resets a few integer
  columns of the pool's best point and repairs with FJ under an objective
  cutoff. Its finds carry the new solution-source letter `N`. #244 later
  measured no gain (1.005 [0.972, 1.041], 15 instances).
- **Objective cut** (#208, #221, #222): `mip_heuristic_objective_cut`,
  `_rel` and `_abs`. Removed in v0.1.9, which says why.

### Changed

- **The solution pool refuses a twin** (#204): an offer whose integer
  columns match an entry's replaces that entry if it is better, and is
  refused otherwise, where the pool used to admit every offer while
  filling, so copies of one assignment took several slots. **This changes
  a default run.** No A/B of it was posted.
- **macOS and Apple clang build** (#214), and our targets compile with
  `-ffp-contract=off`: on arm64 the compilers fused multiply-adds by
  default and FJ's incremental activities drifted. Baseline x86-64 has no
  FMA, so a Linux run is unchanged.
