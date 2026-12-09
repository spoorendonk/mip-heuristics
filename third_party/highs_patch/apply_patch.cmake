# Patch script for HiGHS: insert heuristic call sites and options
# Called by FetchContent PATCH_COMMAND
# Idempotent: safe to run multiple times.

# ── The clean-rebuild incantation, stated once ───────────────────────────────
# Nearly every failure below needs the same remedy for the same reason: this
# script decides "already applied?" by searching for text it previously
# inserted, so a tree patched by an older version of the script cannot be
# rewritten in place.  Any change to the text this script inserts therefore
# needs PATCH_VERSION bumped and the fetched tree cleaned before it takes
# effect; this string keeps the command itself in front of whoever hit the
# error, and keeps its many copies from drifting apart.
string(CONCAT CLEAN_REBUILD
    "Rebuild from a clean HiGHS source tree: configure a fresh build directory "
    "(cmake -B <new-dir> -DCMAKE_BUILD_TYPE=Release -DMIP_HEURISTICS_REQUIRE_LINT=ON "
    "&& cmake --build <new-dir>), "
    "or rm -rf build/_deps/highs-src build/_deps/highs-subbuild build/CMakeCache.txt "
    "&& cmake -B build -DCMAKE_BUILD_TYPE=Release -DMIP_HEURISTICS_REQUIRE_LINT=ON "
    "&& cmake --build build; in a warm local-CI worktree (hooks.localCiWorktree), "
    "remove the worktree")

# Detect source layout: v1.13+ uses highs/ subdirectory
if(EXISTS "${SOURCE_DIR}/highs/mip")
    set(MIP_DIR "${SOURCE_DIR}/highs/mip")
    set(LP_DATA_DIR "${SOURCE_DIR}/highs/lp_data")
    set(IO_DIR "${SOURCE_DIR}/highs/io")
else()
    set(MIP_DIR "${SOURCE_DIR}/src/mip")
    set(LP_DATA_DIR "${SOURCE_DIR}/src/lp_data")
    set(IO_DIR "${SOURCE_DIR}/src/io")
endif()

# ── Patch HighsIO.cpp: self-identify patched binaries in the log header ──
# A patched build prints the same "Running HiGHS <version> (git hash: ...)"
# banner as an unpatched build of the same tag, so logs from the two are
# otherwise indistinguishable when no custom option is set — a mislabeled
# benchmark results directory would be undetectable.  Emit one marker line
# right after the banner, unconditionally (highsLogHeader is the single
# banner site used by both the CLI and the library API).  Keep the leading
# token "mip-heuristics patch" stable: bench scripts and humans grep for it.
file(READ "${IO_DIR}/HighsIO.cpp" IO_CONTENT)
string(FIND "${IO_CONTENT}" "mip-heuristics patch" _marker_found)
if(_marker_found EQUAL -1)
    string(REPLACE
      "  highsLogUser(log_options, HighsLogType::kInfo, \"%s\\n\",\n               HighsExternalApi::thirdPartyNoticeHeader().c_str());"
      "  highsLogUser(log_options, HighsLogType::kInfo, \"%s\\n\",\n               HighsExternalApi::thirdPartyNoticeHeader().c_str());\n\n  highsLogUser(log_options, HighsLogType::kInfo,\n               \"mip-heuristics patch active (custom MIP presolve heuristics; \"\n               \"spoorendonk/mip-heuristics)\\n\");"
      IO_CONTENT "${IO_CONTENT}")

    string(FIND "${IO_CONTENT}" "mip-heuristics patch" _marker_check)
    if(_marker_check EQUAL -1)
        message(FATAL_ERROR
            "HighsIO.cpp patch failed: the thirdPartyNoticeHeader anchor in "
            "highsLogHeader no longer matches (upstream reformat?). "
            "Update the marker patch in third_party/highs_patch/apply_patch.cmake. "
            "${CLEAN_REBUILD}")
    endif()

    file(WRITE "${IO_DIR}/HighsIO.cpp" "${IO_CONTENT}")
    message(STATUS "Applied patched-binary log marker to HighsIO.cpp")
else()
    message(STATUS "Log marker already applied to HighsIO.cpp, skipping")
endif()

# ── Patch HighsOptions.h: register custom heuristic options ──
file(READ "${LP_DATA_DIR}/HighsOptions.h" OPTIONS_CONTENT)

# Defensive check: reject a tree patched by an older version of this script.
#
# Every per-file idempotency check below keys on text this script itself
# inserted, so none of them can tell a tree patched by an *earlier* version
# from a current one: the sentinel is present in both, the block is skipped,
# and the stale layout survives into the build as a silently wrong option set.
# The version marker is the one probe: a tree carrying any marker other than
# the current one is rejected outright rather than rewritten in place.
#
# Bump PATCH_VERSION whenever any inserted text changes.  It is per-tree
# state, not a per-change counter: version 8 covered two independent
# changes to inserted text that landed together — the four per-heuristic
# effort option records plus the now-argument-less run_presolve call site
# (#110), and the suite option's registered description, which enumerated
# six values as if exhaustive (#112).  Two such changes need one bump, not
# two; what the marker has to distinguish is trees, not commits.
#
# Version 9 is #106's calibration surface: the four
# `mip_heuristic_<name>_patience` option records (registered as
# `_stall` at the time; renamed by #116), the
# `mip_heuristic_presolve_only` record, and the presolve-only early exit
# inserted into HighsMipSolver.cpp beside the run_presolve call site.
#
# Version 10 widens the four effort records' upper bound from 1.0 to
# `kEffortMax` (#113).  The bound is what a *record* carries, so it is
# inserted text and needs the bump even though nothing else moved.
#
# Version 11 replaces all eight effort and patience defaults with the
# values #113's calibration probe measured.  They are record defaults, so
# they are inserted text.  See `bench/ablation_effort/` for the derivation
# and `dev/options.md` for the rule; the short version is that effort
# is the median budget that reached a dispatch's last incumbent
# improvement, and patience is the measured wait for the next one, clamped
# to a quarter of the ceiling so a barren dispatch cannot spend the whole
# budget finding nothing.
#
# Version 14 renames the four `mip_heuristic_<name>_stall` records to
# `mip_heuristic_<name>_patience` (#116).  A record identifier is inserted
# text, and there is no alias: a tree registering the old name is rejected
# rather than upgraded, which is the whole contract above.  The name change
# is not cosmetic — the parameter is a floor on spend, not a description of
# a state the search is in — and it lands with the gate's signal moving
# from pool acceptance to incumbent improvement, which is what makes the
# measured values mean anything.
#
# Version 15 is a comment inside inserted text (#147): the
# `printSolutionSourceKey` limits line called the stripped legend the
# "vanilla-equivalent key".  Nothing executable moved and the printed key is
# unchanged — but that comment ships into the generated HiGHS tree of every
# checkout, which made it the last place in the artifact still asserting the
# claim #147 retracts everywhere else.  A bump for a comment is the contract
# working as designed: what the marker distinguishes is trees, and this tree's
# inserted text differs.
#
# Version 16 adds two const accessors to `HighsCliqueTable` — `getCliques()`
# and `getCliqueEntries()` — so the paper's Sect. 4.1 clique-cover rankings
# can read the clique table itself rather than `cliquePartition`'s output
# (#141).  The equality flag, the stored literal order within a clique, and
# every clique the partition greedy did not pick are all unreachable through
# the public API; nothing upstream is modified, only exposed.  The marker
# lives in HighsOptions.h and speaks for the tree, not for that file, so a
# tree carrying version 15 is rejected even though HighsOptions.h itself is
# unchanged — which is the contract, since its HighsCliqueTable.h would
# silently lack the accessors.
#
# Version 17 corrects two upstream FeasibilityJump defects in
# `feasibilityjump.hh` (#139).  `JumpMove::updateValue` divides both endpoints
# of a row's bound interval by the coefficient without swapping them when the
# coefficient is negative, so such a row is discarded as empty and contributes
# neither a critical value nor a slope to the jump; and the objective term in
# the move score is added with the sign that makes a move *worsening* the
# objective score positively.  The marker speaks for the tree, so a version-16
# tree is rejected even though HighsOptions.h itself is unchanged, because its
# `feasibilityjump.hh` would silently lack both.
# Version 25 retires `mip_heuristic_suite` (#167).  The five
# `mip_heuristic_<name>_effort` options are now the only selector — a value
# at or below zero skips the heuristic — so the subset choice is the
# zero-pattern of five continuous options rather than that plus a string
# HiGHS does not validate.  Three pieces of inserted text move with it: the
# option record is gone, the version marker that rode on its member
# declaration is now its own insertion, and the two call sites that compared
# the value verbatim are rewritten — upstream's standalone FeasibilityJump
# no longer runs at any configuration, and `printSolutionSourceKey` asks
# `heuristics::any_enabled` instead.
#
# Version 26 adds `mip_heuristic_skip_submip_chain` (#178): a bool record,
# default false, which `heuristics::run_presolve` reads to return before the
# chain in a RINS/RENS sub-MIP.  A record is inserted text.
#
# Version 27 adds the rebuild restart options (#200): two int records,
# `mip_heuristic_fj_restart` and `mip_heuristic_local_mip_restart` (0..2,
# default 0), and one bool, `mip_heuristic_local_mip_restart_weights`.
#
# Version 28 moves `~HighsMipWorker()` out of line (HighsMipWorker.h/.cpp),
# so that our C++23 sources build against libc++; see that block below.
#
# Version 29 adds `mip_heuristic_early_fj_effort` (#205): a double record,
# default 0, and the `heuristics::EarlyFj` call site around `runMipPresolve`
# in HighsMipSolver.cpp (Patch A0).
#
# Version 30 adds `mip_heuristic_fj_personas` (#206): a bool record,
# default false.
#
# Version 31 adds `mip_heuristic_ruin_effort` and `mip_heuristic_ruin_patience`
# (#207): double records, default 0, and `kSolutionSourceRuin` (letter `N`).
#
# Version 32 adds the objective cut options (#208): one bool record,
# `mip_heuristic_objective_cut` (default false), and two doubles,
# `mip_heuristic_objective_cut_rel` (1e-3) and `_abs` (1e-7).
# Version 33 inserts FJ's objective cut into `feasibilityjump.hh` (#222):
# `FeasibilityJumpSolver::setObjectiveCut`, `Problem::refreshConstraint` and
# the `solveInitialized` flag `init` sets.
#
# Version 34 adds `mip_heuristic_recombine_effort` and
# `mip_heuristic_recombine_patience` (#229): double records, default 0, and
# `kSolutionSourceRecombine` (letter `O`).
#
# Version 35 adds `mip_heuristic_fj_lp_persona` (#217): a bool record,
# default false.
#
# Version 36 inserts cuOpt's cardinality exchange into `feasibilityjump.hh`
# (#218) and adds `mip_heuristic_fj_exchange`: a bool record, default false.
#
# Version 37 adds `mip_heuristic_line_segment` (#250): a bool record,
# default false.
#
# Version 38 adds the option of FJ's SAT lane (#237): a bool record,
# default false.
#
# Version 39 removes `mip_heuristic_line_segment` (#254): the line-segment
# search was measured without gain (#252) and deleted.
#
# Version 40 removes the objective cut (#255), which measured worse on every
# seed: its three option records and version 33's insertions
# (`setObjectiveCut`, `refreshConstraint`, `solveInitialized`).  The
# exchange's scratch is sized to the rows present, as no row is added after
# the groups any more.
#
# Version 41 removes version 38's option record (#257): FJ's SAT lane was
# measured without gain (#212) and deleted.
#
# Version 42 is the HiGHS v1.16.0 tree (#267): upstream now carries #139's
# two FeasibilityJump fixes and the out-of-line `~HighsMipWorker`, so those
# insertions are gone, and the resume, exchange, early-FJ and fpr_lp
# insertions are re-anchored on upstream's new text.
#
# Version 43 adds FJ's read-only `effort()` accessor to the resume patch
# (#270): v1.16's `solve()` can end on "no move" between callbacks, and the
# worker charges that attempt from the solver's own `totalEffort`.
#
# Version 44 adds `mip_heuristic_fj_gpu` (#265): a bool record, default
# false.
#
# Version 45 adds `mip_heuristic_scylla_cuopt_pump` (#290): a bool record,
# default false.
#
# Version 46 removes cuPDLP-C's `cudaDeviceReset()` at the end of every
# solve (Patch D, #299).
#
# Version 47 makes FJ's callback period a settable member (#309):
# `FeasibilityJumpSolver::setCallbackEffort`, default upstream's 500000.
#
# Version 48 lets one FJ model serve many searches (#316): `resetWeights`,
# `resetSearch` and `setConstraintRhs`, a `const` `addConstraint`, and the
# built row moved rather than copied.
#
# Version 49 adds `mip_heuristic_long_lived` (#332): a bool record, default
# false, and Patch E's long-lived owner, drain and stop sites, the B&B
# loop's exit when a drain empties the node queue, and the user-solution
# callback's post-drain objective.
#
# Version 50 adds `mip_heuristic_long_lived_threads` (#356): an int record,
# default 0, and Patch E's slot start (after the presolve chain) and restart
# stop (the top of `performRestart`).
#
# Version 51 adds Patch E's slot resume in `performRestart`, after
# `runSetup` (#361), and says in the threads option's description that the
# slots pause across a restart rather than stop at the first.
#
# Version 52 rewords `mip_heuristic_fj_personas` and
# `mip_heuristic_fj_exchange` for FJ's lane table (#365): every FJ slot,
# long-lived ones included, is cuOpt's lane `slot % 16`.
#
# Version 53 inserts cuOpt's per-lane weight policy into `feasibilityjump.hh`
# (#366): `FeasibilityJumpSolver::setWeightPolicy` (smoothing, SAPS, weight
# donation, the objective-weight floor and initial weight), and
# `setConstraintWeight` / `constraintWeight` / `currentObjectiveWeight` /
# `numWeightBumps`.  With no policy set the solver is upstream's.
#
# Version 54 rewords `mip_heuristic_fj_personas` for the completion lanes
# (#369: lanes 1, 9, 11, 12, 15) and `mip_heuristic_skip_submip_chain` for
# the skip long-lived slots imply (#337, #378).
#
# Version 55 inserts cuOpt's per-lane tabu and move sampling into
# `feasibilityjump.hh` (#367): `FeasibilityJumpSolver::setMovePolicy` (tabu
# tenure, good-column sample sizes, the local-minimum row-scan cap, degree
# balance), and `currentMoveClock` / `tabuMarks` / `goodSampleSize`.  With
# no policy set the solver is upstream's.
#
# Version 56 adds lane 8's precedence start to
# `mip_heuristic_fj_personas` (#370).
#
# Version 57 adds cuOpt's infeasible kicks to the move policy (#380):
# `MovePolicy::kickInterval` / `kickVars` / `directedKick`, tracked at each
# local minimum by `trackInfeasibleProgress`; `clearTabu` becomes
# `clearMoveState`.
#
# Version 58 adds the affine equality start of lanes 2, 4 and 11 to
# `mip_heuristic_fj_personas` (#371).
#
# Version 59 adds cuOpt's infeasible checkpoint restore and randomized
# restart to the move policy (#381): `MovePolicy::restoreWindow` /
# `restoreDegrade` / `softRestart`, and `numRestores` / `numRestarts`.
#
# Version 60 adds cuOpt's feasible-stall perturbation to the move policy
# (#382): `MovePolicy::perturbInterval`, the best point kept at each new
# best (`recordBest`), and `numPerturbs`.
#
# Version 61 adds the fixed-charge network start of every lane but 0 and 8
# to `mip_heuristic_fj_personas` (#383).
#
# Version 62 adds `mip_heuristic_fj_gpu_grid` (#317): a bool record, default
# false and read by nothing yet, reserved to select the grid climber (#315).
#
# Version 63 adds cuOpt's fundamental-cycle pivot on the network start's
# tree to `feasibilityjump.hh` (#384): `FeasibilityJumpSolver::NetworkBasis`,
# `setNetworkBasis` / `clearNetworkBasis`, and `numPivots`.  With no basis
# set the solver is upstream's.
#
# Version 64 adds `FeasibilityJumpSolver::movePolicyInUse` (#385), the move
# policy a caller set, read by the tests of FJ's seed-to-restart mapping.
#
# Version 65 adds cuOpt's pair lift (#398): `MovePolicy::pairLift`,
# `tryPairLift` and `numPairLifts`.  Unset, the solver is upstream's.
#
# Version 66 adds cuOpt's compound repair (#399): `MovePolicy::compoundRepair`,
# `tryCompoundRepair` and `numCompoundRepairs`; the exchange's pair score is
# `pairScore` over `forPairRows`.  Unset, the solver is upstream's.
#
# Version 67 adds cuOpt's tight-row exchange (#400):
# `MovePolicy::tightRowExchange`, `tryTightRowExchange` and
# `numTightRowExchanges`.  Unset, the solver is upstream's.
#
# Version 68 adds cuOpt's move magnitude hold (#405):
# `MovePolicy::magnitudeLimit` and `holdMagnitude`.  At 0, the solver is
# upstream's.
#
# Version 69 adds `mip_heuristic_scylla_pdlp_per_worker` (#410): a bool
# record, default false, giving each Scylla worker a PDLP of its own on CPU
# PDLP builds.
#
# Version 70 adds `mip_heuristic_scylla_objective_cut` (#412): a bool
# record, default false, adding cuOpt's objective cut row to Scylla's
# projection LP once an incumbent exists.
#
# Version 71 adds `mip_heuristic_pool_radius` (#313): an int record, default
# 0, 0 to 2, giving the solution pool a diversity radius.
#
# Version 72 names Scylla among the slots in the text of
# `mip_heuristic_long_lived_threads` (#414); no code changes.
#
# Version 73 adds Patch F (#430): a device failure in cuPDLP-C ends the solve
# with an error.
#
# Versions 74 and 75 rewrite the descriptions of four options as finished
# text, since docs/options.md is generated from them (#442); 75 also gives
# `mip_heuristic_fpr_lp_effort`'s real cap.  No code changes.
#
# Version 76 turns `mip_heuristic_fj_personas` and `mip_heuristic_fj_exchange`
# on by default (#312), record defaults, so inserted text.
#
# Version 77 removes `mip_heuristic_fj_gpu_grid` (#423), which nothing
# read, and rewrites `mip_heuristic_fj_gpu`'s text: it races the grid
# climber, in long-lived mode only.
#
# Version 78 removes `mip_heuristic_pool_radius` (#451).
#
# Version 79 makes the record defaults of `mip_heuristic_long_lived`,
# `mip_heuristic_long_lived_threads` and `mip_heuristic_fj_gpu` depend on
# `heuristics::long_lived_gpu_default()` (#457), declared in HighsOptions.h.
#
# Version 80 is the HiGHS v1.16.1 tree (#461): the user-solution
# callback's objective is re-anchored on upstream's renamed parameter.
#
# Version 81 adds `mip_heuristic_fj_native_equal` (#462): a bool record,
# default false.
#
# Version 82 narrows that option's description to the CPU FeasibilityJump
# workers (#462): the GPU climber's model is unchanged.
#
# Version 83 turns `mip_heuristic_fj_native_equal` on by default (#464).
#
# Version 84 corrects the tight-row exchange's note on how a model row
# reaches FJ: an equality row is one `Equal` constraint by default (#464).
#
# Version 85 rewrites `mip_heuristic_fj_lp_persona`'s description: its
# size floor holds at an fpr_lp share of 1.0, not the default share (#439).
#
# Version 86 adds `mip_heuristic_long_lived_min_nnz` (#467): an int record,
# default 1000, and `HighsMipSolver::long_lived_slots_`, which
# `solveSubMip` copies into each sub-MIP.
set(PATCH_VERSION "86")
string(FIND "${OPTIONS_CONTENT}" "mip-heuristics patch version ${PATCH_VERSION}" _patch_version_found)
if(_patch_version_found EQUAL -1)
    string(FIND "${OPTIONS_CONTENT}" "mip-heuristics patch version" _patch_marker_found)
    if(NOT _patch_marker_found EQUAL -1)
        message(FATAL_ERROR
            "HighsOptions.h was patched by an older version of apply_patch.cmake "
            "(expected 'mip-heuristics patch version ${PATCH_VERSION}'). "
            "The inserted text has changed since; an in-place rewrite is not safe. "
            "${CLEAN_REBUILD}")
    endif()
endif()

# ── Stamp the patch version marker into HighsOptions.h ──
# The marker the stale-tree probe above reads.  It is its own insertion and
# not a comment riding on some option's member declaration, which is what it
# used to be: it rode on `mip_heuristic_suite`, and #167 retiring that option
# would have taken the marker with it — the one probe that can reject a
# stale tree, removed by an edit that is exactly the kind of edit it exists
# to catch.  Standing alone, no option retirement can move it again.
#
# It anchors on *upstream's* `mip_heuristic_run_shifting` for the reason
# every insertion in this file does: anchoring on our own inserted text is
# what made the previous option blocks a chain, where deleting one silently
# dropped the next from the build.  The option loop further down inserts its
# members against the same anchor, so the marker and the ten options end up
# adjacent in whichever order the two blocks run; nothing depends on that
# order.
string(FIND "${OPTIONS_CONTENT}" "mip-heuristics patch version" _marker_found)
if(_marker_found EQUAL -1)
    string(REPLACE
      "bool mip_heuristic_run_shifting;\n"
      "bool mip_heuristic_run_shifting;\n  // mip-heuristics patch version ${PATCH_VERSION}\n"
      OPTIONS_CONTENT "${OPTIONS_CONTENT}")

    # The insertion must land exactly once.  A miss is silent and expensive:
    # the tree builds, and every later configure reads a markerless
    # HighsOptions.h as an unpatched one, so the stale-tree probe never
    # fires again for this checkout.
    string(REGEX MATCHALL "mip-heuristics patch version" _marker_hits "${OPTIONS_CONTENT}")
    list(LENGTH _marker_hits _marker_count)
    if(NOT _marker_count EQUAL 1)
        message(FATAL_ERROR
            "HighsOptions.h post-patch sanity check failed for the patch "
            "version marker (hits=${_marker_count}). "
            "Upstream HiGHS likely reformatted HighsOptions.h so the "
            "mip_heuristic_run_shifting anchor no longer matches. "
            "${CLEAN_REBUILD}")
    endif()
    file(WRITE "${LP_DATA_DIR}/HighsOptions.h" "${OPTIONS_CONTENT}")
    message(STATUS "Applied mip-heuristics patch version ${PATCH_VERSION} marker to HighsOptions.h")
else()
    message(STATUS "Patch version marker already applied to HighsOptions.h, skipping")
endif()

# ── Assert mip_heuristic_effort keeps the vanilla default 0.05 ──
# The patch leaves upstream's own B&B heuristic knob exactly as it is, so a
# patched binary at default options matches vanilla's heuristic budget.  This
# is a sanity check, not an edit: a FATAL_ERROR fires if upstream ever changes
# the default or reformats the OptionRecordDouble line, because we would
# otherwise silently ship against a different budget than the docs claim.
file(READ "${LP_DATA_DIR}/HighsOptions.h" OPTIONS_CONTENT)
string(FIND "${OPTIONS_CONTENT}" "&mip_heuristic_effort, 0.0, 0.05, 1.0" _effort_default_found)
if(_effort_default_found EQUAL -1)
    message(FATAL_ERROR
        "HighsOptions.h sanity check failed: '&mip_heuristic_effort, 0.0, "
        "0.05, 1.0' not found. Upstream HiGHS changed the default or "
        "reformatted the option-record block. "
        "${CLEAN_REBUILD}")
endif()

# ── Add the per-heuristic calibration options ──
# One effort-budget multiplier per presolve heuristic (#110), replacing the
# single shared mip_heuristic_presolve_effort and the kWeight* constants
# that split it, plus — since #164 — one for the dive-time fpr_lp, which is
# **not** in the same unit: see its own paragraph below.  `src/mode_dispatch.cpp` reads each one and sizes that
# heuristic's dispatch with `heuristic_effort_budget(nnz, value)`:
# `nnz << 12` effort units at the anchor 0.05, linear in the value.  No
# shared envelope means raising one heuristic's budget no longer lowers
# the others', which is what makes a per-heuristic calibration possible.
#
# ── Where the four effort and four patience defaults come from ──
#
# **They are selected, from a search, and validated out of sample.**  Source:
# #107's joint irace search over mix, effort and patience, and its held-out
# confirmation at the 600 s campaign limit.  Artifacts in
# `bench/ablation_search/`.  The vector is `B'-mix-cheapest`, irace id 337 at
# cost weight 1/600.
#
# THE NUMBERS:
#
#   heuristic   effort   patience   gate
#   fj          0.3317   0.0        off
#   fpr         3.1610   0.3372     0.107 x effort -- below the clamp, so live
#   local_mip   3.2865   3.1943     0.972 x effort -- above the clamp (see below)
#   scylla      0.0      0.0        disabled
#
# WHY THIS VECTOR.  The pre-registered selection rule (section 4 of
# `bench/irace/PREREGISTRATION.md`) says that among statistically
# indistinguishable configurations the **simpler** one is chosen -- fewer
# heuristics enabled, then lower total effort.  Confirmation eliminated the
# one-heuristic survivors (`fj` alone was separated and ~30% worse on every
# analysis set), leaving eleven three-heuristic survivors, of which this is
# the cheapest at total effort 6.78.
#
# It is not only the rule's pick: on the 48 held-out instances it is
# **12.6% better than the previous default vector on primal-integral SGM,
# 95% CI [0.782, 0.977]** -- the first arm shown *separated* from it at the
# campaign metric, where the previously-shipped four-heuristic vector was
# only ever indistinguishable from its rivals.  The held-out ordering is
# monotone in total effort: 6.78 -> 17.12, 10.78 -> 18.48, 29.85 -> 19.58.
#
# WHY SCYLLA SHIPS AT 0.  Not because the search dropped it -- though it did,
# from all 14 survivors at every cost weight -- but because reading the
# solution-source characters in the logs shows it produced **zero accepted
# incumbents in ~380 runs**: 49 + 48 + 49 runs across #107's own trees and
# 233 in #108's full-mipfeas run.  It is neither disabled nor skipped in those
# runs; a traced solve emits `[Heur] name=scylla phase=presolve` every time,
# and on `50v-10` reports `found=0` after spending 220.7 ms of a 342 ms
# chain.  The criterion is **incumbent improvements**, which is this
# project's own definition of productive since #116, not pool acceptances.
# Effort 0 is the tested spelling of "off" and is equivalent to omitting the
# token from the suite (`tests/test_fpr_lp.cpp` pins the analogous property
# for fpr_lp; `effort-zero` cases cover the chain).
#
# PATIENCE HERE IS SEARCHED, NOT DERIVED, and the four values are therefore
# **not** each a quarter of their effort -- which is what the previous
# vector's were, because #113 measured every p95 wait above the ceiling and
# the clamp bound all four.  These came from the search's own domain, so:
# FJ's gate is **off** (0 means no gate at all, and 13 of 19 survivors across
# both searches wanted that for FJ); FPR's is live and well below its clamp,
# matching the one concentrated signal the searches gave -- FPR never wanted
# its gate off, 0 of 16; LocalMIP's sampled *above* its clamp, so
# `patience_threshold` reduces it to `effort / 4` = 0.8216 and it is
# behaviourally the loosest live gate rather than the value written here.
# That last case is a known degeneracy of the searched domain, recorded in
# `bench/ablation_search/README.md`: a sampled patience at or above its own
# clamp is indistinguishable from every other such value, and 15 of 56
# survivor-parameters landed there.  It is not a defect in this vector, but
# it does mean the LocalMIP patience carries less information than the digits
# suggest.
#
# THE UNITS ARE NOT COMPARABLE ACROSS HEURISTICS.  Both options are a
# multiple of `nnz << 10` -- vanilla HiGHS's own hardcoded single-thread FJ
# limit -- so `effort = 1.0` is one vanilla FJ budget and `patience < effort`
# is legible without arithmetic (#116).  But what each heuristic's effort
# *counter* counts differs: FJ step units, FPR and LocalMIP coefficient
# accesses, Scylla PDLP iterations x nnz.  Scope differs too: FJ's pair sizes
# **one worker's** allowance, the other three size a whole dispatch which
# `make_budget` then divides by N.
#
# VALID AT 16 WORKERS.  Because of that scope split, changing the worker
# count *reallocates* budget between heuristics rather than rescaling it.
# The search and its confirmation both ran at 16.
#
# HISTORY, kept because the previous rationale is referenced elsewhere.  The
# vector shipped before this one was **measured per heuristic** rather than
# searched jointly: fj 0.5665 / 0.1416, fpr 12.2559 / 3.0640, local_mip
# 13.9607 / 3.4902, scylla 3.0680 / 0.7670, from #113's presolve calibration
# probe (re-run 2026-09-05/06, artifacts in `bench/ablation_effort/`).  Each
# effort was the median *yield knee* -- the charged effort at a dispatch's
# last incumbent improvement -- over the dispatches that finished improving,
# taken with each heuristic running **alone** at an unbindable budget and no
# patience gate so the wall clock was the single stopping rule.  Each
# patience was `min(p95 inter-improvement gap, effort / 4)`, with the clamp
# binding on all four.  That derivation is still the best available account
# of what one heuristic alone can use, and `bench/ablation_effort/` remains
# the reference for it.  What it could not see is the chain: measuring each
# heuristic alone gave Scylla a budget it never converts into an incumbent
# when the other three run first, which is exactly the finding above.  Before
# #113 the four were *inherited* from what the retired shared envelope handed
# each heuristic at the #110 split -- fj 0.0125, and fpr / local_mip / scylla
# at `0.30 * w/sum(w)` for the retired weights 2.99 / 6.16 / 1.00.
#
# ── mip_heuristic_fpr_lp_effort: a share, and why its default is 0 ──
#
# The ninth option is **not** in the unit of the eight above and is not a
# multiple of `nnz << 10`.  `fpr_lp` runs during the B&B dive and draws from
# upstream's own RENS/RINS LP-iteration envelope, charging back what it
# spends, so its budget is zero-sum against those two heuristics rather than
# an independent allowance.  What a calibration should range over there is
# therefore a **share of the envelope**, which is what this option is:
# `fpr_lp::dive_budget` sizes a call at
# `share x min(headroom_units, cap_units)`, where the cap is the unchanged
# `vanilla_effort_budget(nnz, mip_heuristic_effort)`.
#
# The share multiplies the **whole `min`**, not the headroom term inside it.
# #164's body writes `min(headroom x share, cap)` and that spelling shipped
# first; it leaves the per-call cap binding however large the share is, so
# the option could not express a budget that never binds — which is the one
# thing it was added to make possible.  Scaling the `min` is identical at
# `share == 1.0` (`min(h, c)` either way, so the shipped binary does not
# move — checked instance by instance against the previous build), grows
# without bound above it, and below it throttles both terms proportionally,
# which is a truer reading of "share" than throttling one of them.
# Overdrawing the envelope at a large share is self-correcting rather than a
# leak: the charge-back depletes the same counters the headroom is computed
# from, so the next call sees no headroom and skips.
#
# **The default is 0, i.e. `fpr_lp` ships off, and it is measured** — #165,
# Ablation C, derived in `bench/ablation_fprlp/`.  #164 landed at `1.0`,
# which was only ever "whatever the call happened to take before the option
# existed": a status quo, since #113's probe is presolve-only and `fpr_lp`
# is a dive-time heuristic, so it calibrated the other four and never
# touched this one.
#
# What the measurement found, in two stages.  Given every advantage —
# running alone, RENS/RINS disabled so it owns the envelope, and a per-call
# budget that cannot bind — `fpr_lp` reaches dive nodes on 79% of a
# 49-instance set and produces accepted incumbents on 20% of it.  So it is
# capable.  In the shipped chain at `share = 1.0`, paired against the same
# configuration without it, it costs **27%** of the primal integral on the
# 57% of instances where it engages and finds nothing, pays nothing back on
# the instances where it does find something, and is exactly neutral (ratio
# 1.007, CI [0.99, 1.02]) where the dive never reaches — which is the null
# control that says the other numbers are an effect rather than run-to-run
# noise.
#
# The mechanism is that it is **dominated by RENS/RINS inside the shared
# envelope**, not that it is a bad heuristic: it finds solutions when
# nothing competes for the LP iterations and none when they do, while
# spending wall clock either way.  That is also why no share fixes it —
# raising the share feeds a heuristic that already fires and mostly finds
# nothing, lowering it shrinks cost and yield together — so Ablation C
# records a decision not to sweep rather than a deferral.  The lever the
# data points at is a *gate* (do not dispatch where it will not yield),
# which is a code change and is not in this option.
#
# Turning it on is still one option and needs no rebuild.  A pleasant
# consequence: #107's search leaves `fpr_lp` off, and so do the shipped
# binary and #108's headline arm, so all three agree instead of the search
# optimising a configuration that differs from what ships by a whole
# heuristic.
#
# For the record, `1.0` is the value that reproduces what this call took before the option
# existed — the whole slice — so a default-options binary is unmoved by
# #164, which is the constraint that issue's comment puts above everything
# else.  It is the starting point of an `fpr_lp` calibration, not the result
# of one; #113's probe measured the four presolve heuristics and never
# touched the dive-time one.
#
# `0` disables `fpr_lp`, the same way `0` disables each of the four presolve
# heuristics, and it disables it *above* every read and write of
# `heuristic_lp_iterations` / `total_lp_iterations` — the counters
# `moreHeuristicsAllowed()` reads to decide whether RENS and RINS run.  A
# disable that charged even one iteration back would silently move those two
# heuristics, which would make an `fpr_lp` ablation measure something else.
#
# The `1e6` ceiling is shared with the other eight and is there for the same
# reason: above `1.0` this share grows the per-call budget without bound, so
# a calibration arm can hand `fpr_lp` a budget that cannot bind and leave
# the wall clock as the single stopping rule.

# All three insertions of every option anchor on *upstream's*
# mip_heuristic_run_shifting text, like the suite block above.  Anchoring
# on our own inserted text is what made the older option blocks a chain,
# where deleting one silently dropped the next from the build.
#
# Ordering invariant, and the reason this is one loop rather than four
# hand-written blocks: every insertion lands directly after the same
# anchor, so the resulting declaration order is the *reverse* of the
# application order.  That is harmless only while the member list and the
# constructor initializer list come out in the same relative sequence —
# otherwise GCC's -Wreorder fires on HighsOptions' constructor, which is a
# warning about our patch in a file nobody reads.  One loop applying the
# member and ctor insertions together, in one iteration order, makes that
# true by construction: both lists come out in the reverse of the list
# below, with the suite option last (its block ran first).  Add an option
# by appending to the list below — of any kind; the loop dispatches on
# the entry's `kind` field — never by writing a separate block with an
# ordering of its own.  A second loop would keep the invariant only by
# accident.
#
# Record registrations are appended after the same anchor too, so they
# come out in that same reversed order; nothing depends on it, but each
# one still needs its own sanity check.  A missed *record* insertion is
# the silent failure: the header still compiles, the option keeps its
# constructor default, and every setOptionValue for it fails with no
# diagnostic anywhere.
#
# ── The patience options, and the presolve-only switch (#106) ──
#
# The four `mip_heuristic_<name>_patience` options were `constexpr` values
# in each heuristic's own header until #106, and were spelled `_stall`
# until #116.  They are the parameter that actually limits a presolve
# dispatch — a 64x sweep of the LocalMIP effort option moved median
# presolve wall time by under 4%, because the patience gate, not the
# budget, is what stops the search — and a constant cannot be swept
# without a rebuild per point, so the calibration could not reach it at
# all.
#
# Each is a multiple of `nnz << 10`, the same unit as the effort option
# beside it (#116), so the pair reads as a floor and a ceiling on one
# axis and `patience < effort` needs no arithmetic.  They are **not
# comparable across heuristics**: FJ counts step units, FPR and LocalMIP
# coefficient accesses, Scylla PDLP iterations x nnz.  Scope follows each
# heuristic's effort option — FJ's is per worker, the other three size a
# whole dispatch (see `kChain` in src/mode_dispatch.cpp).  The defaults
# are #113's measured p95 wait for the next incumbent improvement, clamped
# to a quarter of the ceiling, which is where all four of them land.
#
# **0 means no patience gate at all**, not "give up immediately" — see
# `patience_threshold` in src/heuristic_common.h.  That is why the zero
# end of the range is load-bearing: a search of the patience axis needs a
# point where the gate provably never fires.
#
# `mip_heuristic_presolve_only` exits the solve after the presolve
# heuristic chain, before the root LP, keeping whatever incumbent the
# chain produced.  It is what makes a presolve-heuristic measurement
# possible at all: in a full solve a heuristic runs for ~2 s of a 60 s
# limit and B&B owns the rest, so the campaign's primal-integral metric
# dilutes the thing being tuned into seed noise.  The two alternatives
# that look like they should work do not — `mip_max_nodes = 0` is checked
# inside the B&B loop, so the root LP and the dive heuristics all run
# first, and `mip_root_presolve_only` controls where presolve is applied,
# not termination.  The early exit itself is inserted into
# HighsMipSolver.cpp further down.

# The upper bound of an effort option.  1.0 was the natural ceiling while
# the option only ever expressed a fraction of a fixed envelope, and it is
# still the top of the range anything ships or tunes at.  #113's
# calibration probe needs one configuration the bound cannot express: a
# budget so large that it never binds, so the only thing that stops a
# heuristic is the wall clock and the trace measures the heuristic rather
# than the setting being derived from it.
#
# `1e6` is a million times the base, i.e. `1.0e9` effort units per matrix
# nonzero — beyond anything a per-run cap has been observed to reach, and
# far enough below where `nnz << 10` times it would trouble a `size_t` on
# the largest MIPLIB model.  It was `1e4` while the options multiplied
# `nnz << 12` anchored at 0.05; #116 moved them onto `nnz << 10`, which cut
# the largest expressible budget by exactly 80x, and the #113 probe tree
# shows that is not enough headroom — re-read with the new unit, 84 of its
# 857 dispatches would have been budget-bound, one of them charging 50x.
# The bound has to be raised with the unit or the probe silently starts
# measuring its own budget again.
set(kEffortMax "1e6")

# No `;` and no `:` in a list entry: set() builds a cmake list and would
# split on the first, and the field split below uses the second.
# Fields are <identifier>:<kind>:<record default>:<record bound>:<record
# description>, where <kind> is one of double / int / bool.  <record
# bound> is the record's upper bound, or `-` for a kind that has none
# (bool); it sits *before* the description because the description is the
# one field allowed to contain anything, so it has to be last.  A default
# spelled <cpu>/<gpu> is <gpu> where `heuristics::long_lived_gpu_default()`
# holds (a MIP_HEURISTICS_CUDA build that finds a device) and <cpu>
# elsewhere (#457): the record's default itself, so a value the caller sets
# replaces it as any other's does.
set(_patch_options
    "mip_heuristic_fj_effort:double:0.3317:${kEffortMax}:Per-worker effort budget multiplier for the FeasibilityJump presolve heuristic"
    "mip_heuristic_fpr_effort:double:3.161:${kEffortMax}:Effort budget multiplier for the FPR presolve heuristic"
    "mip_heuristic_local_mip_effort:double:3.2865:${kEffortMax}:Effort budget multiplier for the LocalMIP presolve heuristic"
    "mip_heuristic_scylla_effort:double:0.0:${kEffortMax}:Effort budget multiplier for the Scylla presolve heuristic. The default 0 disables it, since on the 233-instance benchmark it produced no accepted incumbent while dispatching on every solve. Raising it runs Scylla with no rebuild"
    "mip_heuristic_ruin_effort:double:0.0:${kEffortMax}:Effort budget multiplier for the ruin-and-repair LNS presolve heuristic, after Scylla in the chain, which ruins the pool's best point and repairs it with FeasibilityJump under an objective cutoff. The default 0 disables it"
    "mip_heuristic_recombine_effort:double:0.0:${kEffortMax}:Effort budget multiplier for the recombination presolve heuristic, last in the chain, which recombines pairs of pool points and runs FeasibilityJump from the offspring. The default 0 disables it"
    "mip_heuristic_fpr_lp_effort:double:0.0:${kEffortMax}:Effort budget multiplier for the dive-time fpr_lp heuristic, as a share of the lesser of the remaining RENS/RINS LP-iteration headroom and 80 x mip_heuristic_effort x nnz<<10 (nnz<<12 at HiGHS's default 0.05). The default 0 disables fpr_lp, since RENS/RINS dominate it inside the shared envelope and it costs primal integral where it engages without finding a solution. 1.0 takes the whole slice and larger values take more"
    "mip_heuristic_fj_patience:double:0.0:${kEffortMax}:Per-worker patience for the FeasibilityJump presolve heuristic: improvement-free effort tolerated before it gives up, as a multiple of nnz<<10, the same unit as this heuristic's effort option, clamped to a quarter of it (0 disables the gate)"
    "mip_heuristic_fpr_patience:double:0.3372:${kEffortMax}:Patience for the FPR presolve heuristic: improvement-free effort tolerated before it gives up, as a multiple of nnz<<10, the same unit as this heuristic's effort option, clamped to a quarter of it (0 disables the gate)"
    "mip_heuristic_local_mip_patience:double:3.1943:${kEffortMax}:Patience for the LocalMIP presolve heuristic: improvement-free effort tolerated before it gives up, as a multiple of nnz<<10, the same unit as this heuristic's effort option, clamped to a quarter of it (0 disables the gate)"
    "mip_heuristic_scylla_patience:double:0.0:${kEffortMax}:Patience for the Scylla presolve heuristic: improvement-free effort tolerated before it gives up, as a multiple of nnz<<10, the same unit as this heuristic's effort option, clamped to a quarter of it (0 disables the gate)"
    "mip_heuristic_ruin_patience:double:0.0:${kEffortMax}:Patience for the ruin-and-repair LNS presolve heuristic: improvement-free effort tolerated before it gives up, as a multiple of nnz<<10, the same unit as this heuristic's effort option, clamped to a quarter of it (0 disables the gate)"
    "mip_heuristic_recombine_patience:double:0.0:${kEffortMax}:Patience for the recombination presolve heuristic: improvement-free effort tolerated before it gives up, as a multiple of nnz<<10, the same unit as this heuristic's effort option, clamped to a quarter of it (0 disables the gate)"
    "mip_heuristic_presolve_only:bool:false:-:Exit the solve after the presolve heuristic chain, before the root LP, keeping the incumbent it found"
    "mip_heuristic_skip_submip_chain:bool:false:-:Run no presolve heuristic in a RINS/RENS sub-MIP, which inherits every other option from its parent. The default false runs the chain there as in the top-level solve, except while the top-level solve runs long-lived slots (mip_heuristic_long_lived_threads), when a sub-MIP skips it too"
    "mip_heuristic_fj_restart:int:0:2:Point a rebuilt FeasibilityJump presolve worker restarts from. 0 the default (the pool's best). 1 best (the same for FJ). 2 hybrid (Local-MIP v2's hybrid restart, each column the best's value or a random one within its bounds, 50/50)"
    "mip_heuristic_local_mip_restart:int:0:2:Point a rebuilt LocalMIP presolve worker restarts from. 0 the default (a pool draw, perturbed). 1 best (the pool's best, unperturbed). 2 hybrid (Local-MIP v2's hybrid restart, each column the best's value or a random one within its bounds, 50/50)"
    "mip_heuristic_local_mip_restart_weights:bool:false:-:Start a rebuilt LocalMIP presolve worker's weights, with probability one half, at draws from {1, 2} instead of 1 (CP-SAT's restart weight draw)"
    "mip_heuristic_fj_personas:bool:true:-:Run FeasibilityJump's slots, long-lived ones included, as cuOpt's lane table, slot s being lane s mod 16. A slot's first worker starts as its lane does, by cuOpt's seeding rule (with a point, lane 0 and odd lanes keep it and the other even lanes drop it) and from the lane's structural start where the model supports it (greedy covering on lanes 3 and 10, exact-k then covering then the precedence start on lane 8, the affine equality start on lanes 2 and 4, and on lanes 1, 9, 11, 12 and 15 the structural completion, with covering around it and the affine equality start after them on lane 11, ambiguous-lock bounds and covering before it on lane 12 and the ordinal midpoint after it on lane 15), and on every lane but 0 and 8, on a fixed-charge flow network, cuOpt's network start after those and before the affine start"
    "mip_heuristic_fj_lp_persona:bool:false:-:Give the last worker of the dive-time fpr_lp heuristic, when it has two or more, to FeasibilityJump started from the dive's LP solution rounded at random (cuOpt's LP start persona) instead of an LP-FPR arm, when its budget holds FJ's callback period (about 488 nonzeros per worker, a little more after the LP's setup, at a share of 1.0, HiGHS's default mip_heuristic_effort and the envelope's headroom to spare). Needs mip_heuristic_fpr_lp_effort above 0"
    "mip_heuristic_fj_exchange:bool:true:-:Give the FeasibilityJump workers on cuOpt's exchange lanes (slots 1, 7, 11 and 15 mod 16, long-lived ones included) cuOpt's cardinality exchange, a compound move that sets one member of a uniform binary equality row from 1 to 0 and another from 0 to 1 so the row's count is kept"
    "mip_heuristic_fj_native_equal:bool:true:-:Hand FeasibilityJump each equality row as one equality constraint, with one weight, instead of a >= and a <= constraint over the same entries, in every CPU FeasibilityJump worker. Ranged rows keep the two, and the GPU FeasibilityJump worker's model is unchanged"
    "mip_heuristic_scylla_cuopt_pump:bool:false:-:Run the Scylla presolve heuristic's pump as cuOpt's: an L1 distance projection blended with the objective, its weight reset on each improvement, a PDLP tolerance set by how integral the last LP point is, a warm start from the rounding, and fix-and-propagate with repair on every chain. Needs mip_heuristic_scylla_effort above 0"
    "mip_heuristic_scylla_pdlp_per_worker:bool:false:-:Give each Scylla presolve worker a PDLP of its own, so no worker waits for another's LP solve or rounds a peer's last LP point, at one copy of the LP per worker. A build with the GPU PDLP ignores it and keeps one shared instance. Needs mip_heuristic_scylla_effort above 0"
    "mip_heuristic_scylla_objective_cut:bool:false:-:Keep the Scylla presolve heuristic's pump going after the first incumbent, as cuOpt does: its projection LP takes the row objective <= best - max(0.1% of |best|, 1e-7), moved down as the incumbent improves, and a pump whose LP is infeasible under the cut stops. Needs mip_heuristic_scylla_effort above 0"
    "mip_heuristic_fj_gpu:bool:false/true:-:Race a GPU FeasibilityJump worker beside the whole solve in long-lived mode. Needs a MIP_HEURISTICS_CUDA build, mip_heuristic_long_lived on and mip_heuristic_presolve_only off. Any other run with it on runs FeasibilityJump on the CPU only, and warns unless true is the default. The default is true in a MIP_HEURISTICS_CUDA build where CUDA finds a device when the options are created, and false elsewhere"
    "mip_heuristic_early_fj_effort:double:0.0:${kEffortMax}:Effort budget multiplier for FeasibilityJump on the original model while presolve runs, per worker (one on a thread of its own, and with mip_heuristic_fj_personas, FeasibilityJump in the chain and at least 7 threads a second on lane 6), as a multiple of the original model's nnz<<10. It stops when presolve returns, and its best solution becomes the MIP start, kept in original space as the answer unless the solve finds better. The default 0 disables it"
    "mip_heuristic_long_lived:bool:false/true:-:Keep an owner for heuristics that run on threads of their own beside branch and bound for the main MIP's whole solve, whose solutions the solving thread installs at HiGHS's external-solution poll points and once more at the end. mip_heuristic_long_lived_threads sets how many such threads run. The default is true in a MIP_HEURISTICS_CUDA build where CUDA finds a device when the options are created, with mip_heuristic_fj_gpu's race beside it, and false elsewhere, which allocates nothing and starts no thread"
    "mip_heuristic_long_lived_threads:int:0/2:kHighsIInf:Number of long-lived heuristic threads beside branch and bound, dealt round-robin to FeasibilityJump, LocalMIP, Scylla (not beside the whole-solve GPU race in a MIP_HEURISTICS_CUDA build), ruin-and-repair and recombine, those whose effort option is above zero, from the end of the presolve heuristics to the end of the solve, paused across each restart. Needs mip_heuristic_long_lived. The default is 2 in a MIP_HEURISTICS_CUDA build where CUDA finds a device when the options are created, and 0 elsewhere, which starts none"
    "mip_heuristic_long_lived_min_nnz:int:1000:kHighsIInf:Start no mip_heuristic_long_lived_threads thread on a presolved model with fewer nonzeros than this, tested again over each restart's model. On such a model branch and bound usually ends before a thread repays its start, and a thread that runs on competes with branch and bound for the cores. 0 starts them on any model. The race of mip_heuristic_fj_gpu does not read it")

# The upstream record block all four record insertions anchor on, spelled
# once: four copies of a four-line exact-match string is four chances for
# one of them to drift.
string(CONCAT _shifting_record
    "record_bool = new OptionRecordBool(\"mip_heuristic_run_shifting\",\n"
    "                                       \"Use the Shifting heuristic\", advanced,\n"
    "                                       &mip_heuristic_run_shifting, false);\n"
    "    records.push_back(record_bool);")

file(READ "${LP_DATA_DIR}/HighsOptions.h" OPTIONS_CONTENT)
set(_opt_applied FALSE)

# The function a <cpu>/<gpu> default reads (#457), defined in
# src/mode_dispatch.cpp, which `highs` carries in every build.  C++11, as
# this header is HiGHS's own and installed.
set(_gpu_default_decl
    "// mip-heuristics (#457): whether the long-lived GPU defaults apply, decided\n// once per process (src/mode_dispatch.cpp).\nnamespace heuristics {\nbool long_lived_gpu_default();\n}\n")
string(FIND "${OPTIONS_CONTENT}" "bool long_lived_gpu_default();" _gpu_default_found)
if(_gpu_default_found EQUAL -1)
    set(_option_status_enum "enum class OptionStatus { kOk = 0, kUnknownOption, kIllegalValue };\n")
    string(REPLACE "${_option_status_enum}" "${_option_status_enum}\n${_gpu_default_decl}"
      OPTIONS_CONTENT "${OPTIONS_CONTENT}")
    string(FIND "${OPTIONS_CONTENT}" "bool long_lived_gpu_default();" _gpu_default_found)
    if(_gpu_default_found EQUAL -1)
        message(FATAL_ERROR
            "HighsOptions.h post-patch sanity check failed for the "
            "long_lived_gpu_default declaration. Upstream HiGHS likely "
            "reformatted the OptionStatus enum it anchors on. ${CLEAN_REBUILD}")
    endif()
    set(_opt_applied TRUE)
    message(STATUS "Applied long_lived_gpu_default declaration to HighsOptions.h")
endif()

foreach(_entry IN LISTS _patch_options)
    string(REGEX REPLACE "^([^:]+):.*$" "\\1" _opt_ident "${_entry}")
    string(REGEX REPLACE "^[^:]+:([^:]+):.*$" "\\1" _opt_kind "${_entry}")
    string(REGEX REPLACE "^[^:]+:[^:]+:([^:]+):.*$" "\\1" _opt_default "${_entry}")
    string(REGEX REPLACE "^[^:]+:[^:]+:[^:]+:([^:]+):.*$" "\\1" _opt_bound "${_entry}")
    string(REGEX REPLACE "^[^:]+:[^:]+:[^:]+:[^:]+:(.*)$" "\\1" _opt_desc "${_entry}")
    if(_opt_default MATCHES "^([^/]+)/([^/]+)$")
        set(_opt_default "heuristics::long_lived_gpu_default() ? ${CMAKE_MATCH_2} : ${CMAKE_MATCH_1}")
    endif()

    # Everything the kind decides, in one place.  `_opt_ctor_value` is
    # deliberately *not* the record default: OptionRecord* writes the record
    # default over the member at registration, so the constructor initializer
    # only decides what a *missed* record insertion would leave behind — a
    # stable zero rather than an uninitialised read.  `_opt_ctor_regex` is
    # that same value escaped for the sanity check below.
    #
    # The lower bound is a property of the kind — every one of these is
    # non-negative, and `0` means the same thing for all of them (an inert
    # heuristic, a disabled gate).  The *upper* bound is the entry's own,
    # because it stopped being uniform when #113 needed an effort budget
    # that cannot bind; a bool carries `-` and uses neither.
    if(_opt_kind STREQUAL "double")
        set(_opt_cxx_type "double")
        set(_opt_ctor_value "0.0")
        set(_opt_ctor_regex "\\(0\\.0\\)")
        set(_opt_record_var "record_double")
        set(_opt_record_ctor "OptionRecordDouble")
        set(_opt_record_args "0.0, ${_opt_default}, ${_opt_bound}")
    elseif(_opt_kind STREQUAL "int")
        set(_opt_cxx_type "HighsInt")
        set(_opt_ctor_value "0")
        set(_opt_ctor_regex "\\(0\\)")
        set(_opt_record_var "record_int")
        set(_opt_record_ctor "OptionRecordInt")
        set(_opt_record_args "0, ${_opt_default}, ${_opt_bound}")
    elseif(_opt_kind STREQUAL "bool")
        set(_opt_cxx_type "bool")
        set(_opt_ctor_value "false")
        set(_opt_ctor_regex "\\(false\\)")
        set(_opt_record_var "record_bool")
        set(_opt_record_ctor "OptionRecordBool")
        set(_opt_record_args "${_opt_default}")
    else()
        message(FATAL_ERROR
            "apply_patch.cmake: unknown option kind '${_opt_kind}' for "
            "${_opt_ident}. Add it to the kind dispatch in this file; the "
            "entry format is "
            "<identifier>:<kind>:<default>:<bound>:<description>.")
    endif()

    # A missing field does not fail the regexes above — it leaves the
    # variable holding the whole entry — so an entry written in the old
    # four-field format would reach the record as a bound spelled like a
    # description, and the first sign of it would be a HiGHS compile error
    # a full clean rebuild away.
    if(NOT _opt_kind STREQUAL "bool" AND NOT _opt_bound MATCHES "^[A-Za-z0-9_.+-]+$")
        message(FATAL_ERROR
            "apply_patch.cmake: option '${_opt_ident}' has no usable upper "
            "bound (got '${_opt_bound}'). The entry format is "
            "<identifier>:<kind>:<default>:<bound>:<description>.")
    endif()

    # The member declaration, `;` included: a bare name would also find an
    # option whose name it prefixes (`mip_heuristic_local_mip_restart` in
    # `mip_heuristic_local_mip_restart_weights`).
    string(FIND "${OPTIONS_CONTENT}" " ${_opt_ident};" _opt_found)
    if(NOT _opt_found EQUAL -1)
        message(STATUS "${_opt_ident} option already applied, skipping")
        continue()
    endif()

    # Member variable: insert after mip_heuristic_run_shifting
    string(REPLACE
      "bool mip_heuristic_run_shifting;\n"
      "bool mip_heuristic_run_shifting;\n  ${_opt_cxx_type} ${_opt_ident};\n"
      OPTIONS_CONTENT "${OPTIONS_CONTENT}")

    # Constructor initializer: insert after mip_heuristic_run_shifting(false),
    string(REPLACE
      "mip_heuristic_run_shifting(false),\n"
      "mip_heuristic_run_shifting(false),\n        ${_opt_ident}(${_opt_ctor_value}),\n"
      OPTIONS_CONTENT "${OPTIONS_CONTENT}")

    # Record registration: insert after the mip_heuristic_run_shifting record
    string(CONCAT _opt_record
      "${_shifting_record}\n"
      "\n"
      "    ${_opt_record_var} = new ${_opt_record_ctor}(\n"
      "        \"${_opt_ident}\",\n"
      "        \"${_opt_desc}\", advanced,\n"
      "        &${_opt_ident}, ${_opt_record_args});\n"
      "    records.push_back(${_opt_record_var});")
    string(REPLACE "${_shifting_record}" "${_opt_record}" OPTIONS_CONTENT "${OPTIONS_CONTENT}")

    # Sanity checks: all three insertions must land, per option.
    #
    # Count the member declaration with its trailing semicolon, so an option
    # whose name another one extends (`mip_heuristic_long_lived` in
    # `mip_heuristic_long_lived_threads`) is not counted twice, whatever the
    # list's order.  By length, not REGEX MATCHALL: cmake splits a match containing
    # `;` into list elements.  The type prefix keeps the ctor init and the
    # record out.
    set(_opt_member "${_opt_cxx_type} ${_opt_ident};")
    string(REPLACE "${_opt_member}" "" _opt_member_rest "${OPTIONS_CONTENT}")
    string(LENGTH "${OPTIONS_CONTENT}" _opt_content_len)
    string(LENGTH "${_opt_member_rest}" _opt_member_rest_len)
    string(LENGTH "${_opt_member}" _opt_member_len)
    math(EXPR _opt_member_count
      "(${_opt_content_len} - ${_opt_member_rest_len}) / ${_opt_member_len}")
    string(REGEX MATCHALL "${_opt_ident}${_opt_ctor_regex}" _opt_ctor_hits "${OPTIONS_CONTENT}")
    list(LENGTH _opt_ctor_hits _opt_ctor_count)
    # string(FIND), not REGEX MATCHALL: the record text contains semicolons.
    # The quoted identifier occurs only in the record — member and ctor
    # spell it bare.
    string(FIND "${OPTIONS_CONTENT}" "\"${_opt_ident}\"" _opt_record_idx)
    if(NOT _opt_member_count EQUAL 1 OR NOT _opt_ctor_count EQUAL 1 OR _opt_record_idx EQUAL -1)
        message(FATAL_ERROR
            "HighsOptions.h post-patch sanity check failed for "
            "${_opt_ident} (member=${_opt_member_count}, "
            "ctor=${_opt_ctor_count}, record_idx=${_opt_record_idx}). "
            "Upstream HiGHS likely reformatted HighsOptions.h so one of the "
            "three mip_heuristic_run_shifting anchors no longer matches. "
            "${CLEAN_REBUILD}")
    endif()
    set(_opt_applied TRUE)
    message(STATUS "Applied ${_opt_ident} option to HighsOptions.h")
endforeach()
# Only on a change: an unconditional write would restamp the header's mtime
# on every configure and rebuild all of HiGHS behind it.
if(_opt_applied)
    file(WRITE "${LP_DATA_DIR}/HighsOptions.h" "${OPTIONS_CONTENT}")
endif()

# ── Patch HighsMipSolverData.h: add capture overload + custom solution source enums ──
file(READ "${MIP_DIR}/HighsMipSolverData.h" MIPDATA_H)

# Add heuristic_effort_used field
string(FIND "${MIPDATA_H}" "heuristic_effort_used" _effort_field_found)
if(_effort_field_found EQUAL -1)
    string(REPLACE
      "double heuristic_effort;"
      "double heuristic_effort;\n  size_t heuristic_effort_used = 0;"
      MIPDATA_H "${MIPDATA_H}")
    file(WRITE "${MIP_DIR}/HighsMipSolverData.h" "${MIPDATA_H}")
    message(STATUS "Applied heuristic_effort_used field to HighsMipSolverData.h")
else()
    message(STATUS "heuristic_effort_used field already applied, skipping")
endif()


string(FIND "${MIPDATA_H}" "feasibilityJumpCapture" _fj_h_found)
if(_fj_h_found EQUAL -1)
    string(REPLACE
      "HighsModelStatus feasibilityJump();"
      "HighsModelStatus feasibilityJump();\n  HighsModelStatus feasibilityJumpCapture(std::vector<double>& captured_solution, double& captured_obj, size_t& captured_effort, size_t max_effort = 0, const std::vector<double>* hint_incumbent = nullptr, int seed_override = -1);"
      MIPDATA_H "${MIPDATA_H}")

    file(WRITE "${MIP_DIR}/HighsMipSolverData.h" "${MIPDATA_H}")
    message(STATUS "Applied feasibilityJumpCapture declaration to HighsMipSolverData.h")
else()
    message(STATUS "feasibilityJumpCapture patch already applied, skipping")
endif()

# Add per-heuristic solution source enum entries.
string(FIND "${MIPDATA_H}" "kSolutionSourceFprLp" _src_enum_found)
if(_src_enum_found EQUAL -1)
    string(REPLACE
      "  kSolutionSourceTrivialZ,            // z\n  kSolutionSourceCleanup,"
      "  kSolutionSourceTrivialZ,            // z\n  kSolutionSourceFPR,                 // A (fix-propagate-repair)\n  kSolutionSourceFprLp,               // D (LP-dependent FPR, B&B dive)\n  kSolutionSourceLocalMIP,            // M (local MIP search)\n  kSolutionSourceScylla,              // G (Scylla)\n  kSolutionSourceFJ,                  // J (feasibility jump)\n  kSolutionSourceRuin,                // N (ruin-and-repair LNS)\n  kSolutionSourceRecombine,           // O (recombination)\n  kSolutionSourceCleanup,"
      MIPDATA_H "${MIPDATA_H}")

    # Sanity check: the source-enum insert must produce exactly one occurrence
    # of kSolutionSourceFprLp. If it does not, an upstream reformat likely
    # broke the REPLACE pattern above, leaving the file malformed.
    string(REGEX MATCHALL "kSolutionSourceFprLp" _h_fprlp_hits "${MIPDATA_H}")
    list(LENGTH _h_fprlp_hits _h_fprlp_count)
    if(NOT _h_fprlp_count EQUAL 1)
        message(FATAL_ERROR
            "HighsMipSolverData.h post-patch sanity check failed: "
            "expected exactly 1 occurrence of 'kSolutionSourceFprLp', got ${_h_fprlp_count}. "
            "Upstream HiGHS likely reformatted the source-enum block so the exact-string "
            "REPLACE patterns no longer match. "
            "${CLEAN_REBUILD}")
    endif()
    file(WRITE "${MIP_DIR}/HighsMipSolverData.h" "${MIPDATA_H}")
    message(STATUS "Applied custom solution source enums to HighsMipSolverData.h")
else()
    message(STATUS "Custom solution source enums already applied, skipping")
endif()

# ── Patch HighsCliqueTable.h: expose the raw clique list ──
#
# The paper's clique-cover variable rankings (Salvagnin, Roberti, Fischetti,
# Sect. 4.1) are defined over the clique *table*: they need the equality flag,
# one pass over every clique in stored order, and the literal order within a
# clique.  `cliquePartition` — the only public entry point HiGHS offers —
# supplies none of the three: it returns a partition of the columns a caller
# hands it, in its own greedy's order, with the equality status and every
# clique the partition did not pick discarded.  Two const accessors are the
# whole patch; nothing upstream is modified or removed.
file(READ "${MIP_DIR}/HighsCliqueTable.h" CLQ_H)

string(FIND "${CLQ_H}" "getCliqueEntries" _clq_acc_found)
if(_clq_acc_found EQUAL -1)
    string(REPLACE
      "  HighsInt getNumEntries() const { return numEntries; }"
      "  HighsInt getNumEntries() const { return numEntries; }\n\n  // mip-heuristics: read-only view of the raw clique list.  A slot is live\n  // iff its `start` is not -1 (`removeClique` recycles slots through\n  // `freeslots`); the literals of a live clique `c` are the half-open range\n  // `getCliqueEntries()[c.start, c.end)`.  This is the same mutable state\n  // `cliquePartition` reads, so a caller must be on the dispatching thread\n  // (issue #99): `addIncumbent` mutates the table.\n  const std::vector<Clique>& getCliques() const { return cliques; }\n  const std::vector<CliqueVar>& getCliqueEntries() const {\n    return cliqueentries;\n  }"
      CLQ_H "${CLQ_H}")

    string(FIND "${CLQ_H}" "getCliqueEntries" _clq_acc_ok)
    if(_clq_acc_ok EQUAL -1)
        message(FATAL_ERROR
            "HighsCliqueTable.h clique-list accessor patch failed: the anchor "
            "'HighsInt getNumEntries() const { return numEntries; }' was not found. "
            "Upstream HiGHS likely reformatted or renamed it. "
            "${CLEAN_REBUILD}")
    endif()
    file(WRITE "${MIP_DIR}/HighsCliqueTable.h" "${CLQ_H}")
    message(STATUS "Applied raw clique-list accessors to HighsCliqueTable.h")
else()
    message(STATUS "Clique-list accessors already applied, skipping")
endif()

# ── Patch HighsMipSolverData.cpp: add source strings + fix key display ──
file(READ "${MIP_DIR}/HighsMipSolverData.cpp" MIPDATA_CPP)

# The retired-option probe this file needs, for the reason HighsMipSolver.cpp
# needs one (#167): it carries no version marker, so the HighsOptions.h gate
# cannot speak for it, and its idempotency sentinel below
# ('kSolutionSourceFprLp') is present in every layout the insert has ever
# had.  `printSolutionSourceKey`'s inserted condition used to read
# `mip_heuristic_suite == "off"` and now calls `heuristics::any_enabled`, so
# a half-upgraded tree would skip this block and then fail to compile on a
# `HighsOptionsStruct` member that no longer exists — and without the
# `mode_dispatch.h` include this block also inserts.
string(FIND "${MIPDATA_CPP}" "mip_heuristic_suite" _stale_suite_legend)
if(NOT _stale_suite_legend EQUAL -1)
    message(FATAL_ERROR
        "HighsMipSolverData.cpp gates printSolutionSourceKey on "
        "'mip_heuristic_suite'; that option was retired and the legend now "
        "asks heuristics::any_enabled instead. "
        "${CLEAN_REBUILD}")
endif()

string(FIND "${MIPDATA_CPP}" "kSolutionSourceFprLp" _src_cpp_found)
if(_src_cpp_found EQUAL -1)
    # Add source-to-string entries before kSolutionSourceCleanup
    string(REPLACE
      "} else if (solution_source == kSolutionSourceCleanup) {\n    if (code) return \" \";\n    return \"\";"
      "} else if (solution_source == kSolutionSourceFPR) {\n    if (code) return \"A\";\n    return \"FPR\";\n  } else if (solution_source == kSolutionSourceFprLp) {\n    if (code) return \"D\";\n    return \"FPR LP\";\n  } else if (solution_source == kSolutionSourceLocalMIP) {\n    if (code) return \"M\";\n    return \"Local MIP\";\n  } else if (solution_source == kSolutionSourceScylla) {\n    if (code) return \"G\";\n    return \"Scylla\";\n  } else if (solution_source == kSolutionSourceFJ) {\n    if (code) return \"J\";\n    return \"FJ\";\n  } else if (solution_source == kSolutionSourceRuin) {\n    if (code) return \"N\";\n    return \"Ruin\";\n  } else if (solution_source == kSolutionSourceRecombine) {\n    if (code) return \"O\";\n    return \"Recombine\";\n  } else if (solution_source == kSolutionSourceCleanup) {\n    if (code) return \" \";\n    return \"\";"
      MIPDATA_CPP "${MIPDATA_CPP}")

    # Our seven solution sources need one extra group in the printed legend,
    # and that group is dropped again when none of them can appear.
    #
    # The condition is `heuristics::any_enabled`, i.e. every one of the seven
    # `mip_heuristic_<name>_effort` options at or below zero (with FJ also
    # honouring `mip_heuristic_run_feasibility_jump`).  It used to be
    # `mip_heuristic_suite == "off"`, a verbatim string compare; #167 retired
    # that option, and asking the dispatcher rather than re-deriving the
    # answer here is what keeps the legend from disagreeing with it about
    # which heuristics are live.
    #
    # Why the group is dropped at all: a legend advertising FPR / FPR LP /
    # Local MIP / Scylla / FJ / Ruin / Recombine when the configuration can produce none of them
    # names solution sources the run cannot emit.  Dropping it keeps the
    # printed key equal to upstream's, which is in turn what lets the
    # patch-overhead comparison — every effort zeroed plus
    # `mip_heuristic_run_feasibility_jump=false`, the configuration
    # `bench/check_vanilla_equivalence.py` diffs against an unpatched binary
    # — compare whole logs rather than a filtered subset of them.  (Zeroing
    # our seven is the ablation with our heuristics disabled, not a vanilla
    # baseline; see dev/benchmarking.md.)
    #
    # The literal {4, 9, 14, 19} is deliberate — reusing `last_enum` here
    # would print [14, 24) and list the seven custom sources in the *third*
    # group instead.  With the literal, the printed key is byte-identical to
    # vanilla's: same four groups over indices 0..18, same trailing-semicolon
    # logic (limits.size() is 4 in both).  The enum values themselves stay
    # registered — printSolutionSourceKey's group limits are positional index
    # literals and renumbering them corrupts the legend.
    string(REPLACE
      "std::vector<int> limits = {4, 9, 14, last_enum};"
      "std::vector<int> limits = {4, 9, 14, 19, last_enum};\n  if (!heuristics::any_enabled(*mipsolver.options_mip_))\n    limits = {4, 9, 14, 19};  // mip-heuristics: key matches upstream"
      MIPDATA_CPP "${MIPDATA_CPP}")

    # `any_enabled` lives in our own header, which this file now needs.  It
    # is compiled at HiGHS's CMAKE_CXX_STANDARD 11, which is why
    # `mode_dispatch.h` declares nothing it cannot express — see the note
    # there and the matching one in `fpr_lp.h`.
    string(REPLACE
      "#include \"mip/HighsMipSolverData.h\""
      "#include \"mip/HighsMipSolverData.h\"\n#include \"mode_dispatch.h\""
      MIPDATA_CPP "${MIPDATA_CPP}")

    # Sanity checks: the source-to-string insert must produce exactly one
    # kSolutionSourceFprLp branch, one "FPR LP" display string, and one
    # updated printSolutionSourceKey limits vector. If any count is wrong,
    # an upstream reformat likely broke the strip-and-restore REPLACEs,
    # leaving the file with a missing or duplicated insert.
    string(REGEX MATCHALL "kSolutionSourceFprLp" _cpp_fprlp_hits "${MIPDATA_CPP}")
    list(LENGTH _cpp_fprlp_hits _cpp_fprlp_count)
    if(NOT _cpp_fprlp_count EQUAL 1)
        message(FATAL_ERROR
            "HighsMipSolverData.cpp post-patch sanity check failed: "
            "expected exactly 1 occurrence of 'kSolutionSourceFprLp', got ${_cpp_fprlp_count}. "
            "Upstream HiGHS likely reformatted the source-to-string chain so the exact-string "
            "REPLACE patterns no longer match. "
            "${CLEAN_REBUILD}")
    endif()
    string(REGEX MATCHALL "\"FPR LP\"" _cpp_fprlp_str_hits "${MIPDATA_CPP}")
    list(LENGTH _cpp_fprlp_str_hits _cpp_fprlp_str_count)
    if(NOT _cpp_fprlp_str_count EQUAL 1)
        message(FATAL_ERROR
            "HighsMipSolverData.cpp post-patch sanity check failed: "
            "expected exactly 1 occurrence of '\"FPR LP\"', got ${_cpp_fprlp_str_count}. "
            "Upstream HiGHS likely reformatted the source-to-string chain so the exact-string "
            "REPLACE patterns no longer match. "
            "${CLEAN_REBUILD}")
    endif()
    string(REGEX MATCHALL "\\{4, 9, 14, 19, last_enum\\}" _cpp_limits_hits "${MIPDATA_CPP}")
    list(LENGTH _cpp_limits_hits _cpp_limits_count)
    if(NOT _cpp_limits_count EQUAL 1)
        message(FATAL_ERROR
            "HighsMipSolverData.cpp post-patch sanity check failed: "
            "expected exactly 1 occurrence of '{4, 9, 14, 19, last_enum}', got ${_cpp_limits_count}. "
            "Upstream HiGHS likely reformatted printSolutionSourceKey so the limits-vector "
            "REPLACE pattern no longer matches. "
            "${CLEAN_REBUILD}")
    endif()
    # A missed include is a HiGHS compile error rather than a silent wrong
    # build, but the error names our symbol inside upstream's file and says
    # nothing about why it is there, so catch it here where the anchor is.
    string(FIND "${MIPDATA_CPP}" "#include \"mode_dispatch.h\"" _cpp_include_idx)
    if(_cpp_include_idx EQUAL -1)
        message(FATAL_ERROR
            "HighsMipSolverData.cpp post-patch sanity check failed: the "
            "mode_dispatch.h include did not land, so the any_enabled call "
            "in printSolutionSourceKey will not compile. Upstream HiGHS "
            "likely reformatted its own leading include. "
            "${CLEAN_REBUILD}")
    endif()
    file(WRITE "${MIP_DIR}/HighsMipSolverData.cpp" "${MIPDATA_CPP}")
    message(STATUS "Applied solution source strings to HighsMipSolverData.cpp")
else()
    message(STATUS "Solution source strings already applied, skipping")
endif()

# ── Patch HighsFeasibilityJump.cpp: add capture implementation ──
file(READ "${MIP_DIR}/HighsFeasibilityJump.cpp" FJ_CONTENT)

string(FIND "${FJ_CONTENT}" "feasibilityJumpCapture" _fj_found)
if(_fj_found EQUAL -1)
    # Append the capture variant after the original function
    string(APPEND FJ_CONTENT "\n\
HighsModelStatus HighsMipSolverData::feasibilityJumpCapture(\n\
    std::vector<double>& captured_solution, double& captured_obj,\n\
    size_t& captured_effort, size_t max_effort,\n\
    const std::vector<double>* hint_incumbent, int seed_override) {\n\
  const HighsLp* model = this->mipsolver.model_;\n\
  const HighsLogOptions& log_options = mipsolver.options_mip_->log_options;\n\
  double sense_multiplier = static_cast<double>(model->sense_);\n\
\n\
#ifdef HIGHSINT64\n\
  highsLogUser(log_options, HighsLogType::kInfo,\n\
               \"Feasibility Jump code isn't currently compatible \"\n\
               \"with a 64-bit HighsInt: skipping Feasibility Jump\\n\");\n\
  return HighsModelStatus::kNotset;\n\
#else\n\
\n\
  bool found_integer_feasible_solution = false;\n\
  std::vector<double> col_value(model->num_col_, 0.0);\n\
  double objective_function_value = 0.0;\n\
\n\
  const auto& inc = hint_incumbent ? *hint_incumbent : incumbent;\n\
  const bool use_incumbent = !inc.empty();\n\
\n\
  const int fj_seed = (seed_override >= 0) ? seed_override : mipsolver.options_mip_->random_seed;\n\
  auto solver = external_feasibilityjump::FeasibilityJumpSolver(\n\
      log_options,\n\
      fj_seed,\n\
      epsilon,\n\
      feastol);\n\
\n\
  for (HighsInt col = 0; col < model->num_col_; ++col) {\n\
    double lower = model->col_lower_[col];\n\
    double upper = model->col_upper_[col];\n\
\n\
    external_feasibilityjump::VarType fjVarType;\n\
    if (model->integrality_[col] == HighsVarType::kContinuous) {\n\
      fjVarType = external_feasibilityjump::VarType::Continuous;\n\
    } else {\n\
      fjVarType = external_feasibilityjump::VarType::Integer;\n\
      lower = std::ceil(lower - feastol);\n\
      upper = std::floor(upper + feastol);\n\
    }\n\
\n\
    const bool legal_bounds = lower <= upper && lower < kHighsInf &&\n\
                              upper > -kHighsInf && !std::isnan(lower) &&\n\
                              !std::isnan(upper);\n\
    if (!legal_bounds) {\n\
      return HighsModelStatus::kInfeasible;\n\
    }\n\
    solver.addVar(fjVarType, lower, upper,\n\
                  sense_multiplier * model->col_cost_[col]);\n\
\n\
    double initial_assignment = 0.0;\n\
    if (use_incumbent && std::isfinite(inc[col])) {\n\
      initial_assignment = std::max(lower, std::min(upper, inc[col]));\n\
    } else {\n\
      if (std::isfinite(lower)) {\n\
        initial_assignment = lower;\n\
      } else if (std::isfinite(upper)) {\n\
        initial_assignment = upper;\n\
      }\n\
    }\n\
    col_value[col] = initial_assignment;\n\
  }\n\
\n\
  HighsSparseMatrix a_matrix;\n\
  a_matrix.createRowwise(model->a_matrix_);\n\
\n\
  for (HighsInt row = 0; row < model->num_row_; ++row) {\n\
    bool hasFiniteLower = std::isfinite(model->row_lower_[row]);\n\
    bool hasFiniteUpper = std::isfinite(model->row_upper_[row]);\n\
    if (hasFiniteLower || hasFiniteUpper) {\n\
      HighsInt row_num_nz = a_matrix.start_[row + 1] - a_matrix.start_[row];\n\
      auto row_index = a_matrix.index_.data() + a_matrix.start_[row];\n\
      auto row_value = a_matrix.value_.data() + a_matrix.start_[row];\n\
      if (hasFiniteLower) {\n\
        solver.addConstraint(external_feasibilityjump::RowType::Gte,\n\
                             model->row_lower_[row], row_num_nz, row_index,\n\
                             row_value, 0);\n\
      }\n\
      if (hasFiniteUpper) {\n\
        solver.addConstraint(external_feasibilityjump::RowType::Lte,\n\
                             model->row_upper_[row], row_num_nz, row_index,\n\
                             row_value, 0);\n\
      }\n\
    }\n\
  }\n\
\n\
  const HighsInt nnz = a_matrix.numNz();\n\
  const size_t kMaxTotalEffort = (max_effort > 0) ? max_effort : ((size_t)nnz << 10);\n\
  const size_t kMaxEffortSinceLastImprovement = std::min((size_t)nnz << 8, (max_effort > 0) ? max_effort : ((size_t)nnz << 8));\n\
\n\
  size_t last_total_effort = 0;\n\
  auto fjControlCallback =\n\
      [=, &col_value, &found_integer_feasible_solution,\n\
       &objective_function_value, &last_total_effort](external_feasibilityjump::FJStatus status)\n\
      -> external_feasibilityjump::CallbackControlFlow {\n\
    last_total_effort = status.totalEffort;\n\
    if (status.solution != nullptr) {\n\
      found_integer_feasible_solution = true;\n\
      col_value = std::vector<double>(status.solution,\n\
                                      status.solution + status.numVars);\n\
      objective_function_value =\n\
          model->offset_ + sense_multiplier * status.solutionObjectiveValue;\n\
    }\n\
    if (status.effortSinceLastImprovement > kMaxEffortSinceLastImprovement ||\n\
        status.totalEffort > kMaxTotalEffort) {\n\
      return external_feasibilityjump::CallbackControlFlow::Terminate;\n\
    } else {\n\
      return external_feasibilityjump::CallbackControlFlow::Continue;\n\
    }\n\
  };\n\
\n\
  solver.solve(col_value.data(), fjControlCallback);\n\
  captured_effort = last_total_effort;\n\
\n\
  if (found_integer_feasible_solution) {\n\
    captured_solution = std::move(col_value);\n\
    captured_obj = objective_function_value;\n\
  }\n\
  return HighsModelStatus::kNotset;\n\
#endif\n\
}\n")

    file(WRITE "${MIP_DIR}/HighsFeasibilityJump.cpp" "${FJ_CONTENT}")
    message(STATUS "Applied feasibilityJumpCapture to HighsFeasibilityJump.cpp")
else()
    message(STATUS "feasibilityJumpCapture already applied, skipping")
endif()

# ── Patch feasibilityjump.hh: drop upstream FJ's per-bump log line ──────
# `updateWeights()` logs "Reached a local minimum." at kVerbose, once per
# weight bump, from every parallel FJ worker, each with an fflush.  Our own
# `[Heur]` / `[HeurSol]` instrumentation is kVerbose too, so anything that
# reads a trace pays for this line as well — and it is not a rounding cost.
# Measured on one 30 s presolve-only probe run of `50v-10` (2745 nonzeros,
# 16 workers): **453 MB**, of which 99.8 % is this line, which puts the
# 233-instance probe of #113 past 400 GB.
#
# It is also a measurement error and not only a disk problem.  Such a run is
# bounded by the wall clock, so an fflush per bump is time FJ does not spend
# searching, and it lands asymmetrically — FJ logs this per bump while the
# other three heuristics barely log at all, so a traced FJ dispatch is a
# different regime from an untraced one.  That is where nearly all of the
# documented 1.1-4.4x `log_dev_level=3` cost lives.
#
# The line is dropped rather than moved to a quieter level: kVerbose is the
# quietest level there is, and adding an option to gate it is a larger
# change to upstream code than removing one diagnostic.
#
# Consequence to keep in mind: at `log_dev_level=3` a patched binary's FJ
# output is no longer identical to vanilla's, and `suite=off` is faster than
# vanilla there.  The vanilla-equivalence claim is at the default log level,
# which is where `bench/check_vanilla_equivalence.py` makes it.
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_CONTENT)
string(FIND "${FJ_CONTENT}" "Reached a local minimum" _fj_log_found)
if(NOT _fj_log_found EQUAL -1)
    string(REPLACE
      "    highsLogDev(logOptions, HighsLogType::kVerbose,\n                FJ_LOG_PREFIX \"Reached a local minimum.\\n\");"
      "    // mip-heuristics: per-bump local-minimum log removed.  It is\n    // kVerbose, the same level our [Heur]/[HeurSol] trace needs, and one\n    // fflushed line per weight bump per worker is 99.8% of a traced run's\n    // log volume and most of level 3's wall-time cost."
      FJ_CONTENT "${FJ_CONTENT}")

    string(FIND "${FJ_CONTENT}" "Reached a local minimum" _fj_log_check)
    if(NOT _fj_log_check EQUAL -1)
        message(FATAL_ERROR
            "feasibilityjump.hh patch failed: the updateWeights() log anchor "
            "no longer matches (upstream reformat?). Update the FJ log patch "
            "in third_party/highs_patch/apply_patch.cmake. ${CLEAN_REBUILD}")
    endif()

    file(WRITE "${MIP_DIR}/feasibilityjump.hh" "${FJ_CONTENT}")
    message(STATUS "Removed upstream FJ per-bump log line from feasibilityjump.hh")
else()
    message(STATUS "FJ per-bump log line already removed, skipping")
endif()

# ── Check feasibilityjump.hh: upstream's own fixes of #139 are present ──
# Our two corrections to FeasibilityJump (#139) are upstream since HiGHS
# v1.16.0, so this script no longer edits either; it checks they are still
# there, since nothing else in the build would notice a tag that lost them.
#  - `JumpMove::updateValue` picks the bound interval's endpoints by the
#    coefficient's sign before dividing, so a negative coefficient no longer
#    yields a back-to-front valid range that drops the row (paper eq. (5)/(6)).
#  - The objective term is *subtracted* from a move's score in both
#    `resetMoves` and `updateWeights`, so a move that worsens a minimization
#    no longer scores positively (paper Sect. 2.6).
# The behaviour is pinned by `tests/test_fj_jump_value.cpp` and
# `tests/test_fj_objective_sign.cpp`; this is only a spelling check.
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_UPSTREAM)
string(FIND "${FJ_UPSTREAM}" "boundForValidLower = bound.second;" _fj_swap_upstream)
string(FIND "${FJ_UPSTREAM}"
       "move.score -= objectiveWeight * problem.vars[varIdx].objectiveCoeff *"
       _fj_obj_reset_upstream)
string(FIND "${FJ_UPSTREAM}" "move.score -= weightUpdateIncrement *"
       _fj_obj_bump_upstream)
if(_fj_swap_upstream EQUAL -1 OR _fj_obj_reset_upstream EQUAL -1
   OR _fj_obj_bump_upstream EQUAL -1)
    message(FATAL_ERROR
        "feasibilityjump.hh no longer carries upstream's #139 fixes "
        "(negative-coefficient range: ${_fj_swap_upstream}, objective sign in "
        "resetMoves: ${_fj_obj_reset_upstream}, in updateWeights: "
        "${_fj_obj_bump_upstream}; -1 means missing). Re-read "
        "JumpMove::updateValue, resetMoves and updateWeights, and restore the "
        "fix as a patch block if upstream dropped it.")
endif()

# ── Patch feasibilityjump.hh: add resume parameter to solve() ──
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_HH)

string(FIND "${FJ_HH}" "bool resume = false" _fj_resume_found)
if(_fj_resume_found EQUAL -1)
    string(REPLACE
      "  int solve(double* initialValues,\n            const std::function<CallbackControlFlow(FJStatus)>& callback) {\n    assert(callback);\n    highsLogDev(logOptions, HighsLogType::kInfo,\n                FJ_LOG_PREFIX\n                \"starting solve. weightUpdateDecay=%g, relaxContinuous=%d  \\n\",\n                weightUpdateDecay, problem.usedRelaxContinuous);\n\n    init(initialValues);\n\n    effortAtLastLogging = -kMinEffortToLogging;  // Enabling step=0 logging\n    int num_logging_lines_since_header = 0;"
      "  // mip-heuristics (#270): the solver's cumulative effort, read after\n  // solve() returns, so an attempt is charged exactly whether or not a\n  // callback fired in it.\n  size_t effort() const { return totalEffort; }\n\n  int solve(double* initialValues,\n            const std::function<CallbackControlFlow(FJStatus)>& callback,\n            bool resume = false) {\n    assert(callback);\n    if (!resume) {\n      highsLogDev(logOptions, HighsLogType::kInfo,\n                  FJ_LOG_PREFIX\n                  \"starting solve. weightUpdateDecay=%g, relaxContinuous=%d  \\n\",\n                  weightUpdateDecay, problem.usedRelaxContinuous);\n      init(initialValues);\n      effortAtLastLogging = -kMinEffortToLogging;  // Enabling step=0 logging\n    }\n    int num_logging_lines_since_header = 0;"
      FJ_HH "${FJ_HH}")

    string(FIND "${FJ_HH}" "bool resume = false" _fj_resume_check)
    if(_fj_resume_check EQUAL -1)
        message(FATAL_ERROR
            "feasibilityjump.hh patch failed: the solve() head anchor no "
            "longer matches (upstream reformat?). Re-anchor the resume "
            "patch. ${CLEAN_REBUILD}")
    endif()
    file(WRITE "${MIP_DIR}/feasibilityjump.hh" "${FJ_HH}")
    message(STATUS "Applied resume parameter patch to feasibilityjump.hh")
else()
    message(STATUS "Resume parameter patch already applied to feasibilityjump.hh, skipping")
endif()

# ── Patch feasibilityjump.hh: a settable callback period (#309) ──
# Upstream's `CALLBACK_EFFORT` is a local constant of `user_terminate`, and
# the callback is where a caller reads its budgets, so no run could stop
# below 500000 effort units.  It becomes the member `callbackEffort`, at
# the same default, with a setter: `FjWorker` lowers it for a one-shot run
# whose whole budget is smaller.  Unset, the solver is upstream's.
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_HH)

string(FIND "${FJ_HH}" "setCallbackEffort" _fj_cb_found)
if(_fj_cb_found EQUAL -1)
    set(_fj_cb_member_old "  size_t effortAtLastCallback = 0;\n")
    set(_fj_cb_member_new
        "  size_t effortAtLastCallback = 0;\n  // mip-heuristics (#309): upstream's CALLBACK_EFFORT, settable.\n  size_t callbackEffort = 500000;  // Originally 500000\n")
    set(_fj_cb_setter_old
        "\n public:\n  FeasibilityJumpSolver(const HighsLogOptions& _logOptions,")
    set(_fj_cb_setter_new
        "\n public:\n  // mip-heuristics (#309): the effort between two callbacks that carry no\n  // solution, so a caller's budget below upstream's period still holds.\n  void setCallbackEffort(size_t effort) { callbackEffort = effort; }\n\n  FeasibilityJumpSolver(const HighsLogOptions& _logOptions,")
    set(_fj_cb_use_old
        "    const int CALLBACK_EFFORT = 500000;  // Originally 500000\n    if (solution != nullptr ||\n        totalEffort - effortAtLastCallback > CALLBACK_EFFORT) {")
    set(_fj_cb_use_new
        "    if (solution != nullptr ||\n        totalEffort - effortAtLastCallback > callbackEffort) {")
    foreach(_anchor _fj_cb_member_old _fj_cb_setter_old _fj_cb_use_old)
        string(FIND "${FJ_HH}" "${${_anchor}}" _fj_cb_anchor_at)
        if(_fj_cb_anchor_at EQUAL -1)
            message(FATAL_ERROR
                "feasibilityjump.hh patch failed: the callback-period anchor "
                "${_anchor} no longer matches (upstream reformat?). Re-anchor "
                "the #309 patch. ${CLEAN_REBUILD}")
        endif()
    endforeach()
    string(REPLACE "${_fj_cb_member_old}" "${_fj_cb_member_new}" FJ_HH "${FJ_HH}")
    string(REPLACE "${_fj_cb_setter_old}" "${_fj_cb_setter_new}" FJ_HH "${FJ_HH}")
    string(REPLACE "${_fj_cb_use_old}" "${_fj_cb_use_new}" FJ_HH "${FJ_HH}")
    file(WRITE "${MIP_DIR}/feasibilityjump.hh" "${FJ_HH}")
    message(STATUS "Applied callback-period patch to feasibilityjump.hh")
else()
    message(STATUS "Callback-period patch already applied to feasibilityjump.hh, skipping")
endif()

# ── Patch feasibilityjump.hh: cuOpt's cardinality exchange (#218) ──
# A compound move on uniform binary equality rows: one member of a group
# from 1 to 0 and another from 0 to 1, so the row's count is kept where two
# scalar jumps would each break it.  After NVIDIA cuOpt's CPU FJ
# (`feasibility_jump/cpu/search/moves.hpp`, `find_cardinality_exchange`, and
# its two call sites in `cpu/loop.cpp`; Apache-2.0, technique only).
# `setExchangeGroups` hands the solver its groups (the caller's exact-k
# rows); with none set the solver is upstream's draw for draw, since every
# exchange path is behind that test.  Rewrites three pieces of upstream:
# the step loop skips its scalar move after an exchange, `selectVariable`
# becomes `selectScalarVariable` behind a wrapper that runs the periodic
# exchange, and `doVariableMove`'s tail becomes `moveVariable`, which the
# exchange's two halves share with it.  Pinned by `tests/test_fj_exchange.cpp`.
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_EX)
string(FIND "${FJ_EX}" "void setExchangeGroups(" _fj_ex_found)
if(_fj_ex_found EQUAL -1)
    set(_fj_ex_step_anchor [=[
      uint32_t var = selectVariable();
      if (var == UINT_MAX) {
        break;
      }
      doVariableMove(var);
]=])
    set(_fj_ex_select_anchor [=[
  uint32_t selectVariable() {
    if (!goodVarsSet.empty()) {
]=])
    set(_fj_ex_local_min_anchor [=[
    // Local minimum, update weights.
    updateWeights();
]=])
    set(_fj_ex_move_anchor [=[
    totalEffort += problem.setValue(varIdx, newValue, [&](LhsModification mod) {
      forEachMove(mod.varIdx, [&](Move& m) { modifyMove(mod, problem, m); });
      updateGoodMoves(mod.varIdx);
    });

    resetMoves(varIdx);
  }
]=])
    set(_fj_ex_api_anchor [=[
    return problem.addConstraint(sense, rhs, numCoeffs, rowVarIdxs, rowCoeffs,
                                 relax_continuous);
  }
]=])
    foreach(_a step select local_min move api)
        string(FIND "${FJ_EX}" "${_fj_ex_${_a}_anchor}" _fj_ex_${_a}_found)
    endforeach()
    if(_fj_ex_step_found EQUAL -1 OR _fj_ex_select_found EQUAL -1
       OR _fj_ex_local_min_found EQUAL -1 OR _fj_ex_move_found EQUAL -1
       OR _fj_ex_api_found EQUAL -1)
        message(FATAL_ERROR
            "feasibilityjump.hh patch failed: the exchange anchors no longer "
            "match (step loop: ${_fj_ex_step_found}, selectVariable: "
            "${_fj_ex_select_found}, local minimum: ${_fj_ex_local_min_found}, "
            "doVariableMove: ${_fj_ex_move_found}, addConstraint wrapper: "
            "${_fj_ex_api_found}; -1 means missing). Re-anchor the block. "
            "${CLEAN_REBUILD}")
    endif()

    string(REPLACE "${_fj_ex_step_anchor}" [=[
      uint32_t var = selectVariable();
      if (var == UINT_MAX) {
        break;
      }
      if (var != kExchangeMoved) doVariableMove(var);
]=] FJ_EX "${FJ_EX}")

    string(REPLACE "${_fj_ex_select_anchor}" [=[
  // mip-heuristics (#218): cuOpt's periodic exchange, around upstream's
  // selection.  Every `kExchangePeriod` steps while this solver has no
  // feasible point, an exchange is taken if its score is positive and above
  // the scalar move's (`loop.cpp`, `exchange_period`).  A periodic step at
  // a local minimum has no scalar move to beat: `selectScalarVariable`'s
  // local-minimum branch tries the exchange after the weights move, as
  // cuOpt's does, so one step runs at most one search.  Returns
  // `kExchangeMoved` when an exchange was applied.
  uint32_t selectVariable() {
    if (exchangeSeen.empty()) return selectScalarVariable();
    const bool periodic =
        bestObjective == std::numeric_limits<double>::infinity() &&
        exchangeStep % kExchangePeriod == 0;
    exchangeStep += 1;
    const bool hadGood = !goodVarsSet.empty();
    const uint32_t var = selectScalarVariable();
    // `UINT_MAX` is upstream's "no move" (a sample of only -inf scores),
    // which ends the solve; it has no move to score against.
    if (periodic && hadGood && var != UINT_MAX &&
        tryExchange(bestMove(var).score))
      return kExchangeMoved;
    return var;
  }

  uint32_t selectScalarVariable() {
    if (!goodVarsSet.empty()) {
]=] FJ_EX "${FJ_EX}")

    string(REPLACE "${_fj_ex_local_min_anchor}" [=[
    // Local minimum, update weights.
    updateWeights();

    // mip-heuristics (#218): cuOpt's local-minimum exchange, after the
    // weights moved and ahead of the scalar fallback.
    if (!exchangeSeen.empty() && tryExchange(0.0)) return kExchangeMoved;
]=] FJ_EX "${FJ_EX}")

    string(REPLACE "${_fj_ex_move_anchor}" [=[
    moveVariable(varIdx, newValue);
  }

  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
  void moveVariable(uint32_t varIdx, double newValue) {
    totalEffort += problem.setValue(varIdx, newValue, [&](LhsModification mod) {
      forEachMove(mod.varIdx, [&](Move& m) { modifyMove(mod, problem, m); });
      updateGoodMoves(mod.varIdx);
    });

    resetMoves(varIdx);
  }

  struct ExchangeMove {
    uint32_t off = UINT_MAX;  // from 1 to 0
    uint32_t on = UINT_MAX;   // from 0 to 1
    double score = -std::numeric_limits<double>::infinity();
  };

  // Moving `first` by `firstDelta` and `second` by `secondDelta` together:
  // `f(row, lhs after)` for each row of either column, a shared row's two
  // deltas summed first.  The deltas gather in a dense per-row scratch with
  // a touched list, left all zero, so a pair costs its two columns'
  // entries, which is what it is charged.
  template <typename F>
  void forPairRows(uint32_t first, double firstDelta, uint32_t second,
                   double secondDelta, F f) {
    const std::pair<uint32_t, double> sides[2] = {{first, firstDelta},
                                                  {second, secondDelta}};
    for (const auto& side : sides) {
      const std::vector<IdxCoeff>& coeffs = problem.vars[side.first].coeffs;
      totalEffort += coeffs.size();
      for (const IdxCoeff& cell : coeffs) {
        if (!exchangeRowMark[cell.idx]) {
          exchangeRowMark[cell.idx] = 1;
          exchangeTouched.push_back(cell.idx);
        }
        exchangeLhsDelta[cell.idx] += cell.coeff * side.second;
      }
    }
    for (const uint32_t cIdx : exchangeTouched) {
      Constraint& c = problem.constraints[cIdx];
      f(c, c.incumbentLhs + exchangeLhsDelta[cIdx]);
      exchangeLhsDelta[cIdx] = 0.0;
      exchangeRowMark[cIdx] = 0;
    }
    exchangeTouched.clear();
  }

  // The score of that pair of moves, in the units of a scalar move's: the
  // weighted violation change over its rows (cuOpt's
  // `two_opt_compute_pair_score`), less `objectiveWeight` times the change
  // in objective, as `resetMoves` scores one column.
  double pairScore(uint32_t first, double firstDelta, uint32_t second,
                   double secondDelta) {
    double score = 0.0;
    forPairRows(first, firstDelta, second, secondDelta,
                [&](Constraint& c, double lhs) {
                  score += c.weight * (c.score(lhs) - c.score(c.incumbentLhs));
                });
    return score -
           objectiveWeight * (problem.vars[first].objectiveCoeff * firstDelta +
                              problem.vars[second].objectiveCoeff * secondDelta);
  }

  // cuOpt's `find_cardinality_exchange`: the groups met by up to
  // `kExchangeViolatedRows` consecutive violated rows from a random one
  // (`kExchangeRowScan` entries of each, from a random entry; a column in
  // two groups names neither), then cyclic groups from a random one, up to
  // `kExchangeDraws` groups in all; in each, its members at 1 and at 0 from
  // two random offsets, then pairs in that order, at most
  // `kExchangeMaxPairs` scored per call.  Deviations: HiGHS's FJ has no
  // tabu, so cuOpt's tabu filter and its age and objective tie-breaks are
  // absent and the first best score wins; a column is moved only within its
  // FJ bounds.  Charged per entry and member scanned, so a call costs
  // O(scanned entries + group widths + pairs' entries).
  ExchangeMove findCardinalityExchange() {
    ExchangeMove best;
    // Local copies: the header builds as C++11, where binding a
    // `static constexpr` member to `std::min`'s reference odr-uses it.
    const uint32_t maxDraws = kExchangeDraws;
    const size_t maxRows = kExchangeViolatedRows;
    const size_t maxScan = kExchangeRowScan;
    const size_t maxPairs = kExchangeMaxPairs;
    const uint32_t nGroups = static_cast<uint32_t>(exchangeSeen.size());
    const uint32_t draws = std::min(nGroups, maxDraws);
    exchangeDraw.clear();
    const std::vector<uint32_t>& violated = problem.violatedConstraints;
    if (!violated.empty()) {
      const size_t first = rng() % violated.size();
      const size_t rows = std::min(maxRows, violated.size());
      for (size_t r = 0; r < rows && exchangeDraw.size() < draws; r += 1) {
        const std::vector<IdxCoeff>& coeffs =
            problem.constraints[violated[(first + r) % violated.size()]].coeffs;
        const size_t width = coeffs.size();
        if (width == 0) continue;
        const size_t scan = std::min(maxScan, width);
        for (size_t q = 0, p = rng() % width;
             q < scan && exchangeDraw.size() < draws;
             q += 1, p = p + 1 == width ? 0 : p + 1) {
          totalEffort += 1;
          const int32_t g = exchangeGroupOf[coeffs[p].idx];
          if (g >= 0 && !exchangeSeen[g]) {
            exchangeSeen[g] = 1;
            exchangeDraw.push_back(static_cast<uint32_t>(g));
          }
        }
      }
    }
    const uint32_t randomStart = rng() % nGroups;
    for (uint32_t d = 0; exchangeDraw.size() < draws && d < nGroups; d += 1) {
      const uint32_t g = (randomStart + d) % nGroups;
      totalEffort += 1;
      if (!exchangeSeen[g]) {
        exchangeSeen[g] = 1;
        exchangeDraw.push_back(g);
      }
    }

    size_t scored = 0;
    for (uint32_t g : exchangeDraw) {
      exchangeSeen[g] = 0;
      if (scored >= maxPairs) continue;
      const uint32_t begin = exchangeOffsets[g];
      const uint32_t width = exchangeOffsets[g + 1] - begin;
      if (width <= 1) continue;
      const uint32_t offStart = rng() % width;
      const uint32_t onStart = rng() % width;
      // One joint pass for the members that may go off and those that may
      // go on, so a group with no pair costs its width, not its square; it
      // stops once they make the pairs the budget has left.
      exchangeOffs.clear();
      exchangeOns.clear();
      const size_t pairsLeft = maxPairs - scored;
      for (uint32_t i = 0;
           i < width && exchangeOffs.size() * exchangeOns.size() < pairsLeft;
           i += 1) {
        totalEffort += 2;
        const uint32_t off = exchangeMembers[begin + (offStart + i) % width];
        if (problem.incumbentAssignment[off] >= 0.5 &&
            problem.vars[off].lb <= 0.0)
          exchangeOffs.push_back(off);
        const uint32_t on = exchangeMembers[begin + (onStart + i) % width];
        if (problem.incumbentAssignment[on] < 0.5 && problem.vars[on].ub >= 1.0)
          exchangeOns.push_back(on);
      }
      for (size_t i = 0; i < exchangeOffs.size() && scored < maxPairs; i += 1)
        for (size_t j = 0; j < exchangeOns.size() && scored < maxPairs;
             j += 1) {
          const uint32_t off = exchangeOffs[i];
          const uint32_t on = exchangeOns[j];
          const double score =
              pairScore(off, 0.0 - problem.incumbentAssignment[off], on,
                        1.0 - problem.incumbentAssignment[on]);
          if (score > best.score) {
            best.off = off;
            best.on = on;
            best.score = score;
          }
          scored += 1;
        }
    }
    return best;
  }

  // Apply the best exchange if it scores above both 0 and `toBeat`.
  bool tryExchange(double toBeat) {
    const ExchangeMove m = findCardinalityExchange();
    if (!(m.score > 0.0 && m.score > toBeat)) return false;
    moveVariable(m.off, 0.0);
    moveVariable(m.on, 1.0);
    nExchangeMoves += 1;
    return true;
  }
]=] FJ_EX "${FJ_EX}")

    string(REPLACE "${_fj_ex_api_anchor}" [=[
    return problem.addConstraint(sense, rhs, numCoeffs, rowVarIdxs, rowCoeffs,
                                 relax_continuous);
  }

  // mip-heuristics (#218): the exchange groups, as CSR over column indices:
  // group `g` is `members[offsets[g] .. offsets[g + 1])`, binary columns of
  // one uniform binary equality row.  Call after the columns are added and
  // before `solve`; with no group the solver never exchanges.
  void setExchangeGroups(std::vector<uint32_t> offsets,
                         std::vector<uint32_t> members) {
    exchangeOffsets = std::move(offsets);
    exchangeMembers = std::move(members);
    const uint32_t nGroups =
        exchangeOffsets.empty()
            ? 0
            : static_cast<uint32_t>(exchangeOffsets.size() - 1);
    exchangeGroupOf.assign(problem.vars.size(), -1);
    uint32_t maxWidth = 0;
    for (uint32_t g = 0; g < nGroups; g += 1) {
      maxWidth = std::max(maxWidth,
                          exchangeOffsets[g + 1] - exchangeOffsets[g]);
      for (uint32_t p = exchangeOffsets[g]; p < exchangeOffsets[g + 1];
           p += 1) {
        int32_t& owner = exchangeGroupOf[exchangeMembers[p]];
        owner = owner == -1 ? static_cast<int32_t>(g)
                            : (owner == static_cast<int32_t>(g) ? owner : -2);
      }
    }
    exchangeSeen.assign(nGroups, 0);
    exchangeDraw.reserve(nGroups);
    // Sized to the rows present, so no search allocates: every row goes in
    // before the groups.
    exchangeLhsDelta.assign(problem.constraints.size(), 0.0);
    exchangeRowMark.assign(problem.constraints.size(), 0);
    exchangeTouched.reserve(problem.constraints.size());
    exchangeOffs.reserve(maxWidth);
    exchangeOns.reserve(maxWidth);
  }

  // Exchanges applied so far (#218).
  size_t numExchangeMoves() const { return nExchangeMoves; }

 private:
  // cuOpt's constants: `exchange_period`; `max(4, two_opt_max_rows)` groups
  // drawn; the violated rows and the entries of each its lookup reads;
  // `two_opt_max_pairs`.
  static constexpr uint32_t kExchangePeriod = 32;
  static constexpr uint32_t kExchangeDraws = 4;
  static constexpr size_t kExchangeViolatedRows = 4;
  static constexpr size_t kExchangeRowScan = 128;
  static constexpr size_t kExchangeMaxPairs = 256;
  // What `selectVariable` returns when it applied an exchange.
  static constexpr uint32_t kExchangeMoved = UINT_MAX - 1;
  std::vector<uint32_t> exchangeOffsets;
  std::vector<uint32_t> exchangeMembers;
  // A column's group, -1 for none, -2 for more than one.
  std::vector<int32_t> exchangeGroupOf;
  // Per group, set only while a search holds it in `exchangeDraw`.
  std::vector<uint8_t> exchangeSeen;
  std::vector<uint32_t> exchangeDraw;
  // A drawn group's members that may go off and on, in draw order.
  std::vector<uint32_t> exchangeOffs;
  std::vector<uint32_t> exchangeOns;
  // `forPairRows`'s scratch: per-row delta and mark, all zero between
  // calls, and the rows it touched.
  std::vector<double> exchangeLhsDelta;
  std::vector<uint8_t> exchangeRowMark;
  std::vector<uint32_t> exchangeTouched;
  size_t exchangeStep = 0;
  size_t nExchangeMoves = 0;

 public:
]=] FJ_EX "${FJ_EX}")

    file(WRITE "${MIP_DIR}/feasibilityjump.hh" "${FJ_EX}")
    message(STATUS "Applied cardinality-exchange patch to feasibilityjump.hh")
else()
    message(STATUS "Cardinality-exchange patch already applied to feasibilityjump.hh, skipping")
endif()

# ── Patch feasibilityjump.hh: one model, many searches (#316) ──
# Ruin's repair and recombine's local search used to build and free a whole
# solver per attempt.  `resetWeights` and `resetSearch` put a built solver
# back to what a fresh one of the same model starts its search with (`init`
# resets the incumbent, the LHSs and the move scores, but none of this), and
# `setConstraintRhs` moves ruin's cutoff row between searches.
# `addConstraint` takes its coefficients by `const` pointer, so `FjWorker`
# hands it the view's row-wise matrix instead of a second transpose, and
# moves the row it built into place instead of copying it twice.  None of
# it changes a search: a solver neither reset nor given a new RHS is
# upstream's.  Pinned by `tests/test_fj_reuse.cpp`.
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_RE)
string(FIND "${FJ_RE}" "void resetSearch(" _fj_re_found)
if(_fj_re_found EQUAL -1)
    set(_fj_re_sig_old [=[
  int addConstraint(RowType sense, double rhs, int numCoeffs, int* rowVarIdxs,
                    double* rowCoeffs, int relax_continuous) {
]=])
    set(_fj_re_sig_new [=[
  int addConstraint(RowType sense, double rhs, int numCoeffs,
                    const int* rowVarIdxs, const double* rowCoeffs,
                    int relax_continuous) {
]=])
    set(_fj_re_copy_old [=[
    newConstraint.coeffs = coeffs;
]=])
    set(_fj_re_copy_new [=[
    newConstraint.coeffs = std::move(coeffs);
]=])
    set(_fj_re_push_old [=[
    constraints.push_back(newConstraint);
]=])
    set(_fj_re_push_new [=[
    constraints.push_back(std::move(newConstraint));
]=])
    set(_fj_re_api_old [=[
  size_t effort() const { return totalEffort; }
]=])
    set(_fj_re_api_new [=[
  size_t effort() const { return totalEffort; }

  // mip-heuristics (#316): one model, many searches.  A fresh solver starts
  // with every constraint weight at 1, the objective weight at 0 and the
  // weight increment at 1, which `resetWeights` restores.  `resetSearch`
  // restores the rest of a fresh solver's search state: every best-so-far
  // and effort mark, `totalEffort` included, so callbacks and reported
  // effort fall where a fresh solver's do; the good set and its index
  // (`init` clears the set and leaves the index stale); the exchange's step
  // counter; the rng, reseeded with `seed`.  The model, the exchange groups
  // and the callback period stay.  Both, then a `solve` that does not
  // resume, search exactly as a fresh solver built with `seed`; skipping
  // `resetWeights` keeps the weights the last search learned.
  void resetWeights() {
    for (auto& c : problem.constraints) c.weight = 1.0;
    objectiveWeight = 0.0;
    weightUpdateIncrement = 1.0;
  }

  void resetSearch(int seed) {
    rng.seed(seed);
    bestObjective = std::numeric_limits<double>::infinity();
    bestViolationScore = SIZE_MAX;
    effortAtLastCallback = 0;
    effortAtLastImprovement = 0;
    effortAtLastLogging = 0;
    totalEffort = 0;
    nBumps = 0;
    need_logging_header = true;
    goodVarsSet.clear();
    std::fill(goodVarsSetIdx.begin(), goodVarsSetIdx.end(), -1);
    exchangeStep = 0;
    nExchangeMoves = 0;
  }

  // mip-heuristics (#316): the right-hand side of row `idx`, the index
  // `addConstraint` returned, for a cutoff row that moves between searches.
  // Read from the next `solve` that does not resume.
  void setConstraintRhs(int idx, double rhs) {
    problem.constraints[idx].rhs = rhs;
  }
]=])
    foreach(_a sig copy push api)
        string(FIND "${FJ_RE}" "${_fj_re_${_a}_old}" _fj_re_${_a}_at)
        if(_fj_re_${_a}_at EQUAL -1)
            message(FATAL_ERROR
                "feasibilityjump.hh patch failed: the #316 anchor '${_a}' no "
                "longer matches (upstream reformat?). Re-anchor the block. "
                "${CLEAN_REBUILD}")
        endif()
        string(REPLACE "${_fj_re_${_a}_old}" "${_fj_re_${_a}_new}" FJ_RE "${FJ_RE}")
    endforeach()
    # The signature anchor is `Problem`'s and the solver's wrapper's alike;
    # one left non-const would refuse the view's buffers at compile time,
    # but say which.
    string(FIND "${FJ_RE}" "int numCoeffs, int* rowVarIdxs" _fj_re_left)
    if(NOT _fj_re_left EQUAL -1)
        message(FATAL_ERROR
            "feasibilityjump.hh patch failed: an addConstraint signature is "
            "still non-const after the #316 block. ${CLEAN_REBUILD}")
    endif()
    file(WRITE "${MIP_DIR}/feasibilityjump.hh" "${FJ_RE}")
    message(STATUS "Applied reusable-model patch to feasibilityjump.hh")
else()
    message(STATUS "Reusable-model patch already applied to feasibilityjump.hh, skipping")
endif()

# --- FeasibilityJump: cuOpt's per-lane weight policy (#366) ---
# cuOpt gives each CPU FJ lane its own weight dynamics (`portfolio.cpp`
# `apply_lane_diversification`; `search/score.hpp` `update_weights`,
# `smooth_weights`, `donate_row_weight`; `search/update.hpp`'s incumbent
# gate; `loop.cpp`'s feasible start).  `setWeightPolicy` carries one lane's:
# smoothing at a local minimum, SAPS's multiplicative bump, weight donation
# before the first feasible point, and the objective weight's floor, bump
# and initial value.  A default `WeightPolicy`, or none set, draws nothing
# and computes exactly what upstream does.  The weight accessors are for the
# tests and for a caller that hands a search learned weights (#376).
# Pinned by `tests/test_fj_weight_policy.cpp`.
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_WP)
string(FIND "${FJ_WP}" "void setWeightPolicy(" _fj_wp_found)
if(_fj_wp_found EQUAL -1)
    set(_fj_wp_member_old [=[
  double weightUpdateDecay;
  double weightUpdateIncrement = 1.0;
]=])
    set(_fj_wp_member_new [=[
  double weightUpdateDecay;
  double weightUpdateIncrement = 1.0;

 public:
  // mip-heuristics (#366): cuOpt's per-lane weight policy.  cuOpt's weights
  // are in units of its +1 bump, which here is `weightUpdateIncrement`: 1 at
  // the decay of 1 every caller of this repo uses, and rescaled with the
  // weights.  So every constant below counts increments, and the objective
  // weight's count increments per `objectiveMagnitude` of objective.  The
  // default is upstream's search, draw for draw.
  struct WeightPolicy {
    // Per local minimum, the chance the weight update is a smoothing
    // instead (`weight_smoothing_probability`).  0 draws nothing.
    double smoothingProbability = 0.0;
    // Above 0, SAPS: a violated row's weight becomes
    // `round(max(w + 1, sapsMultiplier * w))`, capped at `kSapsWeightCap`,
    // and smoothing pulls a satisfied row toward 1 by `kSapsSmoothing`
    // (`use_multiplicative_weights`, `saps_multiplier`).  0: upstream's +1.
    double sapsMultiplier = 0.0;
    // Before the first feasible point, each violated row's bump is taken
    // from a satisfied neighbour row (`use_weight_donation`).
    bool donation = false;
    // Each improving feasible point sets the objective weight to
    // `min(kObjectiveWeightCap, max(w, floor) + kObjectiveWeightBump)`, a
    // feasible start to `max(w, floor)`; smoothing decays it to no less than
    // the floor (`objective_weight_floor`).  Off: upstream's.
    bool objectiveFloor = false;
    double objectiveWeightFloor = 0.0;
    // The objective weight a search starts from, upstream's 0
    // (`h_objective_weight`'s lane value).
    double initialObjectiveWeight = 0.0;
  };

 private:
  WeightPolicy weightPolicy;
  // Whether the search is still at the point `init` started it from, no
  // move made: a feasible point found then is a feasible start.  Kept
  // across a resumed `solve`, which a callback can force before step 0's
  // incumbent check.
  bool startUnmoved = false;
  // cuOpt's `obj_magnitude`, the mean |cost| over the columns with one, or
  // 1: cuOpt's objective term is the weight times |change| / this, where
  // HiGHS's is the weight times the change, so the policy's objective
  // weights count increments per this much objective.  Read by
  // `setWeightPolicy` from the columns added so far, for a policy that
  // touches the objective weight.
  double objectiveMagnitude = 1.0;
  double objectiveUnit() const {
    return weightUpdateIncrement / objectiveMagnitude;
  }
  // cuOpt's SAPS smoothing factor and `weight_cap`; `weight_donor_samples`
  // and `weight_donation_floor`; `obj_weight_incumbent_bump` and
  // `obj_weight_incumbent_cap`.
  static constexpr double kSapsSmoothing = 0.8;
  static constexpr double kSapsWeightCap = 1.0e5;
  static constexpr size_t kDonorSamples = 4;
  static constexpr double kDonationFloor = 1.0;
  static constexpr double kObjectiveWeightBump = 4.0;
  static constexpr double kObjectiveWeightCap = 64.0;
]=])
    set(_fj_wp_reset_old [=[
  void resetWeights() {
    for (auto& c : problem.constraints) c.weight = 1.0;
    objectiveWeight = 0.0;
]=])
    set(_fj_wp_reset_new [=[
  void resetWeights() {
    for (auto& c : problem.constraints) c.weight = 1.0;
    objectiveWeight = weightPolicy.initialObjectiveWeight / objectiveMagnitude;
]=])
    set(_fj_wp_api_old [=[
  void setConstraintRhs(int idx, double rhs) {
    problem.constraints[idx].rhs = rhs;
  }
]=])
    set(_fj_wp_api_new [=[
  void setConstraintRhs(int idx, double rhs) {
    problem.constraints[idx].rhs = rhs;
  }

  // mip-heuristics (#366): this solver's weight policy, from its next search
  // on.  Call after the columns are added and before a `solve` that does
  // not resume; the objective weight starts at the policy's, and
  // `resetWeights` restores that one too.
  void setWeightPolicy(const WeightPolicy& policy) {
    weightPolicy = policy;
    objectiveMagnitude = 1.0;
    if (policy.objectiveFloor || policy.initialObjectiveWeight > 0.0) {
      double sum = 0.0;
      size_t count = 0;
      for (const auto& var : problem.vars) {
        if (var.objectiveCoeff == 0.0) continue;
        sum += std::fabs(var.objectiveCoeff);
        count += 1;
      }
      if (sum > 0.0) objectiveMagnitude = sum / double(count);
    }
    objectiveWeight = policy.initialObjectiveWeight / objectiveMagnitude;
  }

  // Row `idx`'s weight, read by the next `solve` that does not resume
  // (#366, #376); `resetWeights` puts it back to 1.
  void setConstraintWeight(int idx, double weight) {
    problem.constraints[idx].weight = weight;
  }
  double constraintWeight(int idx) const {
    return problem.constraints[idx].weight;
  }
  double currentObjectiveWeight() const { return objectiveWeight; }
  // Local minima this search reached, each a weight update or a smoothing.
  size_t numWeightBumps() const { return nBumps; }
]=])
    set(_fj_wp_cross_old [=[
          effortAtLastImprovement = totalEffort;
          bestObjective = problem.incumbentObjective;
]=])
    set(_fj_wp_cross_new [=[
          effortAtLastImprovement = totalEffort;
          // mip-heuristics (#366): cuOpt's incumbent gate, at every
          // improving feasible point; a start that is feasible gets the
          // floor alone (`loop.cpp`).
          if (weightPolicy.objectiveFloor) crossObjectiveFloor(startUnmoved);
          bestObjective = problem.incumbentObjective;
]=])
    set(_fj_wp_init_old [=[
    problem.resetIncumbent(initialValues);
    jumpMove.init(problem);
]=])
    set(_fj_wp_init_new [=[
    problem.resetIncumbent(initialValues);
    jumpMove.init(problem);
    startUnmoved = true;  // mip-heuristics (#366)
]=])
    set(_fj_wp_move_old [=[
      if (var != kExchangeMoved) doVariableMove(var);
]=])
    set(_fj_wp_move_new [=[
      startUnmoved = false;  // mip-heuristics (#366)
      if (var != kExchangeMoved) doVariableMove(var);
]=])
    set(_fj_wp_smooth_old [=[
    nBumps += 1;
    bool rescaleAllWeights = false;
    size_t dt = 0;
]=])
    set(_fj_wp_smooth_new [=[
    nBumps += 1;
    // mip-heuristics (#366): cuOpt's smoothing replaces the update, the
    // increment's decay included (cuOpt's bump has none).
    if (weightPolicy.smoothingProbability > 0.0 &&
        std::uniform_real_distribution<double>(0., 1.)(rng) <=
            weightPolicy.smoothingProbability) {
      smoothWeights();
      return;
    }
    bool rescaleAllWeights = false;
    size_t dt = 0;
]=])
    set(_fj_wp_bump_old [=[
        auto& constraint = problem.constraints[cIdx];
        constraint.weight += weightUpdateIncrement;
        if (constraint.weight > 1.0e20) rescaleAllWeights = true;
]=])
    set(_fj_wp_bump_new [=[
        auto& constraint = problem.constraints[cIdx];
        // mip-heuristics (#366): upstream's increment, or SAPS's.
        const double increment = rowWeightIncrement(constraint.weight);
        constraint.weight += increment;
        if (constraint.weight > 1.0e20) rescaleAllWeights = true;
]=])
    set(_fj_wp_diff_old [=[
            double diff = weightUpdateIncrement *
                          (constraint.score(candidateLhs) -
                           constraint.score(constraint.incumbentLhs));
            move.score += diff;
          });

          updateGoodMoves(cell.idx);
        }
      }
    }
]=])
    set(_fj_wp_diff_new [=[
            double diff = increment *
                          (constraint.score(candidateLhs) -
                           constraint.score(constraint.incumbentLhs));
            move.score += diff;
          });

          updateGoodMoves(cell.idx);
        }
        // mip-heuristics (#366): cuOpt donates only before this search's
        // first feasible point.
        if (weightPolicy.donation &&
            bestObjective == std::numeric_limits<double>::infinity())
          dt += donateRowWeight(cIdx, increment);
      }
    }
]=])
    set(_fj_wp_helpers_old [=[
      for (auto& c : problem.constraints) c.weight *= 1.0e-20;
      dt += problem.constraints.size();

      for (size_t i = 0; i < problem.vars.size(); i += 1) resetMoves(i);
    }

    totalEffort += dt;
  }
]=])
    set(_fj_wp_helpers_new [=[
      for (auto& c : problem.constraints) c.weight *= 1.0e-20;
      dt += problem.constraints.size();

      for (size_t i = 0; i < problem.vars.size(); i += 1) resetMoves(i);
    }

    totalEffort += dt;
  }

  // mip-heuristics (#366): the weight policy's steps.

  // A violated row's bump: upstream's increment, or SAPS's
  // `round(max(w + 1, m w))` capped at `kSapsWeightCap`, less `w`.  cuOpt
  // rounds because its scores are integral; the rounding is kept, as the
  // trajectory is cuOpt's.
  double rowWeightIncrement(double weight) const {
    const double unit = weightUpdateIncrement;
    if (weightPolicy.sapsMultiplier <= 0.0) return unit;
    const double units = weight / unit;
    // `double(...)`: a prvalue, so C++11 odr-uses no `static constexpr`.
    const double next = std::min(
        double(kSapsWeightCap),
        std::round(std::max(units + 1.0, weightPolicy.sapsMultiplier * units)));
    // A weight handed in above the cap (`setConstraintWeight`) stays put.
    return std::max(0.0, unit * next - weight);
  }

  // cuOpt's `smooth_weights`: every satisfied row's weight down by 1 to no
  // less than 0, or under SAPS toward 1 by `kSapsSmoothing`, rounded; and
  // the objective weight down by 1 to no less than the floor while the
  // incumbent is no better than this search's best.  Every move is scored
  // again, as a rescale does.
  void smoothWeights() {
    const double unit = weightUpdateIncrement;
    for (auto& c : problem.constraints) {
      if (c.violatedIdx != -1) continue;
      c.weight =
          weightPolicy.sapsMultiplier > 0.0
              ? unit * std::max(1.0, std::round((c.weight / unit - 1.0) *
                                                    kSapsSmoothing +
                                                1.0))
              : std::max(0.0, c.weight - unit);
    }
    const double objUnit = objectiveUnit();
    if (objectiveWeight > 0.0 && problem.incumbentObjective >= bestObjective)
      objectiveWeight = std::max(weightPolicy.objectiveWeightFloor * objUnit,
                                 objectiveWeight - objUnit);
    totalEffort += problem.constraints.size();
    for (size_t i = 0; i < problem.vars.size(); i += 1) resetMoves(i);
  }

  // cuOpt's `donate_row_weight`: of `kDonorSamples` rows, each one of a
  // random column's rows for a random column of row `cIdx`, the heaviest
  // satisfied one that keeps `kDonationFloor` after giving `delta` gives
  // it, and its columns' moves are scored again.  Returns the effort.
  size_t donateRowWeight(uint32_t cIdx, double delta) {
    const std::vector<IdxCoeff>& row = problem.constraints[cIdx].coeffs;
    size_t dt = kDonorSamples;
    if (row.empty()) return dt;
    const double donorMinimum = kDonationFloor * weightUpdateIncrement + delta;
    int64_t donor = -1;
    double donorWeight = 0.0;
    for (size_t sample = 0; sample < kDonorSamples; sample += 1) {
      const std::vector<IdxCoeff>& column =
          problem.vars[row[rng() % row.size()].idx].coeffs;
      if (column.empty()) continue;
      const uint32_t candidate = column[rng() % column.size()].idx;
      const Constraint& c = problem.constraints[candidate];
      if (candidate == cIdx || c.violatedIdx != -1) continue;
      if (c.weight < donorMinimum) continue;
      if (donor >= 0 && c.weight <= donorWeight) continue;
      donor = candidate;
      donorWeight = c.weight;
    }
    if (donor < 0) return dt;
    Constraint& d = problem.constraints[donor];
    d.weight -= delta;
    dt += d.coeffs.size();
    for (auto& cell : d.coeffs) {
      forEachMove(cell.idx, [&](Move& move) {
        double candidateLhs =
            d.incumbentLhs +
            cell.coeff * (move.value - problem.incumbentAssignment[cell.idx]);
        move.score -=
            delta * (d.score(candidateLhs) - d.score(d.incumbentLhs));
      });
      updateGoodMoves(cell.idx);
    }
    return dt;
  }

  // cuOpt's incumbent gate, at each improving feasible point: the objective
  // weight to `max(w, floor)`, plus `kObjectiveWeightBump` up to
  // `kObjectiveWeightCap` unless the point is the unmoved start, and every
  // move's objective term with it.
  void crossObjectiveFloor(bool feasibleStart) {
    const double unit = objectiveUnit();
    double weight =
        std::max(objectiveWeight, weightPolicy.objectiveWeightFloor * unit);
    if (!feasibleStart)
      weight = std::min(kObjectiveWeightCap * unit,
                        weight + kObjectiveWeightBump * unit);
    const double delta = weight - objectiveWeight;
    objectiveWeight = weight;
    if (delta == 0.0) return;
    totalEffort += problem.vars.size();
    for (size_t varIdx = 0; varIdx < problem.vars.size(); varIdx += 1) {
      forEachMove(varIdx, [&](Move& move) {
        // -= to align objective minimization with score maximization
        move.score -= delta * problem.vars[varIdx].objectiveCoeff *
                      (move.value - problem.incumbentAssignment[varIdx]);
      });
      updateGoodMoves(varIdx);
    }
  }
]=])
    foreach(_a member reset api cross init move smooth bump diff helpers)
        string(FIND "${FJ_WP}" "${_fj_wp_${_a}_old}" _fj_wp_${_a}_at)
        if(_fj_wp_${_a}_at EQUAL -1)
            message(FATAL_ERROR
                "feasibilityjump.hh patch failed: the #366 anchor '${_a}' no "
                "longer matches (upstream reformat?). Re-anchor the block. "
                "${CLEAN_REBUILD}")
        endif()
        string(REPLACE "${_fj_wp_${_a}_old}" "${_fj_wp_${_a}_new}" FJ_WP "${FJ_WP}")
    endforeach()
    file(WRITE "${MIP_DIR}/feasibilityjump.hh" "${FJ_WP}")
    message(STATUS "Applied weight-policy patch to feasibilityjump.hh")
else()
    message(STATUS "Weight-policy patch already applied to feasibilityjump.hh, skipping")
endif()

# --- FeasibilityJump: cuOpt's per-lane tabu and move sampling (#367) ---
# cuOpt's CPU FJ lanes each draw a tabu tenure range and MTM sample sizes
# (`portfolio.cpp` `apply_lane_diversification`; `search/update.hpp`'s tabu
# update; `search/score.hpp` `tabu_check`; `search/moves.hpp`
# `find_mtm_move`).  `setMovePolicy` carries one lane's.  HiGHS's engine
# samples good columns where cuOpt's samples rows, so the reading is: one
# good column per sampled row, `nnz_samples` capping the local-minimum row
# scan (cuOpt's `find_mtm_move_viol(1, localmin)`).  The infeasible kicks
# (#380; `search/escape.cpp` `infeasible_kick`), the checkpoint restore and
# randomized restart (#381; `track_infeasible_checkpoint`) and the
# feasible-stall perturbation (#382; `perturb`, `loop.cpp` `should_perturb`)
# ride on the same policy.  A default `MovePolicy`, or none set, draws
# nothing and searches exactly as upstream.  Pinned by
# `tests/test_fj_move_policy.cpp`.
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_MP)
string(FIND "${FJ_MP}" "void setMovePolicy(" _fj_mp_found)
if(_fj_mp_found EQUAL -1)
    set(_fj_mp_member_old [=[
  static constexpr double kObjectiveWeightCap = 64.0;
]=])
    set(_fj_mp_member_new [=[
  static constexpr double kObjectiveWeightCap = 64.0;

 public:
  // mip-heuristics (#367): cuOpt's per-lane tabu and move sampling.  The
  // default is upstream's search, draw for draw.
  struct MovePolicy {
    // Above 0, tabu: each move draws a tenure uniformly in
    // [tabuTenureMin, tabuTenureMax) (cuOpt's `pcgenerator_t::uniform` is
    // half-open); a decrease forbids increasing for the tenure and
    // decreasing again for half of it, an increase the reverse
    // (`tabu_tenure_min`, `tabu_tenure_max`).
    size_t tabuTenureMin = 0;
    size_t tabuTenureMax = 0;
    // Good columns sampled per step while a row is violated, and while none
    // is (`mtm_viol_samples`, `mtm_sat_samples`, one column per row
    // cuOpt samples).  0: upstream's `maxMovesToEvaluate`.
    size_t violatedSamples = 0;
    size_t satisfiedSamples = 0;
    // Above 0, the local-minimum row scan visits at most this many entries
    // from a random one, each kept with probability this / (entries x mean
    // column degree) when that is below 1 (`nnz_samples`).  0: the row.
    size_t nnzSamples = 0;
    // A column above `degreeCap` entries is skipped, in the good-column
    // sample and the row scan, with probability 1 - cap / its degree
    // (`degree_balance_mtm`).
    bool degreeBalance = false;
    // Above 0, cuOpt's infeasible kick (#380; `infeasible_kick`): before
    // this search's first feasible point, at a local minimum whose count
    // since the total violation last improved is a positive multiple of
    // `kickInterval`, a directed kick when `directedKick` (the column of a
    // random violated row that best meets it), else or failing that
    // max(1, `kickVars`) random columns of random violated rows set
    // uniformly in their bounds (`infeasible_kick_interval`,
    // `infeasible_kick_vars`, `use_directed_infeasible_kick`).
    size_t kickInterval = 0;
    size_t kickVars = 0;
    bool directedKick = false;
    // Above 0, cuOpt's infeasible checkpoint (#381;
    // `track_infeasible_checkpoint`): after this many local minima without
    // a better total violation, one worse than the best by more than
    // `restoreDegrade` restores the checkpoint, at most `kRestoreMaxStreak`
    // times per improvement; before the first feasible point, a search that
    // exhausted them and waited `restartWindow()` local minima randomizes,
    // soft (the checkpoint, `kSoftRestartFraction` of its columns redrawn)
    // when `softRestart`, else hard (every column)
    // (`infeasible_restart_window`, `infeasible_restart_degrade_ratio`; the
    // seed's parity).
    size_t restoreWindow = 0;
    double restoreDegrade = 1.0;
    bool softRestart = false;
    // Above 0, cuOpt's feasible-stall perturbation (#382; `perturb`,
    // `should_perturb`): a step with no row violated and more than this
    // many steps since this search's best (or its last perturbation) is a
    // local minimum that goes back to the best point and redraws
    // min(`kPerturbEscalateCap`, `kPerturbVars` + streak) random objective
    // columns in their bounds, the streak counting perturbations since the
    // best (`perturb_interval`).
    size_t perturbInterval = 0;
  };
  // One column's tabu marks, in `moveClock` steps; `size_t(-1)` for a
  // direction it never moved in.
  struct TabuMarks {
    size_t lastIncrease;
    size_t lastDecrease;
    size_t noIncreaseUntil;
    size_t noDecreaseUntil;
  };
  // A directed kick that found its column (#380): the row it drew, and the
  // column's value before and after.
  struct DirectedKick {
    uint32_t row;
    uint32_t var;
    double from;
    double to;
  };

 private:
  MovePolicy movePolicy;
  // cuOpt's `iterations`: one tick per solve-loop step, before its move.
  size_t moveClock = 0;
  std::vector<size_t> tabuLastIncrease;
  std::vector<size_t> tabuLastDecrease;
  std::vector<size_t> tabuNoIncreaseUntil;
  std::vector<size_t> tabuNoDecreaseUntil;
  // cuOpt's mean reverse degree (nonzeros / columns) and its degree-balance
  // cap, max(512, ceil(32 x mean)); set by `setMovePolicy`.
  double meanColumnDegree = 0.0;
  size_t degreeCap = 0;
  static constexpr size_t kDegreeCapFloor = 512;
  static constexpr double kDegreeCapPerMean = 32.0;
  // Whether this step's selection reached the local-minimum branch.
  bool stepAtLocalMinimum = false;
  // cuOpt's `best_infeasible_severity` and `iters_since_infeasible_improve`
  // (#380): the least total violation at a local minimum of this search's
  // infeasible stretch, and the local minima since it last fell.
  double bestInfeasibleSeverity = std::numeric_limits<double>::infinity();
  size_t itersSinceInfeasibleImprove = 0;
  size_t nKicks = 0;
  size_t nDirectedKicks = 0;
  DirectedKick lastDirected = DirectedKick{UINT_MAX, UINT_MAX, 0.0, 0.0};
  // A random kick's picks, drawn before any is applied (#380).
  std::vector<std::pair<uint32_t, double>> kickPicks;
  // cuOpt's `randomize_variable` bound clamp.
  static constexpr double kKickValueCap = 1e7;
  // cuOpt's infeasible checkpoint (#381): `restores_since_improvement`,
  // `checkpoint_severity` and `h_best_infeasible_assignment` (empty for
  // none), and this search's restores and randomized restarts.
  size_t restoresSinceImprove = 0;
  double checkpointSeverity = std::numeric_limits<double>::infinity();
  std::vector<double> checkpoint;
  size_t nRestores = 0;
  size_t nRestarts = 0;
  // cuOpt's `infeasible_restart_max_streak`, `infeasible_checkpoint_
  // refresh_ratio`, `restart_window_nnz_scale`, `restart_window_scale_max`
  // and `restart_window_multiple`, and its soft restart's 0.3.
  static constexpr size_t kRestoreMaxStreak = 20;
  static constexpr double kCheckpointRefresh = 0.99;
  static constexpr size_t kRestartNnzScale = 80000;
  static constexpr size_t kRestartScaleMax = 4;
  static constexpr size_t kRestartMultiple = 4;
  static constexpr double kSoftRestartFraction = 0.3;
  // cuOpt's feasible-stall perturbation (#382): `iterations_since_best` (in
  // steps, cuOpt's iterations), `perturb_streak`, `h_best_assignment`
  // (empty before a best, and with no perturbation set), the objective
  // columns it draws from (`h_objective_vars`, in index order at each fresh
  // search) and this search's perturbations.
  size_t stepsSinceBest = 0;
  size_t perturbStreak = 0;
  std::vector<double> bestAssignment;
  std::vector<uint32_t> objectiveVars;
  size_t nPerturbs = 0;
  // cuOpt's `perturb_vars` and `perturb_escalate_cap`.
  static constexpr size_t kPerturbVars = 2;
  static constexpr size_t kPerturbEscalateCap = 24;
]=])
    set(_fj_mp_api_old [=[
  double currentObjectiveWeight() const { return objectiveWeight; }
]=])
    set(_fj_mp_api_new [=[
  double currentObjectiveWeight() const { return objectiveWeight; }

  // mip-heuristics (#367): this solver's move policy, from its next search
  // on.  Call after the columns and rows are added and before a `solve`
  // that does not resume; it clears the tabu marks, the clock, the kicks'
  // progress (#380), the checkpoint with its restore and restart counts
  // (#381) and the perturbation's best, streak and count (#382).
  void setMovePolicy(const MovePolicy& policy) {
    movePolicy = policy;
    const size_t nVars = problem.vars.size();
    meanColumnDegree =
        nVars > 0 ? double(problem.nNonzeros) / double(nVars) : 0.0;
    // A local copy: binding a `static constexpr` member to `std::max`'s
    // reference odr-uses it in C++11, which this header builds as.
    const size_t capFloor = kDegreeCapFloor;
    degreeCap = std::max(
        capFloor,
        static_cast<size_t>(std::ceil(kDegreeCapPerMean * meanColumnDegree)));
    if (tabuOn()) {
      tabuLastIncrease.resize(nVars);
      tabuLastDecrease.resize(nVars);
      tabuNoIncreaseUntil.resize(nVars);
      tabuNoDecreaseUntil.resize(nVars);
    } else {
      tabuLastIncrease.clear();
      tabuLastDecrease.clear();
      tabuNoIncreaseUntil.clear();
      tabuNoDecreaseUntil.clear();
    }
    kickPicks.clear();
    kickPicks.reserve(std::max(size_t{1}, policy.kickVars));
    if (policy.restoreWindow > 0) checkpoint.reserve(nVars);
    if (policy.perturbInterval > 0) {
      bestAssignment.reserve(nVars);
      objectiveVars.reserve(nVars);
    }
    clearMoveState();
  }

  // Read by the tests (#367, #380, #381, #382): the clock, a column's marks,
  // the good-column sample size the next step takes, this search's kicks
  // (all, and the directed ones that found a column, with the last of
  // those), its checkpoint restores, randomized restarts and perturbations,
  // and a column's current value; and the move policy set (#385).
  size_t currentMoveClock() const { return moveClock; }
  const MovePolicy& movePolicyInUse() const { return movePolicy; }
  size_t numPerturbs() const { return nPerturbs; }
  size_t numRestores() const { return nRestores; }
  size_t numRestarts() const { return nRestarts; }
  size_t numKicks() const { return nKicks; }
  size_t numDirectedKicks() const { return nDirectedKicks; }
  DirectedKick lastDirectedKick() const { return lastDirected; }
  double incumbentValue(int idx) const {
    return problem.incumbentAssignment[idx];
  }
  TabuMarks tabuMarks(int idx) const {
    return TabuMarks{tabuLastIncrease[idx], tabuLastDecrease[idx],
                     tabuNoIncreaseUntil[idx], tabuNoDecreaseUntil[idx]};
  }
  size_t goodSampleSize() const {
    const size_t size = problem.violatedConstraints.empty()
                            ? movePolicy.satisfiedSamples
                            : movePolicy.violatedSamples;
    return size > 0 ? size : maxMovesToEvaluate;
  }
]=])
    set(_fj_mp_reset_old [=[
    exchangeStep = 0;
    nExchangeMoves = 0;
  }
]=])
    set(_fj_mp_reset_new [=[
    exchangeStep = 0;
    nExchangeMoves = 0;
    clearMoveState();  // mip-heuristics (#367, #380)
  }
]=])
    set(_fj_mp_clock_old [=[
      uint32_t var = selectVariable();
]=])
    set(_fj_mp_clock_new [=[
      moveClock += 1;  // mip-heuristics (#367)
      stepsSinceBest += 1;  // mip-heuristics (#382)
      uint32_t var = selectVariable();
]=])
    # cuOpt's incumbent gate (`update.hpp`) records the best point and
    # clears the steps since it and the perturbation streak (#382).
    set(_fj_mp_best_old [=[
          bestObjective = problem.incumbentObjective;
]=])
    set(_fj_mp_best_new [=[
          bestObjective = problem.incumbentObjective;
          recordBest();  // mip-heuristics (#382)
]=])
    # The periodic exchange asked whether the good set was non-empty, which
    # was whether selection skipped the local-minimum branch; a filtered
    # sample can now reach it with a non-empty set, so it asks that.
    set(_fj_mp_periodic_old [=[
    const bool hadGood = !goodVarsSet.empty();
    const uint32_t var = selectScalarVariable();
    // `UINT_MAX` is upstream's "no move" (a sample of only -inf scores),
    // which ends the solve; it has no move to score against.
    if (periodic && hadGood && var != UINT_MAX &&
]=])
    set(_fj_mp_periodic_new [=[
    const uint32_t var = selectScalarVariable();
    // `UINT_MAX` is upstream's "no move" (a sample of only -inf scores),
    // which ends the solve; it has no move to score against.
    if (periodic && !stepAtLocalMinimum && var != UINT_MAX &&
]=])
    set(_fj_mp_sample_old [=[
  uint32_t selectScalarVariable() {
    if (!goodVarsSet.empty()) {
      if (std::uniform_real_distribution<double>(0., 1.)(rng) <
          randomVarProbability)
        return goodVarsSet[rng() % goodVarsSet.size()];

      auto sampleSize = std::min(maxMovesToEvaluate, goodVarsSet.size());
      totalEffort += sampleSize;

      double bestScore = -std::numeric_limits<double>::infinity();
      uint32_t bestVar = UINT_MAX;
      for (size_t i = 0; i < sampleSize; i++) {
        auto setidx = rng() % goodVarsSet.size();
        auto varIdx = goodVarsSet[setidx];
        Move move = bestMove(varIdx);
        if (move.score > bestScore) {
          bestScore = move.score;
          bestVar = varIdx;
        }
      }
      return bestVar;
    }

    // Local minimum, update weights.
    updateWeights();
]=])
    set(_fj_mp_sample_new [=[
  uint32_t selectScalarVariable() {
    stepAtLocalMinimum = false;  // mip-heuristics (#367)
    // mip-heuristics (#382): a perturbation step is a local minimum.
    const bool perturbing = perturbDue();
    if (!perturbing && !goodVarsSet.empty()) {
      // mip-heuristics (#367): the random walk is upstream's, which cuOpt
      // has none of; under tabu, a forbidden pick goes on to the sample.
      if (std::uniform_real_distribution<double>(0., 1.)(rng) <
          randomVarProbability) {
        const uint32_t pick = goodVarsSet[rng() % goodVarsSet.size()];
        if (!tabuOn() || !tabuForbids(pick, bestMove(pick).value, false))
          return pick;
      }

      // mip-heuristics (#367): the policy's sample size, tabu filter and
      // degree balance; with none, upstream's 25 and no filter.
      auto sampleSize = std::min(goodSampleSize(), goodVarsSet.size());
      totalEffort += sampleSize;

      double bestScore = -std::numeric_limits<double>::infinity();
      uint32_t bestVar = UINT_MAX;
      for (size_t i = 0; i < sampleSize; i++) {
        auto setidx = rng() % goodVarsSet.size();
        auto varIdx = goodVarsSet[setidx];
        if (degreeBalanceSkips(varIdx)) continue;
        Move move = bestMove(varIdx);
        if (tabuForbids(varIdx, move.value, false)) continue;
        if (move.score > bestScore) {
          bestScore = move.score;
          bestVar = varIdx;
        }
      }
      // A sample the policy filtered to nothing is cuOpt's step with no
      // improving move: a local minimum.  Unfiltered, upstream's (a sample
      // of only -inf scores ends the solve).
      if (bestVar != UINT_MAX || !filtersMoves()) return bestVar;
    }

    // Local minimum, update weights.
    stepAtLocalMinimum = true;  // mip-heuristics (#367)
    updateWeights();
    trackInfeasibleProgress();  // mip-heuristics (#380)
    if (perturbing) perturb();  // mip-heuristics (#382)
]=])
    # cuOpt runs no 2-opt on a perturbation step (#382).
    set(_fj_mp_lmexchange_old [=[
    if (!exchangeSeen.empty() && tryExchange(0.0)) return kExchangeMoved;
]=])
    set(_fj_mp_lmexchange_new [=[
    // mip-heuristics (#382): none on a perturbation step, as cuOpt's.
    if (!perturbing && !exchangeSeen.empty() && tryExchange(0.0))
      return kExchangeMoved;
]=])
    set(_fj_mp_scan_old [=[
      double bestScore = -std::numeric_limits<double>::infinity();
      uint32_t bestVarIdx = UINT_MAX;

      for (auto& cell : constraint.coeffs) {
]=])
    set(_fj_mp_scan_new [=[
      // mip-heuristics (#367): the policy's bounded, filtered scan.
      if (filtersRowScan()) return localMinimumColumn(constraint);

      double bestScore = -std::numeric_limits<double>::infinity();
      uint32_t bestVarIdx = UINT_MAX;

      for (auto& cell : constraint.coeffs) {
]=])
    set(_fj_mp_move_old [=[
  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
  void moveVariable(uint32_t varIdx, double newValue) {
]=])
    set(_fj_mp_move_new [=[
  bool tabuOn() const { return movePolicy.tabuTenureMax > 0; }
  bool filtersMoves() const { return tabuOn() || movePolicy.degreeBalance; }
  bool filtersRowScan() const {
    return filtersMoves() || movePolicy.nnzSamples > 0;
  }

  // The clock, the tabu marks, the kicks' progress, the checkpoint and the
  // perturbation's state, as a fresh search's.
  void clearMoveState() {
    moveClock = 0;
    std::fill(tabuLastIncrease.begin(), tabuLastIncrease.end(), SIZE_MAX);
    std::fill(tabuLastDecrease.begin(), tabuLastDecrease.end(), SIZE_MAX);
    std::fill(tabuNoIncreaseUntil.begin(), tabuNoIncreaseUntil.end(), 0);
    std::fill(tabuNoDecreaseUntil.begin(), tabuNoDecreaseUntil.end(), 0);
    resetCheckpoint();
    restoresSinceImprove = 0;
    nKicks = 0;
    nDirectedKicks = 0;
    lastDirected = DirectedKick{UINT_MAX, UINT_MAX, 0.0, 0.0};
    nRestores = 0;
    nRestarts = 0;
    stepsSinceBest = 0;
    perturbStreak = 0;
    bestAssignment.clear();
    nPerturbs = 0;
    objectiveVars.clear();
    if (movePolicy.perturbInterval > 0) {
      for (size_t idx = 0; idx < problem.vars.size(); ++idx)
        if (problem.vars[idx].objectiveCoeff != 0.0)
          objectiveVars.push_back(uint32_t(idx));
    }
  }

  // cuOpt's `reset_infeasible_checkpoint`.  It leaves the restore count,
  // but with the best back at infinity the next infeasible local minimum
  // improves on it and clears that too, as cuOpt's does.
  void resetCheckpoint() {
    checkpoint.clear();
    bestInfeasibleSeverity = std::numeric_limits<double>::infinity();
    checkpointSeverity = std::numeric_limits<double>::infinity();
    itersSinceInfeasibleImprove = 0;
  }

  // cuOpt's `track_infeasible_checkpoint` (#380, #381), at every local
  // minimum after the weights move: with no row violated the checkpoint
  // resets; a total violation (cuOpt's severity: unweighted, over the
  // violated rows) below the best so far restarts the count and the
  // restores, and snapshots the point when it is below the checkpoint's by
  // `kCheckpointRefresh`.  Else, before this search's first feasible point,
  // the count's positive multiples of `kickInterval` kick, and a search
  // whose restores are exhausted and whose count reached `restartWindow()`
  // randomizes; the count goes on; and past `restoreWindow` local minima a
  // severity worse than the best by more than `restoreDegrade` restores the
  // checkpoint, unless the restores are exhausted.  The restore is not
  // gated on a feasible point, as cuOpt's is not.
  //
  // Deviation: cuOpt raises the count only after its exhausted-restores
  // return, and a restore zeroes it, so after the last restore the count is
  // stuck at 0 until the severity improves, and the randomized restart,
  // which needs it at `restartWindow()`, can never fire (nor the kicks).
  // Here the count goes up before that return, which is cuOpt's evident
  // intent and its order until the restores run out.  Rejected reading: a
  // second count only the restart reads, state cuOpt has none of.
  void trackInfeasibleProgress() {
    if (movePolicy.kickInterval == 0 && movePolicy.restoreWindow == 0)
      return;
    const std::vector<uint32_t>& violated = problem.violatedConstraints;
    if (violated.empty()) {
      resetCheckpoint();
      return;
    }
    double severity = 0.0;
    for (uint32_t cIdx : violated) {
      Constraint& c = problem.constraints[cIdx];
      severity -= c.score(c.incumbentLhs);
    }
    totalEffort += violated.size();
    if (severity < bestInfeasibleSeverity) {
      bestInfeasibleSeverity = severity;
      itersSinceInfeasibleImprove = 0;
      restoresSinceImprove = 0;
      if (movePolicy.restoreWindow > 0 &&
          severity < checkpointSeverity * kCheckpointRefresh) {
        checkpoint = problem.incumbentAssignment;
        checkpointSeverity = severity;
        totalEffort += checkpoint.size();
      }
      return;
    }
    if (bestObjective == std::numeric_limits<double>::infinity()) {
      if (movePolicy.kickInterval > 0 && itersSinceInfeasibleImprove > 0 &&
          itersSinceInfeasibleImprove % movePolicy.kickInterval == 0)
        infeasibleKick();
      if (movePolicy.restoreWindow > 0 &&
          itersSinceInfeasibleImprove >= restartWindow() &&
          restoresSinceImprove >= kRestoreMaxStreak) {
        randomizedRestart();
        return;
      }
    }
    itersSinceInfeasibleImprove += 1;
    if (movePolicy.restoreWindow == 0) return;
    if (restoresSinceImprove >= kRestoreMaxStreak) return;
    if (itersSinceInfeasibleImprove < movePolicy.restoreWindow) return;
    // The severity is the local minimum's, from before any kick, as cuOpt's.
    if (severity <= bestInfeasibleSeverity * movePolicy.restoreDegrade)
      return;
    if (checkpoint.empty()) return;
    problem.incumbentAssignment = checkpoint;
    totalEffort += checkpoint.size();
    rebuildFromAssignment();
    nRestores += 1;
    restoresSinceImprove += 1;
    itersSinceInfeasibleImprove = 0;
  }

  // cuOpt's restart threshold, `restart_window_multiple x window x
  // min(restart_window_scale_max, 1 + nnz / restart_window_nnz_scale)`.
  // The nonzeros are this solver's, a caller's cutoff row included, as the
  // mean column degree's are (#367): a reading of cuOpt's model nnz.
  size_t restartWindow() const {
    // Local copies: `std::min` binds by reference, which would odr-use the
    // C++11 members that have no out-of-class definition.
    const size_t scaleMax = kRestartScaleMax;
    const size_t scale =
        std::min(scaleMax, 1 + (problem.nNonzeros / kRestartNnzScale));
    return kRestartMultiple * movePolicy.restoreWindow * scale;
  }

  // cuOpt's randomized restart: soft, from the checkpoint with each column
  // redrawn with probability `kSoftRestartFraction` (the draw, then the
  // value's, per column in order); hard, every column redrawn.  Then the
  // checkpoint and the restores reset.
  void randomizedRestart() {
    const bool soft = movePolicy.softRestart && !checkpoint.empty();
    if (soft) problem.incumbentAssignment = checkpoint;
    const size_t nVars = problem.vars.size();
    for (size_t idx = 0; idx < nVars; ++idx) {
      if (!soft || std::uniform_real_distribution<double>(0., 1.)(rng) <
                       kSoftRestartFraction)
        problem.incumbentAssignment[idx] = randomValue(uint32_t(idx));
    }
    totalEffort += nVars;
    rebuildFromAssignment();
    resetCheckpoint();
    restoresSinceImprove = 0;
    nRestarts += 1;
  }

  // cuOpt's incumbent gate (#382): a new best clears the steps since it and
  // the streak, and, with a perturbation set, is kept to go back to.
  void recordBest() {
    stepsSinceBest = 0;
    perturbStreak = 0;
    if (movePolicy.perturbInterval == 0) return;
    bestAssignment = problem.incumbentAssignment;
    totalEffort += bestAssignment.size();
  }

  // cuOpt's `should_perturb`: no row violated and more steps since the best
  // than the interval.  The count restarts here, so the next perturbation
  // waits a full interval.  cuOpt finds this step's move first and then
  // drops it; it is not searched for here, a reading that changes only
  // which draws the step takes and the effort that search would charge.
  bool perturbDue() {
    if (movePolicy.perturbInterval == 0 ||
        !problem.violatedConstraints.empty() ||
        stepsSinceBest <= movePolicy.perturbInterval)
      return false;
    stepsSinceBest = 0;
    return true;
  }

  // cuOpt's `perturb`, after the weights move and the checkpoint resets:
  // back to the best point, then min(`kPerturbEscalateCap`, max(1,
  // `kPerturbVars` + streak)) distinct random objective columns, each
  // redrawn as a random kick draws (`randomValue`), and the LHSs, moves and
  // good set rebuilt; the step goes on to its local-minimum move.  cuOpt
  // shuffles every objective column and takes the first ones; a partial
  // Fisher-Yates over `objectiveVars` draws the same uniform ordered sample,
  // and in place, so the next one starts from this order.  Left out (#382):
  // cuOpt's shared-incumbent adoption; the LP polish of a feasible point its
  // polish lanes run before they perturb (`apply_lp_polish`; this FJ has no
  // LP); and its continuous (radius-bounded, objective-directed) and
  // categorical variants, which it turns on only on an all-continuous
  // objective over certified big-M geometry.
  void perturb() {
    if (!bestAssignment.empty()) {
      problem.incumbentAssignment = bestAssignment;
      totalEffort += bestAssignment.size();
    }
    // Local copies: `std::min` and `std::max` bind by reference, which
    // would odr-use the C++11 members that have no out-of-class definition.
    const size_t cap = kPerturbEscalateCap;
    const size_t base = kPerturbVars;
    const size_t kick = std::min(cap, std::max(size_t{1}, base + perturbStreak));
    const size_t nObj = objectiveVars.size();
    const size_t picks = std::min(kick, nObj);
    for (size_t i = 0; i < picks; ++i)
      std::swap(objectiveVars[i], objectiveVars[i + rng() % (nObj - i)]);
    for (size_t i = 0; i < picks; ++i) {
      const uint32_t idx = objectiveVars[i];
      problem.incumbentAssignment[idx] = randomValue(idx);
    }
    totalEffort += picks;
    perturbStreak += 1;
    nPerturbs += 1;
    rebuildFromAssignment();
  }

  // The LHSs, violated rows, objective, moves and good set from
  // `problem.incumbentAssignment` as it now stands, as `init` builds them
  // (cuOpt's `recompute_slack` and `invalidate_mtm_cache`).  The weights,
  // tabu marks and objective weight stay.
  void rebuildFromAssignment() {
    problem.resetIncumbent(nullptr);
    totalEffort += problem.nNonzeros;
    goodVarsSet.clear();
    std::fill(goodVarsSetIdx.begin(), goodVarsSetIdx.end(), -1);
    for (size_t i = 0; i < problem.vars.size(); i += 1) resetMoves(i);
  }

  // cuOpt's `infeasible_kick`.  Directed: over a random violated row, each
  // column's value that moves the row's LHS by what it lacks, an integer's
  // rounded away from its value, clamped to its bounds; of those that move
  // the LHS toward the RHS by more than the violation tolerance, the one
  // that leaves the least gap.  Random, or a directed kick that found none:
  // max(1, `kickVars`) draws of a random violated row, a random column of
  // it and a value uniform in its bounds clamped to +-`kKickValueCap`
  // (rounded for an integer), all drawn before any is applied, since cuOpt
  // recomputes its violated set only after.  The columns move as a move
  // does, without the tabu record, which cuOpt's kick skips.
  void infeasibleKick() {
    const std::vector<uint32_t>& violated = problem.violatedConstraints;
    if (violated.empty()) return;
    nKicks += 1;
    if (movePolicy.directedKick) {
      const uint32_t rowIdx = violated[rng() % violated.size()];
      const Constraint& row = problem.constraints[rowIdx];
      const double lacks = row.rhs - row.incumbentLhs;
      const double gap = std::fabs(lacks);
      const double toward = lacks > 0.0 ? 1.0 : -1.0;
      totalEffort += row.coeffs.size();
      double bestError = std::numeric_limits<double>::infinity();
      uint32_t bestVar = UINT_MAX;
      double bestValue = 0.0;
      for (const IdxCoeff& cell : row.coeffs) {
        if (cell.coeff == 0.0) continue;
        const Var& var = problem.vars[cell.idx];
        const double old = problem.incumbentAssignment[cell.idx];
        double value = old + lacks / cell.coeff;
        if (var.vartype == VarType::Integer)
          value = value > old ? std::ceil(value) : std::floor(value);
        value = std::min(std::max(value, var.lb), var.ub);
        const double progress = toward * cell.coeff * (value - old);
        if (progress <= problem.rowTolerance()) continue;
        const double error = std::fabs(progress - gap);
        if (error < bestError) {
          bestError = error;
          bestVar = cell.idx;
          bestValue = value;
        }
      }
      if (bestVar != UINT_MAX) {
        nDirectedKicks += 1;
        lastDirected = DirectedKick{rowIdx, bestVar,
                                    problem.incumbentAssignment[bestVar],
                                    bestValue};
        kickVariable(bestVar, bestValue);
        return;
      }
    }
    kickPicks.clear();
    const size_t picks = std::max(size_t{1}, movePolicy.kickVars);
    for (size_t k = 0; k < picks; ++k) {
      const Constraint& row =
          problem.constraints[violated[rng() % violated.size()]];
      if (row.coeffs.empty()) continue;
      const uint32_t idx = row.coeffs[rng() % row.coeffs.size()].idx;
      kickPicks.emplace_back(idx, randomValue(idx));
    }
    for (const auto& pick : kickPicks) kickVariable(pick.first, pick.second);
  }

  // cuOpt's `randomize_variable`.  The draw is lo + u (hi - lo), as cuOpt's
  // `uniform` is, which stays defined when a bound beyond the cap puts lo
  // above hi; the clamp to the bounds then takes it back in.
  double randomValue(uint32_t idx) {
    const Var& var = problem.vars[idx];
    // A local copy: `std::min` binds by reference, which would odr-use the
    // C++11 member that has no out-of-class definition.
    const double cap = kKickValueCap;
    const double lo = std::max(var.lb, -cap);
    const double hi = std::min(var.ub, cap);
    double value =
        lo + std::uniform_real_distribution<double>(0., 1.)(rng) * (hi - lo);
    if (var.vartype == VarType::Integer) value = std::round(value);
    return std::min(std::max(value, var.lb), var.ub);
  }

  // `moveVariable` without the tabu record.
  void kickVariable(uint32_t varIdx, double newValue) {
    totalEffort += problem.setValue(varIdx, newValue, [&](LhsModification mod) {
      forEachMove(mod.varIdx, [&](Move& m) { modifyMove(mod, problem, m); });
      updateGoodMoves(mod.varIdx);
    });
    resetMoves(varIdx);
  }

  // cuOpt's `tabu_check` for moving `varIdx` to `value`, `localMinimum` its
  // relaxed form: only reversing the previous step's move is forbidden.  A
  // move to the current value counts as an increase, as cuOpt's delta 0
  // does.  A column never moved in a direction has `SIZE_MAX` there, whose
  // `+ 1` wraps to 0, which the clock never is during a solve.  Deviation:
  // cuOpt starts those marks at 0 with its clock at 0, so its relaxed check
  // forbids every unmoved column at its first step; that one-step artifact
  // is not reproduced.
  bool tabuForbids(uint32_t varIdx, double value, bool localMinimum) const {
    if (!tabuOn()) return false;
    const bool decrease = value < problem.incumbentAssignment[varIdx];
    if (localMinimum) {
      const size_t opposite =
          decrease ? tabuLastIncrease[varIdx] : tabuLastDecrease[varIdx];
      return moveClock == opposite + 1;
    }
    const size_t until =
        decrease ? tabuNoDecreaseUntil[varIdx] : tabuNoIncreaseUntil[varIdx];
    return moveClock < until;
  }

  // cuOpt's tabu update at every applied move (`update.hpp`), the tenure
  // from this solver's rng.
  void recordTabu(uint32_t varIdx, double newValue) {
    if (!tabuOn()) return;
    const size_t span = movePolicy.tabuTenureMax > movePolicy.tabuTenureMin
                            ? movePolicy.tabuTenureMax - movePolicy.tabuTenureMin
                            : 1;
    const size_t tenure = movePolicy.tabuTenureMin + rng() % span;
    if (newValue > problem.incumbentAssignment[varIdx]) {
      tabuLastIncrease[varIdx] = moveClock;
      tabuNoDecreaseUntil[varIdx] = moveClock + tenure;
      tabuNoIncreaseUntil[varIdx] = moveClock + tenure / 2;
    } else {
      tabuLastDecrease[varIdx] = moveClock;
      tabuNoIncreaseUntil[varIdx] = moveClock + tenure;
      tabuNoDecreaseUntil[varIdx] = moveClock + tenure / 2;
    }
  }

  // cuOpt's `degree_balance_mtm` skip; it draws only for a column above
  // the cap, as cuOpt's does.
  bool degreeBalanceSkips(uint32_t varIdx) {
    if (!movePolicy.degreeBalance) return false;
    const size_t degree = problem.vars[varIdx].coeffs.size();
    if (degree <= degreeCap) return false;
    return std::uniform_real_distribution<double>(0., 1.)(rng) >
           double(degreeCap) / double(degree);
  }

  // cuOpt's local-minimum move, `find_mtm_move_viol(1, localmin)`, in
  // HiGHS's scoring: over the violated row `constraint`, at most
  // `nnzSamples` entries from a random one when it is wider, each kept with
  // cuOpt's pick probability, degree-balanced and under the relaxed tabu,
  // the best move's column whatever its score.  Upstream's row scan
  // otherwise.  A scan that keeps nothing takes a random column of the row,
  // upstream's random cell (cuOpt's applies a zero move to column 0).
  uint32_t localMinimumColumn(const Constraint& constraint) {
    const std::vector<IdxCoeff>& coeffs = constraint.coeffs;
    const size_t width = coeffs.size();
    const size_t cap =
        movePolicy.nnzSamples > 0 ? movePolicy.nnzSamples : width;
    const size_t visit = std::min(width, cap);
    const size_t start = visit == width ? 0 : rng() % width;
    double keep = 1.0;
    const double nnzSum = double(visit) * meanColumnDegree;
    if (movePolicy.nnzSamples > 0 && nnzSum > double(movePolicy.nnzSamples))
      keep = double(movePolicy.nnzSamples) / nnzSum;

    double bestScore = -std::numeric_limits<double>::infinity();
    uint32_t bestVarIdx = UINT_MAX;
    for (size_t q = 0, p = start; q < visit;
         q += 1, p = p + 1 == width ? 0 : p + 1) {
      const uint32_t idx = coeffs[p].idx;
      if (degreeBalanceSkips(idx)) continue;
      if (keep < 1.0 &&
          std::uniform_real_distribution<double>(0., 1.)(rng) > keep)
        continue;
      Move move = bestMove(idx);
      if (tabuForbids(idx, move.value, true)) continue;
      if (move.score > bestScore) {
        bestScore = move.score;
        bestVarIdx = idx;
      }
    }
    if (bestVarIdx != UINT_MAX) return bestVarIdx;
    return coeffs[rng() % width].idx;
  }

  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
  void moveVariable(uint32_t varIdx, double newValue) {
    recordTabu(varIdx, newValue);  // mip-heuristics (#367)
]=])
    set(_fj_mp_exchange_old [=[
        if (problem.incumbentAssignment[off] >= 0.5 &&
            problem.vars[off].lb <= 0.0)
          exchangeOffs.push_back(off);
        const uint32_t on = exchangeMembers[begin + (onStart + i) % width];
        if (problem.incumbentAssignment[on] < 0.5 && problem.vars[on].ub >= 1.0)
          exchangeOns.push_back(on);
]=])
    set(_fj_mp_exchange_new [=[
        // mip-heuristics (#367): cuOpt's relaxed tabu on both members.
        if (problem.incumbentAssignment[off] >= 0.5 &&
            problem.vars[off].lb <= 0.0 && !tabuForbids(off, 0.0, true))
          exchangeOffs.push_back(off);
        const uint32_t on = exchangeMembers[begin + (onStart + i) % width];
        if (problem.incumbentAssignment[on] < 0.5 &&
            problem.vars[on].ub >= 1.0 && !tabuForbids(on, 1.0, true))
          exchangeOns.push_back(on);
]=])
    set(_fj_mp_exdoc_old [=[
  // `kExchangeMaxPairs` scored per call.  Deviations: HiGHS's FJ has no
  // tabu, so cuOpt's tabu filter and its age and objective tie-breaks are
  // absent and the first best score wins; a column is moved only within its
]=])
    set(_fj_mp_exdoc_new [=[
  // `kExchangeMaxPairs` scored per call.  cuOpt's relaxed tabu filters the
  // members under a tabu `MovePolicy` (#367).  Deviations: cuOpt's age and
  // objective tie-breaks are absent and the first best score wins; a column
  // is moved only within its
]=])
    set(_fj_mp_tolerance_old [=[
  Problem(double equalityTolerance, double violationTolerance)
]=])
    set(_fj_mp_tolerance_new [=[
  // mip-heuristics (#380): the violation tolerance, read by the kicks.
  double rowTolerance() const { return violationTolerance; }

  Problem(double equalityTolerance, double violationTolerance)
]=])
    foreach(_a member api reset clock best periodic sample lmexchange scan move exchange exdoc tolerance)
        string(FIND "${FJ_MP}" "${_fj_mp_${_a}_old}" _fj_mp_${_a}_at)
        if(_fj_mp_${_a}_at EQUAL -1)
            message(FATAL_ERROR
                "feasibilityjump.hh patch failed: the #367 anchor '${_a}' no "
                "longer matches (upstream reformat?). Re-anchor the block. "
                "${CLEAN_REBUILD}")
        endif()
        string(REPLACE "${_fj_mp_${_a}_old}" "${_fj_mp_${_a}_new}" FJ_MP "${FJ_MP}")
    endforeach()
    file(WRITE "${MIP_DIR}/feasibilityjump.hh" "${FJ_MP}")
    message(STATUS "Applied move-policy patch to feasibilityjump.hh")
else()
    message(STATUS "Move-policy patch already applied to feasibilityjump.hh, skipping")
endif()

# --- FeasibilityJump: cuOpt's fundamental-cycle pivot (#384) ---
# cuOpt's network-simplex move on the tree its fixed-charge network start
# kept (`cpu/starts/network.cpp` `try_fundamental_cycle_pivot`, called at
# the top of each iteration in `cpu/loop.cpp`; lanes 3, 5, 10 and 13 in
# `portfolio.cpp`).  `setNetworkBasis` hands the solver that tree; once the
# search has been feasible and no row is violated, each step first tries a
# pivot, which replaces the step's move when it is applied.  With no basis
# set the solver is upstream's, draw for draw.  Pinned by
# `tests/test_fj_network_pivot.cpp`.
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_NP)
string(FIND "${FJ_NP}" "void setNetworkBasis(" _fj_np_found)
if(_fj_np_found EQUAL -1)
    set(_fj_np_api_old [=[
  size_t numPerturbs() const { return nPerturbs; }
]=])
    set(_fj_np_api_new [=[
  size_t numPerturbs() const { return nPerturbs; }

  // mip-heuristics (#384): the tree a fixed-charge network start kept, for
  // cuOpt's fundamental-cycle pivot.  Arc `e` opens through column `binary`
  // and carries column `flow` from node `source` to node `target`, at most
  // `capacity`; `fix` and `unit` are its costs.  `inTree[e]` marks a tree
  // arc.  Node `v`'s arcs, inert and forbidden ones left out, are
  // `adjacency[adjacencyStart[v] .. adjacencyStart[v + 1])`.  `closedArcs`
  // are the non-tree ones of those whose ends lie in one tree component,
  // the pivot's entering candidates.
  struct NetworkArc {
    uint32_t binary;
    uint32_t flow;
    int source;
    int target;
    double capacity;
    double fix;
    double unit;
  };
  struct NetworkBasis {
    std::vector<NetworkArc> arcs;
    std::vector<uint8_t> inTree;
    std::vector<int> adjacencyStart;
    std::vector<int> adjacency;
    std::vector<int> closedArcs;
  };

  // Arm the pivot on `basis`, over the model already added; `temperature`
  // above 0 also takes a non-improving pivot by annealing (cuOpt's
  // `network_temperature`).  The round-robin starts at the first closed arc.
  void setNetworkBasis(const NetworkBasis& basis, double temperature) {
    network = basis;
    networkTemperature = temperature;
    nextClosed = 0;
    nPivots = 0;
    const size_t nodes =
        basis.adjacencyStart.empty() ? 0 : basis.adjacencyStart.size() - 1;
    pathParent.assign(nodes, -1);
    pathArc.assign(nodes, -1);
    pathStack.clear();
    pathStack.reserve(nodes);
    cycleArcs.clear();
    cycleArcs.reserve(nodes + 1);
    cycleSigns.clear();
    cycleSigns.reserve(nodes + 1);
    variableDelta.assign(problem.vars.size(), 0.0);
    touchedVars.clear();
    touchedVars.reserve(2 * (nodes + 1));
    rowTouched.assign(problem.constraints.size(), 0);
    touchedRows.clear();
    touchedRows.reserve(problem.constraints.size());
  }
  // Disarm it: a rebuilt search has no tree (cuOpt's new climber).
  void clearNetworkBasis() {
    network = NetworkBasis();
    networkTemperature = 0.0;
    nPivots = 0;
  }
  // Pivots applied since the basis was last set or cleared.
  size_t numPivots() const { return nPivots; }
  // Read by the tests: arc `e` is in the tree.
  bool arcInTree(size_t e) const { return network.inTree[e] != 0; }
]=])
    set(_fj_np_step_old [=[
      moveClock += 1;  // mip-heuristics (#367)
      stepsSinceBest += 1;  // mip-heuristics (#382)
      uint32_t var = selectVariable();
]=])
    set(_fj_np_step_new [=[
      moveClock += 1;  // mip-heuristics (#367)
      stepsSinceBest += 1;  // mip-heuristics (#382)
      // mip-heuristics (#384): an applied pivot is this step's move.
      if (networkPivotDue() && networkPivot()) {
        startUnmoved = false;
        continue;
      }
      uint32_t var = selectVariable();
]=])
    set(_fj_np_impl_old [=[
  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
]=])
    set(_fj_np_impl_new [=[
  // mip-heuristics (#384): the pivot's basis, its round-robin slot, and its
  // scratch, sized once by `setNetworkBasis`.
  NetworkBasis network;
  double networkTemperature = 0.0;
  size_t nextClosed = 0;
  size_t nPivots = 0;
  std::vector<int> pathParent;
  std::vector<int> pathArc;
  std::vector<int> pathStack;
  std::vector<int> cycleArcs;
  std::vector<int> cycleSigns;
  std::vector<double> variableDelta;
  std::vector<uint32_t> touchedVars;
  std::vector<uint8_t> rowTouched;
  std::vector<uint32_t> touchedRows;
  // cuOpt's bound tolerance floor, its sweep period and the sweep's decay.
  static constexpr double kPivotToleranceFloor = 1e-9;
  static constexpr size_t kPivotSweepPeriod = 16;
  static constexpr double kPivotSweepDecay = 4.0;

  // cuOpt's gate: a basis with a closed arc, a search that has been
  // feasible (`feasible_found`), and no row violated.
  bool networkPivotDue() const {
    return !network.closedArcs.empty() &&
           bestObjective < std::numeric_limits<double>::infinity() &&
           problem.violatedConstraints.empty();
  }

  void addPivotDelta(uint32_t varIdx, double delta) {
    if (delta == 0.0) return;
    if (variableDelta[varIdx] == 0.0) touchedVars.push_back(varIdx);
    variableDelta[varIdx] += delta;
  }
  bool dropPivot() {
    for (uint32_t v : touchedVars) variableDelta[v] = 0.0;
    touchedVars.clear();
    return false;
  }
  // Column `varIdx`'s value after the pivot.
  double pivotValue(uint32_t varIdx) const {
    const Var& var = problem.vars[varIdx];
    double target = problem.incumbentAssignment[varIdx] + variableDelta[varIdx];
    if (var.vartype == VarType::Integer) target = std::round(target);
    return std::min(var.ub, std::max(var.lb, target));
  }

  // cuOpt's `try_fundamental_cycle_pivot`: the next closed arc enters, the
  // flow goes round its cycle in the tree as far as the tightest arc
  // allows, binaries open or close with their flows, and the first path arc
  // left at a bound leaves.  Taken on a lower objective, or by annealing
  // above temperature 0; applied only if every touched column stays in its
  // domain and every touched row satisfied.  Returns whether it was.
  // Readings: cuOpt's iteration count is `moveClock - 1`, the steps before
  // this one; its absolute tolerance is the solver's `feastol`, which also
  // bounds the columns' domains and integrality; a row is satisfied as the
  // solver counts it (its score within `violationTolerance`), recomputed
  // over its coefficients in long double as cuOpt's is.
  bool networkPivot() {
    const size_t slot = nextClosed;
    const int entering = network.closedArcs[slot];
    nextClosed = (slot + 1) % network.closedArcs.size();
    if (network.inTree[entering]) return false;
    const NetworkArc& enter = network.arcs[entering];

    // The tree path from the entering arc's target to its source.
    std::fill(pathParent.begin(), pathParent.end(), -1);
    std::fill(pathArc.begin(), pathArc.end(), -1);
    totalEffort += pathParent.size();
    pathStack.clear();
    pathParent[enter.target] = enter.target;
    pathStack.push_back(enter.target);
    while (!pathStack.empty() && pathParent[enter.source] < 0) {
      const int v = pathStack.back();
      pathStack.pop_back();
      for (int q = network.adjacencyStart[v]; q < network.adjacencyStart[v + 1];
           ++q) {
        totalEffort += 1;
        const int e = network.adjacency[q];
        if (!network.inTree[e]) continue;
        const NetworkArc& arc = network.arcs[e];
        const int w = arc.source == v ? arc.target : arc.source;
        if (pathParent[w] >= 0) continue;
        pathParent[w] = v;
        pathArc[w] = e;
        pathStack.push_back(w);
      }
    }
    if (pathParent[enter.source] < 0) return false;

    // A local copy: `std::max` binds by reference, which would odr-use the
    // C++11 member that has no out-of-class definition.
    const double toleranceFloor = kPivotToleranceFloor;
    const double tol = std::max(toleranceFloor, problem.rowTolerance());
    const std::vector<double>& value = problem.incumbentAssignment;
    const double enteringFlow = value[enter.flow];
    int enteringSign;
    if (std::fabs(enteringFlow) <= tol)
      enteringSign = 1;
    else if (std::fabs(enteringFlow - enter.capacity) <= tol)
      enteringSign = -1;
    else
      return false;
    cycleArcs.clear();
    cycleSigns.clear();
    cycleArcs.push_back(entering);
    cycleSigns.push_back(enteringSign);
    for (int v = enter.source; v != enter.target; v = pathParent[v]) {
      const int e = pathArc[v];
      const int parent = pathParent[v];
      if (e < 0) return false;
      const NetworkArc& arc = network.arcs[e];
      const int sign = arc.source == parent && arc.target == v ? 1 : -1;
      cycleArcs.push_back(e);
      cycleSigns.push_back(enteringSign * sign);
    }
    totalEffort += cycleArcs.size();

    double augmentation = std::numeric_limits<double>::infinity();
    for (size_t k = 0; k < cycleArcs.size(); ++k) {
      const NetworkArc& arc = network.arcs[cycleArcs[k]];
      const double flow = value[arc.flow];
      const double room = cycleSigns[k] > 0 ? arc.capacity - flow : flow;
      if (room < -tol) return false;
      augmentation = std::min(augmentation, std::max(0.0, room));
    }
    if (!(augmentation > tol) || !std::isfinite(augmentation)) return false;

    int leaving = -1;
    touchedVars.clear();
    for (size_t k = 0; k < cycleArcs.size(); ++k) {
      const int cycleArc = cycleArcs[k];
      const NetworkArc& arc = network.arcs[cycleArc];
      const double oldFlow = value[arc.flow];
      double newFlow = oldFlow + double(cycleSigns[k]) * augmentation;
      if (std::fabs(newFlow) <= tol) newFlow = 0.0;
      if (std::fabs(newFlow - arc.capacity) <= tol) newFlow = arc.capacity;
      if (cycleArc != entering && leaving < 0 &&
          (newFlow == 0.0 || newFlow == arc.capacity))
        leaving = cycleArc;
      addPivotDelta(arc.flow, newFlow - oldFlow);
      const bool wasPositive = oldFlow > tol;
      const bool nowPositive = newFlow > tol;
      const double controller = value[arc.binary];
      if (!wasPositive && nowPositive && controller < 0.5)
        addPivotDelta(arc.binary, 1.0 - controller);
      else if (wasPositive && !nowPositive && controller > 0.5)
        addPivotDelta(arc.binary, -controller);
    }
    if (leaving < 0) return dropPivot();
    double objectiveDelta = 0.0;
    for (uint32_t v : touchedVars)
      objectiveDelta += problem.vars[v].objectiveCoeff * variableDelta[v];

    bool accept = objectiveDelta < 0.0;
    if (!accept && networkTemperature > 0.0) {
      const size_t sweep = (moveClock - 1) / network.closedArcs.size();
      const double temperature =
          networkTemperature *
          std::max(1.0, enter.fix + enter.unit * augmentation) *
          std::exp(-double(sweep % kPivotSweepPeriod) / kPivotSweepDecay);
      accept = std::uniform_real_distribution<double>(0., 1.)(rng) <
               std::exp(-objectiveDelta / temperature);
    }
    if (!accept) return dropPivot();

    // Every touched column in its domain, every touched row satisfied,
    // before the search state changes.
    const double feastol = problem.rowTolerance();
    bool valid = true;
    touchedRows.clear();
    for (uint32_t v : touchedVars) {
      const Var& var = problem.vars[v];
      const double candidate = value[v] + variableDelta[v];
      if (!std::isfinite(candidate) || candidate < var.lb - feastol ||
          candidate > var.ub + feastol ||
          (var.vartype == VarType::Integer &&
           std::fabs(candidate - std::round(candidate)) > feastol))
        valid = false;
      totalEffort += var.coeffs.size();
      for (const IdxCoeff& cell : var.coeffs) {
        if (rowTouched[cell.idx]) continue;
        rowTouched[cell.idx] = 1;
        touchedRows.push_back(cell.idx);
      }
    }
    for (uint32_t row : touchedRows) {
      Constraint& constraint = problem.constraints[row];
      long double lhs = 0.0L;
      for (const IdxCoeff& cell : constraint.coeffs)
        lhs += (long double)cell.coeff *
               (value[cell.idx] + variableDelta[cell.idx]);
      totalEffort += constraint.coeffs.size();
      if (!std::isfinite(double(lhs)) ||
          constraint.score(double(lhs)) < -feastol)
        valid = false;
      rowTouched[row] = 0;
    }
    if (!valid) return dropPivot();

    // One network move: binaries open before the flows change and close
    // after, each value rounded if integer and clamped into its bounds, as
    // cuOpt's `apply_move` sets it.
    for (uint32_t v : touchedVars)
      if (problem.vars[v].vartype == VarType::Integer && variableDelta[v] > 0.0)
        moveVariable(v, pivotValue(v));
    for (uint32_t v : touchedVars)
      if (problem.vars[v].vartype != VarType::Integer)
        moveVariable(v, pivotValue(v));
    for (uint32_t v : touchedVars)
      if (problem.vars[v].vartype == VarType::Integer && variableDelta[v] < 0.0)
        moveVariable(v, pivotValue(v));
    dropPivot();
    network.inTree[entering] = 1;
    network.inTree[leaving] = 0;
    network.closedArcs[slot] = leaving;
    nPivots += 1;
    return true;
  }

  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
]=])
    foreach(_a api step impl)
        string(FIND "${FJ_NP}" "${_fj_np_${_a}_old}" _fj_np_${_a}_at)
        if(_fj_np_${_a}_at EQUAL -1)
            message(FATAL_ERROR
                "feasibilityjump.hh patch failed: the #384 anchor '${_a}' no "
                "longer matches (upstream reformat?). Re-anchor the block. "
                "${CLEAN_REBUILD}")
        endif()
        string(REPLACE "${_fj_np_${_a}_old}" "${_fj_np_${_a}_new}" FJ_NP "${FJ_NP}")
    endforeach()
    file(WRITE "${MIP_DIR}/feasibilityjump.hh" "${FJ_NP}")
    message(STATUS "Applied network-pivot patch to feasibilityjump.hh")
else()
    message(STATUS "Network-pivot patch already applied to feasibilityjump.hh, skipping")
endif()

# --- FeasibilityJump: cuOpt's pair lift (#398) ---
# cuOpt's `find_lift_2opt_move` (`cpu/search/moves.hpp`), which
# `cpu/loop.cpp` tries while no row is violated, once its single lift finds
# nothing, and ahead of its regular move, on every lane.  HiGHS's FJ has no
# single lift: a flip that improves the objective and breaks no row is a
# good column.  So with `MovePolicy::pairLift` set, a step with no row
# violated tries the pair lift when its scalar pick breaks a row, or when it
# has no pick, before the local-minimum branch.  An applied pair is the
# step's move.  Unset, the solver is upstream's, draw for draw.  Pinned by
# `tests/test_fj_move_policy.cpp`.
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_PL)
string(FIND "${FJ_PL}" "bool tryPairLift(" _fj_pl_found)
if(_fj_pl_found EQUAL -1)
    set(_fj_pl_field_old [=[
    size_t perturbInterval = 0;
  };
]=])
    set(_fj_pl_field_new [=[
    size_t perturbInterval = 0;
    // mip-heuristics (#398): cuOpt's pair lift (`find_lift_2opt_move`).  At
    // a step with no row violated whose scalar pick breaks a row, or that
    // has no pick, it takes the pair of binary flips with the largest
    // objective gain that keeps every row feasible.  The first column is
    // one of `kPairLiftCandidates` objective columns drawn whose flip
    // breaks exactly one row; the second is a column of that row.
    bool pairLift = false;
  };
]=])
    set(_fj_pl_reserve_old [=[
    if (policy.perturbInterval > 0) {
      bestAssignment.reserve(nVars);
      objectiveVars.reserve(nVars);
    }
]=])
    set(_fj_pl_reserve_new [=[
    if (policy.perturbInterval > 0) bestAssignment.reserve(nVars);
    // mip-heuristics (#398): the pair lift draws objective columns too, and
    // shares the exchange's row scratch, all zero between calls.
    if (policy.perturbInterval > 0 || policy.pairLift)
      objectiveVars.reserve(nVars);
    if (policy.pairLift) {
      exchangeLhsDelta.assign(problem.constraints.size(), 0.0);
      exchangeRowMark.assign(problem.constraints.size(), 0);
      exchangeTouched.reserve(problem.constraints.size());
    }
]=])
    set(_fj_pl_clear_old [=[
    nPerturbs = 0;
    objectiveVars.clear();
    if (movePolicy.perturbInterval > 0) {
]=])
    set(_fj_pl_clear_new [=[
    nPerturbs = 0;
    nPairLifts = 0;  // mip-heuristics (#398)
    objectiveVars.clear();
    if (movePolicy.perturbInterval > 0 || movePolicy.pairLift) {
]=])
    set(_fj_pl_api_old [=[
  size_t numPerturbs() const { return nPerturbs; }
]=])
    set(_fj_pl_api_new [=[
  size_t numPerturbs() const { return nPerturbs; }
  // The pair lifts this search applied (#398).
  size_t numPairLifts() const { return nPairLifts; }
]=])
    set(_fj_pl_periodic_old [=[
    if (periodic && !stepAtLocalMinimum && var != UINT_MAX &&
]=])
    set(_fj_pl_periodic_new [=[
    if (periodic && !stepAtLocalMinimum && var != UINT_MAX &&
        var != kExchangeMoved &&  // mip-heuristics (#398): a pair lift
]=])
    set(_fj_pl_walk_old [=[
        if (!tabuOn() || !tabuForbids(pick, bestMove(pick).value, false))
          return pick;
]=])
    set(_fj_pl_walk_new [=[
        if (!tabuOn() || !tabuForbids(pick, bestMove(pick).value, false))
          return pairLiftOr(pick);  // mip-heuristics (#398)
]=])
    set(_fj_pl_sample_old [=[
      if (bestVar != UINT_MAX || !filtersMoves()) return bestVar;
    }

    // Local minimum, update weights.
    stepAtLocalMinimum = true;  // mip-heuristics (#367)
]=])
    set(_fj_pl_sample_new [=[
      // mip-heuristics (#398): a pick that breaks a row may give way to a
      // pair lift.
      if (bestVar != UINT_MAX) return pairLiftOr(bestVar);
      if (!filtersMoves()) return bestVar;
    }

    // mip-heuristics (#398): with no pick, the pair lift comes before the
    // local minimum, as cuOpt tries it before its regular move.  None on a
    // perturbation step, which is a local minimum.
    if (!perturbing && pairLiftDue() && tryPairLift()) return kExchangeMoved;

    // Local minimum, update weights.
    stepAtLocalMinimum = true;  // mip-heuristics (#367)
]=])
    set(_fj_pl_impl_old [=[
  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
]=])
    set(_fj_pl_impl_new [=[
  // mip-heuristics (#398): cuOpt's `two_opt_candidates`, and the pair
  // lifts applied.
  static constexpr size_t kPairLiftCandidates = 32;
  size_t nPairLifts = 0;

  // No objective column, no pair to draw.
  bool pairLiftDue() const {
    return movePolicy.pairLift && problem.violatedConstraints.empty() &&
           !objectiveVars.empty();
  }

  // cuOpt's `h_is_binary_variable`.
  bool isBinaryVar(uint32_t varIdx) const {
    const Var& v = problem.vars[varIdx];
    return v.vartype == VarType::Integer && v.lb == 0.0 && v.ub == 1.0;
  }

  // The scalar pick, unless the pair lift is due, the pick breaks a row (so
  // it is no single lift, which cuOpt would have taken first) and a pair
  // lift applies.  Our reading: cuOpt's `find_lift_move` scans every
  // objective column for a single lift, HiGHS's FJ only has its pick, so a
  // lift column the sample passed over can lose its step to a pair here.
  uint32_t pairLiftOr(uint32_t pick) {
    if (!pairLiftDue()) return pick;
    const double delta =
        bestMove(pick).value - problem.incumbentAssignment[pick];
    if (rowsBroken(pick, delta, nullptr) == 0) return pick;
    return tryPairLift() ? kExchangeMoved : pick;
  }

  // The rows moving `varIdx` by `delta` would leave violated, counted up to
  // two; `row`, when given, gets the first.
  size_t rowsBroken(uint32_t varIdx, double delta, uint32_t* row) {
    const std::vector<IdxCoeff>& coeffs = problem.vars[varIdx].coeffs;
    size_t broken = 0;
    for (const IdxCoeff& cell : coeffs) {
      totalEffort += 1;  // the entries read, up to the second broken row
      Constraint& c = problem.constraints[cell.idx];
      if (c.score(c.incumbentLhs + cell.coeff * delta) <
          -problem.rowTolerance()) {
        if (broken == 0 && row != nullptr) *row = cell.idx;
        if (++broken == 2) break;
      }
    }
    return broken;
  }

  // cuOpt's `paired_flip_keeps_feasible`: no row of either column is
  // violated after both move (`forPairRows`).
  bool pairKeepsFeasible(uint32_t first, double firstDelta, uint32_t second,
                         double secondDelta) {
    bool feasible = true;
    forPairRows(first, firstDelta, second, secondDelta,
                [&](Constraint& c, double lhs) {
                  if (c.score(lhs) < -problem.rowTolerance()) feasible = false;
                });
    return feasible;
  }

  // cuOpt's `find_lift_2opt_move`, the pair then applied as two moves.
  // min(objective columns, `kPairLiftCandidates`) draws, with repeats, as
  // cuOpt's.  A draw is kept if it is binary, its flip improves the
  // objective, it is not tabu, and its flip breaks exactly one row.  Its
  // partner is a binary of that row, not tabu, whose flip with it improves
  // the objective and keeps every row feasible.  The largest objective gain
  // wins, the first found on a tie; the score is the gain alone, as
  // cuOpt's code has it (#398's text names `two_opt_move_t`'s objective and
  // age tie-breaks, which `find_lift_2opt_move` never reads).  A flip lands
  // on 0 or 1 exactly, from a kept start's value
  // within tolerance of either.
  bool tryPairLift() {
    const size_t nObj = objectiveVars.size();
    const size_t maxDraws = kPairLiftCandidates;
    const size_t draws = std::min(nObj, maxDraws);
    uint32_t first = UINT_MAX;
    uint32_t second = UINT_MAX;
    double firstValue = 0.0;
    double secondValue = 0.0;
    double bestGain = 0.0;
    for (size_t t = 0; t < draws; ++t) {
      const uint32_t v1 = objectiveVars[rng() % nObj];
      if (!isBinaryVar(v1)) continue;
      const double x1 = problem.incumbentAssignment[v1];
      const double c1 = problem.vars[v1].objectiveCoeff;
      const double t1 = x1 < 0.5 ? 1.0 : 0.0;
      const double d1 = t1 - x1;
      if (d1 * c1 >= 0.0) continue;
      if (tabuForbids(v1, t1, false)) continue;
      uint32_t broken = UINT_MAX;
      if (rowsBroken(v1, d1, &broken) != 1) continue;
      const std::vector<IdxCoeff>& row = problem.constraints[broken].coeffs;
      totalEffort += row.size();
      for (const IdxCoeff& cell : row) {
        const uint32_t v2 = cell.idx;
        if (v2 == v1 || !isBinaryVar(v2)) continue;
        const double x2 = problem.incumbentAssignment[v2];
        const double t2 = x2 < 0.5 ? 1.0 : 0.0;
        const double d2 = t2 - x2;
        const double combined = d1 * c1 + d2 * problem.vars[v2].objectiveCoeff;
        // A pair that cannot beat the best skips its feasibility check:
        // the same pair wins, for less effort.
        if (combined >= 0.0 || -combined <= bestGain) continue;
        if (tabuForbids(v2, t2, false)) continue;
        if (!pairKeepsFeasible(v1, d1, v2, d2)) continue;
        bestGain = -combined;
        first = v1;
        second = v2;
        firstValue = t1;
        secondValue = t2;
      }
    }
    if (first == UINT_MAX) return false;
    moveVariable(first, firstValue);
    moveVariable(second, secondValue);
    nPairLifts += 1;
    return true;
  }

  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
]=])
    foreach(_a field reserve clear api periodic walk sample impl)
        string(FIND "${FJ_PL}" "${_fj_pl_${_a}_old}" _fj_pl_${_a}_at)
        if(_fj_pl_${_a}_at EQUAL -1)
            message(FATAL_ERROR
                "feasibilityjump.hh patch failed: the #398 anchor '${_a}' no "
                "longer matches (upstream reformat?). Re-anchor the block. "
                "${CLEAN_REBUILD}")
        endif()
        string(REPLACE "${_fj_pl_${_a}_old}" "${_fj_pl_${_a}_new}" FJ_PL "${FJ_PL}")
    endforeach()
    file(WRITE "${MIP_DIR}/feasibilityjump.hh" "${FJ_PL}")
    message(STATUS "Applied pair-lift patch to feasibilityjump.hh")
else()
    message(STATUS "Pair-lift patch already applied to feasibilityjump.hh, skipping")
endif()

# --- FeasibilityJump: cuOpt's compound repair (#399) ---
# cuOpt's `find_compound_repair` (`cpu/search/moves.hpp`), which
# `cpu/loop.cpp` tries at a local minimum while a row is violated, after the
# weights move and the cardinality exchange, and not on a perturbation step,
# on lanes 3, 5 and 11 (`cpu/portfolio.cpp`).  With
# `MovePolicy::compoundRepair` set, `selectScalarVariable`'s local-minimum
# branch tries it there, when no exchange applied; an applied pair is the
# step's move.  Unset, the solver is upstream's, draw for draw.  Pinned by
# `tests/test_fj_move_policy.cpp`.
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_CR)
string(FIND "${FJ_CR}" "bool tryCompoundRepair(" _fj_cr_found)
if(_fj_cr_found EQUAL -1)
    set(_fj_cr_field_old [=[
    bool pairLift = false;
  };
]=])
    set(_fj_cr_field_new [=[
    bool pairLift = false;
    // mip-heuristics (#399): cuOpt's compound repair
    // (`find_compound_repair`).  At a local minimum with a row violated, it
    // moves a column of a violated row to close that row's gap and a second
    // column to close the gap the first opens in its worst other row, the
    // best such pair taken if it scores above 0.
    bool compoundRepair = false;
  };
]=])
    set(_fj_cr_reserve_old [=[
    // mip-heuristics (#398): the pair lift draws objective columns too, and
    // shares the exchange's row scratch, all zero between calls.
    if (policy.perturbInterval > 0 || policy.pairLift)
      objectiveVars.reserve(nVars);
    if (policy.pairLift) {
]=])
    set(_fj_cr_reserve_new [=[
    // mip-heuristics (#398, #399): the pair lift draws objective columns
    // too; it and the compound repair share the exchange's row scratch, all
    // zero between calls.
    if (policy.perturbInterval > 0 || policy.pairLift)
      objectiveVars.reserve(nVars);
    if (policy.pairLift || policy.compoundRepair) {
]=])
    set(_fj_cr_clear_old [=[
    nPairLifts = 0;  // mip-heuristics (#398)
]=])
    set(_fj_cr_clear_new [=[
    nPairLifts = 0;  // mip-heuristics (#398)
    nCompoundRepairs = 0;  // mip-heuristics (#399)
]=])
    set(_fj_cr_api_old [=[
  size_t numPairLifts() const { return nPairLifts; }
]=])
    set(_fj_cr_api_new [=[
  size_t numPairLifts() const { return nPairLifts; }
  // The compound repairs this search applied (#399).
  size_t numCompoundRepairs() const { return nCompoundRepairs; }
]=])
    set(_fj_cr_local_min_old [=[
    if (!perturbing && !exchangeSeen.empty() && tryExchange(0.0))
      return kExchangeMoved;
]=])
    set(_fj_cr_local_min_new [=[
    if (!perturbing && !exchangeSeen.empty() && tryExchange(0.0))
      return kExchangeMoved;
    // mip-heuristics (#399): cuOpt's compound repair, when no exchange
    // applied.
    if (!perturbing && movePolicy.compoundRepair && tryCompoundRepair())
      return kExchangeMoved;
]=])
    set(_fj_cr_impl_old [=[
  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
]=])
    set(_fj_cr_impl_new [=[
  // mip-heuristics (#399): cuOpt's `find_compound_repair` samples: the
  // violated rows, the primaries of each, the helpers of a blocker; and the
  // repairs applied.
  static constexpr size_t kCompoundRepairRows = 4;
  static constexpr size_t kCompoundRepairPrimaries = 12;
  static constexpr size_t kCompoundRepairHelpers = 16;
  size_t nCompoundRepairs = 0;

  // A compound repair's target for `varIdx`, an entry `coeff` of a row
  // whose `rhs - lhs` is `gap`: a binary flips, landing on 0 or 1 exactly
  // as the pair lift's; any other column moves by `gap / coeff`, which
  // closes the row's gap, an integer one rounded away from its value; then
  // clamped to its bounds.  cuOpt's `slack / a` in its `<=` form, and the
  // same move for a violated `>=` or `=` row.
  double repairTarget(uint32_t varIdx, double gap, double coeff) const {
    const Var& v = problem.vars[varIdx];
    const double old = problem.incumbentAssignment[varIdx];
    if (isBinaryVar(varIdx)) return old < 0.5 ? 1.0 : 0.0;
    double value = old + gap / coeff;
    if (v.vartype == VarType::Integer)
      value = value > old ? std::ceil(value) : std::floor(value);
    return std::min(std::max(value, v.lb), v.ub);
  }

  // cuOpt's `two_opt_move_t::age`: the later of two columns' last moves in
  // either direction, a column never moved as at clock 0, as cuOpt's
  // marks start; 0 for every pair without tabu marks.
  size_t pairAge(uint32_t a, uint32_t b) const {
    if (!tabuOn()) return 0;
    const auto mark = [](size_t m) { return m == SIZE_MAX ? size_t{0} : m; };
    return std::max(
        std::max(mark(tabuLastIncrease[a]), mark(tabuLastDecrease[a])),
        std::max(mark(tabuLastIncrease[b]), mark(tabuLastDecrease[b])));
  }

  // cuOpt's `find_compound_repair`, the pair then applied as two moves.
  // From min(`kCompoundRepairRows`, violated) consecutive violated rows
  // from a random one, min(`kCompoundRepairPrimaries`, width) cyclic
  // entries of each from a random one are primaries, each moved to its
  // `repairTarget` for that row.  A primary's blocker is its other row worst
  // violated after that move, an already-violated row included, as cuOpt's;
  // with none, the primary is skipped.  min(`kCompoundRepairHelpers`,
  // width) cyclic entries of the blocker from a random one are helpers,
  // each moved to its `repairTarget` for the blocker's gap after the
  // primary's move.  A zero entry, a non-finite target, a move below the
  // row tolerance or one cuOpt's relaxed tabu bars skips the column.  Each
  // pair is scored by `pairScore`; the best wins, a tie going to the older
  // pair (`pairAge`), then the smaller primary, then the smaller helper, as
  // `two_opt_move_t::operator>`; it is applied only if its score is above
  // 0.  Reading: `operator>`'s objective tie-break is absent, as
  // `find_compound_repair` never sets `objective_delta` (#399's text names
  // it).  Charged per entry read and per pair's entries scored.
  bool tryCompoundRepair() {
    const std::vector<uint32_t>& violated = problem.violatedConstraints;
    if (violated.empty()) return false;
    // Local copies: the header builds as C++11, where binding a
    // `static constexpr` member to `std::min`'s reference odr-uses it.
    const size_t maxRows = kCompoundRepairRows;
    const size_t maxPrimaries = kCompoundRepairPrimaries;
    const size_t maxHelpers = kCompoundRepairHelpers;
    const double tol = problem.rowTolerance();
    uint32_t first = UINT_MAX;
    uint32_t second = UINT_MAX;
    double firstValue = 0.0;
    double secondValue = 0.0;
    double bestScore = -std::numeric_limits<double>::infinity();
    size_t bestAge = SIZE_MAX;
    const size_t firstRow = rng() % violated.size();
    const size_t rows = std::min(maxRows, violated.size());
    for (size_t r = 0; r < rows; ++r) {
      const uint32_t targetIdx = violated[(firstRow + r) % violated.size()];
      const Constraint& target = problem.constraints[targetIdx];
      const size_t width = target.coeffs.size();
      if (width == 0) continue;
      const size_t primaries = std::min(maxPrimaries, width);
      for (size_t q = 0, p = rng() % width; q < primaries;
           ++q, p = p + 1 == width ? 0 : p + 1) {
        totalEffort += 1;
        const IdxCoeff& entry = target.coeffs[p];
        if (entry.coeff == 0.0) continue;
        const uint32_t primary = entry.idx;
        const double value =
            repairTarget(primary, target.rhs - target.incumbentLhs, entry.coeff);
        const double delta = value - problem.incumbentAssignment[primary];
        if (!std::isfinite(value) || std::fabs(delta) < tol ||
            tabuForbids(primary, value, true))
          continue;

        // The blocker, and its activity after the primary's move.
        uint32_t blocker = UINT_MAX;
        double blockerScore = 0.0;
        double blockerLhs = 0.0;
        const std::vector<IdxCoeff>& column = problem.vars[primary].coeffs;
        totalEffort += column.size();
        for (const IdxCoeff& cell : column) {
          if (cell.idx == targetIdx) continue;
          Constraint& c = problem.constraints[cell.idx];
          const double lhs = c.incumbentLhs + cell.coeff * delta;
          const double after = c.score(lhs);
          if (after < -tol && (blocker == UINT_MAX || after < blockerScore)) {
            blocker = cell.idx;
            blockerScore = after;
            blockerLhs = lhs;
          }
        }
        if (blocker == UINT_MAX) continue;

        // The primary is an entry of its blocker, so the row is not empty.
        const Constraint& b = problem.constraints[blocker];
        const size_t helperWidth = b.coeffs.size();
        const size_t helpers = std::min(maxHelpers, helperWidth);
        for (size_t hq = 0, hp = rng() % helperWidth; hq < helpers;
             ++hq, hp = hp + 1 == helperWidth ? 0 : hp + 1) {
          totalEffort += 1;
          const IdxCoeff& h = b.coeffs[hp];
          if (h.idx == primary || h.coeff == 0.0) continue;
          const double helperValue =
              repairTarget(h.idx, b.rhs - blockerLhs, h.coeff);
          const double helperDelta =
              helperValue - problem.incumbentAssignment[h.idx];
          if (!std::isfinite(helperValue) || std::fabs(helperDelta) < tol ||
              tabuForbids(h.idx, helperValue, true))
            continue;
          const double score = pairScore(primary, delta, h.idx, helperDelta);
          const size_t age = pairAge(primary, h.idx);
          const bool better =
              score != bestScore ? score > bestScore
              : age != bestAge   ? age < bestAge
              : primary != first ? primary < first
                                 : h.idx < second;
          if (!better) continue;
          bestScore = score;
          bestAge = age;
          first = primary;
          second = h.idx;
          firstValue = value;
          secondValue = helperValue;
        }
      }
    }
    if (first == UINT_MAX || !(bestScore > 0.0)) return false;
    moveVariable(first, firstValue);
    moveVariable(second, secondValue);
    nCompoundRepairs += 1;
    return true;
  }

  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
]=])
    foreach(_a field reserve clear api local_min impl)
        string(FIND "${FJ_CR}" "${_fj_cr_${_a}_old}" _fj_cr_${_a}_at)
        if(_fj_cr_${_a}_at EQUAL -1)
            message(FATAL_ERROR
                "feasibilityjump.hh patch failed: the #399 anchor '${_a}' no "
                "longer matches (upstream reformat?). Re-anchor the block. "
                "${CLEAN_REBUILD}")
        endif()
        string(REPLACE "${_fj_cr_${_a}_old}" "${_fj_cr_${_a}_new}" FJ_CR "${FJ_CR}")
    endforeach()
    file(WRITE "${MIP_DIR}/feasibilityjump.hh" "${FJ_CR}")
    message(STATUS "Applied compound-repair patch to feasibilityjump.hh")
else()
    message(STATUS "Compound-repair patch already applied to feasibilityjump.hh, skipping")
endif()

# --- FeasibilityJump: cuOpt's tight-row exchange (#400) ---
# cuOpt's `find_tight_row_exchange` (`cpu/search/moves.hpp`), which
# `cpu/loop.cpp` tries at a local minimum after the cardinality exchange and
# the compound repair, and not on a perturbation step, on every lane (no
# `use_` flag gates it).  With `MovePolicy::tightRowExchange` set,
# `selectScalarVariable`'s local-minimum branch tries it there, when neither
# applied; an applied pair is the step's move.  Unset, the solver is
# upstream's, draw for draw.  Pinned by `tests/test_fj_move_policy.cpp`.
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_TR)
string(FIND "${FJ_TR}" "bool tryTightRowExchange(" _fj_tr_found)
if(_fj_tr_found EQUAL -1)
    set(_fj_tr_field_old [=[
    bool compoundRepair = false;
  };
]=])
    set(_fj_tr_field_new [=[
    bool compoundRepair = false;
    // mip-heuristics (#400): cuOpt's tight-row exchange
    // (`find_tight_row_exchange`).  At a feasible local minimum with an
    // objective weight above 0, it steps an integer objective column of a
    // tight row by 1 in its improving direction and moves a second column of
    // that row to keep the row's activity, the best such pair taken if it
    // scores above 0.
    bool tightRowExchange = false;
  };
]=])
    set(_fj_tr_reserve_old [=[
    if (policy.pairLift || policy.compoundRepair) {
]=])
    set(_fj_tr_reserve_new [=[
    // mip-heuristics (#400): the tight-row exchange shares it too.
    if (policy.pairLift || policy.compoundRepair || policy.tightRowExchange) {
]=])
    set(_fj_tr_clear_old [=[
    nCompoundRepairs = 0;  // mip-heuristics (#399)
]=])
    set(_fj_tr_clear_new [=[
    nCompoundRepairs = 0;  // mip-heuristics (#399)
    nTightRowExchanges = 0;  // mip-heuristics (#400)
]=])
    set(_fj_tr_api_old [=[
  size_t numCompoundRepairs() const { return nCompoundRepairs; }
]=])
    set(_fj_tr_api_new [=[
  size_t numCompoundRepairs() const { return nCompoundRepairs; }
  // The tight-row exchanges this search applied (#400).
  size_t numTightRowExchanges() const { return nTightRowExchanges; }
]=])
    set(_fj_tr_local_min_old [=[
    if (!perturbing && movePolicy.compoundRepair && tryCompoundRepair())
      return kExchangeMoved;
]=])
    set(_fj_tr_local_min_new [=[
    if (!perturbing && movePolicy.compoundRepair && tryCompoundRepair())
      return kExchangeMoved;
    // mip-heuristics (#400): cuOpt's tight-row exchange, when neither
    // applied.
    if (!perturbing && movePolicy.tightRowExchange && tryTightRowExchange())
      return kExchangeMoved;
]=])
    set(_fj_tr_impl_old [=[
  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
]=])
    set(_fj_tr_impl_new [=[
  // mip-heuristics (#400): cuOpt's `find_tight_row_exchange` samples: the
  // rows, the primaries of a tight row, the helpers of each primary; and
  // the exchanges applied.
  static constexpr size_t kTightRowRows = 4;
  static constexpr size_t kTightRowPrimaries = 12;
  static constexpr size_t kTightRowHelpers = 16;
  size_t nTightRowExchanges = 0;
  // The first constraint of each model row, and the constraints that list
  // was built over (#400).  The model's ranged row, and its equality row
  // with `mip_heuristic_fj_native_equal` off, reaches this solver as a `>=`
  // and a `<=` over the same entries, one after the other, and cuOpt draws
  // over model rows, where that is one row; an `Equal` row is one already.
  std::vector<uint32_t> tightRowStarts;
  size_t tightRowStartsOver = 0;

  // Whether constraint `k` is the `<=` half of a model row whose `>=` half
  // is constraint `k - 1`: the same entries, in the same order.
  bool secondHalfOfRow(size_t k) const {
    if (k == 0) return false;
    const Constraint& lo = problem.constraints[k - 1];
    const Constraint& up = problem.constraints[k];
    if (lo.sense != RowType::Gte || up.sense != RowType::Lte ||
        lo.coeffs.size() != up.coeffs.size())
      return false;
    for (size_t e = 0; e < lo.coeffs.size(); ++e)
      if (lo.coeffs[e].idx != up.coeffs[e].idx ||
          lo.coeffs[e].coeff != up.coeffs[e].coeff)
        return false;
    return true;
  }

  // `tightRowStarts` over the current constraints, rebuilt only when
  // constraints were added since: once per model, not per step.
  void refreshTightRowStarts() {
    const size_t n = problem.constraints.size();
    if (tightRowStartsOver == n) return;
    tightRowStarts.clear();
    tightRowStarts.reserve(n);
    for (size_t k = 0; k < n; ++k)
      if (!secondHalfOfRow(k)) tightRowStarts.push_back(uint32_t(k));
    tightRowStartsOver = n;
  }

  // cuOpt's `find_tight_row_exchange`, the pair then applied as two moves.
  // Only with no row violated and `objectiveWeight` above 0.  Of
  // `kTightRowRows` consecutive model rows (`tightRowStarts`) from a random
  // one, cyclic, so a model with fewer rows sees one twice as cuOpt's
  // does, a row is used if `|rhs - lhs|` is within the row tolerance for
  // either of its halves and it has 2 entries or more.  Reading: the
  // objective cutoff row, which this solver may carry as its last
  // constraint, is a row of the model here and is drawn like any other.
  // min(`kTightRowPrimaries`, width) cyclic entries of it from a random one
  // are primaries: an integer column with a cost, stepped by -1 if the cost
  // is positive and +1 if not, within its bounds up to the row tolerance
  // and not barred by cuOpt's relaxed tabu.  min(`kTightRowHelpers`,
  // width) cyclic entries from a random one are each primary's helpers: a
  // helper `h` of entry `b` goes to `h - a * delta / b`, which keeps the
  // row's activity, an integer one rounded away from its value, then
  // clamped to its bounds.  A zero entry, the primary itself, a non-finite
  // target, a move below the row tolerance or one the relaxed tabu bars
  // skips the helper.  Each pair is scored by `pairScore`; the best wins, a
  // tie going to the smaller objective change, then the older pair
  // (`pairAge`), then the smaller primary, then the smaller helper, as
  // `two_opt_move_t::operator>`; it is applied only if its score is above
  // 0.  Reading: cuOpt's bounds check allows its integrality tolerance;
  // the row tolerance here is HiGHS's `mip_feasibility_tolerance`, which
  // HiGHS uses as its integrality tolerance too.  Charged per entry read
  // and per pair's entries scored.
  bool tryTightRowExchange() {
    if (!problem.violatedConstraints.empty() || !(objectiveWeight > 0.0) ||
        problem.constraints.empty())
      return false;
    refreshTightRowStarts();
    const size_t nRows = tightRowStarts.size();
    // Local copies: the header builds as C++11 (`tryCompoundRepair`).
    const size_t maxRows = kTightRowRows;
    const size_t maxPrimaries = kTightRowPrimaries;
    const size_t maxHelpers = kTightRowHelpers;
    const double tol = problem.rowTolerance();
    uint32_t first = UINT_MAX;
    uint32_t second = UINT_MAX;
    double firstValue = 0.0;
    double secondValue = 0.0;
    double bestScore = -std::numeric_limits<double>::infinity();
    double bestObjectiveDelta = std::numeric_limits<double>::infinity();
    size_t bestAge = SIZE_MAX;
    const size_t firstRow = rng() % nRows;
    for (size_t r = 0; r < maxRows; ++r) {
      const size_t at = (firstRow + r) % nRows;
      const size_t k = tightRowStarts[at];
      const Constraint& row = problem.constraints[k];
      // The row's `<=` half follows it when the next start is not `k + 1`.
      const size_t next =
          at + 1 < nRows ? tightRowStarts[at + 1] : problem.constraints.size();
      const bool split = next > k + 1;
      const auto tight = [&](const Constraint& c) {
        return std::fabs(c.rhs - c.incumbentLhs) <= tol;
      };
      if (!tight(row) && !(split && tight(problem.constraints[k + 1])))
        continue;
      const size_t width = row.coeffs.size();
      if (width < 2) continue;
      const size_t primaries = std::min(maxPrimaries, width);
      const size_t helpers = std::min(maxHelpers, width);
      for (size_t q = 0, p = rng() % width; q < primaries;
           ++q, p = p + 1 == width ? 0 : p + 1) {
        totalEffort += 1;
        const IdxCoeff& entry = row.coeffs[p];
        const uint32_t primary = entry.idx;
        const Var& pv = problem.vars[primary];
        if (entry.coeff == 0.0 || pv.objectiveCoeff == 0.0 ||
            pv.vartype != VarType::Integer)
          continue;
        const double delta = pv.objectiveCoeff > 0.0 ? -1.0 : 1.0;
        const double value = problem.incumbentAssignment[primary] + delta;
        if (value < pv.lb - tol || value > pv.ub + tol ||
            tabuForbids(primary, value, true))
          continue;

        for (size_t hq = 0, hp = rng() % width; hq < helpers;
             ++hq, hp = hp + 1 == width ? 0 : hp + 1) {
          totalEffort += 1;
          const IdxCoeff& h = row.coeffs[hp];
          if (h.idx == primary || h.coeff == 0.0) continue;
          const Var& hv = problem.vars[h.idx];
          const double old = problem.incumbentAssignment[h.idx];
          double helperValue = old - entry.coeff * delta / h.coeff;
          if (hv.vartype == VarType::Integer)
            helperValue = helperValue > old ? std::ceil(helperValue)
                                            : std::floor(helperValue);
          helperValue = std::min(std::max(helperValue, hv.lb), hv.ub);
          const double helperDelta = helperValue - old;
          if (!std::isfinite(helperValue) || std::fabs(helperDelta) < tol ||
              tabuForbids(h.idx, helperValue, true))
            continue;
          const double score = pairScore(primary, delta, h.idx, helperDelta);
          const double objective =
              pv.objectiveCoeff * delta + hv.objectiveCoeff * helperDelta;
          const size_t age = pairAge(primary, h.idx);
          const bool better =
              score != bestScore ? score > bestScore
              : objective != bestObjectiveDelta
                  ? objective < bestObjectiveDelta
              : age != bestAge   ? age < bestAge
              : primary != first ? primary < first
                                 : h.idx < second;
          if (!better) continue;
          bestScore = score;
          bestObjectiveDelta = objective;
          bestAge = age;
          first = primary;
          second = h.idx;
          firstValue = value;
          secondValue = helperValue;
        }
      }
    }
    if (first == UINT_MAX || !(bestScore > 0.0)) return false;
    moveVariable(first, firstValue);
    moveVariable(second, secondValue);
    nTightRowExchanges += 1;
    return true;
  }

  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
]=])
    foreach(_a field reserve clear api local_min impl)
        string(FIND "${FJ_TR}" "${_fj_tr_${_a}_old}" _fj_tr_${_a}_at)
        if(_fj_tr_${_a}_at EQUAL -1)
            message(FATAL_ERROR
                "feasibilityjump.hh patch failed: the #400 anchor '${_a}' no "
                "longer matches (upstream reformat?). Re-anchor the block. "
                "${CLEAN_REBUILD}")
        endif()
        string(REPLACE "${_fj_tr_${_a}_old}" "${_fj_tr_${_a}_new}" FJ_TR "${FJ_TR}")
    endforeach()
    file(WRITE "${MIP_DIR}/feasibilityjump.hh" "${FJ_TR}")
    message(STATUS "Applied tight-row exchange patch to feasibilityjump.hh")
else()
    message(STATUS "Tight-row exchange patch already applied to feasibilityjump.hh, skipping")
endif()

# --- FeasibilityJump: cuOpt's move magnitude hold (#405) ---
# cuOpt's `apply_move` (`cpu/search/update.hpp`) holds every move's new
# value, integer and continuous columns alike, to the column's domain cut to
# ±`start_magnitude_limit` (`tuning.hpp`), unless that cut is empty, on
# every lane.  Here every move that counterparts one `apply_move` carries
# (the jump, the exchanges and pair moves, the network pivot) goes through
# `moveVariable`, which holds it; the kicks, which cuOpt writes
# directly (`search/escape.cpp`), keep `kickVariable` unheld (a random
# redraw already draws inside `kKickValueCap`; the directed kick does not).
# The tabu record reads the held value, as cuOpt's reads the delta it
# recomputes.  With `MovePolicy::magnitudeLimit` at 0, the solver is
# upstream's, draw for draw.  Pinned by `tests/test_fj_move_policy.cpp`.
file(READ "${MIP_DIR}/feasibilityjump.hh" FJ_MH)
string(FIND "${FJ_MH}" "double holdMagnitude(" _fj_mh_found)
if(_fj_mh_found EQUAL -1)
    set(_fj_mh_field_old [=[
    bool tightRowExchange = false;
  };
]=])
    set(_fj_mh_field_new [=[
    bool tightRowExchange = false;
    // mip-heuristics (#405): above 0, cuOpt's `start_magnitude_limit` on
    // every move (`apply_move`): a move's value is clamped into the
    // column's bounds cut to [-magnitudeLimit, magnitudeLimit], unless that
    // range is empty.
    double magnitudeLimit = 0.0;
  };
]=])
    set(_fj_mh_impl_old [=[
  void moveVariable(uint32_t varIdx, double newValue) {
    recordTabu(varIdx, newValue);  // mip-heuristics (#367)
]=])
    set(_fj_mh_impl_new [=[
  void moveVariable(uint32_t varIdx, double newValue) {
    newValue = holdMagnitude(varIdx, newValue);  // mip-heuristics (#405)
    recordTabu(varIdx, newValue);  // mip-heuristics (#367)
]=])
    set(_fj_mh_api_old [=[
  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
]=])
    set(_fj_mh_api_new [=[
  // mip-heuristics (#405): `value` held to `magnitudeLimit`, as cuOpt's
  // `apply_move` holds it; `value` itself when the limit is 0 or the
  // column's domain lies wholly past it.  Bounds and the limit are
  // integral, so an integer column's value stays integral.
  double holdMagnitude(uint32_t varIdx, double value) const {
    const double limit = movePolicy.magnitudeLimit;
    if (!(limit > 0.0)) return value;
    const Var& var = problem.vars[varIdx];
    const double lo = std::max(var.lb, -limit);
    const double hi = std::min(var.ub, limit);
    if (lo <= hi) value = std::min(std::max(value, lo), hi);
    return value;
  }

  // Set `varIdx` to `newValue` and update every move it touches: upstream's
  // `doVariableMove` tail, shared with the exchange (#218).
]=])
    foreach(_a field impl api)
        string(FIND "${FJ_MH}" "${_fj_mh_${_a}_old}" _fj_mh_${_a}_at)
        if(_fj_mh_${_a}_at EQUAL -1)
            message(FATAL_ERROR
                "feasibilityjump.hh patch failed: the #405 anchor '${_a}' no "
                "longer matches (upstream reformat?). Re-anchor the block. "
                "${CLEAN_REBUILD}")
        endif()
        string(REPLACE "${_fj_mh_${_a}_old}" "${_fj_mh_${_a}_new}" FJ_MH "${FJ_MH}")
    endforeach()
    file(WRITE "${MIP_DIR}/feasibilityjump.hh" "${FJ_MH}")
    message(STATUS "Applied move magnitude hold patch to feasibilityjump.hh")
else()
    message(STATUS "Move magnitude hold patch already applied to feasibilityjump.hh, skipping")
endif()

# Note: upstream's standalone `feasibilityJump()` is *not* patched to charge
# `heuristic_effort_used`, and used to be.  That charge existed for the one
# configuration where the native call site fired — `mip_heuristic_suite=off`
# — and Patch A below retires that site at every configuration (#167), so
# the `+=` had no reachable caller left.  `EffortLedger` is now the only
# writer of that counter anywhere in the build.

# ── Patch HighsMipSolver.cpp: insert heuristic call sites ──
file(READ "${MIP_DIR}/HighsMipSolver.cpp" CONTENT)

# Defensive check, and the one place a retired option name still earns its
# keep: this file carries no version marker, so the HighsOptions.h gate
# above cannot speak for it, and the idempotency sentinel below
# ('heuristics::run_presolve') is present in every layout the call site has
# ever had.  An in-place upgrade would therefore keep the old call site,
# which computed one shared budget from mip_heuristic_presolve_effort and
# passed it in — an option that no longer exists, and an arity run_presolve
# no longer has.  Force a clean rebuild with an actionable message rather
# than a confusing compile error.
string(FIND "${CONTENT}" "mip_heuristic_presolve_effort" _stale_presolve_budget)
if(NOT _stale_presolve_budget EQUAL -1)
    message(FATAL_ERROR
        "HighsMipSolver.cpp derives one shared presolve heuristic budget from "
        "'mip_heuristic_presolve_effort'; that option was replaced by the four "
        "per-heuristic 'mip_heuristic_<name>_effort' options, which "
        "heuristics::run_presolve now reads itself. "
        "${CLEAN_REBUILD}")
endif()

# The second retired option, by the same contract and for the same reason
# (#167).  Patch A's inserted condition used to read
# `mip_heuristic_suite == "off"`, gating upstream's standalone
# FeasibilityJump call site; that option no longer exists on
# `HighsOptionsStruct`.  A tree whose HighsOptions.h was restored while this
# file kept its version-24 patch passes the marker gate as fresh, skips this
# block as already applied, and fails deep inside upstream's own file
# referencing a member that is gone.
string(FIND "${CONTENT}" "mip_heuristic_suite" _stale_suite_call_site)
if(NOT _stale_suite_call_site EQUAL -1)
    message(FATAL_ERROR
        "HighsMipSolver.cpp gates a call site on 'mip_heuristic_suite'; that "
        "option was retired and a heuristic is now selected by its own "
        "'mip_heuristic_<name>_effort' being above zero. "
        "${CLEAN_REBUILD}")
endif()

string(FIND "${CONTENT}" "heuristics::run_presolve" _found)
if(_found EQUAL -1)
    # Add includes at top (after existing includes)
    string(REPLACE
      "#include \"mip/HighsMipSolver.h\""
      "#include \"mip/HighsMipSolver.h\"\n#include \"early_heuristics.h\"\n#include \"fpr_lp.h\"\n#include \"mode_dispatch.h\""
      CONTENT "${CONTENT}")

    # Patch A0: FeasibilityJump on the original model while presolve runs
    # (#205).  The RAII object starts the worker thread just before
    # `runMipPresolve` (a no-op unless `mip_heuristic_early_fj_effort` is
    # above zero) and `finish()` stops it, joins it and hands its best
    # solution to `solution_`, HiGHS's original-space incumbent, which
    # `runSetup` then crushes into the presolved space as a MIP start.
    # `finish()` sits behind presolve's status verdict (time limit, memory,
    # error) and ahead of the exit that acts on it, so it sees that verdict
    # too; the destructor joins on every other return.  Since v1.16.0 the
    # time-limit verdict is presolve's own `kTimeout` only: a presolve that
    # finishes past the clock leaves `kNotset` and goes on to `runSetup`,
    # as an unpatched binary does.
    string(REPLACE
      "  profiling_->start(kMipClockRunPresolve);\n"
      "  profiling_->start(kMipClockRunPresolve);\n  heuristics::EarlyFj early_fj(*this);  // mip-heuristics (#205)\n"
      CONTENT "${CONTENT}")
    string(REPLACE
      "  if (modelstatus_ != HighsModelStatus::kNotset) {\n    HighsModelStatus presolveStatus = modelstatus_;\n"
      "  early_fj.finish();  // mip-heuristics (#205)\n  if (modelstatus_ != HighsModelStatus::kNotset) {\n    HighsModelStatus presolveStatus = modelstatus_;\n"
      CONTENT "${CONTENT}")

    # Patch A: retire upstream's standalone FeasibilityJump call site.
    #
    # It never fires.  Our chain owns FJ at every configuration, so leaving
    # the native site live would double-run the heuristic, and the condition
    # is rewritten to a literal `false` rather than deleted so the code
    # upstream maintains stays visible and the anchor stays exact.
    #
    # It used to fire at `mip_heuristic_suite == "off"`, on the rationale
    # that the patch-overhead row "must run exactly what an unpatched binary
    # runs — which includes upstream's single-threaded FeasibilityJump".
    # That stopped being true when #139 corrected two defects in
    # `feasibilityjump.hh`, which both call sites share: what ran at `off`
    # was *our* FJ at upstream's call site, so `off` was neither a vanilla
    # baseline nor a heuristic-free run, and the one thing that did need it
    # — `bench/check_vanilla_equivalence.py` — disables FJ on both sides
    # anyway, precisely because the two FJ paths differ.  #167 retired the
    # suite option and the restore with it.
    #
    # `mip_heuristic_run_feasibility_jump` keeps its meaning and is read in
    # `heuristics::entry_enabled` instead: setting it false disables
    # FeasibilityJump, the same thing `mip_heuristic_fj_effort = 0` does.
    string(REPLACE
      "if (options_mip_->mip_heuristic_run_feasibility_jump) {"
      "if (false) {  // mip-heuristics: our chain owns FJ; the native call site never runs"
      CONTENT "${CONTENT}")

    # Patch A2: insert custom heuristics block via mode_dispatch.  The call
    # is bare: each heuristic's budget comes from its own
    # mip_heuristic_<name>_effort option, derived inside run_presolve, so
    # the patch string carries no budget arithmetic to drift out of sync
    # with the source tree.
    #
    # Patch A3 rides along directly behind it: the mip_heuristic_presolve_only
    # early exit (#106).  It takes the same path the infeasibility exit above
    # takes — this is the last point in `run()` before `evaluateRootNode`, so
    # returning here is what "before the root LP" means — with a status that
    # keeps the incumbent instead of discarding it.
    #
    # The status is `kSolutionLimit`, and the choice is not arbitrary:
    #
    #  * It is what HiGHS itself assigns when a user-configured *search-size*
    #    limit stops the solve — `mip_max_nodes`, `mip_max_leaves` and
    #    `mip_max_improving_sols` all set it in `HighsMipSolverData::
    #    checkLimits`.  Presolve-only is that same kind of limit; it is
    #    morally `mip_max_nodes = 0`, which is the option this feature exists
    #    because HiGHS checks *inside* the B&B loop, after the root LP.
    #  * `cleanupSolve` overwrites only `kNotset` and `kInfeasible`, so this
    #    survives to the caller.  `kNotset` would be rewritten to `kOptimal`
    #    whenever the chain found anything — claiming optimality for a solve
    #    that never computed a dual bound — and `kInfeasible` would do the
    #    same, having lied in the log line on the way.
    #  * It maps to `HighsStatus::kWarning`, so a caller sees that the solve
    #    did not run to completion, and the solution is still extracted:
    #    `Highs::callSolveMip` keys that off `solution_objective_`, never off
    #    the model status.
    #  * It stays honest when the chain found nothing: status kSolutionLimit,
    #    infinite primal bound, solution status "-".
    #
    # No `!submip` guard: presolve-only never reaches B&B, so it never
    # reaches the dive heuristics that build sub-MIPs, and no sub-MIP can be
    # constructed under this option in the first place.
    string(REPLACE
      "    }\n    // End of pre-root-node heuristics"
      "    }\n    if (heuristics::run_presolve(*this)) {\n      modelstatus_ = HighsModelStatus::kInfeasible;\n      cleanupSolve();\n      return;\n    }\n    if (options_mip_->mip_heuristic_presolve_only) {\n      // mip-heuristics: stop before the root LP, keeping the incumbent.\n      // kSolutionLimit is what HiGHS assigns for its own search-size\n      // limits (mip_max_nodes/leaves/improving_sols), and cleanupSolve\n      // leaves it alone, so the presolve incumbent is reported as found.\n      modelstatus_ = HighsModelStatus::kSolutionLimit;\n      cleanupSolve();\n      return;\n    }\n\n    // End of pre-root-node heuristics"
      CONTENT "${CONTENT}")

    # This block had no check at all, and it is the one whose miss is
    # worst: if A2's anchor stops matching while A's still does, the tree
    # compiles and links, but `heuristics::run_presolve` is never called
    # *and* vanilla's standalone FJ only runs at suite=off — a binary that
    # runs no primal heuristics whatsoever, in every configuration a
    # benchmark would use, while still printing the "mip-heuristics patch
    # active" banner.  The mirror case (A misses, A2 lands) double-runs FJ
    # and quietly invalidates the vanilla-equivalence row of the benchmark
    # matrix (epic #88 coupling I).  Neither shows up as a build failure,
    # so nothing else would catch it.
    #
    # A3's miss is quieter still: `mip_heuristic_presolve_only` would be a
    # registered option that silently does nothing, so a presolve-only
    # screen would run full solves and score them as if they had stopped
    # after presolve.  It shares A2's anchor, so in practice it lands or
    # misses with it — check it anyway, because it is the half whose
    # failure produces plausible numbers rather than none.
    string(FIND "${CONTENT}" "heuristics::run_presolve" _presolve_check)
    string(FIND "${CONTENT}" "the native call site never runs" _fj_off_check)
    string(FIND "${CONTENT}" "mip_heuristic_presolve_only" _presolve_only_check)
    # A0's two halves miss quietly too, and differently: without the
    # constructor `early_fj` is undeclared and the build fails, but without
    # `finish()` the worker runs until the destructor and its solution is
    # never handed over — an option that costs a thread and returns nothing.
    string(FIND "${CONTENT}" "heuristics::EarlyFj early_fj" _early_start_check)
    string(FIND "${CONTENT}" "early_fj.finish()" _early_finish_check)
    if(_presolve_check EQUAL -1 OR _fj_off_check EQUAL -1 OR _presolve_only_check EQUAL -1
       OR _early_start_check EQUAL -1 OR _early_finish_check EQUAL -1)
        message(FATAL_ERROR
            "HighsMipSolver.cpp presolve patch failed "
            "(run_presolve=${_presolve_check}, fj_disable=${_fj_off_check}, "
            "presolve_only=${_presolve_only_check}, early_start=${_early_start_check}, "
            "early_finish=${_early_finish_check}). "
            "Upstream HiGHS likely restructured the pre-root-node heuristics "
            "block so an exact-string anchor no longer matches. "
            "Please update Patch A/A2 in third_party/highs_patch/apply_patch.cmake. "
            "${CLEAN_REBUILD}")
    endif()

    file(WRITE "${MIP_DIR}/HighsMipSolver.cpp" "${CONTENT}")
    message(STATUS "Applied presolve heuristic patches to HighsMipSolver.cpp")
else()
    message(STATUS "Presolve heuristic patches already applied to HighsMipSolver.cpp, skipping")
endif()

# ── Patch C: insert fpr_lp::run after RENS/RINS in the B&B dive heuristics ──
# Separate idempotency block so it can be applied independently of A/A2.
# HiGHS 1.15 moved the RENS/RINS block into a runHeuristics() lambda; the
# anchor is the profiling stop + infeasible() flag and return that end it
# (1.16 made the lambda report infeasibility through an out-parameter).
# The call is deliberately bare: gating and budget
# derivation (shared RENS/RINS LP-iteration headroom) live inside
# fpr_lp::run so the patch string stays minimal.
file(READ "${MIP_DIR}/HighsMipSolver.cpp" CONTENT)

# Defensive check: the pre-split insertion passed an nnz-based budget and
# gated on mip_heuristic_run_fpr at the call site.  The sentinel below
# ('fpr_lp::run') is present in both layouts; the old two-argument call no
# longer matches the fpr_lp::run signature, so force a clean rebuild with
# an actionable message instead of a confusing compile error.
string(FIND "${CONTENT}" "fpr_lp::run(*this, heuristic_effort_budget" _stale_fprlp_call)
if(NOT _stale_fprlp_call EQUAL -1)
    message(FATAL_ERROR
        "HighsMipSolver.cpp contains the pre-split two-argument fpr_lp::run "
        "call site.  fpr_lp now derives its budget from the shared RENS/RINS "
        "LP-iteration headroom internally. "
        "${CLEAN_REBUILD}")
endif()

string(FIND "${CONTENT}" "fpr_lp::run" _fprlp_found)
if(_fprlp_found EQUAL -1)
    string(REPLACE
      "    if (!mipdata_->parallelLockActive())\n      profiling_->stop(kMipClockDivePrimalHeuristics);\n\n    if (worker.getGlobalDomain().infeasible()) infeasible = true;\n    return false;"
      "    fpr_lp::run(*this);\n    if (!mipdata_->parallelLockActive())\n      profiling_->stop(kMipClockDivePrimalHeuristics);\n\n    if (worker.getGlobalDomain().infeasible()) infeasible = true;\n    return false;"
      CONTENT "${CONTENT}")

    string(FIND "${CONTENT}" "fpr_lp::run" _fprlp_check)
    if(_fprlp_check EQUAL -1)
        message(FATAL_ERROR
            "HighsMipSolver.cpp post-patch sanity check failed: "
            "'fpr_lp::run' not found after patching. "
            "Upstream HiGHS likely restructured the runHeuristics block so the "
            "exact-string anchor no longer matches. "
            "Please update Patch C in third_party/highs_patch/apply_patch.cmake. "
            "${CLEAN_REBUILD}")
    endif()

    file(WRITE "${MIP_DIR}/HighsMipSolver.cpp" "${CONTENT}")
    message(STATUS "Applied fpr_lp B&B dive patch to HighsMipSolver.cpp")
else()
    message(STATUS "fpr_lp B&B dive patch already applied, skipping")
endif()


# ── Patch D: no cudaDeviceReset at the end of a cuPDLP-C solve (#299) ──
# Upstream's `solveLpCupdlp` ends every GPU solve with `cudaDeviceReset()`,
# which destroys the process's primary CUDA context and frees every device
# allocation in it, the other threads' included.  HiGHS v1.16 runs RINS on
# several workers at once, and each sub-MIP's Scylla has its own
# `ContestedPdlp`, so one sub-MIP's reset killed the context under another's
# solve: a SIGSEGV in cuPDLP-C, or "context is destroyed" and a hang.  It
# would do the same to a GPU FJ climber.  On success, `PDHG_Destroy` and
# `problem_clear` above it release the solve's own buffers and its
# cuBLAS/cuSPARSE handles, so the reset frees nothing a solve still holds
# (a failed handle destroy only leaks that handle: Patch F takes out its
# early return from `PDHG_Clear`).  The block's last CUDA error check
# stays, as `cudaGetLastError()`.  The text is the same in a CPU tree (the
# block is `#if !defined(CUPDLP_CPU)`), so it is patched in both.
set(PDLP_DIR "${SOURCE_DIR}/highs/pdlp")
file(READ "${PDLP_DIR}/CupdlpWrapper.cpp" CUPDLP_CONTENT)
string(FIND "${CUPDLP_CONTENT}" "mip-heuristics: no cudaDeviceReset" _no_reset_found)
if(_no_reset_found EQUAL -1)
    string(REPLACE [=[
#if !defined(CUPDLP_CPU)
  if (check_cuda_call(cudaDeviceReset(), __FILE__, __LINE__) != cudaSuccess) {
    model_status = HighsModelStatus::kSolveError;
    return HighsStatus::kError;
    // CHECK_CUDA(cudaDeviceReset())
  }
#endif
]=] [=[
#if !defined(CUPDLP_CPU)
  // mip-heuristics: no cudaDeviceReset (#299).  It destroys the process's
  // CUDA context under every other thread still on the device.
  if (check_cuda_call(cudaGetLastError(), __FILE__, __LINE__) != cudaSuccess) {
    model_status = HighsModelStatus::kSolveError;
    return HighsStatus::kError;
  }
#endif
]=]
      CUPDLP_CONTENT "${CUPDLP_CONTENT}")

    string(FIND "${CUPDLP_CONTENT}" "mip-heuristics: no cudaDeviceReset" _no_reset_check)
    string(FIND "${CUPDLP_CONTENT}" "cudaDeviceReset()," _reset_left)
    if(_no_reset_check EQUAL -1 OR NOT _reset_left EQUAL -1)
        message(FATAL_ERROR
            "CupdlpWrapper.cpp patch failed: the cudaDeviceReset block at the "
            "end of solveLpCupdlp no longer matches (upstream changed it?). "
            "Please update Patch D in third_party/highs_patch/apply_patch.cmake. "
            "${CLEAN_REBUILD}")
    endif()

    file(WRITE "${PDLP_DIR}/CupdlpWrapper.cpp" "${CUPDLP_CONTENT}")
    message(STATUS "Applied no-cudaDeviceReset patch to CupdlpWrapper.cpp")
else()
    message(STATUS "No-cudaDeviceReset patch already applied to CupdlpWrapper.cpp, skipping")
endif()


# ── Patch E: long-lived mode's owner, drain, slot and stop sites (#332, #356) ──
# One solve-scoped owner (`heuristics::LongLived`, src/long_lived.h) for the
# main MIP, from just after the master worker exists to the start of
# `cleanupSolve`.  Declared before the `restart:` label, which only a
# backward `goto` reaches, so one owner spans every restart.  The drain goes
# at the top of `queryExternalSolution`, the one function all seven of
# HiGHS's external-solution poll points call (all `!submip`, none with the
# parallel lock held).  `cleanupSolve` stops it first: every exit of `run`
# after setup goes through it, and its postsolve must see the last drain.
# In a sub-MIP, or with the option off, the pointer stays null and every
# call is a null test.
file(READ "${MIP_DIR}/HighsMipSolver.h" LL_H)
file(READ "${MIP_DIR}/HighsMipSolver.cpp" LL_CPP)
file(READ "${MIP_DIR}/HighsMipSolverData.cpp" LL_DATA)
file(READ "${MIP_DIR}/HighsPrimalHeuristics.cpp" LL_PRIMAL)
string(FIND "${LL_CPP}" "heuristics::LongLived" _ll_found)
if(_ll_found EQUAL -1)
    string(REPLACE
      "class HighsMipSolver {\n"
      "namespace heuristics {\nclass LongLivedOwner;  // mip-heuristics (#332)\n}\n\nclass HighsMipSolver {\n"
      LL_H "${LL_H}")
    string(REPLACE
      "  std::unique_ptr<HighsMipSolverData> mipdata_;\n"
      "  std::unique_ptr<HighsMipSolverData> mipdata_;\n  // mip-heuristics (#332): the long-lived owner while the main MIP's solve\n  // runs with mip_heuristic_long_lived, else null.\n  heuristics::LongLivedOwner* long_lived_ = nullptr;\n  // mip-heuristics (#467): whether the main MIP runs long-lived slots, set\n  // on its solving thread; a sub-MIP holds its parent's (solveSubMip).\n  bool long_lived_slots_ = false;\n"
      LL_H "${LL_H}")
    string(REPLACE
      "#include \"mode_dispatch.h\"\n"
      "#include \"long_lived.h\"\n#include \"mode_dispatch.h\"\n"
      LL_CPP "${LL_CPP}")
    string(REPLACE
      "  HighsMipWorker& master_worker = mipdata_->workers[0];\n\nrestart:\n"
      "  HighsMipWorker& master_worker = mipdata_->workers[0];\n  heuristics::LongLived long_lived(*this);  // mip-heuristics (#332)\n\nrestart:\n"
      LL_CPP "${LL_CPP}")
    # The drain at the B&B loop's poll can prune every open node; the root
    # pass then pops without testing the queue again (`popBestBoundNode` on
    # an empty queue reads `nodes[-1]`).  No worker holds a node at the loop
    # top, so an empty queue there is the loop's own exit, taken as the
    # loop's later empty-queue `break` takes it: lower bound and display
    # line first, so an infeasible-domain `clear()` in `addIncumbent` does
    # not leave the dual bound below the incumbent.
    string(REPLACE
      "          solution_objective_, kExternalMipSolutionQueryOriginBeforeDive);\n"
      "          solution_objective_, kExternalMipSolutionQueryOriginBeforeDive);\n    // mip-heuristics (#332): the drain may have pruned every open node.\n    if (mipdata_->nodequeue.empty()) {\n      mipdata_->updateLowerBound(std::min(\n          mipdata_->upper_bound, mipdata_->nodequeue.getBestLowerBound()));\n      mipdata_->printDisplayLine();\n      break;\n    }\n"
      LL_CPP "${LL_CPP}")
    string(REPLACE
      "void HighsMipSolver::cleanupSolve() {\n"
      "void HighsMipSolver::cleanupSolve() {\n  heuristics::stop_long_lived(*this);  // mip-heuristics (#332)\n"
      LL_CPP "${LL_CPP}")
    # The slots start once the presolve chain has returned (#356), past its
    # presolve-only exit; a restart's `goto restart` reaches this again and
    # starts nothing, the slots running already.  They pause at the top of
    # `performRestart`, before it overwrites the presolved model they read,
    # and resume once its `runSetup` has built the new one (#361): the one
    # place every restart, at the root or in B&B, goes through.
    string(REPLACE
      "\n\n    // End of pre-root-node heuristics\n"
      "\n    heuristics::start_long_lived(*this);  // mip-heuristics (#356)\n\n    // End of pre-root-node heuristics\n"
      LL_CPP "${LL_CPP}")
    string(REPLACE
      "void HighsMipSolverData::performRestart() {\n"
      "void HighsMipSolverData::performRestart() {\n  heuristics::restart_long_lived(mipsolver);  // mip-heuristics (#356)\n"
      LL_DATA "${LL_DATA}")
    string(REPLACE
      "  runSetup();\n  if (mipsolver.terminate()) return;\n\n  postSolveStack.removeCutsFromModel(numCuts);\n"
      "  runSetup();\n  if (mipsolver.terminate()) return;\n\n  postSolveStack.removeCutsFromModel(numCuts);\n  heuristics::resume_long_lived(mipsolver);  // mip-heuristics (#361)\n"
      LL_DATA "${LL_DATA}")
    string(REPLACE
      "#include \"mode_dispatch.h\"\n"
      "#include \"long_lived.h\"\n#include \"mode_dispatch.h\"\n"
      LL_DATA "${LL_DATA}")
    string(REPLACE
      "    const ExternalMipSolutionQueryOrigin external_solution_query_origin) {\n  assert(!mipsolver.submip);\n"
      "    const ExternalMipSolutionQueryOrigin external_solution_query_origin) {\n  assert(!mipsolver.submip);\n  heuristics::drain_long_lived(mipsolver);  // mip-heuristics (#332)\n"
      LL_DATA "${LL_DATA}")
    # Every caller passes `solution_objective_`, read before the drain could
    # improve it; the user-solution callback reads it after.
    string(REPLACE
      "  if (use_callback) {\n    setCallbackDataOut(original_space_objective_value);\n"
      "  if (use_callback) {\n    // mip-heuristics (#332): after the drain, which may have improved it.\n    setCallbackDataOut(mipsolver.long_lived_ != nullptr\n                           ? mipsolver.solution_objective_\n                           : original_space_objective_value);\n"
      LL_DATA "${LL_DATA}")
    # A sub-MIP copies its parent's options but not whether the parent's
    # slots run, which also depends on the size floor and on their start
    # (#467); `run_presolve` skips a sub-MIP's chain on it (#337).
    string(REPLACE
      "  HighsMipSolver submipsolver(*mipsolver.callback_, submipoptions, submip,\n                              solution, true, mipsolver.submip_level + 1);\n"
      "  HighsMipSolver submipsolver(*mipsolver.callback_, submipoptions, submip,\n                              solution, true, mipsolver.submip_level + 1);\n  submipsolver.long_lived_slots_ = mipsolver.long_lived_slots_;  // mip-heuristics (#467)\n"
      LL_PRIMAL "${LL_PRIMAL}")

    foreach(_ll_check
            "LL_H|class LongLivedOwner;"
            "LL_H|heuristics::LongLivedOwner* long_lived_"
            "LL_H|bool long_lived_slots_ = false;"
            "LL_PRIMAL|submipsolver.long_lived_slots_ = mipsolver.long_lived_slots_;"
            "LL_CPP|#include \"long_lived.h\""
            "LL_CPP|heuristics::LongLived long_lived(*this)"
            "LL_CPP|heuristics::stop_long_lived(*this)"
            "LL_CPP|heuristics::start_long_lived(*this)"
            "LL_CPP|the drain may have pruned every open node"
            "LL_DATA|#include \"long_lived.h\""
            "LL_DATA|heuristics::drain_long_lived(mipsolver)"
            "LL_DATA|heuristics::restart_long_lived(mipsolver)"
            "LL_DATA|heuristics::resume_long_lived(mipsolver)"
            "LL_DATA|? mipsolver.solution_objective_")
        string(REGEX REPLACE "^([^|]+)\\|.*$" "\\1" _ll_var "${_ll_check}")
        string(REGEX REPLACE "^[^|]+\\|(.*)$" "\\1" _ll_text "${_ll_check}")
        string(FIND "${${_ll_var}}" "${_ll_text}" _ll_at)
        if(_ll_at EQUAL -1)
            message(FATAL_ERROR
                "Long-lived patch sanity check failed: '${_ll_text}' not found "
                "after patching (upstream changed the anchor?). "
                "Please update Patch E in third_party/highs_patch/apply_patch.cmake. "
                "${CLEAN_REBUILD}")
        endif()
    endforeach()

    file(WRITE "${MIP_DIR}/HighsMipSolver.h" "${LL_H}")
    file(WRITE "${MIP_DIR}/HighsMipSolver.cpp" "${LL_CPP}")
    file(WRITE "${MIP_DIR}/HighsMipSolverData.cpp" "${LL_DATA}")
    file(WRITE "${MIP_DIR}/HighsPrimalHeuristics.cpp" "${LL_PRIMAL}")
    message(STATUS "Applied long-lived patch to HighsMipSolver.h/.cpp, HighsMipSolverData.cpp and HighsPrimalHeuristics.cpp")
else()
    message(STATUS "Long-lived patch already applied, skipping")
endif()


# ── Patch F: a device failure in cuPDLP-C ends the solve, not the process (#430) ──
# Upstream's GPU build calls `exit` on some failed CUDA calls, reads no return
# code of `problem_alloc` and `PDHG_Alloc`, and leaves an allocation macro's
# failure unreported, so a failed `cudaMalloc` ended in a SIGSEGV or in a
# wrong model status.  Every failed check now raises one flag, thread-local
# because a solve runs on one thread, and `solveLpCupdlp` returns kError with
# no valid solution if it is raised.  Three things make that enough:
#   - an allocation macro's failure also sets `retcode`, so `resobj_Alloc`
#     launches no kernel on a null pointer (that would kill the context under
#     every other thread), and a failed setup skips the solve;
#   - the main loop and the adaptive step loop stop when the flag is raised,
#     as a step of NaNs would otherwise never be accepted;
#   - the structs are zeroed at allocation and the cleanup tolerates nulls.
# The C files' other `exit` calls cannot be reached from `solveLpCupdlp` (they
# need a matrix format, device, norm, alpha or line search it never sets).
# The flag exists in GPU trees only; CPU trees get the zeroed structs and the
# reading of the two return codes.  The marker is in the last replacement: a
# run that stops half way leaves none, so the next run fails too.
#
# Replaces `old`, which must occur once, or as often as the optional fourth
# argument says.
function(pdlp_replace file old new)
    file(READ "${PDLP_DIR}/${file}" content)
    set(want 1)
    if(ARGC GREATER 3)
        set(want ${ARGV3})
    endif()
    string(REPLACE "${old}" "" without "${content}")
    string(LENGTH "${content}" length)
    string(LENGTH "${without}" length_without)
    string(LENGTH "${old}" length_old)
    math(EXPR hits "(${length} - ${length_without}) / ${length_old}")
    if(NOT hits EQUAL want)
        message(FATAL_ERROR
            "${file} patch failed: the text '${old}' was found ${hits} times, "
            "not ${want} (upstream changed it?). "
            "Please update Patch F in third_party/highs_patch/apply_patch.cmake. "
            "${CLEAN_REBUILD}")
    endif()
    string(REPLACE "${old}" "${new}" content "${content}")
    file(WRITE "${PDLP_DIR}/${file}" "${content}")
endfunction()

file(READ "${PDLP_DIR}/CupdlpWrapper.cpp" CUPDLP_CONTENT)
string(FIND "${CUPDLP_CONTENT}" "mip-heuristics: device failure" _device_failure_found)
if(_device_failure_found EQUAL -1)
    set(_kernels "cupdlp/cuda/cupdlp_cuda_kernels.cuh")
    pdlp_replace(${_kernels} "exit(EXIT_FAILURE); }" "return; }" 3)
    pdlp_replace(${_kernels} "goto exit_cleanup;" "CUPDLP_DEVICE_BAIL;" 9)
    pdlp_replace(${_kernels}
        "  if (status != cudaSuccess) {\n    printf("
        "  if (status != cudaSuccess) {\n    cupdlp_note_device_failure();\n    printf(" 2)
    pdlp_replace(${_kernels}
        "  if (status != CUSPARSE_STATUS_SUCCESS) {\n"
        "  if (status != CUSPARSE_STATUS_SUCCESS) {\n    cupdlp_note_device_failure();\n")
    pdlp_replace(${_kernels}
        "  if (status != CUBLAS_STATUS_SUCCESS) {\n"
        "  if (status != CUBLAS_STATUS_SUCCESS) {\n    cupdlp_note_device_failure();\n")
    pdlp_replace(${_kernels}
        "static inline cudaError_t check_cuda_call("
        [=[
// mip-heuristics (#430): the calling thread's device failure flag.
#ifdef __cplusplus
extern "C" {
#endif
void cupdlp_note_device_failure(void);
void cupdlp_clear_device_failure(void);
int cupdlp_device_failed(void);
#ifdef __cplusplus
}
#endif

#define CUPDLP_DEVICE_BAIL          \
  {                                 \
    cupdlp_note_device_failure();   \
    retcode = RETCODE_FAILED;       \
    goto exit_cleanup;              \
  }

static inline cudaError_t check_cuda_call(]=])

    set(_linalg_cu "cupdlp/cuda/cupdlp_cudalinalg.cu")
    pdlp_replace(${_linalg_cu}
        "extern \"C\" {\n\ncupdlp_int cuda_alloc_MVbuffer("
        [=[
// mip-heuristics (#430): raised by every failed device call of this thread's
// solve, read by the solve's loops and by solveLpCupdlp.
static thread_local int device_failure = 0;

extern "C" {

void cupdlp_note_device_failure(void) { device_failure = 1; }
void cupdlp_clear_device_failure(void) { device_failure = 0; }
int cupdlp_device_failed(void) { return device_failure; }

cupdlp_int cuda_alloc_MVbuffer(]=])
    pdlp_replace(${_linalg_cu}
        "  int warpSize;\n  CHECK_CUDA_IGNORE("
        "  *dX2 = *dY2 = *dInter = 0.0;\n  int warpSize = 0;\n  CHECK_CUDA_IGNORE(")
    pdlp_replace(${_linalg_cu}
        "    printf(\"warpSize\\n\");\n    exit(1);\n"
        "    printf(\"warpSize\\n\");\n    cupdlp_note_device_failure();\n    return;\n")

    foreach(_type CUPDLPvec CUPDLPdense CUPDLPcsr CUPDLPcsc CUPDLPsettings
            CUPDLPresobj CUPDLPiterates CUPDLPstepsize CUPDLPtimers)
        pdlp_replace("cupdlp/glbopts.h"
            "(${_type}*)malloc((size) * sizeof(${_type}));"
            "(${_type}*)calloc((size), sizeof(${_type}));")
    endforeach()
    foreach(_type CUPDLPwork CUPDLPproblem CUPDLPdata)
        pdlp_replace("CupdlpWrapper.h"
            "(${_type}*)malloc((size) * sizeof(${_type}));"
            "(${_type}*)calloc((size), sizeof(${_type}));")
    endforeach()

    set(_utils "cupdlp/cupdlp_utils.c")
    pdlp_replace(${_utils}
        "CHECK_CUSPARSE(cusparseDestroySpMat("
        "CHECK_CUSPARSE_IGNORE(cusparseDestroySpMat(" 2)
    pdlp_replace(${_utils}
        "    CHECK_CUSPARSE(cusparseDestroyDnVec(vec->cuda_vec))\n"
        "    if (vec->cuda_vec) CHECK_CUSPARSE_IGNORE(cusparseDestroyDnVec(vec->cuda_vec))\n")
    pdlp_replace(${_utils}
        "  CHECK_CUBLAS(cublasDestroy(w->cublashandle))\n"
        "  if (w->cublashandle) CHECK_CUBLAS_IGNORE(cublasDestroy(w->cublashandle))\n")
    pdlp_replace(${_utils}
        "  CHECK_CUSPARSE(cusparseDestroy(w->cusparsehandle))\n"
        "  if (w->cusparsehandle) CHECK_CUSPARSE_IGNORE(cusparseDestroy(w->cusparsehandle))\n")
    pdlp_replace(${_utils}
        "  CHECK_CUDA(cudaFree(w->dBuffer_"
        "  CHECK_CUDA_IGNORE(cudaFree(w->dBuffer_" 2)
    pdlp_replace(${_utils}
        "  timers->FreeDeviceMemTime += getTimeStamp() - begin;\n#endif\n\n  // Call timers_clear"
        "  if (timers) timers->FreeDeviceMemTime += getTimeStamp() - begin;\n#endif\n\n  // Call timers_clear")
    pdlp_replace(${_utils}
        "    timers_clear(settings->nLogLevel, timers);"
        "    timers_clear(settings ? settings->nLogLevel : 0, timers);")

    pdlp_replace("cupdlp/cupdlp_solver.c"
        "    PDHG_Compute_SolvingTime(pdhg);\n    \n#if CUPDLP_DUMP_ITERATES_STATS"
        [=[
#ifndef CUPDLP_CPU
    // mip-heuristics (#430): solveLpCupdlp reports the failure.
    if (cupdlp_device_failed()) break;
#endif
    PDHG_Compute_SolvingTime(pdhg);

#if CUPDLP_DUMP_ITERATES_STATS]=])
    pdlp_replace("cupdlp/cupdlp_step.c"
        "    cupdlp_compute_interaction_and_movement(pdhg, &dMovement, &dInteraction);\n"
        [=[
    cupdlp_compute_interaction_and_movement(pdhg, &dMovement, &dInteraction);
#ifndef CUPDLP_CPU
    // mip-heuristics (#430): no step is accepted on garbage.
    if (cupdlp_device_failed()) {
      retcode = RETCODE_FAILED;
      goto exit_cleanup;
    }
#endif
]=])

    pdlp_replace("CupdlpWrapper.cpp"
        "#ifdef CUPDLP_GPU\n  cupdlp_float cuda_prepare_time"
        "#ifdef CUPDLP_GPU\n  // mip-heuristics (#430): the flag is this solve's, and an\n  // error another user of the device left pending is not.\n  cupdlp_clear_device_failure();\n  cudaGetLastError();\n  cupdlp_float cuda_prepare_time")
    pdlp_replace("CupdlpWrapper.cpp"
        "  if (status_cusparse != CUSPARSE_STATUS_SUCCESS) {\n"
        "  if (status_cusparse != CUSPARSE_STATUS_SUCCESS) {\n    cupdlp_note_device_failure();\n")
    pdlp_replace("CupdlpWrapper.cpp"
        "  if (status_cublas != CUBLAS_STATUS_SUCCESS) {\n"
        "  if (status_cublas != CUBLAS_STATUS_SUCCESS) {\n    cupdlp_note_device_failure();\n")
    pdlp_replace("CupdlpWrapper.cpp"
        "  problem_alloc(prob, nRows, nCols, nEqs, cost, offset, sense_origin, csc_cpu,\n                src_matrix_format, dst_matrix_format, rhs, lower, upper,\n                &alloc_matrix_time, &copy_vec_time);\n"
        [=[
  bool setup_ok =
      problem_alloc(prob, nRows, nCols, nEqs, cost, offset, sense_origin,
                    csc_cpu, src_matrix_format, dst_matrix_format, rhs, lower,
                    upper, &alloc_matrix_time, &copy_vec_time) == RETCODE_OK;
#if !defined(CUPDLP_CPU)
  setup_ok = setup_ok && !cupdlp_device_failed();
#endif
]=])
    pdlp_replace("CupdlpWrapper.cpp"
        "  PDHG_Alloc(w);\n  w->timers->dScalingTime = scaling_time;\n  w->timers->dPresolveTime = 0;  // presolve_time;\n"
        [=[
  setup_ok = setup_ok && PDHG_Alloc(w) == RETCODE_OK;
#if !defined(CUPDLP_CPU)
  setup_ok = setup_ok && !cupdlp_device_failed();
#endif
  if (setup_ok) {
  w->timers->dScalingTime = scaling_time;
  w->timers->dPresolveTime = 0;  // presolve_time;
]=])
    pdlp_replace("CupdlpWrapper.cpp"
        "  w->timers->CudaPrepareTime = cuda_prepare_time;\n#endif\n"
        "  w->timers->CudaPrepareTime = cuda_prepare_time;\n#endif\n  }\n")
    pdlp_replace("CupdlpWrapper.cpp"
        "  cupdlp_retcode retcode = LP_SolvePDHG(\n"
        "  cupdlp_retcode retcode = RETCODE_FAILED;\n  if (!setup_ok) value_valid = dual_valid = 0;\n  if (setup_ok) retcode = LP_SolvePDHG(\n")
    pdlp_replace("CupdlpWrapper.cpp"
        "  if (check_cuda_call(cudaGetLastError(), __FILE__, __LINE__) != cudaSuccess) {\n"
        [=[
  // mip-heuristics: device failure (#430).  Any failed device call of this solve, cleanup
  // included, makes its result an error.
  check_cuda_call(cudaGetLastError(), __FILE__, __LINE__);
  if (cupdlp_device_failed()) {
    highs_solution.value_valid = false;
    highs_solution.dual_valid = false;
]=])
    message(STATUS "Applied device-failure patch to cuPDLP-C")
else()
    message(STATUS "Device-failure patch already applied to cuPDLP-C, skipping")
endif()
