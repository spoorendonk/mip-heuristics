cmake_minimum_required(VERSION 3.25)
project(mip-heuristics LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The Catch2 suite, the bench and docs checks and the lint gates serve this
# repo's own development only.  A parent that pulls this project in with
# FetchContent or add_subdirectory wants the patched `highs` target, not
# these in its ctest (and not a `lint` target colliding with its own), so
# they are on only as the top-level project; a parent can force them on by
# setting this ON.  The early return() at "--- Tests ---" below does the
# skipping.
option(MIP_HEURISTICS_BUILD_TESTS
       "Build and register the tests, bench checks and lint gates" ${PROJECT_IS_TOP_LEVEL})

# Optional instrumentation for the LocalMIP counters: the warm-start
# branches and the deadline polls.  These atomic counters fire on every
# dispatch in the production binary but are only read by five tests.
# When OFF the counter increments compile out via `if constexpr` and the
# public API returns zeros; when ON, the counters fire and the test suite
# uses them as regression sentinels.  So the default follows
# MIP_HEURISTICS_BUILD_TESTS: ON wherever the tests are built to read them,
# OFF for a parent consuming only the library, which would pay the
# overhead for nothing.  A top-level production build wanting zero counter
# overhead passes `-DMIP_HEURISTICS_INSTRUMENT=OFF` explicitly.  Like any
# option default, this only seeds a fresh cache: a tree first configured
# with the tests off keeps INSTRUMENT=OFF until it is set ON explicitly.
option(MIP_HEURISTICS_INSTRUMENT
       "Enable LocalMIP warm-start and deadline-poll instrumentation counters" ${MIP_HEURISTICS_BUILD_TESTS})

option(MIP_HEURISTICS_INSTALL_GIT_HOOKS
       "Point this checkout's core.hooksPath at the tracked .githooks/" ${PROJECT_IS_TOP_LEVEL})

# The git hooks live in .githooks/ under version control, so a fresh clone gets
# them for free -- but git only runs hooks from core.hooksPath, which is
# per-checkout config and cannot be tracked.  Configure sets it, since
# `cmake -B build` is the first thing anyone runs here.  Idempotent, and it
# never overwrites a value someone else set deliberately: only an unset
# hooksPath, or one already pointing at .githooks, is touched.  Defaults OFF
# as a subproject: a copy FetchContent cloned into a parent's build tree is
# not a checkout anyone commits from.
# EXISTS, not IS_DIRECTORY: in a linked worktree .git is a file.
if(MIP_HEURISTICS_INSTALL_GIT_HOOKS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" config --get core.hooksPath
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            OUTPUT_VARIABLE MIP_HEURISTICS_HOOKS_PATH
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(NOT MIP_HEURISTICS_HOOKS_PATH)
            execute_process(
                COMMAND "${GIT_EXECUTABLE}" config core.hooksPath .githooks
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
            message(STATUS "git hooks: core.hooksPath -> .githooks")
        elseif(NOT MIP_HEURISTICS_HOOKS_PATH STREQUAL ".githooks")
            message(WARNING
                "git hooks: core.hooksPath is '${MIP_HEURISTICS_HOOKS_PATH}', not '.githooks'. "
                "The tracked hooks under .githooks/ are NOT running. "
                "Fix with: git config core.hooksPath .githooks")
        endif()
    endif()
endif()

# Compiler cache.  The pre-push gate is a *clean* rebuild (`rm -rf build`),
# which is deliberate — HiGHS is patched in place and `apply_patch.cmake`
# refuses a tree whose PATCH_VERSION marker does not match rather than
# upgrading it, so a wiped tree is the one state guaranteed consistent with
# `src/`.  That guarantee costs a full recompile of the fetched HiGHS tree
# every time, and ccache gives it back without weakening it: the cache is
# keyed on source content, so a differently-patched tree simply misses.
#
# Set before `include(cmake/FetchHiGHS.cmake)` on purpose.  The launcher is a
# directory property that targets read at creation, so HiGHS's own targets --
# which are the recompile worth caching -- only inherit it if it is in scope
# before FetchContent adds their subdirectory.
#
# Every language: HiGHS enables C for cuPDLP after we set these, and the
# variables still seed the property when that happens; CUDA is enabled only
# in a `MIP_HEURISTICS_CUDA` tree, for cuPDLP and the GPU FJ (#261).
option(MIP_HEURISTICS_CCACHE
       "Route compilation through ccache when it is installed" ON)
if(MIP_HEURISTICS_CCACHE)
    find_program(CCACHE_EXE ccache)
    if(CCACHE_EXE)
        set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_EXE}")
        set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_EXE}")
        set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_EXE}")
        message(STATUS "ccache: enabled (${CCACHE_EXE})")
    else()
        message(STATUS "ccache: not found, compiling without a cache")
    endif()
endif()

include(cmake/FetchHiGHS.cmake)

# The heuristics in two layers (#170).
#
# `mip_heuristics_core` is the algorithms, the solution pool and sink, the
# runner scaffold and the model view, and needs no `HighsMipSolver`: it
# includes no `mip/` header but the header-only `feasibilityjump.hh`, and a
# caller can run FJ and LocalMIP from it on a model it owns.  The ctest
# `core_boundary` enforces both halves of that.  Headers are listed so the
# check can read them off the target.
#
# `mip_heuristics` is the HiGHS adapter: the presolve chain and `fpr_lp`
# entry points, the solver-facing sink, the effort ledger, FPR's clique
# rankings and Scylla.  Its objects are injected into `highs`, as the
# whole library's were before the split.
add_library(mip_heuristics_core STATIC
    src/continuous_loop.h
    src/deadline.h
    src/fj.cpp
    src/fj.h
    src/fj_network_start.cpp
    src/fj_pmedian_start.cpp
    src/fj_unit_commitment_start.cpp
    src/fj_personas.cpp
    src/fj_personas.h
    src/fj_start_weights.h
    src/fj_substitution.cpp
    src/fj_substitution.h
    src/fj_worker.cpp
    src/fj_worker.h
    src/fpr_core.cpp
    src/fpr_core.h
    src/fpr_strategies.h
    src/fpr_val_select.cpp
    src/fpr_val_select.h
    src/gpu/gpu_fj_model.h
    src/gpu/host_model.cpp
    src/gpu/host_model.h
    src/heuristic_common.h
    src/heuristic_context.cpp
    src/heuristic_context.h
    src/least_violated.h
    src/local_mip.cpp
    src/local_mip.h
    src/local_mip_caches.h
    src/local_mip_construction.cpp
    src/local_mip_construction.h
    src/local_mip_core.cpp
    src/local_mip_core.h
    src/local_mip_search.cpp
    src/local_mip_worker.cpp
    src/local_mip_worker.h
    src/opportunistic_runner.h
    src/prop_engine.cpp
    src/prop_engine.h
    src/recombine.cpp
    src/recombine.h
    src/repair_search.cpp
    src/repair_search.h
    src/repair_walk.cpp
    src/repair_walk.h
    src/rng.h
    src/ruin_repair.cpp
    src/ruin_repair.h
    src/solution_pool.cpp
    src/solution_pool.h
    src/solution_sink.cpp
    src/solution_sink.h
    src/structure.cpp
    src/structure.h
    src/walksat.cpp
    src/walksat.h
    src/worker_base.h
)
add_library(mip_heuristics OBJECT
    src/clique_cover.cpp
    src/contested_pdlp.cpp
    src/early_heuristics.cpp
    src/effort_ledger.cpp
    src/fj_long_lived_gpu.cpp
    src/fj_race.cpp
    src/fpr.cpp
    src/fpr_lp.cpp
    src/fpr_lp_refs.cpp
    src/fpr_var_order.cpp
    src/incumbent_sink.cpp
    src/long_lived.cpp
    src/mode_dispatch.cpp
    src/scylla_worker.cpp
    src/scylla.cpp
)
# `SolutionSink::offer` is `[[nodiscard]]` because dropping its verdict is
# the bug issue #111 fixed: every presolve worker computed the pool's
# answer, discarded it, and substituted a worker-local notion of
# "improved" that reset on every rebuild.  `[[nodiscard]]` alone does not
# prevent that returning — nothing in this project passes `-Werror`, the
# `.clang-tidy` config opens with `-*` (so `clang-diagnostic-*` is off)
# and sets `WarningsAsErrors: ''`, so a re-drop compiles to exit 0 with a
# warning that scrolls past mid-build.  That is precisely the silent
# failure mode CLAUDE.md warns about for the lint gates.
#
# Promoting just this one diagnostic to an error makes the guard real.
# PRIVATE and per-target on purpose: the flag must not reach HiGHS's own
# translation units, which are third-party and not ours to police.
#
# `-Werror=switch` joins it for the same reason (issue #128's cold
# review): a `switch` over one of our own scoped enums with no `default`
# and a case an edit forgot to add compiles clean today, silently falling
# through to whatever the switch's target was last assigned (or, worse,
# reading it uninitialized) — exactly how `fpr_lp::select_ref`'s
# class-to-pointer mapping could drift without a single diagnostic. Every
# switch presently in `src/` and `tests/` either covers its enum
# exhaustively or carries an explicit `default:`, so this costs nothing
# today; it is meant to catch the next one that doesn't.
# `-ffp-contract=off` on every target of ours: a compiler may fuse a
# multiply and an add into one FMA, rounded once, and on a target that has
# the instruction (arm64; x86-64 only with `-march` beyond the baseline)
# GCC and clang both do so by default.  FJ's incremental row activities
# then drift from what a solve elsewhere computes, enough that on egout it
# found no feasible point at all on arm64 (#214).  On baseline x86-64 there
# is no FMA to fuse into, so the flag changes nothing there.
set(_mip_fp_flags -ffp-contract=off)
foreach(_target mip_heuristics_core mip_heuristics)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${_target} PRIVATE -Werror=unused-result -Werror=switch
                                                       ${_mip_fp_flags})
    endif()
    if(MIP_HEURISTICS_INSTRUMENT)
        target_compile_definitions(${_target} PRIVATE MIP_HEURISTICS_INSTRUMENT_ENABLED=1)
    endif()
endforeach()

# The include directories are spelled out rather than taken from `highs`'s
# usage requirements, which would also bring `-fPIC` and HiGHS's own
# warning flags: the heuristics compile exactly as they did before the
# split.  `$<LINK_ONLY:highs>` supplies the HiGHS utility symbols the core
# needs (timer, sparse transpose, logging) without those requirements.
# Installed, the core's headers sit beside HiGHS's (see the install rules
# below), which they include by the same relative paths.
target_include_directories(mip_heuristics_core PUBLIC
    $<BUILD_INTERFACE:${highs_SOURCE_DIR}/highs>
    $<BUILD_INTERFACE:${highs_SOURCE_DIR}/extern>
    $<BUILD_INTERFACE:${highs_BINARY_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<INSTALL_INTERFACE:include/highs>
    $<INSTALL_INTERFACE:include/mip_heuristics>)
target_link_libraries(mip_heuristics_core PUBLIC $<LINK_ONLY:highs>)
# The core's headers are C++23 (`std::expected`, designated initialisers,
# `[[nodiscard]]` structs), so a caller compiling against them needs it too;
# `CMAKE_CXX_STANDARD` above only reaches this project's own targets.
target_compile_features(mip_heuristics_core PUBLIC cxx_std_23)
target_include_directories(mip_heuristics PRIVATE ${highs_SOURCE_DIR}/highs ${highs_SOURCE_DIR}/extern
    ${highs_BINARY_DIR} src)

# `libhighs` holds both layers: the adapter's objects, as it always has, and
# the core's.  Self-contained, so a plain `-lhighs` link (pkg-config, or any
# build system but CMake) resolves on its own, as on a build without the
# split.  Linking the core to `highs` instead would make the two archives
# each need the other, a cycle CMake can order but a `.pc` file cannot:
# pkg-config collapses the repeated `-lhighs` it would take.  The core
# library below is the same objects again, for a caller that wants the core
# without the adapter; a link naming both archives pulls each object once.
target_sources(highs PRIVATE $<TARGET_OBJECTS:mip_heuristics> $<TARGET_OBJECTS:mip_heuristics_core>)
target_include_directories(highs PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# The GPU feasibility jump's device code (#210, #261), in a
# `MIP_HEURISTICS_CUDA` tree only, injected into `highs` like the adapter.
# Only what needs `cuda_runtime.h` is here; its host half (`src/gpu/
# host_model.cpp`) is core and builds, and is tidied, in every tree.  The
# `.cu` files are not clang-tidied, so nvcc's own warnings are errors.
# `--fmad=false` is the device side of `-ffp-contract=off` (#214): device
# constraint activities, jump values and scores stay bitwise the host's.  `native` targets the GPU on the
# building machine; set the variable to a list (`86`, `75;86`) to build for
# another.  No cudart link of our own: HiGHS links it into `highs` for its
# GPU PDLP (`${CUDA_LIBRARY}`: `CUDA::cudart`, `cublas`, `cusparse` since
# v1.16), and this tree always has it.
if(MIP_HEURISTICS_CUDA)
    set(MIP_HEURISTICS_CUDA_ARCHITECTURES native CACHE STRING
        "CUDA architectures for the GPU feasibility jump")
    add_library(mip_heuristics_gpu OBJECT
        src/gpu/device_internal.cuh
        src/gpu/grid_climber.cu
        src/gpu/grid_climber.h
        src/gpu/grid_internal.cuh
        src/gpu/grid_model.cu
        src/gpu/grid_model.h
    )
    set_target_properties(mip_heuristics_gpu PROPERTIES
        CUDA_ARCHITECTURES "${MIP_HEURISTICS_CUDA_ARCHITECTURES}"
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON)
    # `--expt-relaxed-constexpr` lets a kernel call the grid climber's
    # constexpr draws (`grid_climber.h`), which a host test replays.
    target_compile_options(mip_heuristics_gpu PRIVATE
        --fmad=false --Werror=all-warnings --expt-relaxed-constexpr
        -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off)
    target_sources(highs PRIVATE $<TARGET_OBJECTS:mip_heuristics_gpu>)
    # The core has no device code, yet CMake device-links it against its
    # `$<LINK_ONLY:highs>` dependency, which is built only after the core: a
    # fresh tree failed at `nvlink: Could not open input file libhighs.a`
    # (#299).  The device link belongs to whatever finally links `highs`.
    set_target_properties(mip_heuristics_core PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
    # The long-lived owner's GPU race exists only here; any other build
    # warns that `mip_heuristic_fj_gpu` runs FJ on the CPU alone (#265).
    target_compile_definitions(mip_heuristics PRIVATE MIP_HEURISTICS_HAS_GPU_FJ=1)
endif()

# The core, installed into the export set HiGHS puts `highs` in
# (`install(EXPORT highs-targets)`, cmake/cpp-highs.cmake upstream, plus the
# build-tree `highs-targets.cmake`), so a `find_package(highs)` caller gets
# `highs::mip_heuristics_core` beside `highs::highs`, and its headers under
# `include/mip_heuristics`.
include(GNUInstallDirs)
install(TARGETS mip_heuristics_core
    EXPORT highs-targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    COMPONENT libs)
export(TARGETS mip_heuristics_core
    NAMESPACE highs::
    APPEND FILE "${highs_BINARY_DIR}/highs-targets.cmake")
get_target_property(_core_sources mip_heuristics_core SOURCES)
list(FILTER _core_sources INCLUDE REGEX "\\.h$")
install(FILES ${_core_sources}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mip_heuristics
    COMPONENT libs)

# The Python package's install rules, in a `MIP_HEURISTICS_PYTHON` tree only.
include(cmake/Python.cmake)

# --- Tests ---
# Everything from here to the end of the file is development-only and skipped
# unless MIP_HEURISTICS_BUILD_TESTS is on (see its declaration at the top).
# Consumer-facing targets therefore go above this line.
if(NOT MIP_HEURISTICS_BUILD_TESTS)
    return()
endif()

# A normal variable, overriding the OFF that cmake/FetchHiGHS.cmake set for
# HiGHS's own suite, so include(CTest) below enables testing here.
set(BUILD_TESTING ON)
include(FetchContent)
FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.7.1
    GIT_SHALLOW ON
)
FetchContent_MakeAvailable(Catch2)
list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(CTest)
include(Catch)

add_executable(mip_heuristics_tests
    tests/test_paths.cpp
    tests/test_smoke.cpp
    tests/test_fpr.cpp
    tests/test_fj.cpp
    tests/test_local_mip.cpp
    tests/test_scylla.cpp
    tests/test_fpr_lp.cpp
    tests/test_primitives.cpp
    tests/test_solution_pool.cpp
    tests/test_execution_modes.cpp
    tests/test_attribution.cpp
    tests/test_prop_engine.cpp
    tests/test_repair_search.cpp
    tests/test_repair_walk.cpp
    tests/test_continuous_loop.cpp
    tests/test_contested_pdlp.cpp
    tests/test_patience_gate.cpp
    tests/test_presolve_only.cpp
    tests/test_effort_zero.cpp
    tests/test_heursol_trace.cpp
    tests/test_deadline.cpp
    tests/test_setup_bail.cpp
    tests/test_clique_cover.cpp
    tests/test_fj_jump_value.cpp
    tests/test_fj_objective_sign.cpp
    tests/test_problem_view.cpp
    tests/test_early_fj.cpp
    tests/test_gpu_fj.cpp
    tests/test_gpu_grid.cpp
    tests/test_gpu_warmup.cpp
    tests/test_gpu_pdlp.cpp
    tests/test_long_lived.cpp
)
# Same guard as `mip_heuristics` above — a test that drops the verdict
# would model the bug rather than catch it. `-Werror=switch` joins it for
# the same reason as the `mip_heuristics` target: see that target's comment.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(mip_heuristics_tests PRIVATE -Werror=unused-result -Werror=switch
                                                       ${_mip_fp_flags})
endif()

target_include_directories(mip_heuristics_tests PRIVATE ${highs_SOURCE_DIR}/highs
    ${highs_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mip_heuristics_tests PRIVATE highs Catch2::Catch2WithMain)
# On `tests/test_paths.cpp` alone, not the target: a `-D` holding the build
# tree's absolute path is one ccache's `base_dir` does not rewrite, so as a
# target-wide define every test file would miss the cache in each fresh
# pre-push worktree.  The file is in both test targets; the property is per
# source, so it reaches both.
set_source_files_properties(tests/test_paths.cpp PROPERTIES COMPILE_DEFINITIONS
    "INSTANCES_DIR=\"${highs_SOURCE_DIR}/check/instances\"")
# Mirror the instrumentation flag onto the tests target so
# `local_mip::kInstrumented` has a consistent value across TUs (ODR).
# When MIP_HEURISTICS_INSTRUMENT=OFF the tests that consume the
# counters will simply read zeros — see the per-test guards below.
if(MIP_HEURISTICS_INSTRUMENT)
    target_compile_definitions(mip_heuristics_tests PRIVATE MIP_HEURISTICS_INSTRUMENT_ENABLED=1)
endif()
# Two registrations partitioning the suite on the `[serial]` tag (#146).
#
# `[serial]` marks the cases that measure elapsed time against a threshold:
# the presolve-deadline cases in tests/test_deadline.cpp (a 0.1 s solver
# limit that a descheduled thread spends doing nothing, after which
# `run_sequential` skips the heuristic and no `[Heur]` line is emitted),
# effort-zero's setup-free window, and the two `ContestedPdlp` cases that
# race a sleeping thread against a deadline.  All were calibrated on an idle
# machine and all can fail under `ctest -j$(nproc)` on a saturated host with
# nothing wrong with the code.
#
# The tag is the *last* resort, not the first.  Prefer removing the clock
# from the fixture: the same deadline cases also failed at `readModel`,
# because the MPS parser takes `time_limit` as its own parse budget, and
# that one was fixed by writing the option after the read rather than by
# tagging around it (see the note at that write).  A wall-clock threshold
# tuned until it stops failing is the same test with a longer fuse, and a
# tag is only honest where nothing in the code can bound the wait.
#
# `RUN_SERIAL` rather than `RESOURCE_LOCK`: these cases need an *unloaded*
# machine, not merely exclusion from each other.  A lock only serialises its
# own holders, so the other 160-odd tests would still be running alongside
# them — which is the load that makes them fail.  Neither, though, excludes
# load from *outside* ctest: a shared CI runner is beyond what either can
# do, which is the other half of why the parser fix was worth making.
#
# The two specs partition the suite exactly: Catch2's `~[serial]` is the
# complement of `[serial]` over the non-hidden cases, so no test is dropped
# and none is registered twice (`ctest -N` counts and a `uniq -d` over the
# names both confirm it).  The distinct `TEST_LIST` names are hygiene, not
# a fix for a live bug: `Catch.cmake` keys its generated files on a SHA1 of
# `TEST_SPEC`, so the two calls already write separate include scripts and
# nothing in this project reads either variable.  Keep them distinct anyway
# — the default is `<target>_TESTS` for both, and a future reader of the
# list should not have to work out which call won.
#
# `[libstdcxx-stream]` marks the cases that pin what one seed draws: the
# engine is our own, but `std::uniform_int_distribution` and `std::shuffle`
# over it are implementation-defined, and libc++ (macOS) draws other values.  Where the
# standard library is libc++ those cases are left out of both specs, and of
# the core tests' below; with libstdc++ (Linux, the gate) everything runs.
include(CheckCXXSymbolExists)
check_cxx_symbol_exists(_LIBCPP_VERSION "version" MIP_HEURISTICS_LIBCXX)
set(_stream_spec "")
if(MIP_HEURISTICS_LIBCXX)
    set(_stream_spec "~[libstdcxx-stream]")
    message(STATUS "libc++: skipping the [libstdcxx-stream] test cases")
endif()
#
# `[gpu]` marks the cases that need a device (#261), compiled only in a
# `MIP_HEURISTICS_CUDA` tree: serial too, since cases sharing one laptop GPU
# contend for its memory.  A third spec, so the partition stays exact; in a
# CPU tree it matches nothing.
#
# The other partitions see the device: in a CUDA tree HiGHS's PDLP is
# cuPDLP-C on it, with no CPU fallback, so Scylla's and ContestedPdlp's
# cases need it.  Their FJ must then stay off the device: a case there pins
# the CPU long-lived defaults, and the test binary refuses one that starts
# the GPU race (`test_gpu_warmup.cpp`, #460).
catch_discover_tests(mip_heuristics_tests
    TEST_SPEC "[serial]${_stream_spec}"
    TEST_LIST mip_heuristics_tests_SERIAL
    PROPERTIES RUN_SERIAL TRUE)
catch_discover_tests(mip_heuristics_tests
    TEST_SPEC "[gpu]~[serial]~[no-device]${_stream_spec}"
    TEST_LIST mip_heuristics_tests_GPU
    PROPERTIES RUN_SERIAL TRUE)
# `[no-device]`: a `[gpu]` case run where CUDA sees no device.  The process's
# first CUDA call reads the variable, so ctest sets it.
catch_discover_tests(mip_heuristics_tests
    TEST_SPEC "[gpu][no-device]~[serial]${_stream_spec}"
    TEST_LIST mip_heuristics_tests_NO_DEVICE
    PROPERTIES RUN_SERIAL TRUE ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
catch_discover_tests(mip_heuristics_tests
    TEST_SPEC "~[serial]~[gpu]${_stream_spec}"
    TEST_LIST mip_heuristics_tests_PARALLEL)
if(MIP_HEURISTICS_CUDA)
    target_compile_definitions(mip_heuristics_tests PRIVATE MIP_HEURISTICS_HAS_GPU_FJ=1)
endif()

# The heuristic core on its own (#170): links `mip_heuristics_core` and
# nothing else of ours (HiGHS itself comes with it, for `readModel`), and
# runs FJ and LocalMIP on an original model and on hand-built ones, with no
# `HighsMipSolver`.  A separate executable so that the link line, not only
# the source, is the one a caller of the core would have.  No `[serial]`
# case: no clock read here is bounded on both sides.
add_executable(mip_heuristics_core_tests tests/test_core.cpp tests/test_fj_personas.cpp
    tests/test_paths.cpp tests/test_ruin_repair.cpp tests/test_recombine.cpp
    tests/test_fj_exchange.cpp tests/test_fj_weight_policy.cpp tests/test_fj_move_policy.cpp
    tests/test_fj_network_pivot.cpp tests/test_fj_reuse.cpp tests/test_fj_start_weights.cpp
    tests/test_fj_native_equal.cpp
    tests/test_core_standalone.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(mip_heuristics_core_tests PRIVATE -Werror=unused-result -Werror=switch
                                                            ${_mip_fp_flags})
endif()
target_link_libraries(mip_heuristics_core_tests PRIVATE mip_heuristics_core Catch2::Catch2WithMain)
if(MIP_HEURISTICS_INSTRUMENT)
    target_compile_definitions(mip_heuristics_core_tests PRIVATE MIP_HEURISTICS_INSTRUMENT_ENABLED=1)
endif()
if(MIP_HEURISTICS_LIBCXX)
    catch_discover_tests(mip_heuristics_core_tests
        TEST_SPEC "${_stream_spec}"
        TEST_LIST mip_heuristics_core_tests_ALL)
else()
    catch_discover_tests(mip_heuristics_core_tests TEST_LIST mip_heuristics_core_tests_ALL)
endif()

# Every option as HiGHS writes it to an options file, for `options_doc`
# below: docs/options.md lists the patch's options from it.
add_executable(options_dump tests/options_dump.cpp)
target_link_libraries(options_dump PRIVATE highs)

# No executable links the core against a libhighs with the MIP solver
# taken out: since v1.16, `HighsLp`'s own constructor reaches `Highs.cpp`
# (through `HighsSolution`, `HEkk` and `HighsCallback`), and so the MIP
# solver, for any static caller that builds a model (#274).  `core_boundary`
# (below) asserts the boundary on the core's own symbols instead.
#
# Upstream unity-builds `highs` on Apple (8 sources per member), so a
# `highs/mip/` source has no member of its own there; `core_boundary` is
# skipped on such a build: Linux, where it runs, is the gate.
get_target_property(_highs_unity highs UNITY_BUILD)

# The pool's own tests again, under ThreadSanitizer (#180): the pool shares
# immutable solution vectors across threads by `shared_ptr` and scans them
# outside its lock, which is the kind of claim a sanitizer checks and a
# stress test does not.  Two translation units, nothing of HiGHS but the
# header-only spin-lock, so the instrumented build is seconds; Catch2 stays
# uninstrumented, which costs nothing because no assertion runs on a worker
# thread.  Skipped where the toolchain cannot link `-fsanitize=thread`.
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "-fsanitize=thread")
set(CMAKE_REQUIRED_LINK_OPTIONS "-fsanitize=thread")
check_cxx_source_compiles("int main() { return 0; }" MIP_HEURISTICS_HAVE_TSAN)
unset(CMAKE_REQUIRED_FLAGS)
unset(CMAKE_REQUIRED_LINK_OPTIONS)
if(MIP_HEURISTICS_HAVE_TSAN)
    add_executable(mip_heuristics_pool_tsan_tests
        tests/test_solution_pool.cpp src/solution_pool.cpp)
    target_include_directories(mip_heuristics_pool_tsan_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src ${highs_SOURCE_DIR}/highs ${highs_BINARY_DIR})
    target_compile_options(mip_heuristics_pool_tsan_tests PRIVATE -fsanitize=thread -g)
    target_link_options(mip_heuristics_pool_tsan_tests PRIVATE -fsanitize=thread)
    target_link_libraries(mip_heuristics_pool_tsan_tests PRIVATE Catch2::Catch2WithMain)
    add_test(NAME solution_pool_tsan COMMAND mip_heuristics_pool_tsan_tests)
    set_tests_properties(solution_pool_tsan PROPERTIES
        ENVIRONMENT "TSAN_OPTIONS=halt_on_error=1")
else()
    message(WARNING "ThreadSanitizer does not link here; solution_pool_tsan is not registered")
endif()

# Python bench tests — unit tests for the log parser, the benchmark
# harness and the results analysis.  The measurements themselves run off a
# real MIPLIB results tree and stay a manual/CI step; these tests only cover
# the scripts' own logic (regexes, aggregation, exit codes, error paths) so
# they are kept honest as the harness evolves.
#
# Prefer a venv's python (where `uv sync` puts pytest in this project) over
# the system interpreter.  Skip silently when none has
# pytest so `ctest` on a fresh clone stays green.
#
# The venvs are this tree's `.venv/bin` and then the main checkout's, found
# through the common git directory: the pre-push local CI builds in a linked
# worktree with no `.venv` of its own, and one a developer's worktree has may
# hold only what `uv run` put there.  So each tool is probed across both, in
# that order, as the git hooks do — a directory is not taken whole.  Without
# the second look the choice in a worktree falls to `find_package(Python3)`,
# which takes an active conda env or virtualenv ahead of PATH, and one
# without pytest drops `bench_python_tests` from the gate silently.
# `cmake/Lint.cmake` searches the same list for the pinned clang tools.
#
# The main checkout counts only when this source tree is a work tree's top
# level: as a plain subdirectory of another repository the common git
# directory is the parent's, and so would be the venv.  `--git-common-dir`
# is made absolute here rather than with `--path-format=absolute`, which
# git before 2.31 echoes back as output instead of refusing.
set(MIP_HEURISTICS_VENV_BINS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin")
find_package(Git QUIET)
if(GIT_EXECUTABLE)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --show-toplevel --git-common-dir
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE _git_rc
        OUTPUT_VARIABLE _git_out
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    string(REPLACE "\n" ";" _git_lines "${_git_out}")
    list(LENGTH _git_lines _git_nlines)
    if(_git_rc EQUAL 0 AND _git_nlines EQUAL 2)
        list(GET _git_lines 0 _git_top)
        list(GET _git_lines 1 _git_common_dir)
        get_filename_component(_git_common_dir "${_git_common_dir}" ABSOLUTE
                               BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        file(REAL_PATH "${_git_top}" _git_top)
        file(REAL_PATH "${CMAKE_CURRENT_SOURCE_DIR}" _this_top)
        if(_git_top STREQUAL _this_top AND _git_common_dir MATCHES "/\\.git$")
            get_filename_component(_main_checkout "${_git_common_dir}" DIRECTORY)
            list(APPEND MIP_HEURISTICS_VENV_BINS "${_main_checkout}/.venv/bin")
            list(REMOVE_DUPLICATES MIP_HEURISTICS_VENV_BINS)
        endif()
    endif()
endif()
# The first venv python with pytest, else the first venv python at all (the
# docs-reference and boundary checks below need only the standard library;
# docs_build probes for the `docs` group itself), else
# whatever `find_package` finds.
set(_bench_py "")
foreach(_venv_bin IN LISTS MIP_HEURISTICS_VENV_BINS)
    if(EXISTS "${_venv_bin}/python")
        if(NOT _bench_py)
            set(_bench_py "${_venv_bin}/python")
        endif()
        execute_process(
            COMMAND "${_venv_bin}/python" -c "import pytest"
            RESULT_VARIABLE _venv_has_pytest
            OUTPUT_QUIET ERROR_QUIET)
        if(_venv_has_pytest EQUAL 0)
            set(_bench_py "${_venv_bin}/python")
            break()
        endif()
    endif()
endforeach()
if(NOT _bench_py)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        set(_bench_py "${Python3_EXECUTABLE}")
    endif()
endif()
if(_bench_py)
    execute_process(
        COMMAND ${_bench_py} -c "import pytest"
        RESULT_VARIABLE _have_pytest
        OUTPUT_QUIET ERROR_QUIET
    )
    if(_have_pytest EQUAL 0)
        add_test(
            NAME bench_python_tests
            COMMAND ${_bench_py} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/bench
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        )
    endif()

    # dev/options.md documents ~50 tuning constants by name; this fails the
    # suite when one is renamed or deleted without the entry following it (a
    # `kWeightFj` entry outlived its constant that way, default value and all).
    # Registered outside the pytest gate above because it needs only the
    # standard library — a checkout without pytest still gets the check.
    add_test(
        NAME docs_parameter_references
        COMMAND ${_bench_py} ${CMAKE_CURRENT_SOURCE_DIR}/bench/check_docs_refs.py
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )

    # README's and docs/results.md's results tables, recomputed from the
    # committed per-run CSVs (bench/headline/runs.csv, bench/hard25/runs.csv);
    # --write regenerates.
    add_test(
        NAME results_tables
        COMMAND ${_bench_py} ${CMAKE_CURRENT_SOURCE_DIR}/bench/analyze_results.py
                --check README.md docs/results.md
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )

    # The landing figure's alt text, from the figure's committed trajectories;
    # and the Method page's numbers from runs, from committed per-run rows.
    # Each regenerates with --write.
    add_test(
        NAME figure_numbers
        COMMAND ${_bench_py} ${CMAKE_CURRENT_SOURCE_DIR}/docs/figures/make_figure.py
                check README.md docs/index.md
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
    add_test(
        NAME method_numbers
        COMMAND ${_bench_py} ${CMAKE_CURRENT_SOURCE_DIR}/bench/method_numbers.py
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )

    # Two bundled instances, presolve-only, through the benchmark harness and
    # its scorer: seconds, so the harness behind bench/headline/ keeps working.
    if(TARGET highs-bin)
        add_test(
            NAME bench_smoke
            COMMAND ${_bench_py} ${CMAKE_CURRENT_SOURCE_DIR}/bench/smoke_benchmark.py
                    --binary $<TARGET_FILE:highs-bin>
                    --instances-dir ${highs_SOURCE_DIR}/check/instances
                    --work ${CMAKE_CURRENT_BINARY_DIR}/bench_smoke
        )
    endif()

    # docs/options.md lists the patch's options as the solver writes them,
    # defaults included; regenerate with the same command plus --write.  The
    # page is the CPU defaults: the script runs the dump with no CUDA device
    # visible, so a GPU tree writes them too.
    add_test(
        NAME options_doc
        COMMAND ${_bench_py} ${CMAKE_CURRENT_SOURCE_DIR}/bench/options_doc.py
                --dump $<TARGET_FILE:options_dump>
                --doc ${CMAKE_CURRENT_SOURCE_DIR}/docs/options.md
                --patch ${CMAKE_CURRENT_SOURCE_DIR}/third_party/highs_patch/apply_patch.cmake
    )

    # The documentation site builds warning-free (docs_build, label `docs`):
    # the docs workflow's build, `-W` included; `-E` re-reads every page, so
    # a warning in one that did not change is not lost to Sphinx's cache.
    # Registered when doxygen and the `docs` group (`uv sync`) are found;
    # skipped with a warning otherwise, as the gate installs nothing.  The
    # probe imports what docs/conf.py itself loads, so a venv synced before
    # an extension was added is skipped, not failed; an edit to conf.py
    # reconfigures, so the probe sees a new extension.  A conf.py the probe
    # cannot read (exit 2) fails configure: `uv sync` would not fix it.
    find_program(MIP_HEURISTICS_DOXYGEN doxygen NO_CACHE)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/docs/conf.py
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/docs_python_probe.py)
    set(_docs_python_ok 1)
    if(MIP_HEURISTICS_DOXYGEN)
        execute_process(
            COMMAND ${_bench_py} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/docs_python_probe.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/docs/conf.py
            RESULT_VARIABLE _docs_python_ok
            OUTPUT_QUIET
            ERROR_VARIABLE _docs_python_err)
    endif()
    if(_docs_python_ok EQUAL 2)
        message(SEND_ERROR "cmake/docs_python_probe.py cannot read docs/conf.py: "
                           "${_docs_python_err}")
    elseif(_docs_python_ok EQUAL 0)
        add_test(
            NAME docs_build
            COMMAND ${_bench_py} -m sphinx -W -E -q -b html
                    ${CMAKE_CURRENT_SOURCE_DIR}/docs
                    ${CMAKE_CURRENT_BINARY_DIR}/docs/html
        )
        set_tests_properties(docs_build PROPERTIES
            LABELS docs
            ENVIRONMENT "MIP_HEURISTICS_DOXYGEN=${MIP_HEURISTICS_DOXYGEN};MIP_HEURISTICS_DOXYGEN_OUT=${CMAKE_CURRENT_BINARY_DIR}/docs/doxygen")
    else()
        # The probe's own message too: an interpreter that cannot start
        # leaves a string in the result, not a code.
        message(WARNING "No doxygen, or no Python with the docs group, found: "
                        "docs_build is not registered, so the gate skips the "
                        "Sphinx build of docs/. Install doxygen, and the group "
                        "with: uv sync. Probe: ${_docs_python_ok} ${_docs_python_err}")
    endif()

    # The Python package (#364): pip-installed from this source tree into a
    # clean venv, which builds HiGHS a second time, patched as the git URL
    # install patches it, then solved with from inside that venv.  Standard
    # library only on this side (`venv`); pip fetches the build backend and
    # pytest into the venv, as the gate already fetches HiGHS.
    # Its build holds 4 ctest slots and runs at most 4 jobs, so it does not
    # starve the timing-sensitive tests running beside it.
    execute_process(
        COMMAND ${_bench_py} -c "import ensurepip, venv"
        RESULT_VARIABLE _have_venv
        OUTPUT_QUIET ERROR_QUIET)
    if(_have_venv EQUAL 0)
        add_test(
            NAME python_package
            COMMAND ${_bench_py} ${CMAKE_CURRENT_SOURCE_DIR}/python/tests/run_package_smoke.py
                    --source ${CMAKE_CURRENT_SOURCE_DIR}
                    --work ${CMAKE_CURRENT_BINARY_DIR}/python_package
                    --instances ${highs_SOURCE_DIR}/check/instances
        )
        set_tests_properties(python_package PROPERTIES
            LABELS python TIMEOUT 3600 PROCESSORS 4
            ENVIRONMENT "CMAKE_BUILD_PARALLEL_LEVEL=4")
    else()
        message(WARNING "${_bench_py} has no venv/ensurepip: python_package "
                        "is not registered, so the gate skips the Python "
                        "package's smoke test.")
    endif()

    # The core/adapter boundary (#170): no core unit reaches an adapter or
    # `mip/` header, transitively, and no symbol the core leaves undefined
    # lives in the MIP solver or the adapter.  Standard library only, like
    # the docs check above.  The shared C++ runtime is passed in so what it
    # exports is not charged to whichever member carries a copy.
    #
    # Its archive half names members after their sources, so on a unity
    # build of libhighs (upstream's default on Apple) it can match nothing
    # and would pass whatever the core needed: skipped there.
    if(_highs_unity)
        message(STATUS "libhighs is a unity build: skipping core_boundary")
    else()
        execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++.so
            OUTPUT_VARIABLE _cxx_runtime
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        add_test(
            NAME core_boundary
            COMMAND ${_bench_py} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_core_boundary.py
                    --nm ${CMAKE_NM}
                    --core-lib $<TARGET_FILE:mip_heuristics_core>
                    --highs-lib $<TARGET_FILE:highs>
                    --cxx-runtime ${_cxx_runtime}
                    --highs-mip-dir ${highs_SOURCE_DIR}/highs/mip
                    --src-dir ${CMAKE_CURRENT_SOURCE_DIR}/src
                    --compile-commands ${CMAKE_BINARY_DIR}/compile_commands.json
                    --core-sources $<TARGET_PROPERTY:mip_heuristics_core,SOURCES>
                    --adapter-sources $<TARGET_PROPERTY:mip_heuristics,SOURCES>
            COMMAND_EXPAND_LISTS
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        )
    endif()
endif()

# The `highs` command line as README.md's Usage gives it (#419): the
# patch's header line, and an options file that takes effect.  A CMake script,
# so it needs no Python.  HiGHS builds no `highs-bin` with `HIPO_PYTHON` on
# (MIP_HEURISTICS_PYTHON) or BUILD_CXX_EXE off: skipped there, with a warning.
if(TARGET highs-bin)
    add_test(
        NAME cli_smoke
        COMMAND ${CMAKE_COMMAND}
                -DHIGHS_EXE=$<TARGET_FILE:highs-bin>
                -DINSTANCE=${highs_SOURCE_DIR}/check/instances/egout.mps
                -DWORK=${CMAKE_CURRENT_BINARY_DIR}/cli_smoke
                -DREADME=${CMAKE_CURRENT_SOURCE_DIR}/README.md
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/cli_smoke.cmake
    )
    # Its defaults run is the GPU FJ race where CUDA finds a device (#457),
    # so in a CUDA tree it runs serial, as `[gpu]` does (#460).
    if(MIP_HEURISTICS_CUDA)
        set_tests_properties(cli_smoke PROPERTIES RUN_SERIAL TRUE)
    endif()
else()
    message(WARNING "This build has no `highs` executable (highs-bin): "
                    "cli_smoke is not registered, so the gate skips the "
                    "command line's smoke test.")
endif()

# docs/cpp.md's FetchContent example pins the latest release tag.
add_test(
    NAME docs_cpp_pin
    COMMAND ${CMAKE_COMMAND}
            -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_cpp_pin.cmake
)

# --- Lint gates ---
# clang-format (check-only) and clang-tidy over src/ and tests/, registered as
# ctest tests labelled `lint` and as the `lint` build target.  Must come after
# include(CTest) so add_test() is available.  See cmake/Lint.cmake for the
# pinned tool versions and for why CI has to pass
# -DMIP_HEURISTICS_REQUIRE_LINT=ON.
include(cmake/Lint.cmake)
