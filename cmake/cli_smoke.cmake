# The command line as README.md's Quick Start gives it (#419).  Run via
# `cmake -P`, so the check needs no Python; registered on every tree that
# builds the tests and has a `highs` executable.
#
# Required arguments (pass with -D):
#   HIGHS_EXE  the `highs` executable (HiGHS's `highs-bin`, heuristics in it)
#   INSTANCE   egout.mps from HiGHS's check/instances
#   WORK       scratch directory; wiped first
#
# Three runs: the bare command, which must print the patch's header line and
# solve to optimality; an options file asking only for the `[Heur]` trace,
# which must show the shipped chain FJ, FPR, LocalMIP; and README's own
# options file (FJ and LocalMIP off) plus that trace, which must show FPR
# alone.  The middle run is the contrast that makes the last one mean the
# options file took effect, rather than that the trace went quiet.

if(NOT HIGHS_EXE OR NOT INSTANCE OR NOT WORK)
    message(FATAL_ERROR "cli_smoke.cmake needs -DHIGHS_EXE, -DINSTANCE and -DWORK")
endif()

file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

# Runs the binary in WORK; the log is left in `_out`.
function(run_highs label)
    execute_process(
        COMMAND "${HIGHS_EXE}" ${ARGN} "${INSTANCE}"
        WORKING_DIRECTORY "${WORK}"
        OUTPUT_VARIABLE out ERROR_VARIABLE out
        RESULT_VARIABLE result
        TIMEOUT 300)
    file(WRITE "${WORK}/${label}.log" "${out}")
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "${label}: highs exited with ${result}; log: ${WORK}/${label}.log")
    endif()
    # The MIP solving report's lines.  egout's optimum is 568.1007; Optimal
    # is reported within mip_rel_gap (1e-4, up to 568.157), and a threaded
    # run need not land on the same digits, so the bound is matched to 568.1.
    if(NOT out MATCHES "\n  Status +Optimal\n  Primal bound +568\\.1[0-9]*\n")
        message(FATAL_ERROR "${label}: not solved to egout's optimum; log: ${WORK}/${label}.log")
    endif()
    set(_out "${out}" PARENT_SCOPE)
endfunction()

# The shipped chain's heuristics that `_out`'s presolve `[Heur]` lines show
# ran, in chain order, must be `want`.
function(expect_ran label want)
    set(ran "")
    foreach(name IN ITEMS fj fpr local_mip)
        if(_out MATCHES "\\[Heur\\] name=${name} phase=presolve")
            list(APPEND ran ${name})
        endif()
    endforeach()
    if(NOT ran STREQUAL want)
        message(FATAL_ERROR
            "${label}: presolve heuristics ran: '${ran}', expected '${want}'; "
            "log: ${WORK}/${label}.log")
    endif()
endfunction()

run_highs(bare)
# On the header's third line, where README says it is.
if(NOT _out MATCHES "^[^\n]*\n[^\n]*\nmip-heuristics patch active")
    message(FATAL_ERROR "bare: no patch-active line third in the header; log: ${WORK}/bare.log")
endif()

file(WRITE "${WORK}/trace.opts" "log_dev_level = 3\n")
run_highs(defaults --options_file "${WORK}/trace.opts")
expect_ran(defaults "fj;fpr;local_mip")

# README's two lines, verbatim, then the trace.
file(WRITE "${WORK}/run.opts"
    "mip_heuristic_fj_effort = 0\nmip_heuristic_local_mip_effort = 0\nlog_dev_level = 3\n")
run_highs(readme_opts --options_file "${WORK}/run.opts")
expect_ran(readme_opts "fpr")

message(STATUS "highs CLI: patch header, defaults and options file all as README says")
