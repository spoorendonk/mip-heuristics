# The command line as README.md's Usage gives it (#419).  Run via
# `cmake -P`, so the check needs no Python; registered on every tree that
# builds the tests and has a `highs` executable.
#
# Required arguments (pass with -D):
#   HIGHS_EXE  the `highs` executable (HiGHS's `highs-bin`, heuristics in it)
#   INSTANCE   egout.mps from HiGHS's check/instances
#   WORK       scratch directory; wiped first
#   README     README.md, whose Usage example this runs
#
# Three runs: the bare command, which must print the patch's header line and
# solve to optimality; an options file asking only for the `[Heur]` trace,
# which must show the shipped chain FJ, FPR, LocalMIP; and README's own
# options file (FJ and LocalMIP off) plus that trace, which must show FPR
# alone.  The middle run is the contrast that makes the last one mean the
# options file took effect, rather than that the trace went quiet.

if(NOT HIGHS_EXE OR NOT INSTANCE OR NOT WORK OR NOT README)
    message(FATAL_ERROR "cli_smoke.cmake needs -DHIGHS_EXE, -DINSTANCE, -DWORK and -DREADME")
endif()

# README's example: its `printf '...' > run.opts` line, and the patch line
# its output shows.
file(STRINGS "${README}" readme_printf REGEX "^\\$ printf '[^']*' > run\\.opts$")
file(STRINGS "${README}" readme_patch_line REGEX "^mip-heuristics patch active")
# Its command, verbatim: the one run_highs runs below, binary and model aside.
file(STRINGS "${README}" readme_command
     REGEX "^\\$ \\./build/bin/highs --options_file run\\.opts model\\.mps$")
list(LENGTH readme_printf n_printf)
list(LENGTH readme_patch_line n_patch)
list(LENGTH readme_command n_command)
if(NOT n_printf EQUAL 1 OR NOT n_patch EQUAL 1 OR NOT n_command EQUAL 1)
    message(FATAL_ERROR "README.md: expected one `$ printf '...\\n' > run.opts` line, one "
                        "`$ ./build/bin/highs --options_file run.opts model.mps` line and one "
                        "`mip-heuristics patch active` line, found ${n_printf}, ${n_command} "
                        "and ${n_patch}")
endif()
if(NOT readme_printf MATCHES "\\\\n' > run\\.opts$")
    message(FATAL_ERROR "README.md: its printf must end the options file with \\n")
endif()
# file(STRINGS) returns a line's `;` as `\;`, a list's escape.
string(REPLACE "\\;" ";" readme_patch_line "${readme_patch_line}")
string(REGEX REPLACE "^\\$ printf '([^']*)'.*$" "\\1" readme_opts "${readme_printf}")
string(REPLACE "\\n" "\n" readme_opts "${readme_opts}")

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
string(FIND "${_out}" "\n${readme_patch_line}\n" at)
if(at EQUAL -1)
    message(FATAL_ERROR "bare: README's line '${readme_patch_line}' is not in the log; "
                        "log: ${WORK}/bare.log")
endif()

file(WRITE "${WORK}/trace.opts" "log_dev_level = 3\n")
run_highs(defaults --options_file "${WORK}/trace.opts")
expect_ran(defaults "fj;fpr;local_mip")

# README's options, as its printf writes them, then the trace.
file(WRITE "${WORK}/run.opts" "${readme_opts}log_dev_level = 3\n")
run_highs(readme_opts --options_file "${WORK}/run.opts")
expect_ran(readme_opts "fpr")

message(STATUS "highs CLI: patch header, defaults and options file all as README says")
