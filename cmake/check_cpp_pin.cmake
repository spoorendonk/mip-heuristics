# docs/cpp.md's FetchContent example pins a release tag: it must be the
# highest release tag this commit descends from, so the page never offers an
# older release than the one it documents.  Run via `cmake -P`.
#
# Required arguments (pass with -D):
#   SOURCE_DIR  the repository root
#
# Without git or without a release tag in the history (an archive download, a
# shallow clone) there is nothing to compare against: it passes and says so.

if(NOT SOURCE_DIR)
    message(FATAL_ERROR "check_cpp_pin.cmake needs -DSOURCE_DIR")
endif()

find_package(Git QUIET)
if(NOT GIT_FOUND)
    message(STATUS "no git: docs/cpp.md's pinned tag not checked")
    return()
endif()
# Only this repository's own tags: not those of a repository it was unpacked in.
execute_process(
    COMMAND "${GIT_EXECUTABLE}" rev-parse --show-toplevel
    WORKING_DIRECTORY "${SOURCE_DIR}"
    OUTPUT_VARIABLE top OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE result ERROR_QUIET)
file(REAL_PATH "${SOURCE_DIR}" source_real)
if(result EQUAL 0)
    file(REAL_PATH "${top}" top)
endif()
if(NOT result EQUAL 0 OR NOT top STREQUAL source_real)
    message(STATUS "not a git checkout of its own: docs/cpp.md's pinned tag not checked")
    return()
endif()
# The highest release version this commit descends from, a tag on this commit
# itself aside: a release commit may pin the release before it, or (pin bumped,
# then tagged before the push) its own tag.
execute_process(
    COMMAND "${GIT_EXECUTABLE}" tag --merged HEAD --no-contains HEAD --sort=-v:refname
            --list "v[0-9]*"
    WORKING_DIRECTORY "${SOURCE_DIR}"
    OUTPUT_VARIABLE tags OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE result ERROR_QUIET)
string(REGEX REPLACE "\n.*" "" release "${tags}")
execute_process(
    COMMAND "${GIT_EXECUTABLE}" tag --points-at HEAD --list "v[0-9]*"
    WORKING_DIRECTORY "${SOURCE_DIR}"
    OUTPUT_VARIABLE own_tags OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
string(REPLACE "\n" ";" own_tags "${own_tags}")
if(NOT result EQUAL 0 OR release STREQUAL "")
    message(STATUS "no release tag in the history: docs/cpp.md's pinned tag not checked")
    return()
endif()

file(STRINGS "${SOURCE_DIR}/docs/cpp.md" pins REGEX "^[ \t]*GIT_TAG[ \t]")
list(LENGTH pins count)
if(NOT count EQUAL 1)
    message(FATAL_ERROR "docs/cpp.md: expected one GIT_TAG line, found ${count}")
endif()
string(REGEX REPLACE "^[ \t]*GIT_TAG[ \t]+([^ \t)]+).*$" "\\1" pin "${pins}")
if(pin IN_LIST own_tags)
    message(STATUS "docs/cpp.md pins ${pin}, this commit's own release tag")
    return()
endif()
if(NOT pin STREQUAL release)
    message(FATAL_ERROR
        "docs/cpp.md pins GIT_TAG ${pin}, but the latest release is ${release}: "
        "update the FetchContent example")
endif()
message(STATUS "docs/cpp.md pins ${pin}, the latest release")
