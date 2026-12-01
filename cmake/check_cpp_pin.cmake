# docs/cpp.md's FetchContent example pins a release tag: it must be the
# latest release tag this commit descends from, so the page never offers an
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
execute_process(
    COMMAND "${GIT_EXECUTABLE}" describe --tags --abbrev=0 --match "v[0-9]*"
    WORKING_DIRECTORY "${SOURCE_DIR}"
    OUTPUT_VARIABLE release OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE result ERROR_QUIET)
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
if(NOT pin STREQUAL release)
    message(FATAL_ERROR
        "docs/cpp.md pins GIT_TAG ${pin}, but the latest release is ${release}: "
        "update the FetchContent example")
endif()
message(STATUS "docs/cpp.md pins ${pin}, the latest release")
