# The `mip_heuristics` Python package (#364): highspy, built from the patched
# tree (`MIP_HEURISTICS_PYTHON`, see cmake/FetchHiGHS.cmake), installed under
# its own name so it can sit beside an upstream `highspy`.
#
# A rename, not a wrapper: highspy's Python files import `_core` relatively
# and its pybind11 types are all `py::module_local()`, so they run unchanged
# from any package directory.  Nothing in `highs_bindings.cpp` is touched.
# The stubs are the one place the rename reaches: `_core/cb.pyi` spells
# `highspy._core` and `highspy.HighsStatus` absolutely, so the copies
# installed here say `mip_heuristics.` instead.  `highspy_extras` (HiPO) keeps
# its name: `_core` looks that separate plugin package up at runtime.
#
# Everything goes to the `mip_heuristics` install component, the only one
# pyproject.toml installs, so upstream's own `highspy/` install rules and the
# C++ library's stay out of the wheel.  `options.py` is not here: the wheel
# takes it from python/mip_heuristics/ (`wheel.packages`).
if(NOT MIP_HEURISTICS_PYTHON)
    return()
endif()

set(_highspy_dir "${highs_SOURCE_DIR}/highspy/highspy")
set(_py_files __init__.py highs.py py.typed)
set(_py_stubs __init__.pyi _core/__init__.pyi _core/cb.pyi _core/simplex_constants.pyi)

# An upstream bump that adds, moves or drops one of these fails here rather
# than shipping a package that imports something it does not have.
file(GLOB_RECURSE _found RELATIVE "${_highspy_dir}" "${_highspy_dir}/*")
# Bytecode and dotfiles a local run can leave in the tree are not upstream's.
list(FILTER _found EXCLUDE REGEX "(^|/)(__pycache__/|\\.)|\\.pyc$")
list(SORT _found)
set(_expected ${_py_files} ${_py_stubs})
list(SORT _expected)
if(NOT _found STREQUAL _expected)
    message(FATAL_ERROR
        "highspy's package files are not the ones cmake/Python.cmake installs.\n"
        "  found:    ${_found}\n  expected: ${_expected}\n"
        "Update _py_files / _py_stubs for the new HiGHS tag.")
endif()

foreach(_file IN LISTS _py_files)
    install(FILES "${_highspy_dir}/${_file}" DESTINATION mip_heuristics
            COMPONENT mip_heuristics)
endforeach()

set(_stub_out "${CMAKE_CURRENT_BINARY_DIR}/python_stubs")
foreach(_stub IN LISTS _py_stubs)
    file(READ "${_highspy_dir}/${_stub}" _text)
    string(REPLACE "highspy." "mip_heuristics." _text "${_text}")
    # Any other spelling of the old name (`import highspy`, `from highspy`)
    # would leave the stub pointing at the upstream package.
    if(_text MATCHES "highspy[^_]")
        message(FATAL_ERROR
            "${_stub} names highspy in a way the rename does not rewrite.")
    endif()
    file(WRITE "${_stub_out}/${_stub}" "${_text}")
    get_filename_component(_stub_dir "${_stub}" DIRECTORY)
    install(FILES "${_stub_out}/${_stub}" DESTINATION "mip_heuristics/${_stub_dir}"
            COMPONENT mip_heuristics)
endforeach()

# install(FILES), not install(TARGETS): `_core` belongs to highspy's
# directory, and CMake 4 restricts installing another directory's target.
# It needs no RPATH fix-up, since `highs` is linked in statically.
install(FILES $<TARGET_FILE:_core> DESTINATION mip_heuristics
        COMPONENT mip_heuristics)

# `_core` contains HiGHS, so its licence and notices ship with it, as in
# upstream's highspy wheel.
install(FILES "${highs_SOURCE_DIR}/LICENSE.txt" DESTINATION mip_heuristics
        RENAME HIGHS_LICENSE.txt COMPONENT mip_heuristics)
install(FILES "${highs_SOURCE_DIR}/THIRD_PARTY_NOTICES.md" DESTINATION mip_heuristics
        COMPONENT mip_heuristics)

unset(_highspy_dir)
unset(_py_files)
unset(_py_stubs)
unset(_found)
unset(_expected)
unset(_stub_out)
unset(_text)
unset(_stub_dir)
