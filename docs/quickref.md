# Quick reference

```bash
# Build the highs command line (fetches and patches HiGHS v1.16.0)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
# Install for Python (compiles the patched HiGHS)
pip install git+https://github.com/spoorendonk/mip-heuristics
# Solve a file at the shipped defaults
./build/bin/highs model.mps
# Solve with options: an options file, as the options are not command-line flags
printf 'mip_heuristic_fj_effort = 0\n' > run.opts
./build/bin/highs --options_file run.opts model.mps
# Every option and its default: the Options page, or from Python
python -c "import mip_heuristics.options as o; print(o.heuristic_options())"
```

```python
from mip_heuristics import Highs

h = Highs()
h.setOptionValue("mip_heuristic_fj_effort", 0.0)  # any HiGHS option
h.readModel("model.mps")
h.run()
print(h.getModelStatus(), h.getInfo().objective_function_value)
```

```cmake
# Use from C++: link the patched highs target
include(FetchContent)
FetchContent_Declare(mip_heuristics
    GIT_REPOSITORY https://github.com/spoorendonk/mip-heuristics.git
    GIT_TAG        v0.1.12)
FetchContent_MakeAvailable(mip_heuristics)
target_link_libraries(my_solver PRIVATE highs)
```

- **Formats**: whatever HiGHS reads: MPS (`.mps`, `.mps.gz`) and CPLEX LP (`.lp`).
- **Patched or not**: a patched binary prints `mip-heuristics patch active` as the third line of its log.
- **Trace**: `log_dev_level = 3` prints one `[Heur]` line per heuristic dispatch and one `[HeurSol]` line per point the heuristics' pool accepts, which need not become HiGHS's incumbent; early FJ logs its finds as plain lines.
- **Exit status**: HiGHS's own. An unknown option key stops the run with exit 255. `mip_heuristic_presolve_only = true` stops after the heuristics with `Solution limit reached` and exits 1, or 0 when presolve solves the model; a time limit reached first ends the run as usual.
- **Silent mistake: an unpatched HiGHS.** An options file that sets only HiGHS's own options runs there without the heuristics; check the log's third line.
- **Silent mistake: zeroing every effort.** That also turns off FeasibilityJump, which vanilla HiGHS runs, so it is not vanilla HiGHS.
- **Silent mistake: comparing two runs.** The heuristics run on parallel workers, so two runs differ even at one seed. `threads = 1` with a fixed `random_seed` repeats a run, unless early FJ, long-lived threads, the GPU race or a binding time limit is on.
- **Silent mistake: expecting the extras.** Scylla, ruin-and-repair, recombination, `fpr_lp` and early FJ are off until their effort is set above zero.

[C++ reference](cpp.md) · [llms.txt](https://spoorendonk.dk/mip-heuristics/llms.txt) · [llms-full.txt](https://spoorendonk.dk/mip-heuristics/llms-full.txt)
