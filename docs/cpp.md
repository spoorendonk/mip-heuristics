# C++ reference

A caller of `highs` sets [options](options.md) and includes nothing of
ours. This page is for a caller of `mip_heuristics_core`, the heuristics
without the solver ([As a subproject](https://github.com/spoorendonk/mip-heuristics/blob/main/dev/development.md#as-a-subproject)): build the view with
`make_problem`, receive what the workers find through a `SolutionSink`, and
run one FJ or LocalMIP worker on a thread of your own with `run_until_stopped`.
The contracts are in the headers' comments, which this page does not render:
[`heuristic_context.h`](https://github.com/spoorendonk/mip-heuristics/blob/main/src/heuristic_context.h),
[`solution_sink.h`](https://github.com/spoorendonk/mip-heuristics/blob/main/src/solution_sink.h),
[`fj.h`](https://github.com/spoorendonk/mip-heuristics/blob/main/src/fj.h) and
[`local_mip.h`](https://github.com/spoorendonk/mip-heuristics/blob/main/src/local_mip.h).

## The model view

```{doxygenfunction} make_problem
```

```{doxygenstruct} ProblemView
```

```{doxygenstruct} ProblemStorage
```

```{doxygenstruct} ProblemError
```

## Budget and execution

```{doxygenstruct} HeuristicBudget
```

```{doxygenfunction} make_until_stopped_budget
```

```{doxygenstruct} ExecutionContext
```

```{doxygentypedef} RestartSource
```

## Solutions

```{doxygenclass} SolutionSink
```

```{doxygenfunction} make_solution_pool
```

## Workers on your own threads

```{doxygenfunction} fj::run_until_stopped
```

```{doxygenfunction} local_mip::run_until_stopped
```
