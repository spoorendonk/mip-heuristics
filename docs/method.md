# Method

The heuristics run inside HiGHS's MIP solve, after presolve and before the root LP, as a fixed chain: FeasibilityJump → FPR → LocalMIP → Scylla → ruin-and-repair → recombination.
Each entry runs on parallel workers (HiGHS's `threads`) that share one solution pool and hand every improving point to HiGHS; the chain runs again after a restart that re-enters the pre-root heuristics, and inside a RENS/RINS sub-MIP unless `mip_heuristic_skip_submip_chain` or long-lived threads are on.

## Budget

- **Unit**: effort is a multiple of $\text{nnz} \ll 10$, vanilla HiGHS's own FeasibilityJump limit, so `effort = 1.0` is one vanilla FJ budget. FJ's option sizes each worker; the others size the whole dispatch, split over the workers. Each heuristic counts its own work (FJ steps, coefficient accesses, PDLP iterations × nnz).
- **Patience** is the improvement-free effort a heuristic tolerates before it stops, `mip_heuristic_<name>_patience`, in the same unit and clamped to a quarter of the budget; `0` means no gate. A better best objective resets it, and for FJ also a new fewest count of violated rows.
- **Selection is the budget**: a heuristic runs only if its `mip_heuristic_<name>_effort` is above zero (FJ also needs HiGHS's `mip_heuristic_run_feasibility_jump`).
- **Defaults** run FJ, FPR and LocalMIP: effort `0.3317`, `3.161`, `3.2865`; patience `0`, `0.3372`, `3.1943`.
- **Deadline**: the solve's `time_limit` also stops the chain. Every worker polls it, and an entry reached after it is skipped.

## FeasibilityJump

A weighted local search that jumps one variable at a time to the value minimising its weighted violation (Luteberget and Sartor, 2023).
With $\nu_i(x) = \max\{0,\ L_i - a_i^\top x,\ a_i^\top x - U_i\}$ and $D_j$ the column's domain ($[l_j, u_j]$, its integers for $j \in I$), the jump value and score of column $j$ are

$$
t_j = \arg\min_{v \in D_j,\ v \neq x_j} \sum_i w_i\, \nu_i\big(x + (v - x_j) e_j\big), \qquad
s_j = \sum_i w_i \big[\nu_i(x) - \nu_i(x + (t_j - x_j) e_j)\big] - w_0\, c_j (t_j - x_j).
$$

```text
FJ(x0, seed)
  x ← x0;  w_i ← 1 on every row, w_0 ← 0;  compute t_j, s_j for every column
  while budget, patience and deadline left:
    if some s_j > 0:  j ← best of 25 sampled columns with s_j > 0
    else:                                   # local minimum
      w_i ← w_i + 1 on every violated row (w_0 ← w_0 + 1 if none)
      j ← best column of one random violated row (a random column if none)
    x_j ← t_j;  update t, s of the columns sharing a row with j
    if x is feasible and better:  offer x
```

- It is HiGHS's own FJ (`feasibilityjump.hh`), on N workers with distinct seeds. By default every worker but those of lane 0 takes its lane's start, weights and moves ([FJ personas](#fj-personas)); the pseudocode above and the start rule here are lane 0's, and every worker's with `mip_heuristic_fj_personas` and `mip_heuristic_fj_exchange` both `false`. A worker starts from the pool's best point, else HiGHS's incumbent, else FJ's bound start; a worker that finishes or stalls is rebuilt from the pool.
- The patch makes FJ's `solve()` resumable, so the budget, patience and deadline are read at upstream's progress callback, every 500000 effort units.
- A worker's patience reads FJ's own effort since its last improvement, which also restarts at a new fewest-violated-rows count, so falling violations keep a worker alive before its first feasible point.

## FPR (fix-propagate-repair)

A depth-first fix-and-propagate search that repairs the partial assignment at every node propagation refutes (Salvagnin, Roberti and Fischetti, 2025).
Propagation keeps each row's activity range; a repair shifts a column's whole domain by $s$ to reduce the summed violation:

$$
m_i = \sum_{a_{ij} > 0} a_{ij} l_j + \sum_{a_{ij} < 0} a_{ij} u_j, \quad
M_i = \sum_{a_{ij} > 0} a_{ij} u_j + \sum_{a_{ij} < 0} a_{ij} l_j, \quad
\text{viol}_i = \max\{0,\ m_i - U_i,\ L_i - M_i\}.
$$

```text
FPR(P, variable order π, value rule, mode)
  E ← propagation engine on P;  Q ← [root]
  while Q ≠ ∅ and budget, deadline left:
    (x_j = v, mark) ← pop(Q);  backtrack E to the mark
    infeas ← fix x_j = v in E             # refuted if one of j's rows has no completion
    if not infeas and mode propagates:  infeas ← propagate(E)
    if infeas and mode repairs:         infeas ← repair walk: shift domains in E
    if infeas and mode backtracks:      continue
    j' ← next unfixed integer column in π;  if none: break   # leaf
    if mode backtracks:  push(Q, x_j' = other value)
    push(Q, x_j' = value rule(j', E))
  x ← current point, continuous columns filled
  if a leaf was reached and x violates a row:
    x ← RepairSearch(x) in that mode, WalkSAT(x) in a repairing mode
  return x, and whether every row holds   # Scylla rounds from x either way
```

- The presolve chain rotates eight LP-free (variable order, mode) pairs over workers and attempts, across the paper's modes `dfs`, `dfsrep`, `dive`, `diveprop` and RepairSearch; the orders are computed once per dispatch.
- The repair walk's damage and best-state comparison sum violation magnitudes, not counts of violated rows.
- A dive mode carries an unrepaired node to the bottom, and every leaf gets the continuous fill and the leaf-time repair; one final check over every row decides feasibility.

## LocalMIP

A two-level-scored local search with mixed tight, breakthrough and lift moves (Lin, Zou and Cai, 2024).
The mixed tight move sets $x_j \leftarrow x_j + \Delta_{ij}$, $\Delta_{ij} = (b_i - a_i^\top x)/a_{ij}$, clipped to $[l_j, u_j]$ and rounded for an integer.
An operation is ranked by its progress score: $\pm w_i$ when row $i$ becomes satisfied or violated, or stays violated but moves nearer or farther (the authors' code; the paper gives the last case $w_i/2$), $\pm w_0$ when the objective improves or worsens. Ties go to the bonus score, over the rows the move takes into the strict interior:

$$
\text{bonus}(op) = w_0\,[\,c^\top x^{op} < c^\top x^*\,] + \sum_i w_i\,[\,a_i^\top x \ge b_i,\ a_i^\top x^{op} < b_i\,].
$$

```text
LocalMIP(x0)
  x ← x0;  w_0 ← 1;  w_i ← 1
  while budget, patience and deadline left:
    if x is feasible:
      lift moves: improve c·x while every row stays satisfied
      if c·x < c·x*:  x* ← x;  offer x*
    C ← positive tight moves in violated rows (+ breakthrough moves once x* exists)
    if C = ∅ and x* exists:  C ← positive tight moves in satisfied rows
    if C = ∅:  C ← positive Boolean flips
    if C = ∅:
      with prob. 1 − 0.0003:  w_0 += 1 if x feasible, else w_i += 1 on violated rows
      otherwise:              smooth: w_0 −= 1 if c·x < c·x*, w_i −= 1 on satisfied rows
      C ← breakthrough moves ∪ tight moves of one random violated row
    x ← op(x), op ∈ C of max progress, then max bonus, tabu moves excluded
```

- A worker starts from the pool's best point, else HiGHS's incumbent, else the paper's zero start followed by a greedy construction sweep.
- Rows and candidate columns are sampled (best from multiple selections) as in the authors' code, where Algorithm 2 enumerates them; an integer tight move rounds by the two-sided row's state.
- Beyond the paper: a perturbation after a feasible plateau, an easy-move fallback when no phase yields a move, and a restart after 200000 steps without improvement, alternately from the best and from a random point.

## Scylla

A feasibility pump on approximate LP solutions from PDLP, rounded by fix-and-propagate (Mexi et al., 2023).
Round $K$ projects with the blended cost below ($\alpha = 0.9$; $\Delta_j = 1 - 2\hat x_j$ on a binary, $\operatorname{sign}(\bar x_j - \hat x_j)$ on a general integer, $0$ on a continuous column) and tightens PDLP's tolerance from $\varepsilon^{(1)} = 10^{-2}$:

$$
\hat c = \alpha^K \frac{\sqrt{|I|}}{\lVert c \rVert}\, c + (1 - \alpha^K)\, \Delta(\hat x), \qquad
\varepsilon^{(K+1)} = \max\{0.98\,\varepsilon^{(K)}, 10^{-8}\}.
$$

```text
Scylla chain (one of N)
  ĉ ← c;  ε ← 10⁻²;  K ← 1
  while budget, patience and deadline left:
    x̄ ← PDLP(min ĉᵀx over the LP relaxation, warm start, tolerance ε)
          (the last completed x̄ instead, while a peer holds the PDLP: then no pump advance below)
    if x̄ is MIP-feasible:  offer x̄;  continue
    x̂ ← FPR(x̄)                            # value rule rounds toward x̄
    if x̂ is MIP-feasible:  offer x̂        # x̂ is FPR's point even when its repair failed
    if x̂ repeats one of the last 3 roundings:  perturb x̂
    ĉ ← blended cost above;  ε ← max(0.98 ε, 10⁻⁸);  K ← K + 1
```

- The N chains share one PDLP (HiGHS's cuPDLP-C); a chain that finds it busy rounds the last completed iterate, a bounded number of times in a row. The instance runs without presolve, so a warm start lands on the right columns.
- Each chain rounds with FPR's LP value rule on $\bar x$, under one of four (variable order, mode) pairs; the orders are computed once per dispatch.
- A failed rounding still advances the pump (perturbation, decay, new cost). A feasible point is offered and the chain keeps pumping, where the paper's pump returns.

## Ruin-and-repair

A large-neighborhood search that ruins integer columns of the best point and repairs with FJ under an objective cutoff, after NVIDIA cuOpt's CPU LNS worker.
After $n$ repairs without improvement it ruins $k(n)$ of the $|I|$ non-fixed integer columns, and gives the repair $b(k)$ seconds of FJ effort at $2\cdot 10^8$ per second:

$$
k(n) = \min\Big\{|I|,\ \min\{40, \max\{6, \lfloor |I|/200 \rfloor\}\} \cdot \big(1 + \min\{\lfloor n/6 \rfloor, 6\}\big)\Big\}, \qquad
b(k) = \min\{2,\ 0.15 + 0.02\,k\}.
$$

```text
Ruin-and-repair worker
  x* ← none;  n ← 0
  while budget, patience and deadline left:
    p ← the pool's best point, if feasible, else x*
    if x* = none:  G ← ∅;  x* ← p;  n ← 0
    else if c·p < c·x* − 10⁻⁷:  G ← {j ∈ I : p_j ≠ x*_j};  x* ← p;  n ← 0
    R ← shuffle(G), then uniform non-fixed integer columns, until |R| = k(n)
    y ← x*;  for j ∈ R:  y_j ← p_j or a uniform integer in [l_j, u_j]   (fair coin)
    x ← FJ(y) with the row cᵀx ≤ cᵀx* − 2 max{feastol, |cᵀx*| ε_mach}, budget b(|R|)
    if x is feasible:  x* ← x;  offer x;  n ← 0   else:  n ← n + 1
```

- The repair is bounded by FJ effort rather than seconds, so a `threads=1` run replays.
- The objective bound is a hard row in FJ's model, where cuOpt scores the objective against its best; cuOpt's geometric repair for disjunctive models is not carried over.
- Guidance and the coin compare against the worker's best, not FJ's last assignment; each repair is a fresh FJ search with fresh weights.

## Recombination

Recombines two pool points, chosen by a bandit over three recombiners, then runs FJ from the offspring, after NVIDIA cuOpt's diversity manager.
The bandit is UCB with recency-weighted estimates; the bound-prop recombiner keeps at most $m$ of the $d$ differing integer columns free, adapting $m$ when $d > m$:

$$
a_t = \arg\max_a\ q_a + \sqrt{2 \ln t / n_a}, \quad q_a \leftarrow q_a + 0.05\,(r - q_a), \qquad
m \leftarrow \begin{cases} \lceil 1.1\,m \rceil & \text{offspring equals a parent}\\ \lfloor 0.99\,m \rfloor & \text{otherwise} \end{cases} \in [20, 10^4].
$$

```text
Recombination worker
  while budget, patience and deadline left and the pool holds ≥ 2 points:
    (a, b) ← tournament draw from the pool;  z* ← the pool's best objective
    arm ← UCB over {bound-prop, guided crossover, neighborhood crossover}
    bound-prop: fix integers where a, b agree, free min(d, m) random differing ones,
                fix the rest at a; propagate; FPR completes toward (a + b)/2
    y ← arm(a, b)
    if the recombination failed:  reward(arm, 0);  continue
    if y is feasible:  offer y
    x ← FJ(y) for 1 s (y feasible) or 0.5 s (y infeasible) of effort;  offer x
    reward(arm, r(min(c·y, c·x), z*))   # 8 beats z*; up to 4 if better than both parents and near z*
```

- FPR (DFS, fill, WalkSAT repair) completes the free columns, where cuOpt probes each column once and solves an LP over the continuous ones.
- Every limit is FJ effort at $2\cdot 10^8$ per second, not wall time, and the reward is normalised by effort, so a worker replays from its seed; one bandit per worker, with no lock. The reward reads the pool's best at the draw, before FJ's offers raise it.
- The patience is effort without a better best objective, not cuOpt's rounds without a top-three entry.

## Features

| Feature | Default | Options |
|---|---|---|
| [Scylla](#scylla) | `0` | `mip_heuristic_scylla_effort`, `mip_heuristic_scylla_patience` |
| [Ruin-and-repair](#ruin-and-repair) | `0` | `mip_heuristic_ruin_effort`, `mip_heuristic_ruin_patience` |
| [Recombination](#recombination) | `0` | `mip_heuristic_recombine_effort`, `mip_heuristic_recombine_patience` |
| `fpr_lp` at dive time | `0` | `mip_heuristic_fpr_lp_effort` |
| Early FJ over presolve | `0` | `mip_heuristic_early_fj_effort` |
| Long-lived threads beside branch and bound | `false`, `0` | `mip_heuristic_long_lived`, `mip_heuristic_long_lived_threads` |
| Solution pool radius | `0` | `mip_heuristic_pool_radius` |
| FJ personas | `true` | `mip_heuristic_fj_personas` |
| FJ cardinality exchange | `true` | `mip_heuristic_fj_exchange` |
| FJ LP persona | `false` | `mip_heuristic_fj_lp_persona` |
| Scylla's cuOpt-style pump | `false` | `mip_heuristic_scylla_cuopt_pump` |
| Per-worker PDLP | `false` | `mip_heuristic_scylla_pdlp_per_worker` |
| Scylla's objective cut | `false` | `mip_heuristic_scylla_objective_cut` |
| GPU FJ race | `false` | `mip_heuristic_fj_gpu` |
| Restart points | `0`, `0`, `false` | `mip_heuristic_fj_restart`, `mip_heuristic_local_mip_restart`, `mip_heuristic_local_mip_restart_weights` |
| Sub-MIP chain skip | `false` | `mip_heuristic_skip_submip_chain` |
| Presolve-only | `false` | `mip_heuristic_presolve_only` |

### Chain entries off by default

- Scylla: on the 233-instance benchmark it produced no accepted incumbent in about 380 runs while dispatching on every solve.
- Ruin-and-repair: on 15 instances HiGHS does not solve (60 s, 3 seeds) it was active on 5 to 8 and gained nothing, primal-integral ratio 1.005 [0.972, 1.041].
- Recombination: on the same 15 it was active on 4 to 8 and gained nothing, ratio 1.037 [1.004, 1.071].

### `fpr_lp` at dive time

- FPR with the paper's LP-based strategies, at the end of B&B's dive heuristics after RENS/RINS, inside their LP-iteration envelope. Worker $w$ runs arm $w \bmod 10$, each bound to a reference point: the analytic center, a zero-objective vertex or the dive's LP point.
- A call is sized from the envelope's headroom and charges its LP iterations and effort back to it, with $\sigma$ the option, $e$ = `mip_heuristic_effort`, $T$ and $T_h$ the total and heuristic LP iterations:

$$
B = \sigma \cdot \min\big\{\text{nnz}\,(e\,T + 10^4 - T_h),\ 80\, e\, (\text{nnz} \ll 10)\big\}.
$$

- It skips while more than one B&B worker searches, so under HiGHS's default `parallel=choose` it runs only during the search's single-worker ramp-up.
- Off by default: inside the default chain it produced no accepted incumbent in 49 paired runs, dominated by RENS and RINS on the same envelope; alone, with those off, it found accepted incumbents on 20% of the 49 instances.

### Early FJ over presolve

- One FJ worker on the original model, on a thread of its own, while HiGHS presolves, and with `mip_heuristic_fj_personas`, FJ in the chain and at least 7 threads a second one on lane 6; the best point becomes the MIP start if it is feasible in the presolved space too.
- Off by default. With effort `1.0` on 3 instances with a slow presolve (7.8 to 17.4 s), 60 s and 3 seeds, with one worker and the lane table off, the default run's primal integral was 2.19 [1.68, 2.86] times early FJ's; final bounds were unchanged.

### Long-lived threads beside branch and bound

- `mip_heuristic_long_lived_threads` threads, on top of `threads`, from the end of the chain to the end of the solve, dealt round-robin over the enabled FJ, LocalMIP, Scylla, ruin and recombination entries; paused across each restart.
- Each runs one worker that restarts from one pool spanning the solve, which also takes B&B's incumbents; HiGHS installs their points at its external-solution poll points. While they run, RENS/RINS sub-MIPs skip their chain.

### Solution pool radius

- `0`: the pool holds 10 points and refuses a twin of an entry's integer columns unless it is better; when full, it admits a dominated point within 10% of the best that is far from every entry.
- `1` or `2`: cuOpt's similarity radius over integer columns, fixed at 1 to 10 columns by model size or adapted as the pool fills; a point must beat every member within the radius and then replaces them, and the pool holds 32.

### FJ personas

- FJ slot $s$ runs cuOpt's CPU FJ lane $s \bmod 16$: the lane's start persona (covering, exact-k, precedence, affine equality, structural completion, fixed-charge network, p-median, unit commitment) on its first worker, where the model supports it.
- Every worker of the slot also takes the lane's weight policy (smoothing, SAPS, donation, objective floor) and move policy (tabu, sampling, kicks, restores, perturbation, pair lift, compound repair, tight-row exchange).

### FJ cardinality exchange

- On cuOpt's exchange lanes (slots 1, 7, 11 and 15 mod 16), a move that sets one binary of an exact-k row $\sum_{j \in R} x_j = k$ from 1 to 0 and another from 0 to 1, keeping the count; it is scored as FJ's weighted violation change over both columns' rows, less the objective term.

### FJ LP persona

- With `fpr_lp` on and two or more workers, its last worker runs FJ from a random rounding of the dive's LP point instead of an LP-FPR arm, when the model has at most 8 million nonzeros and the worker's budget holds one FJ callback period.

### Scylla's cuOpt-style pump

- The projection takes the exact L1 distance to the rounding $\tilde x$, through an auxiliary column $d_j \ge |x_j - \tilde x_j|$ per non-binary integer column, and the cost $(1 - a)\,\delta/\lVert\delta\rVert_2 + a\,c/\lVert c\rVert_2$, $\delta$ the distance's cost vector; $a$ starts at $0.99$, is multiplied by $0.9$ before each projection and is reset on an improvement.
- PDLP's tolerance follows how integral $\bar x$ is; two cycle detectors run an FJ escape before a perturbation, and failed roundings earn FJ runs; FPR with repair rounds on every chain.
- Off by default: against the default pump its primal-integral ratio was 0.984 [0.949, 1.020] on 25 instances (60 s, 3 seeds, GPU build), and neither pump produced an improving incumbent.

### Per-worker PDLP

- In a CPU PDLP build each Scylla chain gets its own PDLP instance, so every round is fresh, at one LP copy per worker; a GPU PDLP build keeps the shared one.

### Scylla's objective cut

- Every projection LP, the pump's FJ runs and its rounding carry the row $c^\top x \le z^* - \max\{10^{-3}|z^*|, 10^{-7}\}$ below the pool's best $z^*$, moved down as it improves; a chain whose LP is infeasible under the cut stops.

### GPU FJ race

- In a CUDA build, GPU workers running upstream FJ race FJ's CPU workers in the main MIP's first FJ dispatch and offer into the same pool; in long-lived mode one GPU worker races for the whole solve instead.
- Off by default: in 25 race runs on 5 instances, presolve-only, no GPU worker took a step; on swath3, with GPU workers stepping, FJ took 1.53x its wall time for no better outcome.

### Restart points

- What a rebuilt FJ or LocalMIP worker restarts from: `0` the default (FJ the pool's best, LocalMIP a perturbed pool draw), `1` the pool's best unperturbed, `2` Local-MIP v2's hybrid (each column the best's value or a random one, 50/50). The LocalMIP weight draw starts a rebuilt worker's weights at draws from {1, 2} half the time.
- LocalMIP's three arms showed no gap difference outside noise on 90 instances, presolve-only. At FJ's default patience of 0 a presolve FJ worker is rebuilt only when its search runs out of moves or, on lanes 4, 8 and 12, when a find's lift from the equality-reduced model is rejected.

### Sub-MIP chain skip

- A RENS/RINS sub-MIP copies its parent's options and so runs the chain on the sub-problem; on, it runs none.

### Presolve-only

- The solve exits after the chain, before the root LP, keeping the chain's incumbent. A measurement mode, about 25x cheaper than a full solve.

## References

1. **Salvagnin, Roberti, Fischetti (2025)** — *A fix-propagate-repair heuristic for mixed integer programming*. Mathematical Programming Computation, 17:111–139. DOI: [10.1007/s12532-024-00269-5](https://doi.org/10.1007/s12532-024-00269-5) — FPR and `fpr_lp`.
2. **Lin, Zou, Cai (2024)** — *An Efficient Local Search Solver for Mixed Integer Programming*. Proc. CP 2024, LIPIcs vol. 307, Article 19, pp. 19:1–19:19. DOI: [10.4230/LIPIcs.CP.2024.19](https://doi.org/10.4230/LIPIcs.CP.2024.19) — LocalMIP.
3. **Mexi, Besançon, Bolusani, Chmiela, Hoen, Gleixner (2023)** — *Scylla: a matrix-free fix-propagate-and-project heuristic for mixed-integer optimization*. OR Proceedings 2023, 57–63. DOI: [10.1007/978-3-031-58405-3_9](https://doi.org/10.1007/978-3-031-58405-3_9) — Scylla.
4. **Luteberget, Sartor (2023)** — *Feasibility Jump: an LP-free Lagrangian MIP heuristic*. Mathematical Programming Computation, 15:365–388. DOI: [10.1007/s12532-023-00234-8](https://doi.org/10.1007/s12532-023-00234-8) — FeasibilityJump.

All four are open access under CC BY 4.0 and the PDFs are in
[`docs/`](https://github.com/spoorendonk/mip-heuristics/tree/main/docs), which maps each paper to the source files that
implement it.

## Related Projects

- [**HiGHS**](https://github.com/ERGO-Code/HiGHS) — the solver these heuristics are compiled into, via a patched build of v1.16.0
- [**cuOpt**](https://github.com/NVIDIA/cuopt) — NVIDIA's GPU solver, with variants of LocalMIP and of the Scylla pump (arXiv:2510.20499)
