# Method

The heuristics run inside HiGHS's MIP solve, after presolve and before the root LP, as a fixed chain: FeasibilityJump → FPR → LocalMIP → Scylla → ruin-and-repair → recombination.
Each entry runs on parallel workers (HiGHS's `threads`) that share one solution pool and hand every improving point to HiGHS; the chain runs again after a restart that re-enters the pre-root heuristics, and inside a RENS/RINS sub-MIP unless `mip_heuristic_skip_submip_chain` is on or long-lived threads run. The pool holds 10 points and refuses a twin of an entry's integer columns unless it is better; when full, it admits a dominated point within 10% of the best that is far from every entry.
The algorithms show each heuristic's core and leave out guards, tolerances and caps, which are in the source.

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

```{pcode}
\begin{algorithm}
\caption{FeasibilityJump}
\begin{algorithmic}
\Procedure{FJ}{$x^0$, seed}
  \State $x \gets x^0$; $w_i \gets 1$ on every row, $w_0 \gets 0$; compute $t_j, s_j$ for every column
  \While{budget, patience and deadline are left}
    \If{$x$ is feasible and better}
      \State offer $x$
    \EndIf
    \If{some $s_j > 0$}
      \State $j \gets$ the best of 25 sampled columns with $s_j > 0$
    \Else
      \State $w_i \gets w_i + 1$ on every violated row ($w_0 \gets w_0 + 1$ if none) \Comment{local minimum}
      \State $j \gets$ the best column of one random violated row (a random column if none)
    \EndIf
    \State $x_j \gets t_j$; update $t$ and $s$ of the columns sharing a row with $j$
  \EndWhile
\EndProcedure
\end{algorithmic}
\end{algorithm}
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

```{pcode}
\begin{algorithm}
\caption{FPR}
\begin{algorithmic}
\Procedure{FPR}{$P$, variable order $\pi$, value rule, mode}
  \State $E \gets$ the propagation engine on $P$; $Q \gets [\text{root}]$
  \While{$Q \neq \emptyset$ and budget and deadline are left}
    \State $(x_j = v, \text{mark}) \gets$ pop($Q$); backtrack $E$ to the mark
    \State infeasible $\gets$ fix $x_j = v$ in $E$ \Comment{refuted if a row of $j$ has no completion}
    \If{not infeasible and the mode propagates}
      \State infeasible $\gets$ propagate($E$)
    \EndIf
    \If{infeasible and the mode repairs}
      \State infeasible $\gets$ repair walk: shift domains in $E$
    \EndIf
    \If{infeasible and the mode backtracks}
      \State \textbf{continue}
    \EndIf
    \State $j' \gets$ the next unfixed integer column in $\pi$; \textbf{break} if none \Comment{leaf}
    \If{the mode backtracks}
      \State push($Q$, $x_{j'} =$ the other value)
    \EndIf
    \State push($Q$, $x_{j'} =$ value rule($j'$, $E$))
  \EndWhile
  \State $x \gets$ the current point, unfixed columns filled
  \If{a leaf was reached and $x$ violates a row}
    \State $x \gets$ RepairSearch($x$) in that mode, WalkSAT($x$) in a repairing mode
  \EndIf
  \State \Return $x$, and whether a leaf was reached and every row holds \Comment{Scylla rounds from $x$ either way}
\EndProcedure
\end{algorithmic}
\end{algorithm}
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

```{pcode}
\begin{algorithm}
\caption{LocalMIP}
\begin{algorithmic}
\Procedure{LocalMIP}{$x^0$}
  \State $x \gets x^0$; $w_0 \gets 1$; $w_i \gets 1$
  \While{budget, patience and deadline are left}
    \If{$x$ is feasible}
      \State lift moves: improve $c^\top x$ while every row stays satisfied
      \If{$c^\top x < c^\top x^*$}
        \State $x^* \gets x$; offer $x^*$
      \EndIf
    \EndIf
    \State $C \gets$ positive tight moves in violated rows (and breakthrough moves once $x^*$ exists)
    \If{$C = \emptyset$}
      \State $C \gets$ positive tight moves in satisfied rows
    \EndIf
    \If{$C = \emptyset$}
      \State $C \gets$ positive Boolean flips
    \EndIf
    \If{$C = \emptyset$}
      \If{with probability $1 - 0.0003$}
        \State $w_0 \gets w_0 + 1$ if $x$ is feasible, else $w_i \gets w_i + 1$ on every violated row
      \Else
        \State smooth: $w_0 \gets w_0 - 1$ if $c^\top x < c^\top x^*$, and $w_i \gets w_i - 1$ on every satisfied row
      \EndIf
      \State $C \gets$ breakthrough moves $\cup$ tight moves of one random violated row
    \EndIf
    \State $x \gets op(x)$ for the $op \in C$ of the highest progress, then bonus, tabu moves excluded
  \EndWhile
\EndProcedure
\end{algorithmic}
\end{algorithm}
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

```{pcode}
\begin{algorithm}
\caption{Scylla chain, one of N}
\begin{algorithmic}
\State $\hat c \gets c$; $\varepsilon \gets 10^{-2}$; $K \gets 1$
\While{budget, patience and deadline are left}
  \If{a peer holds the PDLP}
    \State $\hat x \gets$ FPR(the last completed iterate); offer $\hat x$ if it is MIP-feasible
    \State \textbf{continue} \Comment{no pump advance}
  \EndIf
  \State $\bar x \gets$ PDLP($\min \hat c^\top x$ over the LP relaxation, warm start, tolerance $\varepsilon$)
  \If{$\bar x$ is MIP-feasible}
    \State offer $\bar x$; \textbf{continue}
  \EndIf
  \State $\hat x \gets$ FPR($\bar x$) \Comment{the value rule rounds toward $\bar x$}
  \If{$\hat x$ is MIP-feasible}
    \State offer $\hat x$ \Comment{$\hat x$ is FPR's point even when its repair failed}
  \EndIf
  \If{$\hat x$ repeats one of the last 3 roundings}
    \State perturb $\hat x$
  \EndIf
  \State $\hat c \gets$ the blended cost above; $\varepsilon \gets \max\{0.98\,\varepsilon, 10^{-8}\}$; $K \gets K + 1$
\EndWhile
\end{algorithmic}
\end{algorithm}
```

- The N chains share one PDLP (HiGHS's cuPDLP-C); a chain that finds it busy rounds the last completed iterate, a bounded number of times in a row. The instance runs without presolve, so a warm start lands on the right columns.
- Each chain rounds with FPR's LP value rule on $\bar x$, under one of four (variable order, mode) pairs; the orders are computed once per dispatch.
- A failed rounding still advances the pump (perturbation, decay, new cost). A feasible point is offered and the chain keeps pumping, where the paper's pump returns.

## Ruin-and-repair

A large-neighborhood search that ruins integer columns of the best point and repairs with FJ under an objective cutoff: large-neighborhood search (Shaw, 1998), or ruin and recreate (Schrimpf et al., 2000), adapted from the CPU LNS worker in NVIDIA cuOpt's source code.
After $n$ repairs without improvement it ruins $k(n)$ of the $|I|$ non-fixed integer columns, and gives the repair $b(k)$ seconds of FJ effort at $2\cdot 10^8$ per second:

$$
k(n) = \min\Big\{|I|,\ \min\{40, \max\{6, \lfloor |I|/200 \rfloor\}\} \cdot \big(1 + \min\{\lfloor n/6 \rfloor, 6\}\big)\Big\}, \qquad
b(k) = \min\{2,\ 0.15 + 0.02\,k\}.
$$

```{pcode}
\begin{algorithm}
\caption{Ruin-and-repair worker}
\begin{algorithmic}
\State $x^* \gets$ none; $n \gets 0$
\While{budget, patience and deadline are left}
  \State $p \gets$ the pool's best point if it is feasible, else $x^*$
  \If{$x^*$ is none}
    \State $G \gets \emptyset$; $x^* \gets p$; $n \gets 0$
  \ElsIf{$c^\top p < c^\top x^* - 10^{-7}$}
    \State $G \gets \{j \in I : p_j \neq x^*_j\}$; $x^* \gets p$; $n \gets 0$
  \EndIf
  \State $R \gets$ shuffle($G$), then uniform non-fixed integer columns, until $|R| = k(n)$
  \State $y \gets x^*$; for $j \in R$, $y_j \gets p_j$ or a uniform integer in $[l_j, u_j]$, by a fair coin
  \State $x \gets$ FJ($y$) with the row $c^\top x \le c^\top x^* - 2 \max\{\text{feastol}, |c^\top x^*|\,\epsilon_{\text{mach}}\}$ and budget $b(|R|)$
  \If{$x$ is feasible}
    \State $x^* \gets x$; offer $x$; $n \gets 0$
  \Else
    \State $n \gets n + 1$
  \EndIf
\EndWhile
\end{algorithmic}
\end{algorithm}
```

- The repair is bounded by FJ effort rather than seconds, so a `threads=1` run replays.
- The objective bound is a hard row in FJ's model, where cuOpt scores the objective against its best; cuOpt's geometric repair for disjunctive models is not carried over.
- Guidance and the coin compare against the worker's best, not FJ's last assignment; each repair is a fresh FJ search with fresh weights.

## Recombination

Recombines two pool points drawn by tournament, with one of three recombiners chosen by a bandit, then runs FJ from the offspring: the crossover of evolutionary polishing (Rothberg, 2007), which fixes what the parents agree on, adapted from the diversity manager in NVIDIA cuOpt's source code.
The bandit is UCB with recency-weighted estimates; the bound-prop recombiner keeps at most $m$ of the $d$ differing integer columns free, adapting $m$ when $d > m$:

$$
a_t = \arg\max_a\ q_a + \sqrt{2 \ln t / n_a}, \quad q_a \leftarrow q_a + 0.05\,(r - q_a), \qquad
m \leftarrow \begin{cases} \lceil 1.1\,m \rceil & \text{offspring equals a parent}\\ \lfloor 0.99\,m \rfloor & \text{otherwise} \end{cases} \in [20, 10^4].
$$

```{pcode}
\begin{algorithm}
\caption{Recombination worker}
\begin{algorithmic}
\While{budget, patience and deadline are left and the pool holds at least 2 points}
  \State $(a, b) \gets$ a tournament draw from the pool; $z^* \gets$ the pool's best objective
  \State arm $\gets$ UCB over bound-prop, guided crossover and neighborhood crossover
  \State $y \gets$ arm($a$, $b$)
  \If{the recombination failed}
    \State reward(arm, 0); \textbf{continue}
  \EndIf
  \If{$y$ is feasible}
    \State offer $y$
  \EndIf
  \State $x \gets$ FJ($y$) for 1 s ($y$ feasible) or 0.5 s ($y$ infeasible) of effort; offer $x$
  \State reward(arm, $r(z, z^*)$), $z$ the best objective of $y$ and FJ's points that are feasible \Comment{8 beats $z^*$; up to 4 if better than both parents and near $z^*$}
\EndWhile
\end{algorithmic}
\end{algorithm}
```

- Bound-prop fixes the integer columns where $a$ and $b$ agree, frees $\min\{d, m\}$ random differing ones and fixes the rest at $a$, then propagates; FPR (DFS, fill, WalkSAT repair) completes the free columns toward $(a + b)/2$, where cuOpt probes each column once and solves an LP over the continuous ones.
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
| Long-lived threads beside branch and bound | `true`, `2` with a CUDA device, else `false`, `0` | `mip_heuristic_long_lived`, `mip_heuristic_long_lived_threads` |
| FJ personas | `true` | `mip_heuristic_fj_personas` |
| FJ cardinality exchange | `true` | `mip_heuristic_fj_exchange` |
| FJ LP persona | `false` | `mip_heuristic_fj_lp_persona` |
| FJ native equality rows | `true` | `mip_heuristic_fj_native_equal` |
| Scylla's cuOpt-style pump | `false` | `mip_heuristic_scylla_cuopt_pump` |
| Per-worker PDLP | `false` | `mip_heuristic_scylla_pdlp_per_worker` |
| Scylla's objective cut | `false` | `mip_heuristic_scylla_objective_cut` |
| GPU FJ race | `true` with a CUDA device, else `false` | `mip_heuristic_fj_gpu` |
| Restart points | `0`, `0`, `false` | `mip_heuristic_fj_restart`, `mip_heuristic_local_mip_restart`, `mip_heuristic_local_mip_restart_weights` |
| Sub-MIP chain skip | `false` | `mip_heuristic_skip_submip_chain` |
| Presolve-only | `false` | `mip_heuristic_presolve_only` |

### Chain entries off by default

- Scylla: on the [benchmark](results.md) it dispatched on every solve and produced no accepted incumbent.
- Ruin-and-repair: on instances HiGHS does not solve it was active on some and gained nothing; its primal integral was within noise of the default's.
- Recombination: on the same instances it was active on some and gained nothing; its primal integral was slightly worse than the default's.

### `fpr_lp` at dive time

- FPR with the paper's LP-based strategies, at the end of B&B's dive heuristics after RENS/RINS, inside their LP-iteration envelope. Worker $w$ runs arm $w \bmod 10$, each bound to a reference point: the analytic center (HiGHS's own root one when it is centred, else a centred IPM solve of its own), a zero-objective vertex or the dive's LP point.
- A call is sized from the envelope's headroom and charges its LP iterations and effort back to it, with $\sigma$ the option, $e$ = `mip_heuristic_effort`, $T$ and $T_h$ the total and heuristic LP iterations:

$$
B = \sigma \cdot \min\big\{\text{nnz}\,(e\,T + 10^4 - T_h),\ 80\, e\, (\text{nnz} \ll 10)\big\}.
$$

- It skips while more than one B&B worker searches, so under HiGHS's default `parallel=choose` it runs only during the search's single-worker ramp-up.
- Off by default. Alone, with RENS and RINS off, it found accepted incumbents on <!-- num:fprlp-alone-share -->20%<!-- /num --> of the <!-- num:fprlp-alone-instances -->49<!-- /num --> instances.

### Early FJ over presolve

- One FJ worker on the original model, on a thread of its own, while HiGHS presolves, and with `mip_heuristic_fj_personas`, FJ in the chain and at least 7 threads a second one on lane 6; the best point becomes the MIP start if it is feasible in the presolved space too.
- Off by default. With effort `1.0`, one worker and the lane table off, on a few instances with a slow presolve, its primal integral was well below the default run's; final bounds were unchanged.

### Long-lived threads beside branch and bound

- `mip_heuristic_long_lived_threads` threads, on top of `threads`, from the end of the chain to the end of the solve, dealt round-robin over the enabled FJ, LocalMIP, Scylla, ruin and recombination entries; none on a presolved model below `mip_heuristic_long_lived_min_nnz` nonzeros (1000), where B&B usually finishes before a thread repays its start.
- Each runs one worker that restarts from one pool spanning the solve, which also takes B&B's incumbents; HiGHS installs their points at its external-solution poll points. While they run, RENS/RINS sub-MIPs skip their chain.
- Over a solve: the slots start after the chain; at a restart they are joined, their points installed and the pool carried into the new presolved model, and they start again after its setup; at the end they are joined before postsolve. Only the solving thread installs points; a slot reads the presolved model in place, which nothing writes until a restart has joined the slots. The GPU race (below) pauses across restarts the same way.
- On by default in a CUDA build that finds a device, with two slots (one FJ, one LocalMIP) and the GPU race beside them: there the primal integral was below the default's, and solves were no slower.
- Off by default elsewhere: the two CPU slots alone were within noise of the default's primal integral.

### FJ personas

- Adapted from the CPU FJ portfolio in NVIDIA cuOpt's source code; it has no paper.
- FJ slot $s$ runs the portfolio's lane $s \bmod 16$: the lane's start persona (covering, exact-k, precedence, affine equality, structural completion, fixed-charge network, p-median, unit commitment) on its first worker, where the model supports it; given a starting point, lane 0 and the odd lanes keep that point instead.
- Every worker of the slot also takes the lane's weight policy (smoothing, SAPS, donation, objective floor) and move policy (tabu, sampling, kicks, restores, perturbation, pair lift, compound repair, tight-row exchange).

### FJ cardinality exchange

- On the portfolio's exchange lanes (slots 1, 7, 11 and 15 mod 16), a move that sets one binary of an exact-k row $\sum_{j \in R} x_j = k$ from 1 to 0 and another from 0 to 1, keeping the count; it is scored as FJ's weighted violation change over both columns' rows, less the objective term.

### FJ native equality rows

- Every CPU FJ worker gets a row with $L_i = U_i$ as one constraint with one weight $w_i$ on $\nu_i(x) = |a_i^\top x - U_i|$, instead of a $\ge$ and a $\le$ row with a weight each; ranged rows keep the two, and the GPU climber's model is unchanged.

### FJ LP persona

- With `fpr_lp` on and two or more workers, its last worker runs FJ from a random rounding of the dive's LP point instead of an LP-FPR arm, when the model has at most 8 million nonzeros and the worker's budget holds one FJ callback period.

### Scylla's cuOpt-style pump

- Adapted from the feasibility pump in NVIDIA cuOpt's source code.
- The projection takes the exact L1 distance to the rounding $\tilde x$, through an auxiliary column $d_j \ge |x_j - \tilde x_j|$ per non-binary integer column, and the cost $(1 - a)\,\delta/\lVert\delta\rVert_2 + a\,c/\lVert c\rVert_2$, $\delta$ the distance's cost vector; $a$ starts at $0.99$, is multiplied by $0.9$ before each projection and is reset on an improvement.
- PDLP's tolerance follows how integral $\bar x$ is; two cycle detectors run an FJ escape before a perturbation, and failed roundings earn FJ runs; FPR with repair rounds on every chain.
- Off by default: on a GPU build its primal integral was within noise of the default pump's, and neither pump produced an improving incumbent.

### Per-worker PDLP

- In a CPU PDLP build each Scylla chain gets its own PDLP instance, so every round is fresh, at one LP copy per worker; a GPU PDLP build keeps the shared one.

### Scylla's objective cut

- Every projection LP, the pump's FJ runs and its rounding carry the row $c^\top x \le z^* - \max\{10^{-3}|z^*|, 10^{-7}\}$ below the pool's best $z^*$, moved down as it improves; a chain whose LP is infeasible under the cut stops.

### GPU FJ race

- In a CUDA build's long-lived mode, one GPU worker running a cuOpt-style FJ races for the whole solve and offers into the long-lived pool; elsewhere the option warns and FJ runs on the CPU only.
- On by default with long-lived mode, in a CUDA build that finds a device; off elsewhere. A run with it on where no race can run warns, unless on is the default.

### Restart points

- What a rebuilt FJ or LocalMIP worker restarts from: `0` the default (FJ the pool's best, LocalMIP a perturbed pool draw), `1` the pool's best unperturbed, `2` Local-MIP v2's hybrid (each column the best's value or a random one, 50/50). The LocalMIP weight draw starts a rebuilt worker's weights at draws from {1, 2} half the time.
- LocalMIP's three arms showed no gap difference outside noise, presolve-only. At FJ's default patience of 0 a presolve FJ worker is rebuilt only when its search runs out of moves, when it has spent its own share of the budget while the dispatch runs on, or, on lanes 4, 8 and 12, when a find's lift from the equality-reduced model is rejected.

### Sub-MIP chain skip

- A RENS/RINS sub-MIP copies its parent's options and so runs the chain on the sub-problem; on, it runs none.

### Presolve-only

- The solve exits after the chain, before the root LP, keeping the chain's incumbent. A measurement mode, far cheaper than a full solve.

## References

1. **Salvagnin, Roberti, Fischetti (2025)** — *A fix-propagate-repair heuristic for mixed integer programming*. Mathematical Programming Computation, 17:111–139. DOI: [10.1007/s12532-024-00269-5](https://doi.org/10.1007/s12532-024-00269-5) — FPR and `fpr_lp`.
2. **Lin, Zou, Cai (2024)** — *An Efficient Local Search Solver for Mixed Integer Programming*. Proc. CP 2024, LIPIcs vol. 307, Article 19, pp. 19:1–19:19. DOI: [10.4230/LIPIcs.CP.2024.19](https://doi.org/10.4230/LIPIcs.CP.2024.19) — LocalMIP.
3. **Mexi, Besançon, Bolusani, Chmiela, Hoen, Gleixner (2023)** — *Scylla: a matrix-free fix-propagate-and-project heuristic for mixed-integer optimization*. Operations Research Proceedings 2023 (Springer, 2025), 65–72. DOI: [10.1007/978-3-031-58405-3_9](https://doi.org/10.1007/978-3-031-58405-3_9) — Scylla.
4. **Luteberget, Sartor (2023)** — *Feasibility Jump: an LP-free Lagrangian MIP heuristic*. Mathematical Programming Computation, 15:365–388. DOI: [10.1007/s12532-023-00234-8](https://doi.org/10.1007/s12532-023-00234-8) — FeasibilityJump.

Their PDFs, under CC BY 4.0 (Scylla's is the arXiv preprint), are in
[`docs/`](https://github.com/spoorendonk/mip-heuristics/tree/main/docs), which maps each paper to the source files that
implement it. The ideas behind ruin-and-repair and recombination:

5. **Shaw (1998)** — *Using constraint programming and local search methods to solve vehicle routing problems*. Proc. CP 1998, LNCS vol. 1520, 417–431. DOI: [10.1007/3-540-49481-2_30](https://doi.org/10.1007/3-540-49481-2_30) — large-neighborhood search.
6. **Schrimpf, Schneider, Stamm-Wilbrandt, Dueck (2000)** — *Record breaking optimization results using the ruin and recreate principle*. Journal of Computational Physics, 159(2):139–171. DOI: [10.1006/jcph.1999.6413](https://doi.org/10.1006/jcph.1999.6413) — ruin and recreate.
7. **Rothberg (2007)** — *An evolutionary algorithm for polishing mixed integer programming solutions*. INFORMS Journal on Computing, 19(4):534–541. DOI: [10.1287/ijoc.1060.0189](https://doi.org/10.1287/ijoc.1060.0189) — recombination.

## Related Projects

- [**HiGHS**](https://github.com/ERGO-Code/HiGHS) — the solver these heuristics are compiled into, via a patched build of v1.16.1
- [**cuOpt**](https://github.com/NVIDIA/cuopt) — NVIDIA's GPU solver, with variants of LocalMIP and of the Scylla pump (arXiv:2510.20499); ruin-and-repair, recombination, the FJ personas and the cuOpt-style pump are adapted from its source code, not from a paper
