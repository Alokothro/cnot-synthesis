# Learned Heuristic Search for CNOT-Count Minimization

**DeepXube domains for linear reversible circuits and CNOT + R<sub>z</sub> phase polynomials, checked against exact optima.**
CSCE 580 (Artificial Intelligence), graduate project.

## Abstract

Two-qubit gates are the most error-prone operations on current quantum hardware, so compilers try to use few CNOT gates. We pose
two synthesis problems as shortest-path problems in DeepXube: linear reversible circuits over GF(2), and CNOT + R<sub>z</sub> circuits
for phase polynomials such as the diagonal Coulomb operator. A residual network trained by reinforcement learning estimates the
remaining cost as an admissible lower bound plus a learned correction, and batch-weighted A\* searches with it. On 70 uniformly
random targets on 5 to 8 qubits the learned search solves all 70; uniform cost search (UCS), on the same CPU with 100,000
expansions per target, solves 1. Combined with exact search, the same tools give the exact CNOT count of the all-pairs ZZ block on a
line for 3 to 7 qubits when the final qubit order is free, a 31-CNOT circuit on 7 qubits that the learned search found and that breaks
the pattern of the smaller cases, and a construction with $(n-1)^2+1$ CNOTs that we prove correct for every $n\ge4$.

## Key results

| Result | Value | Evidence |
|---|---|---|
| Learned search and UCS on the same 70 targets, same CPU ([4.1](#41-learned-heuristic-against-uniform-cost-search)) | 70 of 70 solved against 1 of 70; 541–7,241 generated nodes per target against at least 1.95 million at 5 qubits and 3.0–5.6 million at 6–8 (UCS stopped at its limit) | measured |
| All 500 stage-1 test targets, 5–8 qubits ([4.2](#42-full-test-sets-and-solution-quality)) | 500 solved; every 5-qubit circuit optimal; 98 of 100 six-qubit circuits certified optimal | exact distances |
| CNOTs against the better of Gauss–Jordan and PMH, 6–8 qubits ([4.2](#42-full-test-sets-and-solution-quality)) | 31–38% fewer on average, never more | measured |
| All pairs ZZ on a line, any final qubit order, $n=3,\dots,7$ ([6](#6-the-cnot-count-of-the-all-pairs-zz-block-on-a-line)) | 5, 9, 15, 23, 31 CNOTs | proven optimal, two independent solvers |
| Same block, every qubit back on its own wire, $n=3,\dots,6$ ([6](#6-the-cnot-count-of-the-all-pairs-zz-block-on-a-line)) | 6, 10, 16, 24 CNOTs | proven optimal |
| All pairs ZZ, any final order, every $n\ge4$ ([7](#7-a-construction-for-every-n)) | $(n-1)^2+1$ CNOTs | proved (upper bound) |
| Random interaction graphs on 3–10 qubits, 100 per size, against the best of five compilers ([4.4](#44-random-interaction-graphs-against-compilers)) | 2–34% fewer CNOTs at 3–8 qubits, never more on 600 graphs; 25% at 9 (longer on 2); 11% at 10 (longer on 21 of 99) | measured |
| Circuits checked as quantum operations ([5](#5-phase-synthesis-and-the-diagonal-coulomb-block)) | more than 2,000 full unitaries, error at most $2.2\cdot10^{-14}$ | verified |

Three words describe evidence below. *Proven optimal*: exact search exhausted every cheaper circuit; a search that stopped early is never
counted. *Verified*: a circuit or claim checked by independent code. *Measured*: an experimental result with the stated setup. Claims about
optimality are relative to what was searched: CNOTs on the stated connectivity (with R<sub>z</sub> rotations in stage 2), no extra qubits, unit cost
per CNOT, and the stated final-order rule. [Section 8](#8-limitations) lists what is not established.

Contents: [Quickstart](#quickstart) · [Graduate project requirements](#graduate-project-requirements) ·
[1 Problem formulation](#1-problem-formulation) · [2 Method](#2-method) · [3 Experimental design](#3-experimental-design) ·
[4 Results](#4-experimental-results) · [5 Phase synthesis and the diagonal Coulomb block](#5-phase-synthesis-and-the-diagonal-coulomb-block) ·
[6 CNOT count of the all-pairs ZZ block](#6-the-cnot-count-of-the-all-pairs-zz-block-on-a-line) · [7 A construction for every n](#7-a-construction-for-every-n) ·
[8 Limitations](#8-limitations) · [9 Reproducibility](#9-reproducibility) · [10 Repository structure](#10-repository-structure) ·
[11 References](#11-references)

## Quickstart

Python 3.10 or newer and DeepXube at commit `150e404` (its `main` branch on 2026-12-03, the version tested here). No other
packages are needed; DeepXube installs NumPy, PyTorch and Matplotlib. Clone or download this repository and run all commands
from its folder.

```bash
pip install "git+https://github.com/forestagostinelli/deepxube@150e404"
python domains/cnot_synth.py selftest
```

`selftest` takes about 25 seconds and ends with "all self tests passed". This repository contains everything needed to run the project,
including six trained heuristics (`models/<name>/heur.pt`):

| Network | Problem | Used in |
|---|---|---|
| `cnot5`, `cnot6`, `cnot7`, `cnot8` | stage 1, all-to-all, 5–8 qubits | Quickstart, Sections 4.1–4.2, 9 |
| `phase6_line_perm` | stage 2, line, 6 qubits | Section 4.4 (6 qubits) |
| `phase8_line_perm_xl` | stage 2, line, 8 qubits | Section 6 (the 43-CNOT circuit), Section 9 |

The other 19 trained networks (for the extended results), all raw results, training logs and research scripts are not in this
repository; they are available on request.
Commits: training, the full test sets and the stage-2 experiments used DeepXube `20eafb1`; Section 4.1 and every command in this
README were re-run with `150e404` in a new environment.

Solve 20 six-qubit targets with the trained heuristic, compare with classical synthesis, and draw a solution:

```bash
deepxube solve --domain cnot.6n --fn heurv,cnot_resnet.512H_4B_bn,models/cnot6/heur.pt \
    --pathfind graph.1B_1.0W --file data/ucs_subsets/cnot6_uniform_first20.pkl \
    --results results/qs_learned --redo
python domains/cnot_synth.py compare --file data/ucs_subsets/cnot6_uniform_first20.pkl \
    --results results/qs_learned
deepxube viz --domain cnot.6n --file results/qs_learned/results.pkl --idx 0 --soln --o qs.gif
```

The same targets with uniform cost search (about 10 minutes on a laptop CPU):

```bash
deepxube solve --domain cnot.6n --fn heurv --pathfind graph.1B_1.0W --max_itrs 100000 \
    --file data/ucs_subsets/cnot6_uniform_first20.pkl --results results/qs_ucs --redo
python domains/cnot_synth.py compare --file data/ucs_subsets/cnot6_uniform_first20.pkl \
    --results results/qs_learned results/qs_ucs
```

Expected: all 20 targets solved with 10.80 CNOTs on average, against none for UCS. To train a network from scratch instead, see
[Section 9](#9-reproducibility) (about 40 minutes for six qubits). `NO_MPS=1` forces the CPU on a Mac.

## Graduate project requirements

| Requirement | Points | Where |
|---|---|---|
| Visualization: `StateGoalVizable`, `StringToAct` | 10 | Both domains in [`domains/cnot_synth.py`](domains/cnot_synth.py); `deepxube viz` (Quickstart) shows the current matrix, the target and the remaining transform |
| Test problem instances | 10 | `data/`: uniform targets and interaction graphs, with exact distances and the reasons random walks are not enough ([Section 3](#3-experimental-design)) |
| Train the heuristic function | 15 | [Section 2.4](#24-training) and the commands in [Section 9](#9-reproducibility) |
| Solve with the trained heuristic | 15 | Quickstart; [Section 2.5](#25-search); results in [Section 4](#4-experimental-results) |
| Trained heuristic as a `.pt` file | – | In this repository: `models/cnot5/heur.pt` … `models/cnot8/heur.pt`, `models/phase6_line_perm/heur.pt`, `models/phase8_line_perm_xl/heur.pt`; the Quickstart runs them without training |
| Results against uniform cost search | 100 | [Section 4.1](#41-learned-heuristic-against-uniform-cost-search): the same 70 targets on the same CPU, with search limits, effort and quality |

Sections 1–4 are the course project; Sections 5–7 describe research that builds on it. Sections 8–11 cover limitations, reproducibility and sources.

## 1. Problem formulation

**Stage 1: linear reversible circuits.** A circuit of CNOT gates on $n$ qubits maps $|x\rangle$ to $|Ax\rangle$, where $x\in\mathrm{GF}(2)^n$
and $A\in\mathrm{GL}(n,2)$. Row $i$ of $A$ is the parity (XOR of input bits) that qubit $i$ carries. A CNOT with control $c$ and target $t$ adds row
$c$ to row $t$ over GF(2):

$$A\;\mapsto\;E_{tc}\,A,\qquad A_t\leftarrow A_t\oplus A_c.$$

Given a target $G\in\mathrm{GL}(n,2)$, find a shortest sequence of allowed CNOTs from $A=I$ to $A=G$. The allowed pairs depend on the
connectivity: all ordered pairs ($n(n-1)$ actions), neighbours on a line ($2(n-1)$), or a ring. Every CNOT costs 1. With option `perm`, any row
permutation of $G$ is a goal, since renaming the qubits afterwards is free. For example, CNOT(0→1) and CNOT(1→2) put
$x_0$, $x_0\oplus x_1$ and $x_0\oplus x_1\oplus x_2$ on the wires, i.e. the rows 100, 110 and 111 of $A$:

```
q0 ──●─────────   row 0 = 100   x0
q1 ──⊕──●──────   row 1 = 110   x0 ⊕ x1
q2 ─────⊕──────   row 2 = 111   x0 ⊕ x1 ⊕ x2
```

**Stage 2: CNOT + R<sub>z</sub> circuits.** The second domain synthesizes a diagonal block $\exp(-i\sum_k\theta_kZ^{p_k})$ for parities $p_k$
(sets of qubits; $Z^{p}$ is the product of $Z$ on the qubits in $p$). With $R_z(\varphi)=\exp(-i\varphi Z/2)$, a term
$\exp(-i\theta_kZ^{p_k})$ is $R_z(2\theta_k)$ on any wire that currently carries the parity $p_k$. A CNOT pair around the rotation exposes a
two-qubit parity, for example $x_0\oplus x_1$ on wire 1:

```
q0 ──●──────────────●──        exp(-i θ Z0 Z1) = CNOT(0→1) · Rz(2θ) on q1 · CNOT(0→1)
     │              │
q1 ──⊕──[Rz(2θ)]────⊕──        the rotation sits where the wire holds the parity x0 ⊕ x1
```

A state is $(A,R)$: the linear map so far and the set $R$ of parities whose rotation is still pending. An action applies a CNOT; if the parity
now on the target wire is in $R$, its rotation is placed there at no cost and the term leaves $R$. The goal is $R=\varnothing$ and
$A=F$ for a required final map $F$ (the identity for one Trotter step; `perm` allows any final qubit order). Weight-1 parities need no CNOT and the
empty parity is a global phase, so both are dropped, and only the *set* of parities matters: the CNOT sequence does not depend on the angles.

**Why the search is hard.** The state space has $|\mathrm{GL}(n,2)|=\prod_{i<n}(2^n-2^i)$ elements, about $10^7$ at $n=5$, $2\cdot10^{10}$ at 6,
$1.6\cdot10^{14}$ at 7 and $5.3\cdot10^{18}$ at 8 qubits, and stage 2 multiplies it by the subsets of pending terms. Exhaustive search works at 5 qubits
(3 seconds). At 6 qubits it does not: there are 30 actions per state, and most uniform targets need 10–12 CNOTs (90 of our 100 test targets), far too many to
enumerate blindly.

## 2. Method

![From problem instance to verified circuit](figures/pipeline.svg)

### 2.1 Domains

`domains/cnot_synth.py` registers two DeepXube domains, `cnot` (`CNOTSynth`) and `cnotphase` (`CNOTPhaseSynth`). Rows are bitmasks, transitions
and goal tests are vectorized over batches, and the goal stores the inverse matrix, so the network input costs one GF(2) product per
state. Domain strings use DeepXube's argument syntax: `cnot.6n` (all-to-all), `cnot.6n_line`, `cnot.6n_perm`, `cnotphase.6n_line_perm`.

### 2.2 Admissible lower bounds

Write $X=A\,G^{-1}$ (stage 2: $X=A\,F^{-1}$). A CNOT changes exactly one row of $X$ and one column of $X^{-1}$, so the following bound is admissible,
where *correct* means equal to the identity, or of weight 1 with `perm`:

$$\mathrm{LB}=\max\bigl(\#\{\text{rows of }X\text{ not yet correct}\},\;\#\{\text{columns of }X^{-1}\text{ not yet correct}\}\bigr).$$

In stage 2 a CNOT changes one wire and can apply at most one pending term, so LB is also at least $|R|+\delta$, where $\delta=1$ if $R\neq\varnothing$ and no
pending term is a row of $F$, and 0 otherwise. The exact solvers use a stronger potential $\Phi$: the number of pending terms, plus the
number of wires not yet in their final place, plus 1 if every wire is in place but terms are pending. It drops by at most 1 per CNOT (no pending term here is a row of $F$) and is 0 at the goal. Both
bounds were verified against the exact cost-to-go of 1.5 million states, and the exact solvers agree with plain BFS and A\*.

### 2.3 Heuristic network

`cnot_resnet` is a residual MLP over the bits of $X$ and $X^{-1}$ and the value LB; in stage 2 it also sees, for every parity $c$ of the current wires,
whether the parity $c\cdot A$ is pending ($2^n$ bits):

$$h(s)=\mathrm{LB}(s)+\mathrm{softplus}\bigl(f_\theta(X,X^{-1},\mathrm{LB},R)\bigr).$$

It has an input layer, four residual blocks of 512 units with batch normalization, and one output (2.1–2.7 million parameters). LB keeps the network from predicting less than
a valid bound, so it learns only what is missing on top of it. With `perm` the cost-to-go is invariant to permuting the columns of $X$,
and the columns are sorted first. LB is admissible; $h$ is not (Section 4.2), so $h$ guides search and certifies nothing.

### 2.4 Training

DeepXube [20] generalizes DeepCubeA [18] and also supports Q\* search [19]. Its `path_rl` updater generates instances by random walks (in stage 2 with the `mix` option, half of them are structured sets of pair terms that must return to the identity),
solves them with batch-weighted A\* using the current network, and updates the network toward limited-horizon Bellman targets. Step balancing doubles the
walk length each time half of the instances are solved, up to a configured maximum (the number before `sm` in the training settings). Training never reads a test file, a known optimum, or a
compiler result.

### 2.5 Search

`graph.<B>B_<W>W` is batch-weighted A\* that expands the $B$ open nodes with the smallest $W\cdot g+h$ ($g$ = cost so far). `graph.1B_1.0W` is A\* with one node
per iteration, and $W<1$ is greedier: it finds solutions more often, but longer ones. UCS is the same search with $h\equiv0$.

### 2.6 Verification

Solutions were replayed by code that shares nothing with the domain (8,862 solutions from 207 result folders, no errors). Circuits are checked as
quantum operations with `unitary_check` (Section 5). Optimality claims come only from exact methods: breadth-first search and
meet-in-the-middle in stage 1 (commands `bfs` and `exact`), `compare_phase --layered` and `zz_exact` in stage 2, and an independent C++ solver used in the audit (Section 6).

## 3. Experimental design

**Targets.** Stage 1 is tested on targets drawn uniformly from $\mathrm{GL}(n,2)$. Random walks are poor tests: their CNOTs often cancel, so the
result of $k$ random CNOTs is usually much closer to the identity than distance $k$. At 5 qubits the exact distances of all 9,999,360 matrices are known: walks of
0–20 CNOTs average 5.42 CNOTs while uniform targets average 8.10, and 68% of all matrices lie at distance 8 or 9 (1.4% within 5). At
6 qubits, meet-in-the-middle search gives the exact distance of 99 of the 100 uniform targets (mean 10.80).

**Test files** (all `.pkl` files in `data/` regenerate identically from the commands in [Section 9](#9-reproducibility)):

| Family | Files | Content |
|---|---|---|
| Stage 1, uniform | `cnot{5,6,7,8}_uniform.pkl` | 200, 100, 100, 100 targets |
| Stage 1, random walks | `cnot{5,6}_walk0-20.pkl` | 200, 100 (comparison only) |
| Stage 1, UCS targets | `ucs_subsets/cnot{5,6,7,8}_uniform_first*.pkl` | the first 30, 20, 10, 10 of the uniform targets |
| Stage 2, all pairs | `phase/zz_all_n{3,…,10}.pkl` | one complete interaction graph per size (the diagonal Coulomb block) |
| Stage 2, random graphs | `phase/zz_random_n{3,…,10}.pkl`, and `_relabeled` | 100 graphs per size; only 8 and 53 distinct graphs among them at 3 and 4 qubits |
| Stage 2, others | `phase/jw_n{6,8}.pkl`, `phase/walk_n6.pkl` | Jordan–Wigner strings; random-walk instances |

**Independence of training and test.** No test file, known optimum or compiler result is used in training. Stage-1 tests are uniform targets while training uses walks.
In stage 2 the structured training sets come from the same family as the interaction-graph tests, and where the curriculum reaches enough pairs
(up to 8 qubits, and with the `dense` option at 9 and 10) they contain the complete graph; at 3–6 qubits few graphs exist, so most test graphs have
probably been seen. Those tests measure whether the search solves the family, not whether it generalizes beyond it.

**Baselines.** Gauss–Jordan elimination, Patel–Markov–Hayes (PMH) [3] with every section size, and Steiner–Gauss [13] on a line (stage 1); Gray-synth [2] and per-term CNOT ladders
(stage 2, all-to-all); per-qubit CNOT fans, a cut swap network and the published Parity Twine counts [1] (line); Qiskit (with and without swap strategies [11] and Rustiq [12]),
TKET (including architecture-aware phase-polynomial synthesis [14]) and 2QAN [10] ([Section 4.4](#44-random-interaction-graphs-against-compilers)).

**Limits and hardware.** UCS expands at most 100,000 nodes per target (without a cap it runs out of memory on 8 GB). Stage-2 searches get 60 s per graph unless stated. All runs used one Apple M2
MacBook Air (8 GB RAM; Python 3.10). "GPU" means its MPS GPU; the matched comparison in Section 4.1 used the CPU. A node is *expanded* when it is taken from the queue and *generated* when it is a child of an
expanded node; times are wall-clock of the solve step, do not include training, and a smaller number of generated nodes is not a speed-up, because evaluating the network costs more per node
than the zero heuristic of UCS.

## 4. Experimental results

### 4.1 Learned heuristic against uniform cost search

The same 70 targets (the first 30, 20, 10 and 10 uniform targets on 5–8 qubits), the same CPU (`NO_MPS=1`, one process after the other), the same search
(`graph.1B_1.0W`, DeepXube `150e404`). Only the heuristic differs: the trained network, or zero. All numbers are means over all targets of a row.

| Qubits | Targets | UCS solved | UCS expanded / generated nodes | UCS time | Learned solved | Learned expanded / generated nodes | Learned time, CPU | Learned time, Mac GPU | Learned mean CNOTs |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 30 | 1 | 97,543 / 1.95 M | 22 s | **30** | 27 / 541 | 0.04 s | 0.12 s | 8.00 |
| 6 | 20 | 0 | 100,000 / 3.00 M | 33 s | **20** | 62 / 1,862 | 0.11 s | 0.24 s | 10.80 |
| 7 | 10 | 0 | 100,000 / 4.20 M | 51 s | **10** | 85 / 3,562 | 0.18 s | 0.31 s | 14.20 |
| 8 | 10 | 0 | 100,000 / 5.60 M | 69 s | **10** | 129 / 7,241 | 0.30 s | 0.56 s | 17.60 |

![Generated nodes per target](figures/search_effort.svg)

*Filled: learned search. Hollow: UCS when stopped after 100,000 expansions, a lower bound on the cost of a solution.*

- **Solved.** The learned search solves all 70 targets. UCS solves 1, the only 5-CNOT target, with the same 5 CNOTs as the learned search.
- **Search effort.** The learned search generates 541, 1,862, 3,562 and 7,241 nodes per target (27, 62, 85 and 129 expansions); UCS generates
  1.95 million at 5 qubits and 3.0–5.6 million at 6–8 qubits, where it finds no solution. The reductions, a factor of 773–3,604, are lower bounds: UCS had not finished.
- **Time.** The learned search takes 0.04–0.30 s per target on the CPU (network evaluation included). UCS runs for 22–69 s before its budget ends, and on an otherwise idle laptop the same runs took 19, 30, 44, 67 s
  (2026-11-11, identical node counts), so the factor is at least 221–436, again a lower bound. A time ratio is not a node ratio: each network evaluation costs more than a zero heuristic.
- **Scope.** Training (16 to 84 minutes per size, Section 4.5) is not included. The Mac's GPU gives the same solutions; the CPU is faster here because one node per iteration makes small batches.
  At 5 qubits UCS solves 1 of 30 targets; at 6 qubits and more none of them.

**Ablation: what the learned correction adds.** The same search with $h=\mathrm{LB}$ alone (the trained network with its output layer
set to a constant, so that it adds nothing to the bound), on the same five-qubit targets, CPU and budget:

| Heuristic | Qubits (targets) | Solved | Expanded nodes | Generated nodes | Time per target | Mean CNOTs (solved) |
|---|---|---|---|---|---|---|
| $h=0$ (UCS) | 5 (30) | 1 | 97,543 | 1,950,869 | 21.7 s | 5 (one target) |
| $h=\mathrm{LB}$ | 5 (30) | 28 | 15,518 | 310,352 | 23.0 s | 7.86 |
| learned, $h=\mathrm{LB}+\mathrm{softplus}(f)$ | 5 (30) | 30 | 27 | 541 | 0.044 s | 8.00 |

With the bound alone, A\* solves 28 of the 30 targets and all 28 of its circuits are optimal, as are all 30 of the learned search's (exact distances), but it needs at least 573 times as many expansions and generated nodes and 529 times as much time per target (means over all 30 targets, the unsolved ones counted at the budget; mean CNOTs are over solved targets). So the speed comes from the learned correction, not from the bound. The ablation has not been run at 6–8 qubits (before the submission deadline only the five-qubit part fit).

### 4.2 Full test sets and solution quality

| Test set | Solved | Mean CNOTs | Optimum | Gauss–Jordan | PMH (best section) | Generated nodes | Time |
|---|---|---|---|---|---|---|---|
| 5 qubits, 200 uniform | 200/200 | 8.10 | 8.10; **200 of 200 optimal** | 12.21 | 10.85 | 712 | 0.12&nbsp;s |
| 6 qubits, 100 uniform | 100/100 | 10.84 | 10.80 (99 exact); **98 of 100 certified optimal** | 17.86 | 15.72 | 1,688 | 0.18&nbsp;s |
| 7 qubits, 100 uniform | 100/100 | 13.97 | unknown | 24.08 | 21.37 | 3,209 | 0.26&nbsp;s |
| 8 qubits, 100 uniform | 100/100 | 17.37 | unknown | 32.22 | 27.90 | 7,609 | 0.47&nbsp;s |

Times are on the Mac GPU (Section 4.1 gives CPU times of the matched comparison). The circuits use 31%–38% fewer CNOTs than the better of the two
classical algorithms at 6–8 qubits (fewer on 99, 100 and 100 of the targets, equal on 1 at six, and never more); 5 qubits: 25% fewer,
fewer on 181 of 200, equal on 19. Of the 100 six-qubit circuits, 97 equal the exact distance, 1 equals a proven lower bound and 2 are one CNOT above an exact distance. Two more 6-qubit training
runs with other seeds solve all 100 targets (10.82 and 10.83 CNOTs). Longer training (60,000 and 75,000 iterations) with 100 nodes per iteration lowers the averages at 7 and 8 qubits to 13.84 and 17.04. As a
spot check of the classical side, we added a randomized greedy cost-minimization search in the style of [15] (best of 16 runs) on the first 40 targets per size: the classical average at 8 qubits falls only from 27.45 to 26.55 CNOTs (DeepXube: 17.48, 34% fewer, never longer).

The heuristic is not admissible. On 20,000 uniform 5-qubit targets, where the exact distance of every matrix is known, LB never exceeds it, but $h$ does on 49% (by more than half a CNOT on
9%, at most 1.5; on average 0.02 below). Every optimality claim above comes from a separate exact method: breadth-first search at 5 qubits and meet-in-the-middle at 6.

### 4.3 Free final order and line connectivity (5 qubits, 200 uniform targets)

| Problem | Optimum | DeepXube | Optimal on | Classical |
|---|---|---|---|---|
| any final qubit order, `cnot.5n_perm` | 5.46 (BFS) | **5.46** | 200 of 200 | – |
| line connectivity, `cnot.5n_line` | 15.41 (BFS) | **15.41** | 200 of 200 | 19.71 (Steiner–Gauss) |

On the line the admissible bound is weak (4.97 on average), and the learned heuristic still reaches the optimum on every target.

### 4.4 Random interaction graphs against compilers

Each instance is the set of ZZ terms of a random graph $G(n,0.5)$ on a line of $n$ qubits. "Same problem" keeps qubit $i$ on wire $i$ at the start, and the final order is free for
everyone; "Free initial order" also lets DeepXube relabel the qubits with a simple layout heuristic and lets each compiler choose its own layout, use ours as a start, or keep ours. The
compiler column is the best per graph of five compilers kept to the initial order (Qiskit level 3, Qiskit swap strategy, Rustiq, TKET `GreedyPauliSimp`, 2QAN), or with a free order of those with their
own layout and of compilers started from our layout. DeepXube's count is the best of its runs; at 9 and 10 qubits it includes re-searches of circuit endings. All 1,998 circuits behind
this table were replayed and checked as unitaries. Per-compiler numbers, settings and the same-layout control are in [`docs/SUPPLEMENT.md`](docs/SUPPLEMENT.md).

| $n$ (100 graphs) | Same problem: DeepXube | Proven optimal on | Best compiler | Fewer (longer) | Free initial order: DeepXube | Best compiler | Fewer (longer) |
|---|---|---|---|---|---|---|---|
| 3 | **3.50** | 100 | 3.56 | 1.7% (0) | **2.72** | 2.78 | 2.2% (0) |
| 4 | **6.72** | 100 | 7.53 | 10.8% (0) | **5.22** | 5.63 | 7.3% (0) |
| 5 | **12.16** | 100 | 15.31 | 20.6% (0) | **9.69** | 11.05 | 12.3% (0) |
| 6 | **18.30** | 99 | 24.32 | 24.8% (0) | **13.62** | 16.27 | 16.3% (0) |
| 7 | **25.66** | 21 proven (of 54 tried) | 36.84 | 30.3% (0) | **19.97** | 26.15 | 23.6% (0) |
| 8 | **33.97** | – | 51.86 | 34.5% (0) | **27.15** | 38.39 | 29.3% (0) |
| 9 | **51.78** | – | 69.24 | 25.2% (2) | **42.73** | 53.12 | 19.6% (6) |
| 10 | **81.16** (99 solved) | – | 91.45 | 11.3% (21) | **67.75** | 72.06 | 6.0% (29) |
| 10, plus re-searching 2QAN's circuits | **76.41** | – | 91.56 | 16.5% (0) | **66.24** | 72.06 | 8.1% (23) |

"Proven optimal on" counts graphs on which exact search (Section 6) showed that no shorter circuit exists ("–" = not known); "fewer" is the reduction in mean CNOTs against the best compiler, "longer" the number of graphs on which DeepXube's circuit is longer.
At 7 qubits the independent solver, with a limit of 45 million states per graph, was tried on the 54 graphs with the shortest DeepXube circuits (17–26 CNOTs; the longer ones are harder): it proves 21 of them optimal; on 1 it finds a circuit that is one CNOT shorter, and reaches the limit undecided on 32. At 3–8 qubits DeepXube is never longer than any compiler on any of the 600 graphs. At 10 qubits the heuristic is the limit: with the default search it solves 24 of the 100 graphs, and 46 with the
longest-trained network; taking the best of several settings and re-searching circuit endings gives 99 (same problem) and 100 (free order). Re-searching 2QAN's circuits as well
makes DeepXube never longer on the same problem; with a free initial order it is still longer on 23 of the 100 graphs. Against Qiskit alone (level 3 and swap strategy) DeepXube uses 12%–47% fewer CNOTs with the same order (longer on 4 ten-qubit graphs), and with a free order 4%–46% fewer
(longer on 2). Compilers are general tools that take seconds per graph; our networks were trained for this problem (Section 4.5), and DeepXube's counts are the best of several runs of up to 60 s per graph.

### 4.5 Training performance

| Model | Problem | Iterations | Training time (wall clock, one M2 laptop) | Result |
|---|---|---|---|---|
| `cnot5`, `cnot6`, `cnot7`, `cnot8` | stage 1 | 6,000 / 15,000 / 20,000 / 25,000 | 16 / 47 / 50 / 84 min | all 500 test targets solved |
| `cnot7_long`, `cnot8_long` | stage 1, continued | 60,000 / 75,000 | 2.6 / 4.9 h in total | 13.93 / 17.26 CNOTs, from 13.97 / 17.37 |
| `phase3_line_perm` … `phase5_line_perm` | stage 2, line | 4,000 / 6,000 / 10,000 | 4.5 / 7 / 14 min | optimal on all random graphs |
| `phase6_line_perm`, `phase7_line_perm` | stage 2, line | 20,000 / 20,000 | 31 / 36 min | 100 of 100 graphs each |
| `phase8_line_perm_xl` | stage 2, line | 150,000 | 8.1 h | 100 of 100 graphs; 43 CNOTs on the complete graph |
| `phase9_line_perm_dense_xl` | stage 2, line, dense | 235,000 | 9.1 h | 91 of 100 graphs with the default search |
| `phase10_line_perm_dense_xxl` | stage 2, line, dense | 432,700 | 19.8 h | 46 of 100 graphs with the default search |

Training runs on the Mac GPU with 6 worker processes. Longer training helps the random graphs and can hurt the complete graph: the 135,000-iteration 9-qubit model gives 56 CNOTs on it
and the 235,000-iteration model 60, and the longest 10-qubit model solves more graphs but loses the complete graph. The supplement describes the other models.

## 5. Phase synthesis and the diagonal Coulomb block

The stage-2 domain is a step toward compiling simulation circuits, not a simulation. The block it treats here is the two-body part of the
**diagonal Coulomb operator**, $\exp(-it\sum_{i<j}V_{ij}n_in_j)$, one block of a low-rank (double-factorized) Trotter step and the same circuit as one
cost layer of QAOA on a complete graph. With $n_i=(1-Z_i)/2$,

$$n_in_j=\tfrac14\,(1-Z_i-Z_j+Z_iZ_j),$$

so the pair terms have angles $\theta_{ij}=tV_{ij}/4$, the single-qubit $Z$ terms (angles $-t\sum_jV_{ij}/4$) are rotations on wires that hold those qubits,
and the constant is a global phase. We optimize the CNOT count of this block. We do not compute energies, optimize a full Trotter step, or treat the orbital rotations between
diagonal blocks.

**Circuits as quantum operations.** Showing that every parity appears is not the same as showing that the circuit is the right operation. `unitary_check` builds the full
$2^n\times2^n$ unitary gate by gate, with $R_z(2\theta)$ on the wire that holds the parity, for random angles (also zero, negative and one-qubit angles), and compares it with
$\exp(-i\sum_k\theta_kZ^{p_k})$ up to a global phase and the qubit permutation. It also checks that every CNOT is allowed by the
coupling graph and that the final map is the requested one (or a permitted permutation), and it exits with status 1 if any check
fails. A wrong factor of 2 in an angle, a missing term or a wrong final order shows up as an error of order 1.

| Circuits | Checked | Largest error |
|---|---|---|
| best circuits for 3–11 qubits, and the circuits printed in this file and in the supplement | 16 | $2.2\cdot10^{-14}$ |
| the construction (4–9 qubits) and Parity Twine (3–9 qubits) | 13 | $2\cdot10^{-14}$ |
| every circuit behind Section 4.4 (3–10 qubits) | 1,998 | $1.5\cdot10^{-14}$ |
| best circuits for 3–8 qubits against the matrix exponential in Qiskit, with zero, negative and one-qubit angles and in the $n_in_j$ form | 18 | equal (Qiskit's equivalence test) |

## 6. The CNOT count of the all-pairs ZZ block on a line

### Research question

How many CNOTs does $\exp(-i\sum_{i<j}\theta_{ij}Z_iZ_j)$ need on a line of $n$ qubits, in the CNOT + R<sub>z</sub> model without extra qubits? The published
answers are constructions: swap networks with $3n(n-1)/2$ CNOTs [5, 6], an encoded-phase circuit with $(n-1)^2$ CNOTs that leaves the register parity-encoded [4], CZ layers in linear
depth [8], and the Parity Twine clean generator with $n^2-1$ CNOTs and depth $4n-4$ [1]. Every pair term needs its parity on some wire, and on a line only neighbours interact.

### Three end states

The count depends on where the qubits end. A final permutation is tracked classically and is free only for steps that do not depend on which wire holds which qubit.

| End state | Who uses it | Free afterwards? | Optimum on a line, $n=2,3,4,5,6$ |
|---|---|---|---|
| Any order | our main results, the compilers of Section 4.4; Parity Twine's *definition* of a clean generator ([1], Def. A.10) allows it | single-qubit steps (QAOA mixer, measurement) | 2, **5, 9, 15, 23** (31 at $n=7$) |
| Own wires | a step that must leave the register unchanged | always | 2, **6, 10, 16, 24** |
| Reversed | Parity Twine's circuit $\mathcal G_2$ ([1], Cor. C.3) and full swap networks | always on a line | 3, **8, 15, 24**; at least 27 at $n=6$ |

- **Against Parity Twine.** Its circuit ends reversed and uses $n^2-1$ CNOTs; that end state is optimal for it: an exact search gives 3, 8, 15 and 24 for $n=2,\dots,5$,
  and reversing the wires with *no terms at all* already costs $n^2-1$ at those sizes, so its terms come for free. Our circuits use fewer CNOTs because they do not reverse the
  qubits; for the reversed end state they are not better.
- **For molecules,** orbital rotations that follow act on neighbouring Jordan–Wigner modes. These stay neighbours after the identity or a reversal but not after an arbitrary permutation,
  and the routing that would be needed is not counted here. "Own wires" is the fair column: 6, 10, 16 and 24 against 8, 15, 24 and 35 (25–33% fewer), and at 7–10 qubits verified circuits with 34, 46, 60
  and 80 CNOTs against 48, 63, 80 and 99.
- **For QAOA** on a complete graph any final order is free, because the mixer acts on single qubits.

### What exact search and the learned search found

For any final order the optimum is 5, 9, 15 and 23 at $n=3,\dots,6$, which equals $n^2-3n+5$. Exact search with the bound $\Phi$ of Section 2.2 proves these values, by exhausting all cheaper circuits. At 7 qubits DeepXube's network
found a 31-CNOT circuit in 5 seconds, two below the formula's 33; an exhaustive search of every circuit with at most 30 CNOTs then proved that 31 is optimal, so the formula is false. Two independent solvers, in
Python and in C++, exhaust the same 31,698,097 canonical states at 7 qubits.

Every optimal circuit we found for $n\le6$ has the same shape: one CNOT per term, each creating a new pair parity on some wire, routing CNOTs, and a final clean-up ladder. An exhaustive enumeration of the states on all optimal circuits for 5 and
6 qubits (one program, not repeated) shows that every wire holds one or two variables (the *pair model*); at 7 qubits, exact search
restricted to the pair model finds an optimal circuit in about a minute. (In the pair model the wire contents are the edges of a spanning tree on $\{0,y_0,\dots,y_{n-1}\}$; the construction of Section 7 uses only paths.) At 8 qubits our circuits have 43 CNOTs, and an exact search
(disk-based runs, not repeated) shows that at least 39 are necessary, and at least 41 within the pair model.

| $n$ | Swap network | Parity Twine (reversed) | **Line, any order** | $n^2-3n+5$ | Line, own wires | All-to-all, any order | Learned search (any order) |
|---|---|---|---|---|---|---|---|
| 3 | 9 | 8 | **5** (proven) | 5 | 6 | 5 | 5 |
| 4 | 18 | 15 | **9** (proven) | 9 | 10 | 9 | 9 |
| 5 | 30 | 24 | **15** (proven) | 15 | 16 | 14 | 15 |
| 6 | 45 | 35 | **23** (proven) | 23 | 24 | 20 | 23 |
| 7 | 63 | 48 | **31** (proven) | 33 | ≤ 34 | 22–27 | 31 |
| 8 | 84 | 63 | 39–43 | 45 | ≤ 46 | 29–35 | 43 |
| 9 | 108 | 80 | ≤ 55 | 59 | ≤ 60 | – | 56 |
| 10 | 135 | 99 | ≤ 71 | 75 | ≤ 80 | – | 73 |

![CNOT counts of all-pairs ZZ circuits on a line, 3 to 15 qubits](figures/cnot_scaling.svg)

*CNOTs for all pairs on a line. Filled markers are proven optimal, hollow markers are verified circuits (upper bounds); the two marker series are shifted sideways by a few pixels so that both stay visible.
Parity Twine's circuit ends with the qubit order reversed.*

"≤" marks verified circuits: 55, 71, 90, 114, 137, 162 and 192 at 9–15 qubits for any order come from a beam search with the same admissible pruning plus re-searches of circuit ends, and "own wires" beyond 6 qubits comes
from a short beam search. The all-to-all entries at 7 and 8 qubits are bounded by Gray-synth circuits from above (27 and 35, which are optimal when the circuit must return to the identity [9]) and by the trivial bound, terms + 1, from below.

Depth: among circuits with the optimal count, the smallest CNOT depth is 9, 13 and 18 at 4–6 qubits and 26 at 7 (within the pair model), against 12, 16, 20 and 24 for Parity Twine; the learned circuits of 8–10
qubits are shallower than the beam search's. Against full compilers on the complete graph our circuits use 37–47% fewer CNOTs than the best of Qiskit's 16 runs for 4–15 qubits (both with free final order).

### Related work

Learned CNOT and Clifford synthesis includes reinforcement-learning policies [22, 23], Monte Carlo tree search (AlphaCNOT) [24] and learned heuristics with beam search [25];
reinforcement learning for Pauli networks is closer to the stage-2 setting [26]. DeepXube-style Clifford+T synthesis of 1–3 qubit unitaries [21] is complementary: the rotations that remain
in a stage-2 circuit are targets for it. On optimal counts, parity networks with all-to-all connectivity that return the wires to the input are settled for chordal graphs, including the complete graph [9]; HOPPS [27] solves CNOT + R<sub>z</sub> blocks with a fixed output map by SAT;
and the CNOT distance is NP-complete with all-to-all connectivity [28]. Classical alternatives for linear reversible circuits include greedy methods [15]. Phase-polynomial methods with connectivity are studied in [14];
QAOA transpilation with swap networks and parity twines is studied in [7], CZ layers in [8], and the argument that each variable crossing a cut costs CNOTs (a rank bound) in [17]; double-factorized simulation, which uses the diagonal Coulomb block, in [16].

### What is open

Whether the optimum for any final order stays near $n^2/2$ or grows like $n^2$ is not known; our best circuits at 10–15 qubits are 5 to 11 CNOTs below the construction's $(n-1)^2+1$. The 8-qubit optimum lies
between 39 and 43. Circuits that return the qubits to their own wires beyond 10 qubits and a structural proof for every $n$ are open, as is the all-to-all count for any final order from 7 qubits on (Cao et al. [9] settle the complete graph when the wires must return to the input).

## 7. A construction for every n

**Theorem.** For every $n\ge4$ there is a circuit of $(n-1)^2+1$ CNOTs between neighbours on a line that places every pair parity
$y_i\oplus y_j$ on some wire and ends with each wire holding a single variable, with CNOT depth $4n-8$ (the depth is checked by simulation for $4\le n\le150$; the count and the coverage are proved here).
$\mathcal G_2$ of Parity Twine has $n^2-1$ CNOTs, depth $4n-4$ and ends with the order reversed; here the first $n-2$ wires end reversed and the last two in place or swapped.
It is an upper bound: at $n=4,\dots,7$ the optima are 9, 15, 23 and 31, below $10, 17, 26, 37$.

**Construction.** Let the wires $0,\dots,n-1$ hold the variables $y_0,\dots,y_{n-1}$, and write the wire contents as a *path* $p_0,p_1,\dots,p_n$, a permutation of $\{0,y_0,\dots,y_{n-1}\}$: wire $q$ holds
$p_q\oplus p_{q+1}$ (a single variable when one of them is $0$). Three moves, all between neighbours:

- *entry ladder* CX(i, i+1) for $i=n-2,\dots,1$, which gives the path $y_0,0,y_1,\dots,y_{n-1}$;
- *swap* of two adjacent interior positions $q,q+1$ (for $1\le q\le n-2$): CX(q, q−1) CX(q, q+1), two CNOTs; CX(0, 1) swaps positions 0, 1 and CX(n−1, n−2) positions $n-1,n$;
- *exit ladder* CX(0, 1), …, CX(n−2, n−1), which turns a path starting with 0 into single variables.

Schedule: the entry ladder; CX(n−1, n−2); for $j=n-4,\dots,1$, move $y_j$ right to position $n-2$ (a run of swaps) followed by CX(n−1, n−2); swap the two left-most positions (0 and $y_0$); move $y_0$ right to
position $n-2$, then CX(n−1, n−2); the exit ladder. (For $n=3$ use CX(1,2) CX(0,1) CX(2,1) CX(0,1) CX(1,2), 5 CNOTs; for $n=4$ the $j$-loop is empty.)

**Proof of coverage.** When two variables are neighbours in the path, the wire between them holds exactly their XOR, so it is enough that every pair is adjacent at some time. The entry ladder makes $y_i,y_{i+1}$ adjacent
for $i\ge1$; the first right-end swap makes $y_{n-3}$ and $y_{n-1}$ adjacent. When $y_j$ is moved to the right (for $j=n-4,\dots,1$, then $y_0$ after its swap with 0), the variables to its right are exactly
$y_{j+1},\dots,y_{n-1}$, in some order. It starts next to the first of them, each swap brings the next one to its right side, and the right-end swap after the move brings the last one. So every pair of the variables is adjacent at some time.
The exit ladder leaves $p_1,\dots,p_n$ (the single variables) on the wires, because each CX(q, q+1) XORs the value of wire $q$ into wire $q+1$ and the path starts with 0. $\square$

**Count.** Entry $n-2$; right-end swap 1; the $j$-loop $\sum_{j=1}^{n-4}(2j+1)$; left-end swap 1; $y_0$'s move $2(n-3)+1$; exit $n-1$. The total is $(n-1)^2+1$. The circuit was re-implemented from this description and agrees gate by gate with `zz_line_construction` for $4\le n\le60$, is correct
for $4\le n\le150$ by simulation, and its unitary is exact for $n\le9$.

## 8. Limitations

- **Heuristic.** $h$ is not admissible, so A\* with it proves nothing at any weight. Optimality claims rest on exact search; the 10-qubit graph results are measured, not certified.
- **Scale.** Exact optimality is settled to 7 qubits for the line all-pairs block, to 6 qubits for random graphs, and to 5 qubits (6 for 99 of 100 targets) for linear circuits. The stage-2 domain accepts at most 10 qubits (its state stores an indicator over all $2^n$ parities); the stage-1 domain accepts 16, and its networks were trained for 5–8.
- **Test data.** The 100 random graphs at 3 and 4 qubits contain 8 and 53 distinct graphs, and training can contain test graphs of up to 6 qubits (Section 3). The stage-1 tests do not share a distribution with training.
- **Comparison with Parity Twine.** Parity Twine is optimal for its own end state (reversed order). Our advantage needs another end state; for molecules the relevant one is "own wires", for which we searched only to 10 qubits.
- **Compilers.** They are general tools with general gate sets and layouts; our networks were trained for this problem, and the counts are the best of several runs of up to 60 s per graph on one laptop.
- **Hardware and time.** Times are from one 8 GB laptop and depend on the machine; UCS limits depend on the memory.
- **Angles.** The CNOT sequence of a fixed set of terms does not depend on the angles. At special angles (for example Clifford angles) other gates could save CNOTs, which we do not consider.
- **Not verified.** The 8-qubit lower bounds (one disk-based run each), the claim in the supplement (S6) that $(n-1)^2+1$ is the best that path-shaped circuits can do for $n\le8$ (one run), and any machine other than one Mac (no Linux, Windows or NVIDIA GPU was tested).

## 9. Reproducibility

**Environment.** Python 3.10 (or later) and DeepXube: commit `20eafb1` (`main` on 2026-11-10) for training, the full test sets and
the stage-2 experiments; commit `150e404` (`main` on 2026-12-03) for Section 4.1 and a re-run of every command in this README in a
new environment;
PyTorch 2.11/2.14 and NumPy 2.2 on macOS. No other packages are needed for anything here.

**Test files** regenerate identically:

```bash
python domains/cnot_synth.py make_insts --n 6 --num 100 --kind uniform --seed 6 \
    --out data/cnot6_uniform.pkl                       # n = 5: --num 200 --seed 5; 7 and 8: seeds 7, 8
python domains/cnot_synth.py make_phase_insts --n 8 --family zz_random --seed 8 \
    --out data/phase/zz_random_n8.pkl                  # sizes 3–10, seed = n
python domains/cnot_synth.py make_phase_insts --n 7 --family zz_all --out data/phase/zz_all_n7.pkl
python domains/cnot_synth.py make_phase_insts --n 6 --family jw --terms 8 --seed 16 \
    --out data/phase/jw_n6.pkl                         # n = 8: --terms 10 --seed 18
python domains/cnot_synth.py subset --file data/cnot6_uniform.pkl --start 0 --num 20 \
    --out data/ucs_subsets/cnot6_uniform_first20.pkl
```

**Training** (stage 1; the other settings and all stage-2 runs are in [`docs/SUPPLEMENT.md`](docs/SUPPLEMENT.md)):

```bash
deepxube train --domain cnot.6n --fn heurv,cnot_resnet.512H_4B_bn --pathfind graph \
    --up path_rl.64sm_100up_25sitrs_lhbl_6p --tr tr_h.500bs_15000maxit_bal \
    --dir models/cnot6_retrained/                      # 35 to 47 minutes in our three runs
```

| Model | `--domain` | `--up` | `--tr` | Time |
|---|---|---|---|---|
| `cnot5` | `cnot.5n` | `path_rl.48sm_100up_25sitrs_lhbl_6p` | `tr_h.500bs_6000maxit_bal` | 16 min |
| `cnot6` | `cnot.6n` | `path_rl.64sm_100up_25sitrs_lhbl_6p` | `tr_h.500bs_15000maxit_bal` | 47 min |
| `cnot7` | `cnot.7n` | `path_rl.96sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_20000maxit_bal` | 50 min |
| `cnot8` | `cnot.8n` | `path_rl.128sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_25000maxit_bal` | 84 min |
| `phase6_line_perm` | `cnotphase.6n_line_perm_mix` | `path_rl.96sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_20000maxit_bal` | 31 min |

Times are wall clock from the training logs. A continued network (`cnot7_long`, `cnot8_long`, and the stage-2 `_long`, `_dense` and `_xl` models) is a copy of the previous model's
folder, trained again with a larger `maxit`: `deepxube train` resumes from the status files in the folder. Those files are written by training and are not shipped.
Train into a new folder, as above: given a folder that already holds `heur.pt`, such as the shipped `models/cnot6/`, `deepxube train` continues from that network and overwrites it.

**Main results.** The matched comparison of Section 4.1 takes about 40 minutes in total (mostly UCS):

```bash
for s in "5 30" "6 20" "7 10" "8 10"; do set -- $s
  NO_MPS=1 deepxube solve --domain cnot.${1}n --pathfind graph.1B_1.0W --redo \
      --fn heurv,cnot_resnet.512H_4B_bn,models/cnot$1/heur.pt \
      --file data/ucs_subsets/cnot${1}_uniform_first$2.pkl --results results/r_learned_$1
  NO_MPS=1 deepxube solve --domain cnot.${1}n --fn heurv --pathfind graph.1B_1.0W --max_itrs 100000 \
      --file data/ucs_subsets/cnot${1}_uniform_first$2.pkl --results results/r_ucs_$1 --redo
done
```

Solution quality (Section 4.2), the 8-qubit circuit (Section 6) and the certificates of Sections 5–7:

```bash
deepxube solve --domain cnot.6n --fn heurv,cnot_resnet.512H_4B_bn,models/cnot6/heur.pt \
    --pathfind graph.1B_1.0W --file data/cnot6_uniform.pkl --results results/r_cnot6 --redo
python domains/cnot_synth.py compare --file data/cnot6_uniform.pkl \
    --exact data/cnot6_uniform_exact.npy --results results/r_cnot6     # 100 solved, 10.84 CNOTs

deepxube solve --domain cnotphase.8n_line_perm \
    --fn heurv,cnot_resnet.512H_4B_bn,models/phase8_line_perm_xl/heur.pt --pathfind graph.100B_1.0W \
    --file data/phase/zz_all_n8.pkl --results results/r_zz8 --redo      # 43 CNOTs

python domains/cnot_synth.py zz_exact --n 7 --topology line --min_bound 30 --max_bound 30 \
    --max_states 55000000 --no_circuit                                  # no 30-CNOT circuit (2 min, 2 GB)
python domains/cnot_synth.py zz_verify --circuit data/zz_line_best/*.pkl
python domains/cnot_synth.py unitary_check --circuit data/zz_line_best/*.pkl
python domains/cnot_synth.py zz_construct --n 12 --n_min 3
```

Expected output: 70 of 70 targets against 1 of 70 (Section 4.1); 10.84 CNOTs against 15.72 for PMH on six qubits; `zz_exact` reports "no solution with 30 CNOTs (31,698,097 canonical states ...)" and then stops at the requested bound; `unitary_check` reports "correct" with errors near
$10^{-14}$. Longer experiments, all settings and per-size tables are in the supplement; compact raw results behind the main claims are in `results_core/` (see its README); the other raw outputs, research scripts and the
independent C++ solver are available on request.

## 10. Repository structure

```
cnot-synthesis/                      this repository
├── README.md                        this file
├── domains/cnot_synth.py            single Python file: both domains, heuristic network, baselines, exact solvers, CLI tools
├── data/                            test instances (.pkl) and exact distances (.npy)
│   ├── cnot{5,6,7,8}_uniform.pkl    uniform targets; cnot{5,6}_walk0-20.pkl for comparison; *_exact.npy
│   ├── phase/                       stage-2 instances: zz_all, zz_random (and _relabeled), jw, walk
│   ├── ucs_subsets/                 targets of the matched comparison and stage-2 UCS subsets
│   └── zz_line_best/                best all-pairs circuits for 3–15 qubits
├── models/                          trained heuristics used in this file (heur.pt): cnot5–cnot8, phase6_line_perm, phase8_line_perm_xl
├── figures/                         figures of this file (SVG)
├── results_core/                    compact raw results: matched UCS benchmark, exact-search logs, verification outputs
└── docs/SUPPLEMENT.md               extended tables, stage-2 settings, proofs and details
```

## 11. References

Numbers in square brackets in the text refer to this list.

1. F. Dreier, C. Fleckenstein, G. Aigner, et al. *Connectivity-aware Synthesis of Quantum Algorithms.* arXiv:2501.14020 (2025).
2. M. Amy, P. Azimzadeh, M. Mosca. *On the controlled-NOT complexity of controlled-NOT–phase circuits.* Quantum Sci. Technol. 4, 015002 (2019); arXiv:1712.01859.
3. K. Patel, I. Markov, J. Hayes. *Optimal synthesis of linear reversible circuits.* Quantum Inf. Comput. 8(3–4), 282–294 (2008).
4. B. Klaver, S. Rombouts, M. Fellner, et al. *SWAP-less implementation of quantum algorithms.* Phys. Rev. A 113 (2026); arXiv:2408.10907.
5. I. Kivlichan, J. McClean, N. Wiebe, et al. *Quantum simulation of electronic structure with linear depth and connectivity.* Phys. Rev. Lett. 120, 110501 (2018).
6. B. O'Gorman, W. J. Huggins, E. G. Rieffel, K. B. Whaley. *Generalized swap networks for near-term quantum computing.* arXiv:1905.05118 (2019).
7. J. A. Montañez-Barrera, Y. Ji, M. R. von Spakovsky, et al. *Optimizing QAOA circuit transpilation with parity twine and SWAP network encodings.* Phys. Rev. Applied 26 (2026); arXiv:2505.17944.
8. D. Maslov, M. Roetteler. *Shorter stabilizer circuits via Bruhat decomposition and quantum circuit transformations.* IEEE Trans. Inf. Theory 64(7), 4729–4738 (2018); arXiv:1705.09176.
9. Y. Cao, Y. Lu, J. Nie, et al. *Toward Minimum Graphic Parity Networks.* arXiv:2509.10070 (2025).
10. L. Lao, D. Browne. *2QAN: a quantum compiler for 2-local qubit Hamiltonian simulation algorithms.* ISCA 2022, 351–365; arXiv:2108.02099.
11. J. Weidenfeller, L. Valor, J. Gacon, et al. *Scaling of the quantum approximate optimization algorithm on superconducting qubit based hardware* (swap strategies). Quantum 6, 870 (2022).
12. T. Goubault de Brugière, S. Martiel. *Faster and shorter synthesis of Hamiltonian simulation circuits* (Rustiq). arXiv:2404.03280 (2024).
13. A. Kissinger, A. Meijer-van de Griend. *CNOT circuit extraction for topologically-constrained quantum memories.* Quantum Inf. Comput. 20(7–8), 581–596 (2020).
14. A. Meijer-van de Griend, R. Duncan. *Architecture-aware synthesis of phase polynomials for NISQ devices.* EPTCS 394, 116–140 (2023); arXiv:2004.06052.
15. T. Goubault de Brugière, M. Baboulin, B. Valiron, et al. *Gaussian elimination versus greedy methods for the synthesis of linear reversible circuits.* ACM Trans. Quantum Comput. 2(3), 1–26 (2021).
16. M. Motta, E. Ye, J. McClean, et al. *Low rank representations for quantum simulation of electronic structure.* npj Quantum Inf. 7, 83 (2021).
17. S. Kutin, D. P. Moulton, L. M. Smithline. *Computation at a distance.* arXiv:quant-ph/0701194 (2007).
18. F. Agostinelli, S. McAleer, A. Shmakov, P. Baldi. *Solving the Rubik's cube with deep reinforcement learning and search.* Nature Mach. Intell. 1, 356–363 (2019).
19. F. Agostinelli, S. S. Shperberg, A. Shmakov, et al. *A\* Search Without Expansions: Learning Heuristic Functions with Deep Q-Networks* (Q\* search). arXiv:2102.04518 (2021).
20. F. Agostinelli. *The DeepXube software package for solving pathfinding problems with learned heuristic functions and search.* arXiv:2603.23873 (2026).
21. I. Turner, F. Agostinelli, P. Fu. *Quantum circuit synthesis with deep reinforcement learning and heuristic search.* PRL workshop at ICAPS 2025. (Clifford+T synthesis on 1–3 qubits; the rotations $R_z(\theta)$ left in a stage-2 circuit are targets for such methods.)
22. D. Kremer, V. Villar, H. Paik, et al. *Practical and efficient quantum circuit synthesis and transpiling with reinforcement learning.* arXiv:2405.13196 (2024).
23. R. Romanello, D. Lizzio Bosco, J. Cossio, et al. *CNOT minimal circuit synthesis: a reinforcement learning approach.* arXiv:2510.23304 (2025).
24. J. Cossio, D. Lizzio Bosco, R. Romanello, et al. *AlphaCNOT: learning CNOT minimization with model-based planning.* arXiv:2604.13812 (2026).
25. N. Bao, G. Hartnett. *Twisty-puzzle-inspired approach to Clifford synthesis.* Phys. Rev. A 109 (2024); arXiv:2307.08684.
26. A. Dubal, D. Kremer, S. Martiel, et al. *Pauli network circuit synthesis with reinforcement learning.* arXiv:2503.14448 (2025).
27. X. Li, J. Liu, S. Xu, et al. *HOPPS: hardware-aware optimal phase polynomial synthesis with blockwise optimization for quantum circuits.* arXiv:2511.18770 (2025).
28. A. Acuaviva, A. Acuaviva, P. Acuaviva. *CNOT-distance is NP-complete under all-to-all connectivity.* arXiv:2608.03825 (2026).
