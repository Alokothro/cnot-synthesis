# Supplement to "Learned Heuristic Search for CNOT-Count Minimization"

Detailed results, settings and methods behind `README.md`. Nothing here is needed to run the project. Commands that start
with `deepxube` or `python domains/cnot_synth.py` work from the repository folder; networks other than the six in `models/` and scripts named
`research/...` are not in this repository (available on request). "README" is the main file; S1 to S8 are the sections below.

Contents: [S1 Stage 2: instances and training settings](#s1-stage-2-instances-and-training-settings) ·
[S2 All-to-all, 6 qubits](#s2-all-to-all-connectivity-6-qubits) · [S3 All-to-all, 8 qubits](#s3-all-to-all-connectivity-8-qubits) ·
[S4 Line connectivity, 3–10 qubits](#s4-line-connectivity-3-to-10-qubits) · [S5 Compiler comparison](#s5-compiler-comparison-details) ·
[S6 Exact and search methods](#s6-exact-and-search-methods) · [S7 Results and findings](#s7-results-and-findings) ·
[S8 Circuits](#s8-circuits)


## S1 Stage 2: instances and training settings

**Gate set.** The circuits contain CNOTs and single-qubit Z rotations Rz(θ). The search chooses only CNOTs, a finite
set. Each term's rotation is placed automatically where its parity appears, one per term, so the number of rotations is
fixed by the problem and the same for every method. For a **fixed set of terms**, the CNOT sequence does not depend on
the angles: one CNOT circuit serves every choice of them. (Angles do matter for which terms exist at all, and a method that
may use other gates could save CNOTs at special angles, such as Clifford angles.) On fault-tolerant Clifford+T hardware, each Rz(θ) is compiled separately into H, S and T gates by
single-qubit synthesis (for example Ross & Selinger's gridsynth), which adds no CNOTs. When θ is a multiple of π/4,
Rz(θ) is exactly a T, S or Z gate up to a global phase. This is the CNOT-phase setting of Amy, Azimzadeh & Mosca
(2018), who also minimize CNOTs over CNOT gates and Z rotations of arbitrary angles.

Domain strings: `cnotphase.6n` (all-to-all), `cnotphase.6n_line_perm` (line, free final qubit order). The option
`mix` only changes training data: half random walks, half structured term sets that must return to the identity.
The option `dense` (with `mix`, for example `cnotphase.9n_line_perm_mix_dense`) also only changes training data: half
of the interaction graphs get between half and all of the n(n−1)/2 pairs. Without it, an interaction graph has at
most half as many pairs as the curriculum's current step limit. In our runs that limit stopped at 64 (of `128sm`), so
a 9-qubit model never trained on its 36-pair complete graph (S4). Without `dense`, training data are
unchanged.

**Instance families** (`python domains/cnot_synth.py make_phase_insts --family ...`; no chemistry package needed):

| Family | Terms | Where it comes from |
|---|---|---|
| `zz_all` | all pairs xᵢ⊕xⱼ | the two-qubit part of the **diagonal Coulomb operator** exp(−it Σ Vᵢⱼ nᵢnⱼ), a block of low-rank / double-factorized Trotter steps for molecular Hamiltonians |
| `zz_random` | random pairs (G(n, 0.5)) | truncated diagonal Coulomb operators (small Vᵢⱼ dropped); Ising-type interaction graphs |
| `jw` | contiguous ranges xᵢ⊕…⊕xⱼ | Jordan–Wigner Z-strings of hopping terms after the basis change |
| `random` | random parities | general phase polynomials |

**Stage-2 test files.** Each regenerates identically with
`python domains/cnot_synth.py make_phase_insts --out <file>` plus these arguments:

| File | Qubits | Instances | Terms needing CNOTs (mean, range) | Arguments |
|---|---|---|---|---|
| `data/phase/zz_all_n{3,...,10}.pkl` | 3–10 | 1 each | n(n−1)/2 | `--n N --family zz_all` |
| `data/phase/zz_random_n6.pkl` | 6 | 100 | 7.25 (2–12) | `--n 6 --family zz_random --seed 6` |
| `data/phase/zz_random_n8.pkl` | 8 | 100 | 14.06 (7–20) | `--n 8 --family zz_random --seed 8` |
| `data/phase/zz_random_n9.pkl` | 9 | 100 | 17.98 (11–26) | `--n 9 --family zz_random --seed 9` |
| `data/phase/zz_random_n{3,4,5}.pkl` | 3, 4, 5 | 100 each, but only **8, 53 and 98 distinct graphs** | 1.39 (0–3), 2.74 (0–5), 5.21 (2–9); 13 and 5 of the 3- and 4-qubit graphs have no pair (0 CNOTs) | `--n N --family zz_random --seed N` |
| `data/phase/zz_random_n7.pkl` | 7 | 100 | 10.62 (6–18) | `--n 7 --family zz_random --seed 7` |
| `data/phase/zz_random_n10.pkl` | 10 | 100 | 22.82 (16–31) | `--n 10 --family zz_random --seed 10` |
| `data/phase/zz_random_n{3,...,10}_relabeled.pkl` | 3–10 | 100 each (5, 17, 47, 84 and 97 distinct at 3–7 qubits, 100 from 8 on) | as the files above | not made by `make_phase_insts`: the same graphs with their qubits relabeled by a layout heuristic (S5) |
| `data/phase/jw_n6.pkl` | 6 | 100 | 8 | `--n 6 --family jw --terms 8 --seed 16` |
| `data/phase/jw_n8.pkl` | 8 | 100 | 10 | `--n 8 --family jw --terms 10 --seed 18` |
| `data/phase/walk_n6.pkl` | 6 | 100 | 10.32 (0–28) | `--n 6 --family walk --walk_max 40 --seed 61` (training distribution, for comparison) |

*Why these instances are interesting.*
- They have the structure of real simulation workloads rather than of random walks. Every instance must return to
  the identity, as a Trotter step does, and the pair terms of `zz_all` and `zz_random` are exactly the diagonal
  Coulomb / Ising interactions.
- The complete-graph instances `zz_all` are the subject of an open question (S6–S7).
- **UCS cannot solve them.** UCS gets the same budget as in stage 1: 100,000 expansions, about 3 million generated
  nodes and 30–40 s per instance. It solves none of the first 10 six-qubit interaction graphs, none of the first 10
  Jordan–Wigner instances, and not the 6-qubit complete graph. DeepXube solves every one of them, most in about a
  second.

  ```bash
  deepxube solve --domain cnotphase.6n --fn heurv --pathfind graph.1B_1.0W --file data/ucs_subsets/zz_random_n6_first10.pkl \
      --results results/ucs/phase_zz_random_n6_first10 --max_itrs 100000 --redo
  ```

**Baselines.** Every baseline circuit is checked by simulation before it is counted.
- All-to-all:
  - Per-term CNOT ladders: the textbook construction, 2(w−1) CNOTs per weight-w term.
  - Gray-synth: our implementation of Amy, Azimzadeh & Mosca (2018), followed by a PMH map fix-up. We report the
    better of the two per instance.
- Line, for sets of ZZ terms:
  - Per-qubit CNOT fans: a descending then an ascending nearest-neighbor ladder puts xᵢ⊕xₖ on wire *k* for every *k*
    between *i* and its farthest partner, so one fan (2(2d−1) CNOTs with its uncompute) serves all of qubit *i*'s
    partners.
  - The odd-even swap network (3 CNOTs per block), cut after the block where the last needed pair meets.
  - For all pairs, the published count of the Parity Twine clean two-body generator, n² − 1 (Dreier et al., 2025,
    Cor. C.3). This is the best published clean construction we found; the audit rebuilt its circuit from the paper (README, Section 6).
- Exact optima for small n: BFS over (A, R), an A* solver, and a layered IDA* solver. With symmetry reduction for all
  pairs, the last one reaches 7 qubits (S6–S7).

**Stage-2 models** (`deepxube train --pathfind graph --fn heurv,cnot_resnet.512H_4B_bn` plus these settings):

| Model | `--domain` | `--up` | `--tr` | Training time |
|---|---|---|---|---|
| `models/phase6/` (walk-only ablation) | `cnotphase.6n` | `path_rl.64sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_15000maxit_bal` | 34 min |
| `models/phase6_mix/` | `cnotphase.6n_mix` | `path_rl.64sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_20000maxit_bal` | 44 min |
| `models/phase8_mix/` | `cnotphase.8n_mix` | `path_rl.96sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_20000maxit_bal` | 80 min |
| `models/phase3_line_perm/` | `cnotphase.3n_line_perm_mix` | `path_rl.32sm_100up_40sitrs_lhbl_4p` | `tr_h.500bs_4000maxit_bal` | 4.5 min |
| `models/phase4_line_perm/` | `cnotphase.4n_line_perm_mix` | `path_rl.48sm_100up_40sitrs_lhbl_4p` | `tr_h.500bs_6000maxit_bal` | 7 min |
| `models/phase5_line_perm/` | `cnotphase.5n_line_perm_mix` | `path_rl.64sm_100up_40sitrs_lhbl_4p` | `tr_h.500bs_10000maxit_bal` | 14 min |
| `models/phase6_line_perm/` | `cnotphase.6n_line_perm_mix` | `path_rl.96sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_20000maxit_bal` | 31 min |
| `models/phase7_line_perm/` | `cnotphase.7n_line_perm_mix` | `path_rl.128sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_20000maxit_bal` | 36 min |
| `models/phase8_line_perm/` | `cnotphase.8n_line_perm_mix` | `path_rl.128sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_25000maxit_bal` | 51 min |
| `models/phase8_line_perm_long/` (continued) | `cnotphase.8n_line_perm_mix` | `path_rl.128sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_60000maxit_bal` | 4.6 h in total |
| `models/phase8_line_perm_xl/` (continued) | `cnotphase.8n_line_perm_mix` | `path_rl.128sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_150000maxit_bal` | 8.1 h in total |
| `models/phase9_line_perm/` | `cnotphase.9n_line_perm_mix` | `path_rl.128sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_35000maxit_bal` | 77 min |
| `models/phase9_line_perm_dense/` (continued) | `cnotphase.9n_line_perm_mix_dense` | `path_rl.128sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_135000maxit_bal` | 5.3 h in total |
| `models/phase9_line_perm_dense_xl/` (continued) | `cnotphase.9n_line_perm_mix_dense` | `path_rl.128sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_235000maxit_bal` | 9.1 h in total |
| `models/phase9_line_perm_long/` (continued, control without `dense`) | `cnotphase.9n_line_perm_mix` | `path_rl.128sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_135000maxit_bal` | 5.3 h in total |
| `models/phase10_line_perm/` | `cnotphase.10n_line_perm_mix` | `path_rl.128sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_45000maxit_bal` | 105 min |
| `models/phase10_line_perm_dense/` (continued) | `cnotphase.10n_line_perm_mix_dense` | `path_rl.128sm_100up_40sitrs_lhbl_4p` | `tr_h.500bs_165000maxit_bal` | 7.4 h in total |
| `models/phase10_line_perm_dense_xl/` (continued) | `cnotphase.10n_line_perm_mix_dense` | `path_rl.128sm_100up_40sitrs_lhbl_6p` | `tr_h.500bs_300000maxit_bal` | 13.6 h in total |
| `models/phase10_line_perm_dense_xxl/` (continued, stopped at 432,700 iterations) | `cnotphase.10n_line_perm_mix_dense` | `path_rl.128sm_100up_40sitrs_lhbl_4p` | `tr_h.500bs_450000maxit_bal` | 19.8 h in total |

Solve with the domain string without `mix` (for example `cnotphase.7n_line_perm`), since `mix` only changes how
training instances are sampled. Continued models are made as in README, Section 9.


## S2 All-to-all connectivity, 6 qubits

```bash
deepxube train --domain cnotphase.6n_mix --fn heurv,cnot_resnet.512H_4B_bn --pathfind graph \
    --up path_rl.64sm_100up_40sitrs_lhbl_6p --tr tr_h.500bs_20000maxit_bal --dir models/phase6_mix/   # 43 minutes
deepxube solve --domain cnotphase.6n --fn heurv,cnot_resnet.512H_4B_bn,models/phase6_mix/heur.pt \
    --pathfind graph.1B_1.0W --file data/phase/zz_random_n6.pkl --results results/phase6mix_zz_random_n6 --time_limit 60 --redo
python domains/cnot_synth.py compare_phase --file data/phase/zz_random_n6.pkl --results results/phase6mix_zz_random_n6
```

Mean CNOT count. For DeepXube, the number of instances solved within 60 s is shown in parentheses:

| Test set (100 instances unless noted) | Lower bound | Per-term ladders | Gray-synth | Best classical (per instance) | DeepXube, walk-only training | **DeepXube, mixed training** |
|---|---|---|---|---|---|---|
| random interaction graphs `zz_random` | 8.25 | 14.50 | 16.08 | 14.13 | 11.37 (67/100) | **12.40 (100/100)** |
| Jordan–Wigner strings `jw` | 9.00 | 37.14 | 15.63 | 15.63 | 12.45 (100/100) | **12.20 (100/100)** |
| random walks (training distribution) | 10.76 | 53.83 | 26.77 | 26.67 | 14.08 (100/100) | **14.19 (100/100)** |
| diagonal Coulomb `zz_all` (1 instance) | 16 | 30 | 20 | 20 | not solved | **20** |

With mixed training, DeepXube is never worse than the best classical method on any instance. It uses fewer CNOTs on
74% of the random interaction graphs (1.73 fewer on average) and 95% of the Jordan–Wigner instances (3.43 fewer). On the
complete graph it ties Gray-synth at 20 CNOTs, which S6–S7 proves optimal (among CNOT + Rz circuits).

**Robustness.** Two more mixed-training models from different random seeds (`models/phase6_mix_s2/`,
`models/phase6_mix_s3/`) solve every instance and give the same 12.40 on the interaction graphs and 12.16 on the
Jordan–Wigner strings (the first model: 12.20). Each of them is one CNOT worse than the best classical method on one
Jordan–Wigner instance, so "never worse" holds for the first model but not for every training run.

**Lesson (ablation).** A heuristic trained only on random-walk instances generalizes poorly to structured instances. It
times out on a third of the interaction graphs and fails the complete graph, because those instances must return to the
identity and contain only weight-2 terms, which random walks rarely produce. Mixing structured term sets with F = I into
training (`mix`) fixes this and cuts the total solve time for `zz_random` from 51 minutes to under 2.


## S3 All-to-all connectivity, 8 qubits

```bash
deepxube train --domain cnotphase.8n_mix --fn heurv,cnot_resnet.512H_4B_bn --pathfind graph \
    --up path_rl.96sm_100up_40sitrs_lhbl_6p --tr tr_h.500bs_20000maxit_bal --dir models/phase8_mix/   # 77 minutes
deepxube solve --domain cnotphase.8n --fn heurv,cnot_resnet.512H_4B_bn,models/phase8_mix/heur.pt \
    --pathfind graph.100B_0.6W --file data/phase/zz_random_n8.pkl --results results/phase8mix_w06_zz_random_n8 \
    --time_limit 60 --redo
```

Mean CNOT count (instances solved within 60 s in parentheses):

| Test set (100 instances unless noted) | Lower bound | Per-term ladders | Gray-synth | Best classical (per instance) | DeepXube, W = 1.0 | **DeepXube, W = 0.6** |
|---|---|---|---|---|---|---|
| random interaction graphs `zz_random` | 15.06 | 28.12 | 33.18 | 27.89 | 18.33 (3/100) | **22.31 (100/100)** |
| Jordan–Wigner strings `jw` | 11.00 | 59.76 | 25.63 | 25.63 | 17.95 (100/100) | **17.53 (100/100)** |
| diagonal Coulomb `zz_all` (1 instance) | 29 | 56 | 35 | 35 | not solved | 36 (35 with W = 0.9) |

With weighted A* DeepXube solves every instance in about 2 seconds (at most 2.8 s). It uses fewer CNOTs than the best
classical method on 97% of the interaction graphs (5.58 fewer on average, 20%) and on all Jordan–Wigner instances (8.10
fewer, 32%), and it is never worse on either set.

On the complete graph, W = 0.6 gives 36 CNOTs. A less greedy setting (100 nodes per iteration, W = 0.9) finds 35 in
4 s. That matches Gray-synth, whose count n(n−1)/2 + n − 1 is optimal up to 6 qubits (S6–S7).

**Lesson (search weight).** DeepXube's graph search orders nodes by f = W·g + h. With W = 1 and one node per iteration
(plain A\*), 97 of the 100 interaction graphs ran out of time without finding *any* goal (about 15,000 iterations and
870,000 generated nodes each). With W = 0.6 and 100 nodes per iteration the same heuristic needs about 23 iterations.
When h is off by a few CNOTs on a 20-step problem, A\* spends its budget on the many slightly cheaper partial circuits
before it commits to one. On the three instances that A\* did solve (7, 12 and 17 terms), the weighted search gives
almost the same circuits (13/19/24 CNOTs against 13/18/24), so greediness costs little quality here. Their mean of
18.33 is low only because they are smaller than average. A sweep on 8 instances with batch sizes 1–1,000 and
W = 0.4–0.8 picked 100 nodes per iteration and W = 0.6. At 1,000 nodes per iteration each iteration was too slow, and
half the instances timed out.


## S4 Line connectivity, 3 to 10 qubits

In this section, the "Parity Twine (published)" column is the count n² − 1 of its circuit, which ends with the qubit order reversed (README, Section 6); all other counts are for a free final order.

Here the final qubit order is free (`perm`). S6–S7 says what that does and does not allow afterwards.

```bash
deepxube train --domain cnotphase.6n_line_perm_mix --fn heurv,cnot_resnet.512H_4B_bn --pathfind graph \
    --up path_rl.96sm_100up_40sitrs_lhbl_6p --tr tr_h.500bs_20000maxit_bal --dir models/phase6_line_perm/   # 30 minutes
deepxube solve --domain cnotphase.6n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase6_line_perm/heur.pt \
    --pathfind graph.1B_1.0W --file data/phase/zz_random_n6.pkl --results results/phase6lineperm_zz_random_n6 \
    --time_limit 60 --redo
python domains/cnot_synth.py compare_phase --file data/phase/zz_random_n6.pkl --topology line --perm \
    --results results/phase6lineperm_zz_random_n6
# complete graph: 100 nodes per iteration, W = 1.0
deepxube solve --domain cnotphase.6n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase6_line_perm/heur.pt \
    --pathfind graph.100B_1.0W --file data/phase/zz_all_n6.pkl --results results/deep_zzall6line_100B_1.0W --redo
```

| Test set (6 qubits, line, free order) | Lower bound | Per-qubit fans | Cut swap network | Parity Twine (published) | Best classical | **DeepXube** | Exact optimum |
|---|---|---|---|---|---|---|---|
| random interaction graphs `zz_random` (100) | 8.25 | 32.90 | 40.49 | – | 32.39 | **18.49 (100/100)** | – |
| diagonal Coulomb `zz_all` (1) | 16 | 50 | 44 | 35 | 35 | **23** | 23 |

DeepXube uses fewer CNOTs than the best line baseline on every interaction graph: 13.90 fewer on average, 43%.

On the complete graph DeepXube finds a **proven-optimal 23-CNOT circuit** in 0.5 s (`graph.100B_1.0W`; one node per
iteration finds 24). That is 12 CNOTs below Parity Twine's 35 (whose circuit ends reversed) and about half the swap network. Its
circuit differs from the one found by exact search, so the optimum is not unique:

```
CX(4,5) CX(3,4) CX(2,3) CX(1,2) CX(2,3) CX(4,3) CX(0,1) CX(2,3) CX(1,2) CX(2,3) CX(4,3) CX(5,4)
CX(4,3) CX(2,3) CX(3,2) CX(1,2) CX(0,1) CX(3,2) CX(1,2) CX(4,3) CX(2,3) CX(3,4) CX(4,5)
```

**3, 4 and 5 qubits.** These sets are small: the 100 graphs per file are only 8, 53 and 98 distinct ones, so "optimal on
100" means optimal on every one of those. Small line models (`models/phase{3,4,5}_line_perm/`, trained for 4, 7 and 14 minutes; table in
S1) solve every test instance. At these sizes the exact optimum of every random graph takes seconds to
compute (`compare_phase --layered`), so optimality can be checked graph by graph:

| Test set (line, free order) | Best compiler (S5) | **DeepXube** `graph.1B_1.0W` | **DeepXube** `graph.100B_1.0W` | Exact optimum |
|---|---|---|---|---|
| 3, 4 and 5 qubits, diagonal Coulomb `zz_all` (1 each) | – | **5, 9, 15** | **5, 9, 15** | 5, 9, 15 |
| 3 qubits, random interaction graphs `zz_random` (100) | 3.56 | **3.50**, optimal on 100 | **3.50**, optimal on 100 | 3.50 |
| 4 qubits, random interaction graphs `zz_random` (100) | 7.53 | **6.72**, optimal on 100 | **6.72**, optimal on 100 | 6.72 |
| 5 qubits, random interaction graphs `zz_random` (100) | 15.31 | 12.22, optimal on 94 | **12.16**, optimal on 100 | 12.16 |

The best compiler is the best, per instance, of five standard compilers with the same initial qubit order
(S5). The models are also optimal on all 300 relabeled graphs of S5 (5, 17 and 47 distinct). Of the five compilers,
2QAN is optimal on 94, 52 and 12 of the 100 graphs at 3, 4 and 5 qubits; the best of all five per graph on 94, 58 and 14;
Qiskit level 3 and its swap strategy on 75, 36 and 7.

```bash
deepxube train --domain cnotphase.5n_line_perm_mix --fn heurv,cnot_resnet.512H_4B_bn --pathfind graph \
    --up path_rl.64sm_100up_40sitrs_lhbl_4p --tr tr_h.500bs_10000maxit_bal --dir models/phase5_line_perm/   # 14 minutes
deepxube solve --domain cnotphase.5n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase5_line_perm/heur.pt \
    --pathfind graph.100B_1.0W --file data/phase/zz_random_n5.pkl --results results/phase5lineperm_zz_random_n5 --redo
python domains/cnot_synth.py compare_phase --file data/phase/zz_random_n5.pkl --topology line --perm --layered \
    --results results/phase5lineperm_zz_random_n5        # exact optima by layered IDA* (a few seconds) and the model
```

**7 and 8 qubits.** These models (`models/phase7_line_perm/`, `models/phase8_line_perm/`) were trained the same way
(table above). The 7-qubit random graphs (`data/phase/zz_random_n7.pkl`) were added on 11-28 and solved with
`graph.100B_0.6W` (60 s), as for 8–10 qubits:

| Test set (line, free order) | Lower bound | Per-qubit fans | Cut swap network | Parity Twine (published) | Best classical | **DeepXube** | Exact optimum |
|---|---|---|---|---|---|---|---|
| 7 qubits, diagonal Coulomb `zz_all` (1) | 22 | 72 | 62 | 48 | 48 | **31** (5 s) | 31 |
| 7 qubits, random interaction graphs `zz_random` (100) | 11.62 | 50.80 | 58.91 | – | 49.84 | **25.89 (100/100)** (0.5 s each) | – |
| 8 qubits, diagonal Coulomb `zz_all` (1) | 29 | 98 | 83 | 63 | 63 | **43** (150,000 iterations, 1 s) | 39–43 |
| 8 qubits, random interaction graphs `zz_random` (100) | 15.06 | 71.30 | 79.79 | – | 69.81 | **34.07 (100/100)** (150,000 iterations) | – |

With the 25,000-iteration model, DeepXube uses fewer CNOTs than the best line baseline on every 8-qubit interaction
graph (39.03 per instance, 30.78 fewer on average, 44%), at 4.1 s per instance (`graph.100B_0.6W`). For the complete
graphs the best search setting was `graph.1000B_0.8W` at 7 qubits (31 CNOTs; 100 nodes per iteration give 32). At 8
qubits, settings with 1, 100 and 1,000 nodes per iteration (W = 0.8–1.0) all give 45 CNOTs, while greedier settings
give 51–55.

**Longer training.** Continuing to train the 8-qubit model helps on both test sets:
- 60,000 iterations (`models/phase8_line_perm_long/`): 44 on the complete graph, in 9 s with 1,000 nodes per
  iteration (W = 0.8 or 1.0).
- 150,000 iterations (`models/phase8_line_perm_xl/`): **43** on the complete graph at all nine settings tried from 30
  to 3,000 nodes per iteration (W = 0.8–1.0), in 0.5 s with 30 nodes per iteration (10 nodes per iteration give 44).
  This matches the best circuit from the beam search of S6–S7, 20 CNOTs below Parity Twine, with three different
  gate sequences; two of them are shallower (depth 35 instead of 37). Re-searching every second cut point (beam
  200,000, as for 9 qubits below) finds no 42 from any of the three, and exact tail optimization shows that the first
  27 and last 27 CNOTs of one of them are already optimal completions.
- 150,000 iterations on the 100 interaction graphs: **34.07** CNOTs per instance instead of 39.03, fewer than the
  best line baseline on every instance (35.74 fewer on average, 51%), at 0.8 s per instance. The search needs 35
  iterations per instance instead of 162: the better heuristic leads almost straight to a solution.

**Exact tail optimization** shortens the 25,000-iteration model's circuits. From the state k CNOTs before the end,
the exact solver of S6–S7 finds an optimal completion, and a shorter one replaces the tail.
- All three 45-CNOT circuits drop to 44: their last 21–23 CNOTs are replaced by 20–22.
- No tail of up to 26 CNOTs can then be shortened further. Longer tails exceed the memory cap.

```bash
python domains/cnot_synth.py zz_tail_opt --n 8 --results results/phase8lineperm_zz_all_n8_100B_1.0W   # 45 -> 44
```

```bash
deepxube solve --domain cnotphase.7n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase7_line_perm/heur.pt \
    --pathfind graph.1000B_0.8W --file data/phase/zz_all_n7.pkl --results results/phase7lineperm_zz_all_n7_1000B_0.8W --redo
python domains/cnot_synth.py compare_phase --file data/phase/zz_all_n7.pkl --topology line --perm \
    --results results/phase7lineperm_zz_all_n7_1000B_0.8W
deepxube solve --domain cnotphase.8n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase8_line_perm_xl/heur.pt \
    --pathfind graph.100B_1.0W --file data/phase/zz_all_n8.pkl --results results/phase8lineperm_xl_zz_all_n8_100B_1.0W --redo
deepxube solve --domain cnotphase.8n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase8_line_perm_xl/heur.pt \
    --pathfind graph.100B_0.6W --file data/phase/zz_random_n8.pkl --results results/phase8lineperm_xl_zz_random_n8 --redo
python domains/cnot_synth.py compare_phase --file data/phase/zz_random_n8.pkl --topology line --perm \
    --results results/phase8lineperm_xl_zz_random_n8
```

**9 qubits.** A model trained the same way for 35,000 iterations (`models/phase9_line_perm/`) found no circuit for
the complete graph within 10 minutes at any of four settings (100 or 1,000 nodes per iteration, W = 0.8 or 1.0). It
solved only 9 of 30 random interaction graphs (10 each of G(9, p) for p = 0.5, 0.75 and 0.9; `graph.100B_0.6W`, 60 s
each). Its curriculum's step limit stopped at 64, so it never trained on a graph with more than 32 pairs, while the
complete graph has 36. We continued it for 100,000 more iterations twice, with and without `dense` (table in
S1). The model trained with `dense` (`models/phase9_line_perm_dense/`):

| Test set (9 qubits, line, free order) | Lower bound | Per-qubit fans | Cut swap network | Parity Twine (published) | Best classical | **DeepXube** | Best known |
|---|---|---|---|---|---|---|---|
| diagonal Coulomb `zz_all` (1) | 37 | 128 | 107 | 80 | 80 | **56** (about 1 min) | 55 |
| random interaction graphs `zz_random` (100) | 18.98 | 96.08 | 104.12 | – | 94.21 | 52.18 (83/100) | – |
| the same, model trained to 235,000 iterations | 18.98 | 96.08 | 104.12 | – | 94.21 | **50.45 (91/100)** | – |

- **Complete graph:** 56 CNOTs at W = 1.0 with every batch size tried (10 to 1,000 nodes per iteration), and with
  3,000 nodes per iteration at W = 0.9, in 61–168 s. That is 24 below Parity Twine and one above the beam search's 55
  (S6–S7). These searches found four different 56-CNOT circuits, all of depth 37 and all different from the 55.
  Lower weights give 64–65 CNOTs in 6–30 s. Re-searching every second cut point with a beam of 200,000 states (as
  `zz_lns` does) shortens none of the three 56-CNOT circuits we tried. An exact search (a separate C++ solver,
  `research/audit_1203/`) shows that the first 28 and the last 27 CNOTs of one of them are already optimal completions.
  (`zz_tail_opt` supports at most 8 qubits; a claim made with it at 9 qubits was wrong and has been replaced.)
- **Test graphs** (`graph.100B_0.6W`, 60 s each): it solves 83 of the 100. On those, its circuits average 52.18 CNOTs
  against 93.27 for the best line baseline (44% fewer, and at least 21 fewer on every instance), in 9.8 s per
  solved instance.
- **Without `dense`** (`models/phase9_line_perm_long/`, the control, same 135,000 iterations):
  - 59 on the complete graph, at W = 1.0 with 100 or 1,000 nodes per iteration; nothing within 10 minutes at the other
    two settings.
  - 87 of the 100 test graphs, averaging 54.18 CNOTs (42% fewer than the best line baseline). On the 74 graphs both
    models solve, the `dense` model averages 51.51 and the control 52.68. Together they solve 96 of the 100.
  - On the 30 graphs G(9, p): 25 solved, against 29 with `dense` (9 for the 35,000-iteration model). On the 20 denser
    graphs (p = 0.75 and 0.9), 17 solved, against 19 with `dense`.
- **Lesson.** Most of the gain comes from training longer. `dense` adds the dense graphs, including the shorter
  complete-graph circuit, and costs a few sparse ones.
- **Training longer still** (`models/phase9_line_perm_dense_xl/`: the `dense` model continued from 135,000 to 235,000
  iterations, 3.8 h more):
  - It solves **91** of the 100 test graphs, averaging 50.45 CNOTs against 93.78 for the best line baseline on those
    (46% fewer, and at least 20 fewer on every instance), in 5.2 s per solved instance. On the 79 graphs both `dense`
    models solve, it averages 49.63 against 51.87, and together they solve 95 of the 100.
  - It solves all 30 graphs G(9, p), with shorter circuits on average than the 135,000-iteration model at every
    density (for example 60.60 against 68.80 CNOTs at p = 0.9, on the graphs both solve).
  - On the complete graph, however, it gives **60** at every setting tried (100 to 3,000 nodes per iteration,
    W = 0.7–1.0). Its heuristic now heads straight to a goal (61 iterations) along a longer route. So the
    135,000-iteration model is the one for the complete graph (56), and the 235,000-iteration model is the one for the
    test graphs.

```bash
deepxube train --domain cnotphase.9n_line_perm_mix --fn heurv,cnot_resnet.512H_4B_bn --pathfind graph \
    --up path_rl.128sm_100up_40sitrs_lhbl_6p --tr tr_h.500bs_35000maxit_bal --dir models/phase9_line_perm/   # 77 min
cp -R models/phase9_line_perm models/phase9_line_perm_dense      # continue it (README, Section 9)
deepxube train --domain cnotphase.9n_line_perm_mix_dense --fn heurv,cnot_resnet.512H_4B_bn --pathfind graph \
    --up path_rl.128sm_100up_40sitrs_lhbl_6p --tr tr_h.500bs_135000maxit_bal --dir models/phase9_line_perm_dense/   # 4 h
deepxube solve --domain cnotphase.9n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase9_line_perm_dense/heur.pt \
    --pathfind graph.100B_1.0W --file data/phase/zz_all_n9.pkl --results results/phase9dense_zz_all_n9_100B_1.0W --redo
python domains/cnot_synth.py zz_verify --n 9 --circuit results/phase9dense_zz_all_n9_100B_1.0W   # 56 CNOTs, depth 37
deepxube solve --domain cnotphase.9n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase9_line_perm_dense/heur.pt \
    --pathfind graph.100B_0.6W --file data/phase/zz_random_n9.pkl --results results/phase9dense_zz_random_n9 \
    --time_limit 60 --redo
python domains/cnot_synth.py compare_phase --file data/phase/zz_random_n9.pkl --topology line --perm \
    --results results/phase9dense_zz_random_n9
cp -R models/phase9_line_perm_dense models/phase9_line_perm_dense_xl      # continue it again
deepxube train --domain cnotphase.9n_line_perm_mix_dense --fn heurv,cnot_resnet.512H_4B_bn --pathfind graph \
    --up path_rl.128sm_100up_40sitrs_lhbl_6p --tr tr_h.500bs_235000maxit_bal --dir models/phase9_line_perm_dense_xl/   # 3.8 h
deepxube solve --domain cnotphase.9n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase9_line_perm_dense_xl/heur.pt \
    --pathfind graph.100B_0.6W --file data/phase/zz_random_n9.pkl --results results/phase9densexl_zz_random_n9 \
    --time_limit 60 --redo
# the 30 graphs G(9, p) for p = 0.5, 0.75, 0.9 (the p = 0.5 graphs are the first 10 of the test file)
python domains/cnot_synth.py make_phase_insts --n 9 --family zz_random --p 0.9 --num 10 --seed 9 --out g9_p0.9.pkl
```

**10 qubits.** A model trained the same way for 45,000 iterations without `dense` (`models/phase10_line_perm/`) also
found nothing for the complete graph within 10 minutes, at any of four settings. Continued with `dense` to 165,000
iterations (`models/phase10_line_perm_dense/`; 4 data workers instead of 6 to save memory, which only changes the
speed), it solves the complete graph in seconds:

| Test set (10 qubits, line, free order) | Lower bound | Per-qubit fans | Cut swap network | Parity Twine (published) | Best classical | **DeepXube** | Best known |
|---|---|---|---|---|---|---|---|
| diagonal Coulomb `zz_all` (1) | 46 | 162 | 134 | 99 | 99 | **73** (30 s) | 71 |
| random graphs G(10, 0.9) (10) | 41.70 | 156.80 | 133.10 | – | 133.10 | **77.83 (6/10)** | – |
| random graphs G(10, 0.5) (10) | 24.10 | 128.40 | 130.40 | – | 125.50 | 76 (1/10) | – |

- **Complete graph:** 73 CNOTs with 1,000 nodes per iteration (W = 0.8, 0.9 or 1.0; 30–35 s), 75 with 30, 300 or
  2,000 nodes per iteration, and 76 with 100 (3 s, 77 iterations). That is 26 below Parity Twine and two above the
  beam search's 71 (S6–S7). Every one of these circuits stays in the pair model, and the 73 has CNOT depth 41,
  against 56 for the beam search's 71. Re-searching every third cut point of the 73 with a beam of 100,000 states (as
  `zz_lns` does) shortens it to 72 CNOTs at depth 49, one above the beam search's 71. A second pass with other
  tie-breaking and mobility settings finds nothing shorter.
- **Random graphs** (`graph.100B_0.6W`, 60 s each; DeepXube's mean is over the solved instances): on the dense graphs
  (p = 0.9) it solves 6 of 10, with 77.83 CNOTs against 132.50 for the best line baseline on those (41% fewer). On the
  sparser graphs (p = 0.5) it solves only 1 of 10 (76 against 132). Like the 9-qubit `dense` model, it is strongest
  on dense graphs.
- **Training longer helps the random graphs and hurts the complete graph**, as at 9 qubits. On the 100 sparse
  graphs G(10, 0.5) of `data/phase/zz_random_n10.pkl` (whose first 10 are the p = 0.5 graphs above), with
  `graph.100B_0.6W` and 60 s per graph:
  - 300,000 iterations (`models/phase10_line_perm_dense_xl/`, 6.2 h more): 24 of 100 solved (3 of the first 10
    instead of 1), 69.00 CNOTs on average; but only 5 of the 10 dense graphs (instead of 6), and 76 on the complete
    graph at both settings tried (instead of 73).
  - 432,700 iterations (`models/phase10_line_perm_dense_xxl/`, 6.1 h more; stopped at a fixed time): **46 of 100**
    solved, 68.15 CNOTs on average (12 s per graph), and 35 of the 100 relabeled graphs of S5 (300,000
    iterations: 24). It finds no circuit for the complete graph within 10 minutes (`graph.100B_1.0W`).
  - So the 165,000-iteration model is the one for the complete graph (73), and the 432,700-iteration model the one
    for the random graphs. S5 combines both longer-trained models with a greedier search setting.

```bash
deepxube train --domain cnotphase.10n_line_perm_mix --fn heurv,cnot_resnet.512H_4B_bn --pathfind graph \
    --up path_rl.128sm_100up_40sitrs_lhbl_6p --tr tr_h.500bs_45000maxit_bal --dir models/phase10_line_perm/   # 104 min
cp -R models/phase10_line_perm models/phase10_line_perm_dense      # continue it (README, Section 9)
deepxube train --domain cnotphase.10n_line_perm_mix_dense --fn heurv,cnot_resnet.512H_4B_bn --pathfind graph \
    --up path_rl.128sm_100up_40sitrs_lhbl_4p --tr tr_h.500bs_165000maxit_bal --dir models/phase10_line_perm_dense/   # 5.7 h
deepxube solve --domain cnotphase.10n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase10_line_perm_dense/heur.pt \
    --pathfind graph.1000B_0.9W --file data/phase/zz_all_n10.pkl --results results/phase10dense_zz_all_n10_1000B_0.9W --redo
python domains/cnot_synth.py zz_verify --n 10 --circuit results/phase10dense_zz_all_n10_1000B_0.9W   # 73 CNOTs, depth 41
# the 20 random graphs: p = 0.5 and 0.9
python domains/cnot_synth.py make_phase_insts --n 10 --family zz_random --p 0.9 --num 10 --seed 10 --out g10_p0.9.pkl
cp -R models/phase10_line_perm_dense models/phase10_line_perm_dense_xl      # continue it again, twice
deepxube train --domain cnotphase.10n_line_perm_mix_dense --fn heurv,cnot_resnet.512H_4B_bn --pathfind graph \
    --up path_rl.128sm_100up_40sitrs_lhbl_6p --tr tr_h.500bs_300000maxit_bal --dir models/phase10_line_perm_dense_xl/   # 6.2 h
cp -R models/phase10_line_perm_dense_xl models/phase10_line_perm_dense_xxl
deepxube train --domain cnotphase.10n_line_perm_mix_dense --fn heurv,cnot_resnet.512H_4B_bn --pathfind graph \
    --up path_rl.128sm_100up_40sitrs_lhbl_4p --tr tr_h.500bs_450000maxit_bal --dir models/phase10_line_perm_dense_xxl/   # stopped after 6.1 h
deepxube solve --domain cnotphase.10n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase10_line_perm_dense_xxl/heur.pt \
    --pathfind graph.100B_0.6W --file data/phase/zz_random_n10.pkl --results results/phase10densexxl_zz_random_n10 \
    --time_limit 60 --redo                                                                     # 46 of 100
```


## S5 Compiler comparison, details

The line baselines of S4 are our own implementations. We also compiled every graph of the 3–10-qubit test files
(100 random graphs G(n, 0.5) per size) with standard compilers, in separate environments that this project does not
need: Qiskit 2.6.2, pytket 2.18.5, and 2QAN (py2qan 0.0.3); the scripts are in `research/` (`baselines_graphs.py`,
`baselines_extra.py`, `baselines_2qan.py`, `baselines_our_layout.py`, `swap_bestof.py`). Each pair gets a random
angle, which does not change the CNOT count. Every DeepXube circuit is replayed by simulation before it is counted, and all
1,998 circuits behind the tables below were also checked as full unitaries (largest error 1.5·10⁻¹⁴). All methods may end
in any qubit order. Two differences remain: the compilers are general tools that take seconds per graph, while
DeepXube was trained for this problem (hours, README, Section 9) and gets up to 60 s per run on the Mac GPU; and the compilers may
use any one-qubit gates, DeepXube only Rz.

- **The same problem as DeepXube:** qubit *i* starts on wire *i*, and any final order is allowed. The compiler
  result is the best, per instance, of five compilers kept to this initial order: Qiskit's level-3 transpiler (best of
  4 seeds), Qiskit's swap-strategy router for commuting gates (best of 5 runs, since its routing is not
  deterministic), Qiskit with Rustiq synthesis, TKET `GreedyPauliSimp`, and **2QAN** (Lao & Browne 2022; best of 5
  seeds). 2QAN was built for exactly these layers of commuting two-qubit terms: it reorders the terms, routes with
  SWAPs and merges a SWAP with the ZZ term on the same pair. It has the lowest average of the five from 4 qubits on (at
  3 qubits Rustiq does: 3.56 against 3.62).
- **A free initial order:** compilers normally also choose the wire each qubit starts on, which is an easier problem.
  To give DeepXube the same freedom, a simple classical layout step relabels each graph's qubits so that interacting
  qubits sit close together on the line (a minimum-linear-arrangement local search, `research/relabel.py`). The same
  model then solves the relabeled instance (`data/phase/zz_random_n{3,...,10}_relabeled.pkl`; `info["perms"]` holds
  each instance's layout), and DeepXube's count is the shorter of its two circuits. The compilers get every
  advantage: the compiler result is the best of eight compilers that choose their own layout (Qiskit level 3; TKET
  `FullPeepholeOptimise`, `PauliSimp`, `GreedyPauliSimp`, and its architecture-aware synthesis `AASRouting` with two
  settings; Qiskit with Rustiq; 2QAN), run on the given graph and five of them again on our relabeled graph, and of
  the five compilers above kept to our layout. Our relabeled graph helps them a lot: started from it, TKET's
  `AASRouting` is the best compiler at 9 and 10 qubits.
- **DeepXube's count per instance** is the best of its runs, as a compiler takes the best of several seeds: the
  default search of S4 and `graph.100B_1.0W` (W = 1.0 weighs the path cost fully) for 3–8 qubits (at 6–8
  qubits also `graph.1000B_1.0W`); at 9 and 10 qubits also the greedier `graph.100B_0.3W` (W = 0.3 finds a circuit
  more often, but a longer one) and re-searching the end of each circuit (below), and at 10 qubits both
  longer-trained models and `graph.100B_0.15W` on the graphs still unsolved.

DeepXube solves every graph up to 9 qubits in both orders, and at 10 qubits 99 of the 100 with the same order and all
100 with a free order. Means are over the instances DeepXube solves, with the compilers on the same instances.
"Optimal on" compares with the exact optimum of each graph. The optima come from layered IDA* (S6–S7). At 3–5 qubits
they are confirmed by the SAT encoding of S6–S7 (CaDiCaL) and by a separate C++ solver that uses only the trivial bound
"one term per CNOT" (600 instances, 228 of them distinct within their file). At 6 qubits layered IDA* finds 90 of the 100 optima
(it runs out of memory on 10) and the C++ solver all 100; they agree wherever both finish. At 7 qubits the same C++ solver (with Φ, up to 45 million states per graph) was tried on the graphs with the shortest DeepXube circuits. With the given start order it proves 21 of 54 tried optimal, finds a circuit one CNOT shorter on 1 and reaches the state limit on 32; on the relabeled graphs it proves 50 of 50 tried optimal. The other graphs were not tried.

- **3–8 qubits:** DeepXube is never longer than the best compiler on any of the 600 graphs. With the same fixed
  order it uses 2%, 11%, 21%, 25%, 30% and 34% fewer CNOTs, with a free order 2%, 7%, 12%, 16%, 24% and
  29% fewer. The margin grows with size. At 3–5 qubits it is optimal on every graph in both orders; 2QAN is optimal on
  94, 52 and 12 of the 100 (3%, 15% and 26% above the optimum on average), Qiskit (level 3 and swap strategy) on 75, 36
  and 7 (14%, 28% and 50% above). (At 3 and 4 qubits the 100 graphs are 8 and 53 distinct ones.)
- **9 qubits:** 25% fewer than the best compiler with the same order (longer on 2 of the 100 graphs, both against
  2QAN) and 20% fewer with a free order (longer on 6). With 2QAN's circuits as extra starts (next bullets), 27%
  fewer with the same order and never longer.
- **10 qubits:** here the heuristic is the limit. With the default search the 300,000-iteration model solves 24 of
  the 100 graphs and the 432,700-iteration model 46 (S4). Taking the best of both models with
  `graph.100B_0.6W` and the greedier `graph.100B_0.3W`, then `graph.100B_0.15W` on the graphs still unsolved, and
  finally re-searching the last 35% and 60% of every circuit with `graph.100B_0.8W` (`research/lns_learned.py`; 31
  and 51 circuits get shorter), DeepXube solves 99 graphs with the same order and all 100 with a free order. It uses
  11% fewer CNOTs than the best compiler with the same order and 16% fewer than the best compiler with its own
  layout, but it is longer on 21 and 11 graphs (where only a greedy setting found a circuit), and with a free order it
  is only 6% below the strictest bar, TKET's `AASRouting` started from our relabeled graph (longer on 29).
- **As a post-optimizer at 10 qubits:** re-searching the last 40% and 70% of 2QAN's circuits the same way shortens
  98 of its 100 circuits (7% fewer CNOTs, never longer; at 9 qubits all 100, 14% fewer). With the better of the two
  circuits per graph (second 10-qubit row), DeepXube is 16.5% below the best compiler with the same order and never
  longer, 18% below the best compiler with its own layout (longer on 3), and 8% below the strictest bar (longer on
  23).
- **Against Qiskit alone** (the earlier comparison): with the same order, DeepXube uses
  12%, 22%, 33%, 38%, 44%, 47%, 41% and 29% fewer CNOTs than the better of Qiskit level 3 and Qiskit's swap strategy
  for 3–10 qubits (longer only on 4 ten-qubit graphs; with 2QAN's circuits as extra starts 33% and never longer);
  with a free order, 4–46% fewer than Qiskit level 3 with its own layout (longer only on 2 ten-qubit graphs).
- **The same layout on both sides:** given the initial order chosen by the relabeling step, the five compilers kept
  to it need as many or more CNOTs than with their own layout, and DeepXube's relabeled circuits use 2%, 11%, 24%,
  29%, 36%, 40%, 29% and 14% fewer than the best of them for 3–10 qubits. They are longer on 1 graph at 9 qubits and
  14 at 10 qubits (never, with 2QAN's circuits as extra starts: 17% fewer). So DeepXube's lead comes from the search,
  not from the layout step.
- With the fixed initial order, our line baselines of S4 are close to Qiskit level 3 (for example 32.39,
  69.81 and 94.21 against 31.36, 69.43 and 94.69 at 6, 8 and 9 qubits). So the comparisons with the best classical
  method in S2–S4 also hold against Qiskit.

```bash
deepxube solve --domain cnotphase.8n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase8_line_perm_xl/heur.pt \
    --pathfind graph.100B_0.6W --file data/phase/zz_random_n8_relabeled.pkl \
    --results results/phase8lineperm_xl_zz_random_n8_relabeled --time_limit 60 --redo
python domains/cnot_synth.py compare_phase --file data/phase/zz_random_n8_relabeled.pkl --topology line --perm \
    --results results/phase8lineperm_xl_zz_random_n8_relabeled
# the greedier setting at 10 qubits (the other runs use the settings listed above)
deepxube solve --domain cnotphase.10n_line_perm --fn heurv,cnot_resnet.512H_4B_bn,models/phase10_line_perm_dense_xl/heur.pt \
    --pathfind graph.100B_0.3W --file data/phase/zz_random_n10.pkl --results results/phase10densexl_zz_random_n10_0.3W \
    --time_limit 60 --redo
```


## S6 Exact and search methods

**Method.** In the `cnotphase` domain with `line` and `perm` (any final order), a shortest path *is* a clean circuit with the
fewest CNOTs among CNOT + Rz circuits without extra qubits.

Exact search becomes feasible with a stronger admissible bound, the potential
Φ = (pending terms) + (wires not yet in a final state), plus 1 if all wires are final but terms are pending. A CNOT
changes one wire. Either it applies a term, after which that wire holds a non-final parity, or it fixes at most one
wire. If all wires are final, any CNOT makes a wire non-final. So Φ drops by at most 1 per CNOT and is 0 at the goal.

The search is iterative deepening on f = g + Φ, run as numpy breadth-first layers over 64-bit state codes
(`phase_layered_optimal`). Each optimum is *certified* by exhausting every cheaper circuit; for example, 1.3 million
states show that no 22-CNOT circuit exists on 6 qubits. Every reported circuit is checked by simulation.

The bound was verified on all 828,807 reachable states of 39 small instances, by exact cost-to-go from reverse BFS, and
again by a second program on 1,487,844 states of 33 other instances (with it, the bound of S1 that the network
uses). The solver agrees with plain BFS and A* on 77 instances (`selftest` repeats part of this). Before the new bound, A*
ran out of memory at 5 qubits. With it, 6 qubits takes 9 seconds.

```bash
python domains/cnot_synth.py compare_phase --file data/phase/zz_all_n6.pkl --topology line --perm --layered
```

For all pairs with any final order, relabeling the logical qubits is also a symmetry: it maps the term set, the
goal set and every CNOT to themselves. `zz_all_optimal_symmetric` keeps one canonical state per class (the columns of
*A* sorted, which is unique because *A* is invertible), with 7- and 8-qubit states packed into exact 128-bit keys (it
refuses more than 8 qubits, where the key would overflow).

This cuts the states about 3× at 6 qubits, and it finds the 6-qubit all-to-all optimum with any order (20) in 145 s.
At 7 qubits it proves that **no line circuit with 30 or fewer CNOTs exists**. The last pass exhausts 31.7 million
canonical states in 156 s.

Before trusting a negative result from new code, we checked the 7- and 8-qubit machinery. Started from intermediate
states of known circuits, the solver always finds a completion at least as short, rebuilds it correctly, and returns
the same optimum after a random relabeling of the qubits.

**Independent check by SAT.** A separate research script (`research/sat_check.py`, outside `domains/cnot_synth.py` and sharing no
code with it) encodes "a line circuit with at most L CNOTs that applies every term and ends in a qubit permutation" as
a SAT problem and solves it with PicoSAT (`pycosat`, which ships with conda) or CaDiCaL. Its symmetry breaking is sound:
adjacent CNOTs on disjoint wires or with the same control are put in a fixed order. It also adds Φ as a redundant counting
constraint. It confirms the optima 5, 9 and 15 for 3–5 qubits: no circuit with one CNOT fewer exists, and it finds a
circuit with the optimum, checked by a separate simulation. The 5-qubit proof takes 5 s. At 6 qubits the SAT solver gave no
answer within hours, and we count that as no information.

**Second independent check (C++).** `research/audit_1203/exact.cpp` is a new solver in another language with another data
structure (a 128-bit hash set). With *only* the trivial bound "pending terms" and no Φ it gives 2, 5, 9, 15 for 2–5 qubits.
With Φ it gives 23 at 6 qubits and exhausts every circuit with at most 30 CNOTs at 7 qubits, with exactly the same numbers of
states as the Python solver (1,853,387 and 31,698,097). It also gives the fixed, reversed, ring and all-to-all optima of
this section.

**Pair model.** Every optimal circuit we found keeps each wire holding a single variable or a pair xₐ ⊕ x_b. For 5
and 6 qubits this holds for *all* optimal circuits: the states on optimal circuits (72 and 526 canonical states,
enumerated by `zz_mindepth`) never leave this pair model. Restricted to it, exact search finds the 7-qubit optimum
by itself, 31 CNOTs with 11.4 million states in about a minute. The learned search is not restricted to the pair
model, yet every circuit of 43–45 CNOTs it found at 8 qubits, of 56–59 at 9 and of 73–76 at 10 stays in it. Only
its weaker circuits leave it: 51 and 55 CNOTs at 8 qubits, 64 and 65 at 9 (each has a wire holding three
variables).

**One bridge wire.** In every optimal circuit for n ≤ 7, one middle wire creates all the cross pairs between the two
halves, while its neighbours hold the within-half pairs it needs. An exact search restricted to such "bridge" circuits
reproduces the optima for n = 4–7. At 8 qubits it proves that no bridge circuit has fewer than 43 CNOTs (about 100
million canonical states for each balanced split, stored on disk). The structure behind every small optimum stops
paying off at 8 qubits. These runs used research scripts outside `domains/cnot_synth.py`.

**Beam search for 8–12 qubits.** `zz_beam` runs the same layered search with the same exact pruning (g + Φ ≤ bound) in
the pair model, but keeps only the best `--beam` canonical states per layer. States are ranked by Φ minus half the
number of CNOTs that would apply a pending term right away. Any circuit it returns is verified, so it is an upper
bound; a failure proves nothing. It finds the exact optima for 5–7 qubits in seconds (31 at 7 qubits with 10,000
states per layer, 2 s). It works for up to 16 qubits: from 12 qubits on, the pending pairs no longer fit one 64-bit
word, and `_ZZSpaceWide` stores them in several.

**Re-searching parts of a circuit.** `zz_lns` keeps the first k CNOTs of a circuit and asks `zz_beam` for a completion
that makes the whole circuit at least one CNOT shorter. It tries every cut point k, and also the reversed circuit,
which is valid too: it visits the same states with the qubits relabeled. So it can rewrite both endings. This shortened
our 10- and 11-qubit circuits from 74 to 71 and from 96 to 90 CNOTs,
and it gave 114 at 12 qubits, 137 at 13, 162 at 14 and 192 at 15.
Each larger size started from the next smaller circuit plus a beam completion of the new qubit's pairs
(`zz_beam --prefix`). From the 7-qubit construction (37 CNOTs) it reaches the optimum, 31.

```bash
python domains/cnot_synth.py zz_exact --n 7 --pair                          # 31, pair model (~1 min)
python domains/cnot_synth.py zz_beam --n 8 --bound 43 --beam 100000         # 43 CNOTs (~1 min)
python domains/cnot_synth.py zz_beam --n 9 --bound 58 --beam 100000         # 56 CNOTs (~2.5 min)
python domains/cnot_synth.py zz_beam --n 9 --bound 55 --beam 1000000        # 55 CNOTs (~15 min, ~2 GB)
python domains/cnot_synth.py zz_beam --n 10 --bound 85 --beam 100000 --out n10.pkl   # 74 CNOTs (~5 min)
python domains/cnot_synth.py zz_lns --circuit n10.pkl --beam 100000 --out n10_lns.pkl  # shorter (71 for ours; hours)
python domains/cnot_synth.py zz_beam --n 12 --bound 125 --beam 20000 --prefix data/zz_line_best/n11_90cnot.pkl \
    --drop 10 --out n12.pkl                                  # grow 11 -> 12 qubits, then run zz_lns on it
python domains/cnot_synth.py zz_verify --circuit data/zz_line_best/*.pkl    # best circuits for 3-15 qubits
python domains/cnot_synth.py zz_construct --n 50 --n_min 3                  # the construction, verified for each n
python domains/cnot_synth.py zz_mindepth --n 6 --bound 23                   # minimum depth 18 among 23-CNOT circuits
```

**Optimal among path circuits.** A separate exact search over circuits of this path form shows that (n − 1)² + 1 is
  the best any of them can do for n ≤ 8 (a research script, run once). The much smaller optima above (31 instead of 37 at 7
  qubits) need general tree-shaped wire contents.


## S7 Results and findings

**Results.** CNOTs to apply all n(n−1)/2 ZZ terms. Swap networks and Parity Twine end reversed:

| Qubits n | Swap network | Parity Twine 𝒢₂ (n² − 1) | **Line, any order: exact optimum** | n² − 3n + 5 | Line, own wires: exact | All-to-all: exact | Gray-synth (all-to-all) | DeepXube |
|---|---|---|---|---|---|---|---|---|
| 3 | 9 | 8 | **5** | 5 | 6 | 5 | 5 | |
| 4 | 18 | 15 | **9** | 9 | 10 | 9 | 9 | 9 (line, UCS) |
| 5 | 30 | 24 | **15** | 15 | 16 | 14 | 14 | |
| 6 | 45 | 35 | **23** | 23 | 24 | 20 | 20 | 23 (line), 20 (all-to-all) |
| 7 | 63 | 48 | **31** | 33 | ≤ 34 | ≤ 27 | 27 | **31** (line) |
| 8 | 84 | 63 | **39–43** | 45 | ≤ 46 | 29–35 | 35 | **43** (line), 35 (all-to-all) |
| 9 | 108 | 80 | **≤ 55** | 59 | ≤ 60 | – | 44 | 56 (line) |
| 10 | 135 | 99 | **≤ 71** | 75 | ≤ 80 | – | 54 | 73 (line) |
| 11 | 165 | 120 | **≤ 90** | 93 | – | – | 65 | – |
| 12 | 198 | 143 | **≤ 114** | 113 | – | – | 77 | – |
| 13 | 234 | 168 | **≤ 137** | 135 | – | – | 90 | – |
| 14 | 273 | 195 | **≤ 162** | 159 | – | – | 104 | – |
| 15 | 315 | 224 | **≤ 192** | 185 | – | – | 119 | – |

For 8–15 qubits the line values are verified circuits from `zz_beam` and `zz_lns` (upper bounds). At 8
qubits, exact search rules out 38 or fewer CNOTs in general and 40 or fewer among pair-model circuits. Both
bounds come from a disk-based version of `zz_exact` outside `domains/cnot_synth.py`:
- the general bound: 500 million canonical states, 101 minutes;
- the pair-model bound: 454 million states, 77 minutes.

The disk-based version reproduces the in-memory state counts exactly at bounds 34 and 35. So a better 8-qubit circuit
than 43 would need 41 or 42 CNOTs in the pair model, or 39–42 CNOTs outside it. The circuits are in
`data/zz_line_best/`. For comparison, the construction for every n gives
(n − 1)² + 1 = 5, 10, 17, 26, 37, 50, 65, 82, 101, 122, 145, 170, 197 for n = 3–15.

**Findings.**
1. **If the qubits need not be reversed, far fewer CNOTs are enough.** With any final order the optimum is 31 CNOTs on 7
   qubits and 23 on 6, against 48 and 35 for Parity Twine (which reverses). Back on their own wires, 3–6 qubits need 6, 10,
   16 and 24 against 8, 15, 24 and 35. For 8–12 qubits our circuits use 43, 55, 71, 90 and 114 CNOTs (any order) against 63,
   80, 99, 120 and 143 (reversed). Under the reversed end state itself we have no improvement.
2. **Small cases suggest a formula that is false.** For n = 3–6 the optimum is exactly
   n² − 3n + 5 = n(n−1)/2 + (n−1) + (n−3)(n−4)/2. Every optimal circuit we found for those sizes has the same anatomy:
   - one CNOT per term, each creating a new pair parity;
   - (n−3)(n−4)/2 routing CNOTs;
   - a final clean-up ladder CX(0,1) CX(1,2) … CX(n−2,n−1), which decodes a "spanning line" of pair parities.

   Exact search alone would suggest the formula for all n. **The learned heuristic refuted it.** At 7 qubits DeepXube
   found a 31-CNOT circuit, two below the formula's 33, and exact search then proved 31 optimal. The optima 5, 9, 15,
   23, 31 grow by 4, 6, 8, 8: the increments stop growing at n = 7, so the quadratic pattern breaks.
3. **Returning to the own wires costs exactly one more CNOT** for n = 3–6: 6, 10, 16, 24 (at 7 qubits our best is 34, three
   more, from a short search). **Reversing costs far more:** 8, 15, 24 for n = 3–5. A ring (a line plus one link
   between its ends) does not help at these sizes either: its optima are also 5, 9, 15, 23
   (`zz_exact --topology ring`).
4. **All-to-all hardware:** for n ≤ 6 our exact search (any final order) gives n(n−1)/2 + n − 1, one CNOT per term plus
   n − 1 to clean up. Gray-synth reaches it, with every qubit back on its own wire, and DeepXube matches it. This is a known result for every n: Cao et al. (2025) prove
   that chordal graphs, including the complete graph, need and reach exactly m + n − 1 CNOTs (m terms, identity
   output).
5. **Learning finds, exact search certifies.**
   - At 7 qubits the unrestricted exact search could not have produced the optimal circuit on this laptop. Proving
     that 30 is impossible already took 31.7 million canonical states, and the pass that contains a 31-CNOT circuit
     would be about 4 times larger, more than 8 GB of memory can hold.
   - DeepXube found an optimal circuit in 5 s with 1,000 nodes per iteration (100 nodes per iteration give 32 in
     1 s), and the admissible bound proved it optimal.
   - Studying these optimal circuits revealed the pair model. With that restriction, exact search finds 31 by itself
     in about a minute.
   - At 8 qubits the model trained for 150,000 iterations finds 43 in 1 s, 20 below Parity Twine and equal to the
     best circuit from the beam search. The exact search proves at least 39, so the 8-qubit optimum is still open.
   - At 9 qubits a model trained with dense interaction graphs (`dense`) finds 56 in about a minute, one above the
     beam search's 55 and 24 below Parity Twine (S4). At 10 qubits the same recipe (165,000 iterations with
     `dense`) gives 73 in 30 s, two above the beam search's 71 and 26 below Parity Twine.
6. **Depth.** `zz_mindepth` computes the exact minimum CNOT depth among count-optimal circuits: 9, 13 and 18 for 4–6
   qubits, and 26 at 7 qubits within the pair model (Parity Twine: 12, 16, 20, 24). One extra CNOT buys depth:
   10 CNOTs reach depth 8 on 4 qubits, 16 reach depth 12 on 5 qubits and 24 reach depth 16 on 6 qubits, shallower than
   Parity Twine with far fewer CNOTs. Our 8–15-qubit beam-search circuits were not optimized for depth (37–88).
   The learned search does not optimize depth either, yet at equal or nearly equal CNOT count its circuits are
   shallower (all verified, from the runs in S4):
   - 8 qubits: 43 CNOTs at depth 35 (the beam search's 43 has depth 37), 44 at depth 31 and 45 at depth 30;
   - 9 qubits: 56 CNOTs at depth 37 and 59 at depth 32 (the beam search's 55 has depth 42). The 59-CNOT circuit has
     Parity Twine's depth, 4n − 4 = 32, with 21 fewer CNOTs;
   - 10 qubits: 73 CNOTs at depth 41 and 76 at depth 40 (the beam search's 71 has depth 56);
   - for comparison, the construction gives 50 CNOTs at depth 24 (8 qubits), 65 at depth 28 (9 qubits) and 82 at
     depth 32 (10 qubits).
7. **How does the optimum grow?** Beyond one CNOT per term plus the n − 1 clean-up CNOTs, the exact optima need 0, 0,
   1, 3 and 4 more CNOTs for n = 3–7, and our 8–15-qubit circuits need at most
   8, 11, 17, 25, 37, 47, 58 and 73 more. For every n the construction bounds the optimum by (n − 1)² + 1.
   Whether the optimum stays near n²/2 (one CNOT per term, as on all-to-all hardware) or grows like Parity Twine's
   n² is open. At 10–15 qubits our circuits are 11, 11, 8, 8, 8 and 5 CNOTs below the
   construction. Re-searching parts of these circuits kept shortening them during the last runs, so they are
   probably still above the optima.

**Against standard compilers.** We compiled the same block (random angles, n qubits on a line, free final order) in
a separate environment (Qiskit 2.6.2, pytket 2.18.5). The script is `research/baselines.py`; it is not needed to run
this project. Four compilers were tried:
- Qiskit's level-3 transpiler;
- Qiskit's swap-strategy router for commuting gates;
- TKET with `FullPeepholeOptimise` and then routing;
- the same TKET passes after `PauliSimp`.

The Qiskit swap strategy varies by a few CNOTs from run to run, so the table gives each compiler its best of 16 runs:

| Qubits n | 4 | 6 | 8 | 10 | 12 | 15 |
|---|---|---|---|---|---|---|
| Qiskit (best) | 15 | 41 | 81 | 130 | 191 | 307 |
| TKET (best) | 24 | 54 | 99 | 156 | 375 | 433 |
| Parity Twine (n² − 1) | 15 | 35 | 63 | 99 | 143 | 224 |
| **Ours** | **9** | **23** | **43** | **71** | **114** | **192** |

Our circuits use 37–47% fewer CNOTs than Qiskit's best for 4–15 qubits. Here the end states match: Qiskit, TKET and our
circuits may end in any order. (Parity Twine ends reversed.)

**How large are these blocks in molecules?** In a double-factorized Trotter step, each "leaf" of the two-electron operator
is an orbital rotation followed by exp(−it (Σₚ fₚ nₚ)²), one all-pairs ZZ block on the N spin-orbital qubits (fewer pairs if
some fₚ are zero, which we do not exploit). The leaf counts below come from PySCF (`research/chemistry.py`, same separate
environment). They use STO-3G, near-equilibrium geometries and a simple truncation: leaves with an eigenvalue above 10⁻³
Hartree are kept. **These are gate counts of the diagonal blocks only, not a simulation of the molecules.**

| Molecule | Qubits N | Leaves L | CNOTs in the diagonal blocks: Parity Twine (ends reversed) | Ours, any final order | Ours, own wires |
|---|---|---|---|---|---|
| H₂ | 4 | 3 | 45 | 27 | **30** |
| LiH | 12 | 18 | 2,574 | 2,052 | – |
| BeH₂ | 14 | 22 | 4,290 | 3,564 | – |
| H₂O | 14 | 23 | 4,485 | 3,726 | – |
| N₂ | 20 | 34 | 13,566 | 12,308 (construction) | – |

The orbital rotations between leaves are not counted. They follow directly after Parity Twine (reversed order) and after an
"own wires" circuit. After an "any order" circuit the qubits would first have to be routed back, at a cost this table
leaves out, so the "any order" column is what the diagonal blocks cost **by themselves**, not a saving for a whole Trotter
step. We did not search for own-wires circuits beyond 10 qubits.

*Caveats.*
- **Depth.** Swap networks and Parity Twine guarantee linear depth for every n; our circuits minimize CNOT count, and
  depth only through Finding 6.
- **Size.** The exact claims stop at 7 qubits. For 8–15 qubits we have verified circuits (upper bounds), and at 8
  qubits a lower bound.
- **End state.** Most counts allow any final order. See the table at the start of this section before comparing them with a
  circuit that ends reversed or in the original order.
- **Run once.** The 8-qubit lower bounds (39 in general, 41 in the pair model, 43 for bridge circuits) and the path-circuit
  optimum come from long runs of research scripts that were not repeated with a second program.
- **Novelty.** "Not aware of published exact optima" means we searched and found none. It is not a proof that none exist, and
  the README claims no state of the art beyond the comparisons it shows.


## S8 Circuits

An optimal 7-qubit circuit (31 CNOTs; found by DeepXube, certified optimal by exact search; wires 0–6 on a line; `*`
marks a CNOT that puts a new pair parity on its target wire, where that term's Rz is applied):

```
CX(5,6)* CX(4,5)* CX(5,4) CX(3,4)* CX(2,3)* CX(1,2)* CX(2,3)* CX(4,3)* CX(2,3)* CX(0,1)* CX(1,2)* CX(2,3)* CX(4,3)*
CX(5,4)* CX(4,5) CX(4,3)* CX(6,5)* CX(5,4)* CX(4,3)* CX(2,3)* CX(1,2) CX(2,3)* CX(4,3)* CX(2,3)* CX(0,1) CX(5,4)
CX(1,2) CX(2,3) CX(3,4) CX(4,5) CX(5,6)
```

An optimal 6-qubit circuit (23 CNOTs; wires 0–5 on a line; `*` marks a CNOT that puts a new pair parity on its target
wire, where that term's Rz is applied):

```
CX(4,5)* CX(3,4)* CX(2,3)* CX(3,4)* CX(4,5)* CX(1,2)* CX(3,2)* CX(0,1)* CX(1,2)* CX(2,3)* CX(4,3)* CX(5,4)
CX(4,3)* CX(2,3)* CX(1,2) CX(2,3)* CX(4,3)* CX(2,1)  |  CX(0,1) CX(1,2) CX(2,3) CX(3,4) CX(4,5)
```

Optimal circuits for 3–5 qubits:
- 3 qubits: `CX(1,2)* CX(0,1)* CX(2,1)* | CX(0,1) CX(1,2)`
- 4 qubits: `CX(2,3)* CX(1,2)* CX(0,1)* CX(1,2)* CX(3,2)* CX(1,2)* | CX(0,1) CX(1,2) CX(2,3)`
- 5 qubits: `CX(3,4)* CX(2,3)* CX(3,4)* CX(1,2)* CX(0,1)* CX(1,2)* CX(3,2)* CX(4,3) CX(3,2)* CX(1,2)* CX(3,2)* | CX(0,1) CX(1,2) CX(2,3) CX(3,4)`
