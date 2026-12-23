# Core raw results

Compact evidence for the main claims of `README.md`, copied from the project's result folders. The only change: in the first line of each `output.txt` (the command),
local folder paths were shortened to `deepxube` and relative result folders. Larger raw results, training logs, the independent
C++ solver and the research scripts are not in this repository (available on request).

| Folder / file | Supports | Produced by |
|---|---|---|
| `same70_cpu/` (`learned_n5`...`learned_n8`, `ucs_n5`...`ucs_n8`, `summary.json`) | Section 4.1: learned heuristic vs. uniform cost search on the same 70 targets, same CPU | `deepxube solve` (DeepXube `150e404`, `NO_MPS=1`); each folder has `results.pkl` (every solution) and `output.txt` (command and log) |
| `ablation_lb_cpu/` | Section 4.1: A* guided by the lower bound LB alone (the trained network with its output layer set to a constant, so that h = LB) | `deepxube solve`, same targets, search and budget |
| `exact_search/exact_zz7_line_log.txt`, `exact_zz7_line_bound30_log.txt` | Section 6: no 7-qubit line circuit with 30 or fewer CNOTs (completed passes; "optimum None" only means the search stopped at the requested bound) | `zz_exact` in `domains/cnot_synth.py` |
| `exact_search/exact_zz8_line_log.txt`, `full_disk_n8_b38_full.txt`, `pair_disk_n8_b40_full.txt` | Section 6: 8-qubit lower bounds (39 in general, 41 in the pair model; single disk-based runs) | `zz_exact` and the disk-based research script |
| `exact_search/out_all_pairs.txt`, `out_n7.txt` | Section 6: the same optima from an independent C++ solver (any order, own wires, reversed, ring, all-to-all) | `research/audit_1203/exact.cpp` (in the supplement) |
| `exact_search/sat_log.txt`, `sat_log_cadical.txt` | Section 6: SAT certificates for 3-5 qubits; no answer at 6 qubits | `research/sat_check.py` (in the supplement) |
| `exact_search/random_opt.json`, `random_opt7.json`, `out_random_opt7.txt` | Section 4.4: exact optima of the random interaction graphs (3-6 qubits all; 7 qubits partial) | the C++ solver |
| `verification/out_unitary.txt`, `out_construct.txt`, `out_qiskit.txt`, `out_table84.txt` | Section 5: circuits checked as full unitaries, negative controls, the construction and Parity Twine, Qiskit equivalence | audit scripts (in the supplement) |
| `verification/out_replay.txt`, `out_bounds.txt`, `out_overestimate.txt`, `out_greedy.txt`, `fixed_order.json` | Sections 2.6, 2.2, 4.2: replay of all solutions, admissibility of the bounds, overestimation of h, greedy baseline, own-wire circuits | audit scripts (in the supplement) |

`results.pkl` files are Python pickles: open only files you trust, from the project folder (so that `domains.cnot_synth` can be imported).
