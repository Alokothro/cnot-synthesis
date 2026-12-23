"""CNOT circuit synthesis as a DeepXube pathfinding domain (CSCE 580 graduate project).

Domain
------
A circuit built only from CNOT gates on n qubits maps every basis state |x> (x in GF(2)^n) to |A x>, where A is an
invertible n x n binary matrix (A in GL(n, 2)). Row i of A is the parity (XOR of input bits) that qubit i holds after
the circuit. Appending CNOT(c -> t) adds row c into row t (mod 2), i.e. A <- E_{t,c} A.

* State:  the matrix A implemented by the circuit built so far (the empty circuit is the identity).
* Goal:   a target matrix G. With the `perm` option the goal is reached by any row permutation of G, because a final
          permutation of the qubits can be absorbed for free by relabeling them (a partially specified goal).
* Action: CNOT(c, t) for every ordered qubit pair allowed by the hardware coupling graph (full, line, or ring).
* Cost:   1 per CNOT, so a shortest path is a CNOT-count-optimal circuit for G.

Heuristic input
---------------
The cost-to-go depends only on the transform that is still missing. From state A we need a circuit C with C A = G,
i.e. C = G A^-1. CNOTs are self-inverse, so d(C) = d(C^-1) = d(A G^-1). The network is therefore given
X = A G^-1 (cheap, because G^-1 is precomputed once per goal) together with X^-1. A CNOT changes exactly one row of X
and exactly one column of X^-1. This gives an admissible lower bound, which the custom network `cnot_resnet` builds
into its output.

Command line tools (instances, classical baselines, exact BFS, result comparison): run from the project root
    python domains/cnot_synth.py --help
"""
if __name__ == "__main__":
    # Re-import this file as `domains.cnot_synth` (the module name DeepXube uses) so that the states/goals pickled by
    # the command line tools below can be loaded by `deepxube solve` and `deepxube viz`.
    import importlib as _importlib
    import os as _os
    import sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    _importlib.import_module("domains.cnot_synth").run_cli()
    _sys.exit(0)

from typing import List, Tuple, Optional, Dict, Any, Type, Sequence
import argparse
import itertools
import os
import pickle
import re
import sys
import time

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn, Tensor
import torch.nn.functional as F

from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap

from deepxube.base.factory import DelimParser
from deepxube.base.domain import (State, Action, Goal, NextStateNPActsEnumFixed, StartGoalWalkable, StateGoalVizable,
                                  StringToAct)
from deepxube.base.nnet_input import FlatIn, HasFlatSGActsEnumFixedIn, HasFlatSGAIn
from deepxube.base.nnet import HeurNNet
from deepxube.factories.domain_factory import domain_factory
from deepxube.factories.nnet_factory import deepxube_nnet_factory
from deepxube.pytorch.pytorch_models import FullyConnectedModel, ResnetModel, OneHot


ROW_DTYPE = np.uint16  # each matrix row is stored as a bitmask: bit j of rows[i] is A[i, j]
MAX_QUBITS = 16
LB_INPUT_IDX = 2  # index of the lower-bound array in the neural network input list


# ---------------------------------------------------------------------------------------------------------------------
# GF(2) linear algebra on batches of matrices stored as bitmask rows, shape (B, n)
# ---------------------------------------------------------------------------------------------------------------------
def identity_rows(n: int) -> NDArray:
    return (ROW_DTYPE(1) << np.arange(n, dtype=ROW_DTYPE)).astype(ROW_DTYPE)


def rows_to_bits(rows: NDArray, n: int) -> NDArray:
    """(..., n) bitmask rows -> (..., n, n) uint8 matrix with bits[..., i, j] = A[i, j]."""
    return ((rows[..., :, None] >> np.arange(n, dtype=ROW_DTYPE)) & 1).astype(np.uint8)


def bits_to_rows(bits: NDArray) -> NDArray:
    n: int = bits.shape[-1]
    return (bits.astype(np.uint32) * identity_rows(n).astype(np.uint32)).sum(axis=-1).astype(ROW_DTYPE)


def gf2_matmul(a_rows: NDArray, b_rows: NDArray, n: int) -> NDArray:
    """C = A B over GF(2). Row i of C is the XOR of the rows j of B with A[i, j] = 1."""
    sel: NDArray = rows_to_bits(a_rows, n).astype(bool)
    picked: NDArray = np.where(sel, b_rows[:, None, :], ROW_DTYPE(0))
    return np.bitwise_xor.reduce(picked, axis=2).astype(ROW_DTYPE)


def gf2_transpose(rows: NDArray, n: int) -> NDArray:
    return bits_to_rows(np.swapaxes(rows_to_bits(rows, n), -1, -2))


def _gauss_jordan(rows: NDArray, n: int, track_inverse: bool) -> Tuple[NDArray, Optional[NDArray]]:
    """Batched Gauss-Jordan elimination over GF(2). Returns (is_invertible, inverse or None)."""
    a: NDArray = rows.astype(np.uint32, copy=True)
    inv: Optional[NDArray] = np.tile(identity_rows(n).astype(np.uint32), (a.shape[0], 1)) if track_inverse else None
    b_idx: NDArray = np.arange(a.shape[0])
    ok: NDArray = np.ones(a.shape[0], dtype=bool)
    for k in range(n):
        has_bit: NDArray = ((a >> np.uint32(k)) & 1).astype(bool)
        has_bit[:, :k] = False
        found: NDArray = has_bit.any(axis=1)
        ok &= found
        piv: NDArray = np.argmax(has_bit, axis=1)
        # swap rows k and piv
        a_k, a_p = a[:, k].copy(), a[b_idx, piv].copy()
        a[:, k], a[b_idx, piv] = a_p, a_k
        if inv is not None:
            i_k, i_p = inv[:, k].copy(), inv[b_idx, piv].copy()
            inv[:, k], inv[b_idx, piv] = i_p, i_k
        # clear bit k from every other row
        elim: NDArray = ((a >> np.uint32(k)) & 1).astype(bool)
        elim[:, k] = False
        elim &= found[:, None]
        a ^= np.where(elim, a[:, k:k + 1], np.uint32(0))
        if inv is not None:
            inv ^= np.where(elim, inv[:, k:k + 1], np.uint32(0))
    return ok, (None if inv is None else inv.astype(ROW_DTYPE))


def gf2_is_invertible(rows: NDArray, n: int) -> NDArray:
    return _gauss_jordan(rows, n, False)[0]


def gf2_inv(rows: NDArray, n: int) -> NDArray:
    ok, inv = _gauss_jordan(rows, n, True)
    if not np.all(ok):
        raise ValueError("matrix is singular over GF(2)")
    assert inv is not None
    return inv


def gf2_sort_cols(rows: NDArray, n: int) -> NDArray:
    """Canonical representative of the coset {X P : P a permutation matrix}: columns sorted by their bitmask value."""
    return gf2_transpose(np.sort(gf2_transpose(rows, n), axis=-1), n)


def random_invertible(num: int, n: int, rng: np.random.Generator) -> NDArray:
    """Uniform samples from GL(n, 2) by rejection sampling (about 29% of random binary matrices are invertible)."""
    out: List[NDArray] = []
    count: int = 0
    while count < num:
        cand: NDArray = rng.integers(0, 1 << n, size=(max(4 * (num - count), 16), n), dtype=np.int64).astype(ROW_DTYPE)
        cand = cand[gf2_is_invertible(cand, n)][:num - count]
        out.append(cand)
        count += cand.shape[0]
    return np.concatenate(out, axis=0)


def parity_str(row: int, n: int) -> str:
    return "⊕".join(f"x{j}" for j in range(n) if (int(row) >> j) & 1)


def coupling_edges(n: int, topology: str) -> List[Tuple[int, int]]:
    """Directed (control, target) pairs allowed by the coupling graph."""
    if topology == "full":
        return [(c, t) for c in range(n) for t in range(n) if c != t]
    pairs: List[Tuple[int, int]] = [(i, i + 1) for i in range(n - 1)]
    if topology not in ("line", "ring"):
        raise ValueError(f"Unknown topology {topology}")
    if topology == "ring" and n > 2:  # with 2 qubits the ring's closing link is the line's only link
        pairs.append((n - 1, 0))
    return [edge for (a, b) in pairs for edge in ((a, b), (b, a))]


def apply_cnots(rows: NDArray, ops: Sequence[Tuple[int, int]]) -> NDArray:
    out: NDArray = np.array(rows, dtype=ROW_DTYPE, copy=True)
    for c, t in ops:
        out[t] ^= out[c]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# State, Action, Goal
# ---------------------------------------------------------------------------------------------------------------------
class CNOTState(State):
    __slots__ = ["rows", "hash"]

    def __init__(self, rows: NDArray):
        self.rows: NDArray = rows
        self.hash: Optional[int] = None

    def __hash__(self) -> int:
        if self.hash is None:
            # hashing an int (not bytes) keeps the hash identical across processes, so pickled states stay valid
            self.hash = hash(int.from_bytes(self.rows.tobytes(), "little"))
        return self.hash

    def __eq__(self, other: object) -> bool:
        if isinstance(other, CNOTState):
            return bool(np.array_equal(self.rows, other.rows))
        return NotImplemented

    def __repr__(self) -> str:
        return f"CNOTState({[int(x) for x in self.rows]})"


class CNOTGoal(Goal):
    def __init__(self, rows: NDArray, rows_inv: Optional[NDArray] = None):
        self.rows: NDArray = np.array(rows, dtype=ROW_DTYPE)
        if rows_inv is None:
            rows_inv = gf2_inv(self.rows[None], self.rows.shape[0])[0]
        self.rows_inv: NDArray = np.array(rows_inv, dtype=ROW_DTYPE)
        self.rows_sorted: NDArray = np.sort(self.rows)

    def __repr__(self) -> str:
        return f"CNOTGoal({[int(x) for x in self.rows]})"


def make_goals(goal_rows: NDArray) -> List[CNOTGoal]:
    """Build goals for a batch of target matrices (B, n), computing all inverses in one vectorized pass."""
    if goal_rows.shape[0] == 0:
        return []
    inv_rows: NDArray = gf2_inv(goal_rows, goal_rows.shape[1])
    return [CNOTGoal(rows, rows_inv) for rows, rows_inv in zip(goal_rows, inv_rows)]


class CNOTAction(Action):
    __slots__ = ["idx", "ctrl", "targ"]

    def __init__(self, idx: int, ctrl: int, targ: int):
        self.idx: int = idx
        self.ctrl: int = ctrl
        self.targ: int = targ

    def __hash__(self) -> int:
        return self.idx

    def __eq__(self, other: object) -> bool:
        if isinstance(other, CNOTAction):
            return self.idx == other.idx
        return NotImplemented

    def __repr__(self) -> str:
        return f"CX({self.ctrl},{self.targ})"


# ---------------------------------------------------------------------------------------------------------------------
# Domain
# ---------------------------------------------------------------------------------------------------------------------
@domain_factory.register_class("cnot")
class CNOTSynth(NextStateNPActsEnumFixed[CNOTState, CNOTAction, CNOTGoal],
                StartGoalWalkable[CNOTState, CNOTAction, CNOTGoal],
                HasFlatSGActsEnumFixedIn[CNOTState, CNOTAction, CNOTGoal],
                HasFlatSGAIn[CNOTState, CNOTAction, CNOTGoal],
                StateGoalVizable[CNOTState, CNOTAction, CNOTGoal],
                StringToAct[CNOTState, CNOTAction, CNOTGoal]):
    def __init__(self, n: int = 6, line: bool = False, ring: bool = False, perm: bool = False):
        super().__init__()
        if not (2 <= n <= MAX_QUBITS):
            raise ValueError(f"n must be between 2 and {MAX_QUBITS}, got {n}")
        if line and ring:
            raise ValueError("choose at most one of line and ring")
        self.n: int = n
        self.topology: str = "line" if line else ("ring" if ring else "full")
        self.perm: bool = perm

        self.edges: List[Tuple[int, int]] = coupling_edges(n, self.topology)
        self.actions_fixed: List[CNOTAction] = [CNOTAction(idx, c, t) for idx, (c, t) in enumerate(self.edges)]
        self.edge_to_idx: Dict[Tuple[int, int], int] = {edge: idx for idx, edge in enumerate(self.edges)}
        self.act_ctrl: NDArray = np.array([c for c, _ in self.edges], dtype=np.int64)
        self.act_targ: NDArray = np.array([t for _, t in self.edges], dtype=np.int64)
        self.ident: NDArray = identity_rows(n)
        self.ident_bits: NDArray = np.eye(n, dtype=np.uint8)

    # Domain
    def is_solved(self, states: List[CNOTState], goals: List[CNOTGoal]) -> List[bool]:
        states_np: NDArray = np.stack([state.rows for state in states], axis=0)
        if self.perm:
            states_np = np.sort(states_np, axis=1)
            goals_np: NDArray = np.stack([goal.rows_sorted for goal in goals], axis=0)
        else:
            goals_np = np.stack([goal.rows for goal in goals], axis=0)
        return np.all(states_np == goals_np, axis=1).tolist()  # type: ignore[no-any-return]

    # ActsEnumFixed
    def get_actions_fixed(self) -> List[CNOTAction]:
        return self.actions_fixed.copy()

    # NextStateNP (vectorized transition function)
    def _states_to_np(self, states: List[CNOTState]) -> List[NDArray]:
        return [np.stack([state.rows for state in states], axis=0)]

    def _np_to_states(self, states_np_l: List[NDArray]) -> List[CNOTState]:
        return [CNOTState(rows) for rows in states_np_l[0]]

    def _next_state_np(self, states_np_l: List[NDArray], actions: List[CNOTAction]) -> Tuple[List[NDArray], List[float]]:
        rows: NDArray = states_np_l[0].copy()
        act_idxs: NDArray = np.fromiter((action.idx for action in actions), dtype=np.int64, count=len(actions))
        b_idx: NDArray = np.arange(rows.shape[0])
        targ: NDArray = self.act_targ[act_idxs]
        rows[b_idx, targ] = rows[b_idx, targ] ^ rows[b_idx, self.act_ctrl[act_idxs]]
        return [rows], [1.0] * len(actions)

    # StartGoalWalkable: start from the empty circuit; the goal is wherever a random walk of CNOTs ends.
    # The network input only depends on A G^-1, so always starting from the identity loses no generality.
    def sample_start_states(self, num_states: int) -> List[CNOTState]:
        return [CNOTState(self.ident.copy()) for _ in range(num_states)]

    def sample_goal_from_state(self, states_start: Optional[List[CNOTState]], states_goal: List[CNOTState]) -> List[CNOTGoal]:
        del states_start  # the goal is the state reached by the walk; where it started does not matter
        return make_goals(np.stack([state.rows for state in states_goal], axis=0))

    # Neural network inputs
    def nn_features(self, states: List[CNOTState], goals: List[CNOTGoal]) -> Tuple[NDArray, NDArray, NDArray]:
        """Returns flattened X = A G^-1, flattened X^-1, and an admissible lower bound on the cost-to-go."""
        n: int = self.n
        a_rows: NDArray = np.stack([state.rows for state in states], axis=0)
        ginv_rows: NDArray = np.stack([goal.rows_inv for goal in goals], axis=0)
        x_rows: NDArray = gf2_matmul(a_rows, ginv_rows, n)
        if self.perm:
            x_rows = gf2_sort_cols(x_rows, n)  # cost-to-go is invariant to column permutations of X in perm mode
        xinv_rows: NDArray = gf2_inv(x_rows, n)
        x_bits: NDArray = rows_to_bits(x_rows, n)
        xinv_bits: NDArray = rows_to_bits(xinv_rows, n)

        # Each CNOT changes one row of X and one column of X^-1, and all must end at the identity (or a permutation)
        if self.perm:
            rows_bad: NDArray = x_bits.sum(axis=2) != 1
            cols_bad: NDArray = xinv_bits.sum(axis=1) != 1
        else:
            rows_bad = np.any(x_bits != self.ident_bits, axis=2)
            cols_bad = np.any(xinv_bits != self.ident_bits, axis=1)
        lower_bound: NDArray = np.maximum(rows_bad.sum(axis=1), cols_bad.sum(axis=1)).astype(np.uint8)

        num: int = len(states)
        return x_bits.reshape(num, n * n), xinv_bits.reshape(num, n * n), lower_bound[:, None]

    def lower_bound(self, states: List[CNOTState], goals: List[CNOTGoal]) -> NDArray:
        return self.nn_features(states, goals)[2][:, 0].astype(int)

    def get_input_info_flat_sg(self) -> Tuple[List[int], List[int]]:
        return [self.n * self.n, self.n * self.n, 1], [1, 1, 1]

    def to_np_flat_sg(self, states: List[CNOTState], goals: List[CNOTGoal]) -> List[NDArray]:
        return list(self.nn_features(states, goals))

    def get_input_info_flat_sga(self) -> Tuple[List[int], List[int]]:
        return [self.n * self.n, self.n * self.n, 1, 1], [1, 1, 1, self.get_num_acts()]

    def to_np_flat_sga(self, states: List[CNOTState], goals: List[CNOTGoal], actions: List[CNOTAction]) -> List[NDArray]:
        return self.to_np_flat_sg(states, goals) + [np.array(self.actions_to_indices(actions))[:, None]]

    def actions_to_indices(self, actions: List[CNOTAction]) -> List[int]:
        return [action.idx for action in actions]

    # Visualization
    def visualize_state_goal(self, state: CNOTState, goal: CNOTGoal, fig: Figure) -> None:
        n: int = self.n
        remaining_rows: NDArray = gf2_matmul(goal.rows[None], gf2_inv(state.rows[None], n), n)[0]  # C = G A^-1
        solved: bool = self.is_solved([state], [goal])[0]
        lower_bound: int = int(self.lower_bound([state], [goal])[0])

        fig.set_size_inches(13.5, 5.0)
        axs = fig.subplots(1, 3)
        panels: List[Tuple[NDArray, str]] = [
            (state.rows, "Current circuit A\n(row i = parity held by qubit i)"),
            (goal.rows, "Target G"),
            (remaining_rows, "Still to build: G·A⁻¹" + ("\n(any row order counts)" if self.perm else "\n(identity when done)")),
        ]
        cmap = ListedColormap(["#eef1f5", "#1f4e79"])
        for ax, (rows, title) in zip(axs, panels):
            self._draw_matrix(ax, rows_to_bits(rows, n), title, cmap)
        axs[0].set_yticklabels([f"q{i} = {parity_str(row, n)}" for i, row in enumerate(state.rows)], fontsize=7)

        status: str = "goal reached" if solved else f"at least {lower_bound} more CNOT(s) needed"
        conn: str = {"full": "all-to-all", "line": "line", "ring": "ring"}[self.topology]
        fig.suptitle(f"CNOT synthesis: {n} qubits, {conn} connectivity{', free qubit relabeling' if self.perm else ''}"
                     f" — {status}", fontsize=11)
        fig.tight_layout()

    def _draw_matrix(self, ax: Axes, bits: NDArray, title: str, cmap: ListedColormap) -> None:
        n: int = self.n
        ax.imshow(bits, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(np.arange(n))
        ax.set_xticklabels([f"x{j}" for j in range(n)], fontsize=8)
        ax.set_yticks(np.arange(n))
        ax.set_yticklabels([f"q{i}" for i in range(n)], fontsize=8)
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", length=0)

    def string_to_action(self, act_str: str) -> Optional[CNOTAction]:
        parts: List[str] = act_str.replace(",", " ").replace(">", " ").split()
        if len(parts) != 2:
            return None
        try:
            edge: Tuple[int, int] = (int(parts[0]), int(parts[1]))
        except ValueError:
            return None
        idx: Optional[int] = self.edge_to_idx.get(edge)
        return None if idx is None else self.actions_fixed[idx]

    def string_to_action_help(self) -> str:
        allowed: str = "any two different qubits" if self.topology == "full" else f"neighbours on a {self.topology}"
        return (f"Type 'c,t' (or 'c t') to apply CNOT with control qubit c and target qubit t, qubits 0..{self.n - 1}, "
                f"{allowed}. Example: 0,1")

    def __repr__(self) -> str:
        return f"CNOTSynth(n={self.n}, topology={self.topology}, perm={self.perm})"


@domain_factory.register_parser("cnot")
class CNOTSynthParser(DelimParser):
    def __init__(self) -> None:
        super().__init__()
        self.add_argument("n", "n", int, f"number of qubits (2-{MAX_QUBITS})")
        self.add_argument("line", "line", None, "only allow CNOTs between neighbouring qubits on a line")
        self.add_argument("ring", "ring", None, "only allow CNOTs between neighbouring qubits on a ring")
        self.add_argument("perm", "perm", None, "goal reached up to a permutation of the qubits (free relabeling)")

    @property
    def delim(self) -> str:
        return "_"


# ---------------------------------------------------------------------------------------------------------------------
# Stage 2: CNOT + Rz synthesis (phase polynomial / parity network synthesis)
#
# A circuit for exp(-i sum_k theta_k Z^{p_k}) is built from CNOTs and Rz rotations. With Rz(phi) = exp(-i phi Z / 2), the
# term exp(-i theta_k Z^{p_k}) is Rz(2 theta_k) on any wire that currently holds the parity p_k. One example is the
# diagonal Coulomb operator exp(-i t sum_{i<j} V_ij n_i n_j): n_i n_j = (1 - Z_i - Z_j + Z_i Z_j) / 4, so its CNOTs are
# spent on the parities x_i xor x_j with theta_ij = t V_ij / 4; the one-qubit Z terms are rotations on single wires (no
# CNOTs) and the constant is a global phase. Synthesis means finding the fewest CNOTs that make every term appear on some
# wire at some time, ending in a required linear map F. The CNOT sequence depends only on the set of terms, not on the
# angles. "Optimal" means optimal among circuits of CNOTs and Rz rotations without extra qubits, where every wire always
# holds a parity; special angles (or other gates) could allow fewer CNOTs.
# ---------------------------------------------------------------------------------------------------------------------
MAX_QUBITS_PHASE = 10  # the remaining terms are stored as an indicator over all 2^n parities


class PhaseState(State):
    """Current linear map A, plus the indicator `rem` (length 2^n) of parities whose rotation is still to be applied."""
    __slots__ = ["rows", "rem", "hash"]

    def __init__(self, rows: NDArray, rem: NDArray):
        self.rows: NDArray = rows
        self.rem: NDArray = rem
        self.hash: Optional[int] = None

    def __hash__(self) -> int:
        if self.hash is None:
            self.hash = hash(int.from_bytes(self.rows.tobytes() + np.packbits(self.rem).tobytes(), "little"))
        return self.hash

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PhaseState):
            return bool(np.array_equal(self.rows, other.rows) and np.array_equal(self.rem, other.rem))
        return NotImplemented

    def __repr__(self) -> str:
        return f"PhaseState(rows={[int(x) for x in self.rows]}, remaining={np.flatnonzero(self.rem).tolist()})"


def make_phase_start(n: int, terms: Sequence[int]) -> PhaseState:
    """Start state of the empty circuit. Terms that a wire already holds (weight-1 parities) are applied at once."""
    rem: NDArray = np.zeros(1 << n, dtype=np.uint8)
    rem[np.array(list(terms), dtype=np.int64)] = 1
    rows: NDArray = identity_rows(n)
    rem[0] = 0
    rem[rows.astype(np.int64)] = 0
    return PhaseState(rows, rem)


def subset_xor_table(rows: NDArray, n: int) -> NDArray:
    """table[b, c] = XOR of the rows j of A_b with bit j set in c, for every c in [0, 2^n)."""
    table: NDArray = np.zeros((rows.shape[0], 1 << n), dtype=ROW_DTYPE)
    for j in range(n):
        table[:, 1 << j: 2 << j] = table[:, : 1 << j] ^ rows[:, j:j + 1]
    return table


@domain_factory.register_class("cnotphase")
class CNOTPhaseSynth(NextStateNPActsEnumFixed[PhaseState, CNOTAction, CNOTGoal],
                     HasFlatSGActsEnumFixedIn[PhaseState, CNOTAction, CNOTGoal],
                     HasFlatSGAIn[PhaseState, CNOTAction, CNOTGoal],
                     StateGoalVizable[PhaseState, CNOTAction, CNOTGoal],
                     StringToAct[PhaseState, CNOTAction, CNOTGoal]):
    """Phase polynomial synthesis.

    State: (A, remaining terms). Action: CNOT(c, t); afterwards the parity now held by wire t is applied if it is
    still needed. Goal: no remaining terms and A = F (with `perm`, any row permutation of F). Cost: 1 per CNOT.
    Training instances come from random walks. The terms are a random subset of the parities created along the walk,
    and F is where the walk ends, so the walk itself is a valid solution.
    """
    def __init__(self, n: int = 5, line: bool = False, ring: bool = False, perm: bool = False, mix: bool = False,
                 dense: bool = False):
        super().__init__()
        if not (2 <= n <= MAX_QUBITS_PHASE):
            raise ValueError(f"n must be between 2 and {MAX_QUBITS_PHASE}, got {n}")
        if line and ring:
            raise ValueError("choose at most one of line and ring")
        self.n: int = n
        self.topology: str = "line" if line else ("ring" if ring else "full")
        self.perm: bool = perm
        self.mix: bool = mix  # also train on structured term sets (ZZ graphs, JW strings, random parities) with F = I
        # with mix: half of the ZZ term sets are dense graphs (half to all pairs). Without it, the curriculum's step
        # limit caps ZZ sets at steps // 2 pairs (32 at 64 steps), so a 9-qubit model never sees the 36-pair graph.
        self.dense: bool = dense
        self.zz_pool: NDArray = np.array([(1 << i) | (1 << j) for i in range(n) for j in range(i + 1, n)], dtype=np.int64)
        self.jw_pool: NDArray = np.array([sum(1 << q for q in range(i, j + 1)) for i in range(n) for j in range(i + 1, n)],
                                         dtype=np.int64)
        self.parity_pool: NDArray = np.array([p for p in range(1 << n) if bin(p).count("1") >= 2], dtype=np.int64)
        self.edges: List[Tuple[int, int]] = coupling_edges(n, self.topology)
        self.actions_fixed: List[CNOTAction] = [CNOTAction(idx, c, t) for idx, (c, t) in enumerate(self.edges)]
        self.edge_to_idx: Dict[Tuple[int, int], int] = {edge: idx for idx, edge in enumerate(self.edges)}
        self.act_ctrl: NDArray = np.array([c for c, _ in self.edges], dtype=np.int64)
        self.act_targ: NDArray = np.array([t for _, t in self.edges], dtype=np.int64)
        self.ident: NDArray = identity_rows(n)
        self.ident_bits: NDArray = np.eye(n, dtype=np.uint8)

    def is_solved(self, states: List[PhaseState], goals: List[CNOTGoal]) -> List[bool]:
        rows: NDArray = np.stack([state.rows for state in states], axis=0)
        done: NDArray = ~np.stack([state.rem for state in states], axis=0).any(axis=1)
        if self.perm:
            match: NDArray = np.all(np.sort(rows, axis=1) == np.stack([goal.rows_sorted for goal in goals], axis=0), axis=1)
        else:
            match = np.all(rows == np.stack([goal.rows for goal in goals], axis=0), axis=1)
        return (done & match).tolist()  # type: ignore[no-any-return]

    def get_actions_fixed(self) -> List[CNOTAction]:
        return self.actions_fixed.copy()

    def _states_to_np(self, states: List[PhaseState]) -> List[NDArray]:
        return [np.stack([state.rows for state in states], axis=0), np.stack([state.rem for state in states], axis=0)]

    def _np_to_states(self, states_np_l: List[NDArray]) -> List[PhaseState]:
        return [PhaseState(rows, rem) for rows, rem in zip(states_np_l[0], states_np_l[1])]

    def _next_state_np(self, states_np_l: List[NDArray], actions: List[CNOTAction]) -> Tuple[List[NDArray], List[float]]:
        rows: NDArray = states_np_l[0].copy()
        rem: NDArray = states_np_l[1].copy()
        act_idxs: NDArray = np.fromiter((action.idx for action in actions), dtype=np.int64, count=len(actions))
        b_idx: NDArray = np.arange(rows.shape[0])
        targ: NDArray = self.act_targ[act_idxs]
        new: NDArray = rows[b_idx, targ] ^ rows[b_idx, self.act_ctrl[act_idxs]]
        rows[b_idx, targ] = new
        rem[b_idx, new.astype(np.int64)] = 0  # the rotation for the parity now on wire t can be applied
        return [rows, rem], [1.0] * len(actions)

    def sample_problem_instances(self, num_steps_l: List[int], times: Optional[Any] = None) -> Tuple[List[PhaseState], List[CNOTGoal]]:
        del times  # part of the DeepXube interface; not needed here
        if not self.mix:
            return self._sample_walk_instances(num_steps_l)
        # half random-walk instances, half structured term sets that must return to the identity (Trotter-step-like)
        steps: NDArray = np.asarray(num_steps_l, dtype=np.int64)
        structured: NDArray = np.random.random(steps.size) < 0.5
        states: List[Optional[PhaseState]] = [None] * steps.size
        goals: List[Optional[CNOTGoal]] = [None] * steps.size
        walk_idxs: NDArray = np.flatnonzero(~structured)
        if walk_idxs.size > 0:
            w_states, w_goals = self._sample_walk_instances(steps[walk_idxs].tolist())
            for i, st, gl in zip(walk_idxs, w_states, w_goals):
                states[i], goals[i] = st, gl
        ident_goal: CNOTGoal = CNOTGoal(self.ident.copy(), self.ident.copy())
        for i in np.flatnonzero(structured):
            pool_idx: int = int(np.random.randint(4))
            pool: NDArray = [self.zz_pool, self.zz_pool, self.jw_pool, self.parity_pool][pool_idx]
            num_terms: int
            if self.dense and pool_idx < 2 and np.random.random() < 0.5:
                num_terms = int(np.random.randint(pool.size // 2, pool.size + 1))  # a dense interaction graph
            else:
                num_terms = int(np.random.randint(1, max(1, int(steps[i]) // 2) + 1)) if steps[i] > 0 else 0
            terms: NDArray = np.random.choice(pool, size=min(num_terms, pool.size), replace=False)
            states[i] = make_phase_start(self.n, terms.tolist())
            goals[i] = ident_goal
        return states, goals  # type: ignore[return-value]

    def _sample_walk_instances(self, num_steps_l: List[int]) -> Tuple[List[PhaseState], List[CNOTGoal]]:
        num: int = len(num_steps_l)
        steps: NDArray = np.asarray(num_steps_l, dtype=np.int64)
        rows: NDArray = np.tile(self.ident, (num, 1))
        terms: NDArray = np.zeros((num, 1 << self.n), dtype=np.uint8)
        keep_prob: NDArray = np.random.uniform(0.25, 1.0, size=num)
        for step in range(int(steps.max(initial=0))):
            active: NDArray = np.flatnonzero(steps > step)
            act_idxs: NDArray = np.random.randint(0, len(self.edges), size=active.size)
            targ: NDArray = self.act_targ[act_idxs]
            new: NDArray = rows[active, targ] ^ rows[active, self.act_ctrl[act_idxs]]
            rows[active, targ] = new
            keep: NDArray = np.random.random(active.size) < keep_prob[active]
            terms[active[keep], new[keep].astype(np.int64)] = 1
        terms[:, 0] = 0
        terms[:, self.ident.astype(np.int64)] = 0  # weight-1 parities are on the wires from the start
        states: List[PhaseState] = [PhaseState(self.ident.copy(), terms[idx].copy()) for idx in range(num)]
        return states, make_goals(rows)

    # Neural network inputs: [X = A F^-1, X^-1, lower bound, remaining terms in the frame of the current wires]
    def nn_features(self, states: List[PhaseState], goals: List[CNOTGoal]) -> Tuple[NDArray, NDArray, NDArray, NDArray]:
        n: int = self.n
        rows: NDArray = np.stack([state.rows for state in states], axis=0)
        rem: NDArray = np.stack([state.rem for state in states], axis=0)
        x_rows: NDArray = gf2_matmul(rows, np.stack([goal.rows_inv for goal in goals], axis=0), n)
        if self.perm:
            x_rows = gf2_sort_cols(x_rows, n)
        xinv_rows: NDArray = gf2_inv(x_rows, n)
        x_bits: NDArray = rows_to_bits(x_rows, n)
        xinv_bits: NDArray = rows_to_bits(xinv_rows, n)
        # frame[c] = 1 iff the parity c.A (XOR of the current wires selected by c) still needs its rotation
        frame: NDArray = np.take_along_axis(rem, subset_xor_table(rows, n).astype(np.int64), axis=1)

        # Lower bound. A CNOT changes one wire, so it applies at most one term: >= |R| CNOTs. If no remaining term is a
        # row of F, the wire holding the last applied term must change again: +1. The final map needs >= the stage-1 bound.
        if self.perm:
            rows_bad: NDArray = x_bits.sum(axis=2) != 1
            cols_bad: NDArray = xinv_bits.sum(axis=1) != 1
        else:
            rows_bad = np.any(x_bits != self.ident_bits, axis=2)
            cols_bad = np.any(xinv_bits != self.ident_bits, axis=1)
        lb_map: NDArray = np.maximum(rows_bad.sum(axis=1), cols_bad.sum(axis=1))
        num_rem: NDArray = rem.sum(axis=1).astype(np.int64)
        goal_rows: NDArray = np.stack([goal.rows for goal in goals], axis=0).astype(np.int64)
        final_row_pending: NDArray = np.take_along_axis(rem, goal_rows, axis=1).any(axis=1)
        lb_terms: NDArray = num_rem + ((num_rem > 0) & ~final_row_pending)
        lower_bound: NDArray = np.maximum(lb_map, lb_terms).astype(np.float32)[:, None]

        num: int = len(states)
        return x_bits.reshape(num, n * n), xinv_bits.reshape(num, n * n), lower_bound, frame

    def lower_bound(self, states: List[PhaseState], goals: List[CNOTGoal]) -> NDArray:
        return self.nn_features(states, goals)[2][:, 0].astype(int)

    def get_input_info_flat_sg(self) -> Tuple[List[int], List[int]]:
        return [self.n * self.n, self.n * self.n, 1, 1 << self.n], [1, 1, 1, 1]

    def to_np_flat_sg(self, states: List[PhaseState], goals: List[CNOTGoal]) -> List[NDArray]:
        return list(self.nn_features(states, goals))

    def get_input_info_flat_sga(self) -> Tuple[List[int], List[int]]:
        return [self.n * self.n, self.n * self.n, 1, 1 << self.n, 1], [1, 1, 1, 1, self.get_num_acts()]

    def to_np_flat_sga(self, states: List[PhaseState], goals: List[CNOTGoal], actions: List[CNOTAction]) -> List[NDArray]:
        return self.to_np_flat_sg(states, goals) + [np.array(self.actions_to_indices(actions))[:, None]]

    def actions_to_indices(self, actions: List[CNOTAction]) -> List[int]:
        return [action.idx for action in actions]

    # Visualization
    def visualize_state_goal(self, state: PhaseState, goal: CNOTGoal, fig: Figure) -> None:
        n: int = self.n
        remaining: NDArray = np.flatnonzero(state.rem).astype(ROW_DTYPE)
        solved: bool = self.is_solved([state], [goal])[0]
        lower_bound: int = int(self.lower_bound([state], [goal])[0])
        fig.set_size_inches(13.5, 5.0)
        axs = fig.subplots(1, 3)
        cmap = ListedColormap(["#eef1f5", "#1f4e79"])
        CNOTSynth._draw_matrix(self, axs[0], rows_to_bits(state.rows, n), "Current wires A\n(row i = parity held by qubit i)", cmap)  # type: ignore[arg-type]
        axs[0].set_yticklabels([f"q{i} = {parity_str(row, n)}" for i, row in enumerate(state.rows)], fontsize=7)
        if remaining.size > 0:
            shown: NDArray = remaining[:40]
            axs[1].imshow(rows_to_bits(shown, n), cmap=cmap, vmin=0, vmax=1, aspect="auto")
            axs[1].set_yticks(np.arange(shown.size))
            axs[1].set_yticklabels([parity_str(p, n) for p in shown], fontsize=6)
            axs[1].set_xticks(np.arange(n))
            axs[1].set_xticklabels([f"x{j}" for j in range(n)], fontsize=8)
        else:
            axs[1].text(0.5, 0.5, "all rotations applied", ha="center", va="center", fontsize=11)
            axs[1].set_axis_off()
        axs[1].set_title(f"Rz rotations still to apply ({remaining.size})", fontsize=10)
        CNOTSynth._draw_matrix(self, axs[2], rows_to_bits(goal.rows, n), "Final linear map F", cmap)  # type: ignore[arg-type]
        status: str = "goal reached" if solved else f"at least {lower_bound} more CNOT(s) needed"
        conn: str = {"full": "all-to-all", "line": "line", "ring": "ring"}[self.topology]
        fig.suptitle(f"CNOT+Rz synthesis: {n} qubits, {conn} connectivity{', free qubit relabeling' if self.perm else ''}"
                     f" — {status}", fontsize=11)
        fig.tight_layout()

    def string_to_action(self, act_str: str) -> Optional[CNOTAction]:
        return CNOTSynth.string_to_action(self, act_str)  # type: ignore[arg-type]

    def string_to_action_help(self) -> str:
        return CNOTSynth.string_to_action_help(self)  # type: ignore[arg-type]

    def __repr__(self) -> str:
        return (f"CNOTPhaseSynth(n={self.n}, topology={self.topology}, perm={self.perm}, mix={self.mix}, "
                f"dense={self.dense})")


@domain_factory.register_parser("cnotphase")
class CNOTPhaseSynthParser(CNOTSynthParser):
    def __init__(self) -> None:
        super().__init__()
        self.add_argument("mix", "mix", None, "training instances: half random walks, half structured term sets with F = I")
        self.add_argument("dense", "dense", None, "with mix: half of the ZZ term sets have half to all of the pairs")


# ---------------------------------------------------------------------------------------------------------------------
# Heuristic function: residual network whose output is an admissible lower bound plus a learned non-negative term (the
# sum is not admissible)
# ---------------------------------------------------------------------------------------------------------------------
@deepxube_nnet_factory.register_class("cnot_resnet")
class CNOTResNet(HeurNNet[FlatIn]):
    """Residual MLP over the remaining transform X = A G^-1 and its inverse.

    The output is h = LB + softplus(f(X, X^-1)), where LB is the admissible bound computed by the domain
    (# rows of X and # columns of X^-1 that still have to change). The network only learns how many extra CNOTs are
    needed on top of LB, so h never drops below a bound we know is valid. LB is admissible; h is NOT (the learned part
    can exceed the true remaining cost), so a search guided by h gives no optimality guarantee at any weight. Optimality is
    only ever claimed from the exact solvers below.
    """
    @staticmethod
    def nnet_input_type() -> Type[FlatIn]:
        return FlatIn

    def __init__(self, nnet_input: FlatIn, out_dim: int, q_fix: bool, res_dim: int = 512, num_blocks: int = 4,
                 batch_norm: bool = False, no_lb: bool = False):
        super().__init__(nnet_input, out_dim, q_fix)
        input_dims, one_hot_depths = self.nnet_input.get_input_info()
        self.one_hots: nn.ModuleList = nn.ModuleList([OneHot(depth, True) for depth in one_hot_depths])
        input_dim_tot: int = sum(dim * depth for dim, depth in zip(input_dims, one_hot_depths))
        self.use_lb: bool = not no_lb

        def res_block_init() -> nn.Module:
            return FullyConnectedModel(res_dim, [res_dim, res_dim], ["RELU", "LINEAR"], batch_norms=[batch_norm, batch_norm])

        self.heur: nn.Module = nn.Sequential(
            nn.Linear(input_dim_tot, res_dim),
            nn.ReLU(),
            ResnetModel(res_block_init, num_blocks, "RELU"),
            nn.Linear(res_dim, self.out_dim),
        )

    def _forward(self, inputs: List[Tensor]) -> Tensor:
        x: Tensor = self.heur(torch.cat([one_hot(inp) for inp, one_hot in zip(inputs, self.one_hots)], dim=1))
        if self.use_lb:
            x = inputs[LB_INPUT_IDX].float() + F.softplus(x)
        return x


@deepxube_nnet_factory.register_parser("cnot_resnet")
class CNOTResNetParser(DelimParser):
    def __init__(self) -> None:
        super().__init__()
        self.add_argument("H", "res_dim", int, "hidden size of the residual blocks")
        self.add_argument("B", "num_blocks", int, "number of residual blocks")
        self.add_argument("bn", "batch_norm", None, "use batch normalization")
        self.add_argument("nolb", "no_lb", None, "do not add the admissible lower bound to the output")

    @property
    def delim(self) -> str:
        return "_"


# ---------------------------------------------------------------------------------------------------------------------
# Classical baselines. Each returns a *reduction* sequence of (control, target) pairs: applying it to A gives I.
# Reversing it gives a circuit that builds A from the identity with the same number of CNOTs.
# ---------------------------------------------------------------------------------------------------------------------
def synth_gauss(rows: Sequence[int], n: int) -> List[Tuple[int, int]]:
    """Textbook Gauss-Jordan elimination (all-to-all connectivity)."""
    a: List[int] = [int(r) for r in rows]
    ops: List[Tuple[int, int]] = []
    for k in range(n):
        if not (a[k] >> k) & 1:
            r: int = next(r for r in range(k + 1, n) if (a[r] >> k) & 1)
            a[k] ^= a[r]
            ops.append((r, k))
        for r in range(n):
            if r != k and (a[r] >> k) & 1:
                a[r] ^= a[k]
                ops.append((k, r))
    return ops


def _pmh_lower(a: List[int], n: int, m: int) -> List[Tuple[int, int]]:
    """Patel-Markov-Hayes lower-triangular pass (in place on a); leaves a upper triangular."""
    ops: List[Tuple[int, int]] = []
    for lo in range(0, n, m):
        hi: int = min(lo + m, n)
        sec_mask: int = (1 << (hi - lo)) - 1
        # remove duplicate sub-rows inside this column section
        first_row: Dict[int, int] = dict()
        for r in range(lo, n):
            patt: int = (a[r] >> lo) & sec_mask
            if patt == 0:
                continue
            if patt not in first_row:
                first_row[patt] = r
            else:
                a[r] ^= a[first_row[patt]]
                ops.append((first_row[patt], r))
        # Gaussian elimination for what remains in this section
        for col in range(lo, hi):
            diag_one: bool = bool((a[col] >> col) & 1)
            for r in range(col + 1, n):
                if (a[r] >> col) & 1:
                    if not diag_one:
                        a[col] ^= a[r]
                        ops.append((r, col))
                        diag_one = True
                    a[r] ^= a[col]
                    ops.append((col, r))
    return ops


def synth_pmh(rows: Sequence[int], n: int, m: int) -> List[Tuple[int, int]]:
    """Patel, Markov & Hayes (2008), asymptotically optimal O(n^2 / log n) CNOT synthesis with section size m."""
    a: List[int] = [int(r) for r in rows]
    ops_lower: List[Tuple[int, int]] = _pmh_lower(a, n, m)
    a_t: List[int] = [int(r) for r in gf2_transpose(np.array([a], dtype=ROW_DTYPE), n)[0]]
    ops_upper: List[Tuple[int, int]] = _pmh_lower(a_t, n, m)
    return ops_lower + [(t, c) for (c, t) in reversed(ops_upper)]


def synth_steiner_line(rows: Sequence[int], n: int) -> List[Tuple[int, int]]:
    """Steiner-Gauss (Kissinger & Meijer-van de Griend 2019) specialized to a line: only CNOTs between neighbours.

    Down pass: for k = 0..n-1 the Steiner tree of the rows with a 1 in column k (among rows k..n-1) is the segment from
    k to the farthest such row. Fill its empty nodes, then clear every row below k from the far end inwards.
    The matrix is then upper triangular. Up pass: for k = n-1..1 row k is exactly e_k, so the rows above k with a 1 in
    column k are cleared the same way along the segment 0..k (fill, then eliminate). This only creates new 1s in columns
    < k, which have not been processed yet.
    """
    a: List[int] = [int(r) for r in rows]
    ops: List[Tuple[int, int]] = []

    def add(c: int, t: int) -> None:  # CNOT(c -> t): row t += row c, with |c - t| = 1
        a[t] ^= a[c]
        ops.append((c, t))

    for k in range(n):
        far: int = max([r for r in range(k, n) if (a[r] >> k) & 1])
        for v in range(far - 1, k - 1, -1):  # fill Steiner nodes (including k itself) from the far end towards k
            if not (a[v] >> k) & 1:
                add(v + 1, v)
        for v in range(far, k, -1):  # eliminate from the far end inwards
            add(v - 1, v)
    for k in range(n - 1, 0, -1):
        ones_above: List[int] = [r for r in range(k) if (a[r] >> k) & 1]
        if not ones_above:
            continue
        near: int = min(ones_above)
        for v in range(k - 1, near, -1):  # fill Steiner nodes between `near` and k
            if not (a[v] >> k) & 1:
                add(v + 1, v)
        for v in range(near, k):  # eliminate from the far end towards k
            add(v + 1, v)
    return ops


def best_classical(rows: Sequence[int], n: int, topology: str = "full") -> Dict[str, int]:
    """CNOT counts of classical algorithms (each circuit is verified), plus the best of them.

    full: Gauss-Jordan and PMH with every section size 1..n. line: Steiner-Gauss on a path.
    """
    counts: Dict[str, int] = dict()
    ident: NDArray = identity_rows(n)
    candidates: Dict[str, List[Tuple[int, int]]] = dict()
    if topology == "full":
        candidates["gauss"] = synth_gauss(rows, n)
        for m in range(1, n + 1):
            candidates[f"pmh{m}"] = synth_pmh(rows, n, m)
    elif topology == "line":
        candidates["steiner"] = synth_steiner_line(rows, n)
    else:
        raise ValueError(f"no classical baseline implemented for topology {topology}")
    allowed: set = set(coupling_edges(n, topology))
    for name, ops in candidates.items():
        assert np.array_equal(apply_cnots(np.array(rows, dtype=ROW_DTYPE), ops), ident), f"{name} produced a wrong circuit"
        assert all(op in allowed for op in ops), f"{name} used a CNOT that is not allowed on a {topology}"
        counts[name] = len(ops)
    if topology == "full":
        counts["pmh_best"] = min(v for k, v in counts.items() if k.startswith("pmh"))
    counts["classical_best"] = min(counts.values())
    return counts


# ---------------------------------------------------------------------------------------------------------------------
# Stage-2 baselines. These return CNOT lists applied to the empty circuit; rotations are placed as soon as their parity
# appears on a wire.
# ---------------------------------------------------------------------------------------------------------------------
def _popcount(x: int) -> int:
    return bin(int(x)).count("1")


def phase_terms_needed(terms: Sequence[int]) -> List[int]:
    """Distinct terms that need CNOTs (weight >= 2; weight-1 terms are on a wire from the start)."""
    return sorted({int(p) for p in terms if _popcount(p) >= 2})


def simulate_phase(n: int, terms: Sequence[int], ops: Sequence[Tuple[int, int]], f_rows: Sequence[int], perm: bool) -> bool:
    """True iff applying `ops` to the empty circuit applies every term and ends in F (or a permutation of F)."""
    rows: List[int] = [1 << i for i in range(n)]
    remaining: set = set(phase_terms_needed(terms))
    for c, t in ops:
        rows[t] ^= rows[c]
        remaining.discard(rows[t])
    target: List[int] = [int(r) for r in f_rows]
    final_ok: bool = sorted(rows) == sorted(target) if perm else rows == target
    return (not remaining) and final_ok


def _map_fixup(rows: Sequence[int], f_rows: Sequence[int], n: int) -> List[Tuple[int, int]]:
    """Shortest of Gauss-Jordan / PMH circuits taking the current wires A to F (reduce M = A F^-1 to I)."""
    m: NDArray = gf2_matmul(np.array([rows], dtype=ROW_DTYPE), gf2_inv(np.array([f_rows], dtype=ROW_DTYPE), n), n)[0]
    cands: List[List[Tuple[int, int]]] = [synth_gauss(m, n)] + [synth_pmh(m, n, s) for s in range(1, n + 1)]
    return min(cands, key=len)


def synth_phase_naive(terms: Sequence[int], f_rows: Sequence[int], n: int) -> List[Tuple[int, int]]:
    """Textbook: for each term, a CNOT ladder computes its parity onto one of its wires and a reversed ladder uncomputes
    it (2(w-1) CNOTs for weight w). Afterwards the identity is mapped to F."""
    ops: List[Tuple[int, int]] = []
    for p in phase_terms_needed(terms):
        bits: List[int] = [j for j in range(n) if (p >> j) & 1]
        ladder: List[Tuple[int, int]] = [(c, bits[0]) for c in bits[1:]]
        ops += ladder + ladder[::-1]
    return ops + _map_fixup([1 << i for i in range(n)], f_rows, n)


def synth_phase_graysynth(terms: Sequence[int], f_rows: Sequence[int], n: int) -> List[Tuple[int, int]]:
    """Gray-synth (Amy, Azimzadeh & Mosca 2018), all-to-all connectivity, followed by a Gauss/PMH map fix-up.

    Terms are tracked as coefficient vectors over the current wires (a term is on wire w when its vector is e_w).
    CNOT(c -> t) toggles bit c of every vector that has bit t set. The term set is split recursively on the index that
    best separates it. Inside a branch with target wire i, every index j that all of the branch's vectors share is
    eliminated with CNOT(j -> i), so the vectors shrink towards e_i. Any term not placed by the recursion falls back to a
    ladder (this does not happen in our tests).
    """
    rows: List[int] = [1 << i for i in range(n)]
    coeff: Dict[int, int] = {k: p for k, p in enumerate(phase_terms_needed(terms))}
    ops: List[Tuple[int, int]] = []

    def cnot(c: int, t: int) -> None:
        rows[t] ^= rows[c]
        ops.append((c, t))
        for k in list(coeff):
            if (coeff[k] >> t) & 1:
                coeff[k] ^= 1 << c
            if _popcount(coeff[k]) == 1:  # the parity is now on a wire: apply its rotation
                del coeff[k]

    stack: List[Tuple[List[int], frozenset, Optional[int]]] = [(list(coeff), frozenset(range(n)), None)]
    while stack:
        branch, free_idxs, target = stack.pop()
        branch = [k for k in branch if k in coeff]
        if target is not None:
            branch = [k for k in branch if (coeff[k] >> target) & 1]
            while branch:
                shared: Optional[int] = next((j for j in range(n) if j != target and
                                              all((coeff[k] >> j) & 1 for k in branch)), None)
                if shared is None:
                    break
                cnot(shared, target)
                branch = [k for k in branch if k in coeff]
        if not branch or not free_idxs:
            continue
        j_split: int = max(sorted(free_idxs), key=lambda j: max(sum((coeff[k] >> j) & 1 for k in branch),
                                                               sum(1 - ((coeff[k] >> j) & 1) for k in branch)))
        ones: List[int] = [k for k in branch if (coeff[k] >> j_split) & 1]
        zeros: List[int] = [k for k in branch if not (coeff[k] >> j_split) & 1]
        rest: frozenset = free_idxs - {j_split}
        stack.append((ones, rest, j_split if target is None else target))
        stack.append((zeros, rest, target))
    for k in list(coeff):  # fallback ladders in the current wire frame
        if k not in coeff:
            continue
        bits = [j for j in range(n) if (coeff[k] >> j) & 1]
        ladder = [(c, bits[0]) for c in bits[1:]]
        for c, t in ladder + ladder[::-1]:
            cnot(c, t)
    return ops + _map_fixup(rows, f_rows, n)


def synth_zz_swap_network(n: int) -> List[Tuple[int, int]]:
    """All-pairs ZZ on a line: odd-even transposition network of ZZ+SWAP blocks (3 CNOTs each). Every pair of logical
    qubits meets once, giving 3 n(n-1)/2 CNOTs, and the qubit order ends reversed (fine with free relabeling)."""
    ops: List[Tuple[int, int]] = []
    for layer in range(n):
        for i in range(layer % 2, n - 1, 2):
            ops += [(i, i + 1), (i + 1, i), (i, i + 1)]
    return ops


def _two_body_pairs(terms: Sequence[int]) -> Optional[List[Tuple[int, int]]]:
    """The (i, j), i < j, of every term needing CNOTs, or None if some term is not two-body."""
    needed: List[int] = phase_terms_needed(terms)
    if any(_popcount(p) != 2 for p in needed):
        return None
    return [(min(b), max(b)) for b in ([j for j in range(p.bit_length()) if (p >> j) & 1] for p in needed)]


def synth_zz_swap_network_cut(terms: Sequence[int], n: int) -> Optional[List[Tuple[int, int]]]:
    """Line baseline for any set of ZZ terms: the odd-even transposition network (ZZ+SWAP or plain SWAP blocks, 3
    CNOTs each), cut after the block where the last needed pair meets; that block skips its SWAP (2 CNOTs). The qubit
    order ends permuted, so this needs free relabeling. None if some term is not two-body."""
    pairs: Optional[List[Tuple[int, int]]] = _two_body_pairs(terms)
    if pairs is None:
        return None
    needed: set = {(1 << i) | (1 << j) for i, j in pairs}
    label: List[int] = list(range(n))  # logical qubit currently at each position
    blocks: List[Tuple[int, bool]] = []
    for layer in range(n):
        for i in range(layer % 2, n - 1, 2):
            blocks.append((i, ((1 << label[i]) | (1 << label[i + 1])) in needed))
            label[i], label[i + 1] = label[i + 1], label[i]
    last: int = max((k for k, (_, need) in enumerate(blocks) if need), default=-1)
    ops: List[Tuple[int, int]] = []
    for k, (i, _) in enumerate(blocks[:last + 1]):
        ops += [(i, i + 1), (i + 1, i), (i, i + 1)] if k < last else [(i, i + 1), (i, i + 1)]
    return ops


def synth_zz_line_fans(terms: Sequence[int], n: int) -> Optional[List[Tuple[int, int]]]:
    """Line baseline for any set of ZZ terms, returning to the identity. A 'fan' from qubit i to j > i is a descending
    ladder CX(j-1,j) ... CX(i,i+1) followed by an ascending one CX(i+1,i+2) ... CX(j-1,j): wire k in (i, j] holds
    x_i + x_k right after its CNOT, so one fan serves every partner of i up to j, and reversing it restores the wires
    (2(2d - 1) CNOTs in total for d = j - i). Each pair is served from its left end (or, mirrored, from its right end;
    the shorter of the two is returned). None if some term is not two-body."""
    pairs: Optional[List[Tuple[int, int]]] = _two_body_pairs(terms)
    if pairs is None:
        return None

    def fans(prs: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        reach: Dict[int, int] = {}
        for i, j in prs:
            reach[i] = max(reach.get(i, i), j)
        ops: List[Tuple[int, int]] = []
        for i in sorted(reach):
            j = reach[i]
            fan: List[Tuple[int, int]] = [(k, k + 1) for k in range(j - 1, i - 1, -1)] + [(k, k + 1) for k in range(i + 1, j)]
            ops += fan + fan[::-1]
        return ops

    m: int = n - 1
    right: List[Tuple[int, int]] = fans(pairs)
    left: List[Tuple[int, int]] = [(m - c, m - t) for c, t in fans([(m - j, m - i) for i, j in pairs])]
    return min(right, left, key=len)


def phase_bfs_optimal(n: int, terms: Sequence[int], f_rows: Sequence[int], topology: str, perm: bool,
                      max_states: int = 1 << 28) -> Optional[int]:
    """Exact optimal CNOT count of a phase instance by BFS over (A, remaining terms); small n and few terms only."""
    needed: List[int] = phase_terms_needed(terms)
    k: int = len(needed)
    if (1 << (n * n + k)) > max_states:
        return None
    term_bit: NDArray = np.zeros(1 << n, dtype=np.int64)
    for idx, p in enumerate(needed):
        term_bit[p] = 1 << idx
    mask: int = (1 << n) - 1
    a_codes: NDArray = rows_to_code(identity_rows(n), n)
    start: int = int(a_codes[0]) << k | ((1 << k) - 1)
    f_arr: NDArray = np.array([f_rows], dtype=ROW_DTYPE)
    goal_a: NDArray
    if perm:
        goal_a = np.unique(rows_to_code(np.stack([f_arr[0][list(p)] for p in itertools.permutations(range(n))]), n))
    else:
        goal_a = rows_to_code(f_arr, n)
    goal_codes: NDArray = goal_a << k  # remaining set empty
    seen: NDArray = np.zeros(1 << (n * n + k), dtype=bool)
    seen[start] = True
    frontier: NDArray = np.array([start], dtype=np.int64)
    depth: int = 0
    while frontier.size > 0:
        if np.isin(frontier, goal_codes).any():
            return depth
        depth += 1
        a: NDArray = frontier >> k
        r: NDArray = frontier & ((1 << k) - 1)
        nxt_l: List[NDArray] = []
        for c, t in coupling_edges(n, topology):
            a2: NDArray = a ^ (((a >> (n * c)) & mask) << (n * t))
            r2: NDArray = r & ~term_bit[(a2 >> (n * t)) & mask]
            codes: NDArray = (a2 << k) | r2
            nxt_l.append(codes[~seen[codes]])
        frontier = np.unique(np.concatenate(nxt_l))
        seen[frontier] = True
    return None


def phase_astar_optimal(n: int, terms: Sequence[int], f_rows: Sequence[int], topology: str, perm: bool,
                        max_expansions: int = 20_000_000) -> Tuple[Optional[int], int]:
    """Exact optimum of a phase instance by A* with the domain's admissible lower bound (pure Python, with
    re-opening, so optimality does not depend on consistency). Returns (optimal cost or None if over budget, expansions)."""
    import heapq
    needed: List[int] = phase_terms_needed(terms)
    bit_of: Dict[int, int] = {p: 1 << i for i, p in enumerate(needed)}
    f_list: List[int] = [int(r) for r in f_rows]
    f_set: frozenset = frozenset(f_list)
    finv: List[int] = [int(r) for r in gf2_inv(np.array([f_list], dtype=ROW_DTYPE), n)[0]]
    edges: List[Tuple[int, int]] = coupling_edges(n, topology)
    final_row_mask: int = sum(bit for p, bit in bit_of.items() if p in f_set)
    goal_rows: set = ({tuple(f_list[i] for i in p) for p in itertools.permutations(range(n))} if perm else {tuple(f_list)})

    def h(rows: Tuple[int, ...], rem: int) -> int:
        """Admissible bound, the largest of: |R| (+1 if the last term cannot be a final row); the number of wires whose
        row of X = A F^-1 is not final; and the potential |R minus rows of F| + #non-final wires (+1 if every wire is
        final but terms are pending). A CNOT changes one wire: it either applies one term, after which that wire holds
        a non-final parity (unless the term is a row of F), or fixes at most one wire. So the potential drops by at
        most 1 per CNOT, it is 0 at the goal, and from a state with all wires final the first CNOT cannot lower it."""
        num_rem: int = bin(rem).count("1")
        lb_terms: int = num_rem + (1 if (rem and not (rem & final_row_mask)) else 0)
        if perm:
            bad: int = sum(1 for row in rows if bin(_row_times(row, finv)).count("1") != 1)
        else:
            bad = sum(1 for i, row in enumerate(rows) if _row_times(row, finv) != 1 << i)
        potential: int = bin(rem & ~final_row_mask).count("1") + bad + (1 if (rem and bad == 0) else 0)
        return max(lb_terms, bad, potential)

    start_rows: Tuple[int, ...] = tuple(1 << i for i in range(n))
    start_rem: int = (1 << len(needed)) - 1
    best_g: Dict[Tuple[Tuple[int, ...], int], int] = {(start_rows, start_rem): 0}
    heap: List[Tuple[int, int, Tuple[int, ...], int]] = [(h(start_rows, start_rem), 0, start_rows, start_rem)]
    expansions: int = 0
    while heap:
        _, g, rows, rem = heapq.heappop(heap)
        if best_g.get((rows, rem), 1 << 30) < g:
            continue
        if rem == 0 and rows in goal_rows:
            return g, expansions
        expansions += 1
        if expansions > max_expansions:
            return None, expansions
        for c, t in edges:
            new_rows: List[int] = list(rows)
            new_rows[t] ^= rows[c]
            nr: Tuple[int, ...] = tuple(new_rows)
            nrem: int = rem & ~bit_of.get(new_rows[t], 0)
            key: Tuple[Tuple[int, ...], int] = (nr, nrem)
            if g + 1 < best_g.get(key, 1 << 30):
                best_g[key] = g + 1
                heapq.heappush(heap, (g + 1 + h(nr, nrem), g + 1, nr, nrem))
    return None, expansions


def phase_layered_optimal(n: int, terms: Sequence[int], f_rows: Sequence[int], topology: str, perm: bool,
                          max_bound: Optional[int] = None, max_states: int = 60_000_000,
                          verbose: bool = False) -> Tuple[Optional[int], int, Optional[List[Tuple[int, int]]]]:
    """Exact optimum by iterative deepening on f = g + h, where every iteration is a breadth-first search in numpy
    layers that keeps only states with g + h <= bound (h is the admissible bound of phase_astar_optimal). A state is
    one int64 code (A, R), so memory is a sorted array of the states with f <= bound. The first bound that reaches the
    goal is the optimum. Returns (optimum, or None if max_bound / max_states was exceeded; states kept in the last
    iteration; an optimal circuit as (control, target) pairs, rebuilt backwards through the stored layers)."""
    needed: List[int] = phase_terms_needed(terms)
    k: int = len(needed)
    assert n * n + k <= 62, "state code does not fit in int64"
    mask: int = (1 << n) - 1
    kmask: int = (1 << k) - 1
    term_bit: NDArray = np.zeros(1 << n, dtype=np.int64)
    for idx, p in enumerate(needed):
        term_bit[p] = 1 << idx
    f_list: List[int] = [int(r) for r in f_rows]
    finv: List[int] = [int(r) for r in gf2_inv(np.array([f_list], dtype=ROW_DTYPE), n)[0]]
    x_of_row: NDArray = np.array([_row_times(r, finv) for r in range(1 << n)], dtype=np.int64)  # row of A -> row of X
    pop_n: NDArray = np.array([_popcount(r) for r in range(1 << n)], dtype=np.int64)
    pop_k: NDArray = np.array([_popcount(r) for r in range(1 << k)], dtype=np.int64)
    final_row_mask: int = sum(1 << idx for idx, p in enumerate(needed) if p in set(f_list))
    goal_mats: NDArray = (np.stack([np.array(f_list)[list(p)] for p in itertools.permutations(range(n))]) if perm
                          else np.array([f_list])).astype(ROW_DTYPE)
    goal_codes: NDArray = np.unique(rows_to_code(goal_mats, n).astype(np.int64) << k)
    edges: List[Tuple[int, int]] = coupling_edges(n, topology)

    def h(codes: NDArray) -> NDArray:
        a: NDArray = codes >> k
        r: NDArray = codes & kmask
        bad: NDArray = np.zeros(codes.shape, dtype=np.int64)
        for i in range(n):
            x_i: NDArray = x_of_row[(a >> (n * i)) & mask]
            bad += (pop_n[x_i] != 1) if perm else (x_i != (1 << i))
        pending: NDArray = r != 0
        lb_terms: NDArray = pop_k[r] + (pending & ((r & final_row_mask) == 0))
        potential: NDArray = pop_k[r & ~final_row_mask] + bad + (pending & (bad == 0))
        return np.maximum(np.maximum(lb_terms, bad), potential)

    def rebuild(layers: List[NDArray], goal_code: int) -> List[Tuple[int, int]]:
        """Walk back from a goal state: the predecessor through CNOT(c, t) has the same wires with row t ^= row c
        (a CNOT is its own inverse) and the same pending terms, plus the term now on wire t if the CNOT applied it."""
        ops: List[Tuple[int, int]] = []
        code: int = goal_code
        for layer in reversed(layers[:-1]):
            a_cur: int = code >> k
            r_cur: int = code & kmask
            for c, t in edges:
                a_prev: int = a_cur ^ (((a_cur >> (n * c)) & mask) << (n * t))
                applied: int = int(term_bit[(a_cur >> (n * t)) & mask])
                prevs: List[int] = [(a_prev << k) | r_cur] + ([(a_prev << k) | r_cur | applied] if applied & ~r_cur else [])
                hit: Optional[int] = next((p for p in prevs if layer[min(np.searchsorted(layer, p), layer.size - 1)] == p), None)
                if hit is not None:
                    ops.append((c, t))
                    code = hit
                    break
            else:
                raise AssertionError("no predecessor found while rebuilding the circuit")
        return ops[::-1]

    start: int = (int(rows_to_code(identity_rows(n)[None], n)[0]) << k) | kmask
    bound: int = int(h(np.array([start], dtype=np.int64))[0])
    kept: int = 1
    while max_bound is None or bound <= max_bound:
        seen: NDArray = np.array([start], dtype=np.int64)
        frontier: NDArray = seen
        layers: List[NDArray] = [frontier]
        g: int = 0
        while frontier.size > 0:
            at_goal: NDArray = frontier[np.isin(frontier, goal_codes)]
            if at_goal.size > 0:
                return g, int(seen.size), rebuild(layers, int(at_goal[0]))
            if g == bound:
                break
            g += 1
            children: List[NDArray] = []
            for lo in range(0, frontier.size, 1 << 22):  # chunks keep the temporaries small
                a: NDArray = frontier[lo:lo + (1 << 22)] >> k
                r: NDArray = frontier[lo:lo + (1 << 22)] & kmask
                for c, t in edges:
                    a2: NDArray = a ^ (((a >> (n * c)) & mask) << (n * t))
                    child: NDArray = (a2 << k) | (r & ~term_bit[(a2 >> (n * t)) & mask])
                    children.append(np.unique(child[g + h(child) <= bound]))
            cand: NDArray = np.unique(np.concatenate(children))
            del children
            cand = cand[~np.isin(cand, seen, assume_unique=True)]
            if seen.size + cand.size > max_states:
                return None, int(seen.size + cand.size), None
            seen = np.union1d(seen, cand)
            frontier = cand
            layers.append(frontier)
        kept = int(seen.size)
        if verbose:
            print(f"  no solution with {bound} CNOTs ({kept:,} states with f <= {bound})", flush=True)
        bound += 1
    return None, kept, None


def zz_all_optimal_symmetric(n: int, topology: str, max_bound: Optional[int] = None, max_states: int = 40_000_000,
                             verbose: bool = False, min_bound: Optional[int] = None, keep_layers: bool = True,
                             start: Optional[Tuple[Sequence[int], Sequence[int]]] = None, pair_only: bool = False
                             ) -> Tuple[Optional[int], int, Optional[List[Tuple[int, int]]]]:
    """Exact optimum for ALL pair terms x_i + x_j, F = I and a free final qubit order, using symmetry. Relabeling the
    logical qubits (permuting the columns of A and the pending pairs with them) maps the problem to itself and never
    changes which wires a CNOT acts on. A is invertible, so its columns are distinct and sorting them gives a canonical
    representative of each class of up to n! equivalent states (n <= 8). Otherwise the same iterative deepening on
    f = g + h as phase_layered_optimal, with h = |R| + #non-final wires (+1 if all wires are final but terms are
    pending). States are complex128 keys (pending pairs and A split into two exact float64 halves), so n = 7 and 8 fit.
    min_bound starts the deepening at a bound already known to be valid (a single pass with f <= bound still returns
    the true optimum if it is at most that bound, since BFS finds the shallowest goal). keep_layers=False saves memory
    when only proving that no cheaper circuit exists (no circuit is rebuilt). start = (wire rows, pending pair
    parities) solves from an intermediate state instead of the empty circuit (used to test the solver). pair_only
    restricts the search to the pair model (every wire always holds a single variable or a pair): its optimum is an
    upper bound on the true one, equal to it for n <= 7, and it needs far fewer states. Returns
    (optimum or None, states kept in the last iteration, an optimal circuit or None)."""
    if n > 8:  # A has n*n bits; from 81 bits on, A and the pending pairs no longer fit the two 53-bit key halves
        raise ValueError("zz_all_optimal_symmetric supports at most 8 qubits (its state key would overflow)")
    pairs: List[Tuple[int, int]] = [(i, j) for i in range(n) for j in range(i + 1, n)]
    k: int = len(pairs)
    pair_idx: NDArray = np.zeros((n, n), dtype=np.int64)
    for q, (i, j) in enumerate(pairs):
        pair_idx[i, j] = pair_idx[j, i] = q
    pu: NDArray = np.array([i for i, _ in pairs], dtype=np.int64)
    pv: NDArray = np.array([j for _, j in pairs], dtype=np.int64)
    term_bit: NDArray = np.zeros(1 << n, dtype=np.int64)
    for q, (i, j) in enumerate(pairs):
        term_bit[(1 << i) | (1 << j)] = 1 << q
    pop_n: NDArray = np.array([_popcount(r) for r in range(1 << n)], dtype=np.int64)
    pop_k: NDArray = np.array([_popcount(r) for r in range(1 << k)], dtype=np.int64) if k <= 22 else None
    mask: int = (1 << n) - 1
    hi_shift: int = max(0, n * n - 46)  # A (n*n bits) is split into its top hi_shift bits and its low 46 bits
    edges: List[Tuple[int, int]] = coupling_edges(n, topology)
    weights: NDArray = (np.uint64(1) << (np.uint64(n) * np.arange(n, dtype=np.uint64)))

    def popcount_r(r: NDArray) -> NDArray:
        if pop_k is not None:
            return pop_k[r]
        return pop_k_big(r)

    def pop_k_big(r: NDArray) -> NDArray:
        out: NDArray = np.zeros(r.shape, dtype=np.int64)
        for q in range(k):
            out += (r >> q) & 1
        return out

    def canon(rows: NDArray, r: NDArray) -> Tuple[NDArray, NDArray]:
        """Sort the columns of A (as numbers whose bit i is A[i, j]); relabel the pending pairs accordingly."""
        cols: NDArray = np.zeros(rows.shape, dtype=np.int64)
        for i in range(n):
            cols |= ((rows[:, i:i + 1] >> np.arange(n)) & 1) << i
        order: NDArray = np.argsort(cols, axis=1, kind="stable")
        new_rows: NDArray = np.zeros(rows.shape, dtype=np.int64)
        for m in range(n):
            new_rows |= ((rows >> order[:, m:m + 1]) & 1) << m
        sigma: NDArray = np.argsort(order, axis=1)  # old column -> new column
        new_r: NDArray = np.zeros(r.shape, dtype=np.int64)
        for q in range(k):
            new_r |= ((r >> q) & 1) << pair_idx[sigma[:, pu[q]], sigma[:, pv[q]]]
        return new_rows, new_r

    def encode(rows: NDArray, r: NDArray) -> NDArray:
        a: NDArray = (rows.astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)
        hi: NDArray = (r.astype(np.uint64) << np.uint64(hi_shift)) | (a >> np.uint64(46))
        lo: NDArray = a & np.uint64((1 << 46) - 1)
        return hi.astype(np.float64) + 1j * lo.astype(np.float64)

    def decode(keys: NDArray) -> Tuple[NDArray, NDArray]:
        hi: NDArray = keys.real.astype(np.uint64)
        lo: NDArray = keys.imag.astype(np.uint64)
        a: NDArray = ((hi & np.uint64((1 << hi_shift) - 1)) << np.uint64(46)) | lo
        r: NDArray = (hi >> np.uint64(hi_shift)).astype(np.int64)
        rows: NDArray = ((a[:, None] >> (np.uint64(n) * np.arange(n, dtype=np.uint64))) & np.uint64(mask)).astype(np.int64)
        return rows, r

    def h(rows: NDArray, r: NDArray) -> NDArray:
        bad: NDArray = (pop_n[rows] != 1).sum(axis=1)
        return popcount_r(r) + bad + ((r != 0) & (bad == 0))

    def children(rows: NDArray, r: NDArray, c: int, t: int) -> Tuple[NDArray, NDArray]:
        rows2: NDArray = rows.copy()
        rows2[:, t] ^= rows[:, c]
        return rows2, r & ~term_bit[rows2[:, t]]

    ident_rows: NDArray = np.array([[1 << i for i in range(n)]], dtype=np.int64)
    goal_key: complex = complex(encode(ident_rows, np.array([0], dtype=np.int64))[0])  # (I, nothing pending)
    start_rows: NDArray = ident_rows if start is None else np.array([list(start[0])], dtype=np.int64)
    start_r: NDArray = (np.array([(1 << k) - 1], dtype=np.int64) if start is None else
                        np.array([sum(int(term_bit[p]) for p in start[1])], dtype=np.int64))
    start_key: NDArray = encode(*canon(start_rows, start_r))

    def in_sorted(keys: NDArray, layer: NDArray) -> NDArray:
        pos: NDArray = np.minimum(np.searchsorted(layer, keys), layer.size - 1)
        return layer[pos] == keys

    def rebuild(layers: List[NDArray]) -> List[Tuple[int, int]]:
        ops: List[Tuple[int, int]] = []
        key: NDArray = np.array([goal_key])
        for layer in reversed(layers[:-1]):
            rows, r = decode(key)
            found: bool = False
            for c, t in edges:
                rows_p: NDArray = rows.copy()
                rows_p[:, t] ^= rows[:, c]  # a CNOT is its own inverse on A
                applied: int = int(term_bit[rows[0, t]])
                for r_p in ([r] + ([r | applied] if applied & ~int(r[0]) else [])):
                    key_p: NDArray = encode(*canon(rows_p, np.asarray(r_p, dtype=np.int64)))
                    if in_sorted(key_p, layer)[0]:
                        ops.append((c, t))
                        key = key_p
                        found = True
                        break
                if found:
                    break
            assert found, "no predecessor found while rebuilding the circuit"
        return ops[::-1]

    bound: int = max(int(h(*canon(start_rows, start_r))[0]), min_bound if min_bound is not None else 0)
    kept: int = 1
    while max_bound is None or bound <= max_bound:
        seen: NDArray = start_key.copy()
        frontier: NDArray = seen
        layers: List[NDArray] = [frontier]
        g: int = 0
        while frontier.size > 0:
            if in_sorted(np.array([goal_key]), frontier)[0]:
                return g, int(seen.size), (rebuild(layers) if keep_layers else None)
            if g == bound:
                break
            g += 1
            parts: List[NDArray] = []
            for lo_i in range(0, frontier.size, 1 << 20):
                rows, r = decode(frontier[lo_i:lo_i + (1 << 20)])
                for c, t in edges:
                    rows2, r2 = children(rows, r, c, t)
                    keep: NDArray = g + h(rows2, r2) <= bound
                    if pair_only:
                        keep &= pop_n[rows2[:, t]] <= 2
                    if keep.any():
                        parts.append(np.unique(encode(*canon(rows2[keep], r2[keep]))))
            cand: NDArray = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.complex128)
            cand = cand[~np.isin(cand, seen, assume_unique=True)]
            if seen.size + cand.size > max_states:
                return None, int(seen.size + cand.size), None
            seen = np.union1d(seen, cand)
            frontier = cand
            if keep_layers:
                layers.append(frontier)
            del cand, parts
        kept = int(seen.size)
        if verbose:
            print(f"  no solution with {bound} CNOTs ({kept:,} canonical states with f <= {bound})", flush=True)
        bound += 1
    return None, kept, None


def _row_times(row: int, mat_rows: List[int]) -> int:
    """Row vector (bitmask) times a matrix given by bitmask rows, over GF(2)."""
    out: int = 0
    j: int = 0
    while row:
        if row & 1:
            out ^= mat_rows[j]
        row >>= 1
        j += 1
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Exact distances by breadth-first search over all of GL(n, 2) (feasible for n <= 5: |GL(5,2)| ~ 1e7)
# ---------------------------------------------------------------------------------------------------------------------
def rows_to_code(rows: NDArray, n: int) -> NDArray:
    rows = np.atleast_2d(rows).astype(np.int64)
    return (rows << (n * np.arange(n, dtype=np.int64))).sum(axis=1)


def bfs_distances(n: int, topology: str = "full", verbose: bool = True) -> NDArray:
    """dist[code(A)] = minimum number of CNOTs that build A from the identity (-1 for singular matrices)."""
    assert n <= 5, "exact BFS is only feasible for n <= 5"
    dist: NDArray = np.full(1 << (n * n), -1, dtype=np.int8)
    frontier: NDArray = rows_to_code(identity_rows(n), n)
    dist[frontier] = 0
    mask: int = (1 << n) - 1
    depth: int = 0
    while frontier.size > 0:
        depth += 1
        new_l: List[NDArray] = []
        for c, t in coupling_edges(n, topology):
            nxt: NDArray = frontier ^ (((frontier >> (n * c)) & mask) << (n * t))
            new_l.append(nxt[dist[nxt] < 0])
        frontier = np.unique(np.concatenate(new_l))
        dist[frontier] = depth
        if verbose and frontier.size > 0:
            print(f"distance {depth}: {frontier.size:,} matrices")
    return dist


def ball_around_identity(n: int, radius: int, topology: str = "full") -> Tuple[NDArray, NDArray]:
    """All matrices within `radius` CNOTs of the identity: (sorted codes, their exact distances)."""
    mask: int = (1 << n) - 1
    edges: List[Tuple[int, int]] = coupling_edges(n, topology)
    frontier: NDArray = rows_to_code(identity_rows(n), n)
    visited: NDArray = frontier.copy()
    codes_l: List[NDArray] = [frontier]
    dists_l: List[NDArray] = [np.zeros(1, dtype=np.int8)]
    for depth in range(1, radius + 1):
        cand: NDArray = np.unique(np.concatenate([frontier ^ (((frontier >> (n * c)) & mask) << (n * t)) for c, t in edges]))
        frontier = cand[~np.isin(cand, visited, assume_unique=True)]
        visited = np.union1d(visited, frontier)
        codes_l.append(frontier)
        dists_l.append(np.full(frontier.size, depth, dtype=np.int8))
    codes: NDArray = np.concatenate(codes_l)
    order: NDArray = np.argsort(codes)
    return codes[order], np.concatenate(dists_l)[order]


def mitm_distance(goal_rows: NDArray, n: int, codes: NDArray, dists: NDArray, radius: int) -> Tuple[int, bool]:
    """Meet-in-the-middle CNOT distance of G using the ball B of the given radius around the identity.

    For every V in B, V G is within d(V) CNOTs of G. A shortest circuit of length <= 2 * radius passes through a matrix
    x in B with x = V G for some V in B, so d(G) = min over such pairs of d(x) + d(V). Returns (d(G), True) when
    d(G) <= 2 * radius, and otherwise (2 * radius + 1, False), which is then a lower bound.
    """
    mask: int = (1 << n) - 1
    patterns: NDArray = np.arange(1 << n, dtype=np.int64)
    table: NDArray = np.zeros(1 << n, dtype=np.int64)  # table[p] = XOR of the rows j of G with bit j set in p
    for j in range(n):
        table ^= np.where((patterns >> j) & 1, np.int64(goal_rows[j]), np.int64(0))
    vg: NDArray = np.zeros_like(codes)
    for i in range(n):
        vg |= table[(codes >> (n * i)) & mask] << (n * i)
    pos: NDArray = np.minimum(np.searchsorted(codes, vg), codes.size - 1)
    hit: NDArray = codes[pos] == vg
    if not hit.any():
        return 2 * radius + 1, False
    return int((dists[pos[hit]].astype(np.int64) + dists[hit].astype(np.int64)).min()), True


# ---------------------------------------------------------------------------------------------------------------------
# Command line tools (run as: python domains/cnot_synth.py <command> ...)
# ---------------------------------------------------------------------------------------------------------------------
def _load(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        return pickle.load(f)  # type: ignore[no-any-return]


def _goal_n(goals: List[CNOTGoal]) -> int:
    return int(goals[0].rows.shape[0])


def _cmd_make_insts(args: argparse.Namespace) -> None:
    rng: np.random.Generator = np.random.default_rng(args.seed)
    n: int = args.n
    if args.kind == "uniform":
        goal_rows: NDArray = random_invertible(args.num, n, rng)
        states: List[CNOTState] = [CNOTState(identity_rows(n)) for _ in range(args.num)]
        goals: List[CNOTGoal] = make_goals(goal_rows)
    else:
        import random
        random.seed(args.seed)
        domain: CNOTSynth = CNOTSynth(n=n)
        steps: List[int] = rng.integers(args.walk_min, args.walk_max + 1, size=args.num).tolist()
        states, goals = domain.sample_problem_instances(steps)
    data: Dict[str, Any] = {"states": states, "goals": goals,
                            "info": {"n": n, "kind": args.kind, "seed": args.seed, "num": args.num,
                                     "walk_min": args.walk_min, "walk_max": args.walk_max}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(data, f, protocol=-1)
    lbs: NDArray = CNOTSynth(n=n).lower_bound(states, goals)
    gauss: List[int] = [best_classical(goal.rows, n)["classical_best"] for goal in goals]
    print(f"Saved {args.num} {args.kind} instances on {n} qubits to {args.out}")
    print(f"lower bound mean {lbs.mean():.2f}; best classical CNOT count mean {np.mean(gauss):.2f} "
          f"(min {min(gauss)}, max {max(gauss)})")


def _cmd_subset(args: argparse.Namespace) -> None:
    data: Dict[str, Any] = _load(args.file)
    idxs: List[int] = list(range(args.start, min(args.start + args.num, len(data["goals"]))))
    out: Dict[str, Any] = {"states": [data["states"][i] for i in idxs], "goals": [data["goals"][i] for i in idxs],
                           "info": dict(data.get("info", {}), subset_of=args.file, idxs=idxs)}
    with open(args.out, "wb") as f:
        pickle.dump(out, f, protocol=-1)
    print(f"Saved instances {idxs[0]}..{idxs[-1]} of {args.file} to {args.out}")


def _cmd_bfs(args: argparse.Namespace) -> None:
    start: float = time.time()
    dist: NDArray = bfs_distances(args.n, args.topology)
    reachable: NDArray = dist[dist >= 0]
    print(f"|GL({args.n},2)| = {reachable.size:,}; diameter = {reachable.max()}; mean distance = {reachable.mean():.3f}; "
          f"time {time.time() - start:.1f}s")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, dist)
    print(f"Saved distance table to {args.out}")


def _cmd_exact(args: argparse.Namespace) -> None:
    data: Dict[str, Any] = _load(args.file)
    goals: List[CNOTGoal] = data["goals"]
    n: int = _goal_n(goals)
    start: float = time.time()
    codes, dists = ball_around_identity(n, args.radius, args.topology)
    print(f"ball of radius {args.radius} around the identity: {codes.size:,} matrices ({time.time() - start:.1f}s)")
    out: NDArray = np.zeros((len(goals), 2), dtype=np.int64)
    for idx, goal in enumerate(goals):
        out[idx] = mitm_distance(goal.rows, n, codes, dists, args.radius)
    np.save(args.out, out)
    exact: NDArray = out[:, 1].astype(bool)
    print(f"exact distance for {exact.sum()}/{len(goals)} instances (mean {out[exact, 0].mean():.2f}); "
          f"the other {(~exact).sum()} need >= {2 * args.radius + 1} CNOTs. Saved to {args.out} ({time.time() - start:.1f}s)")


def _optimal_costs(goals: List[CNOTGoal], dist: NDArray, perm: bool) -> NDArray:
    n: int = _goal_n(goals)
    costs: List[int] = []
    for goal in goals:
        if perm:
            cands: NDArray = np.stack([goal.rows[list(p)] for p in itertools.permutations(range(n))], axis=0)
            costs.append(int(dist[rows_to_code(cands, n)].min()))
        else:
            costs.append(int(dist[rows_to_code(goal.rows, n)][0]))
    return np.array(costs)


def _cmd_compare(args: argparse.Namespace) -> None:
    data: Dict[str, Any] = _load(args.file)
    goals: List[CNOTGoal] = data["goals"]
    n: int = _goal_n(goals)
    num: int = len(goals)
    domain: CNOTSynth = CNOTSynth(n=n, line=args.topology == "line", ring=args.topology == "ring", perm=args.perm)
    classical: List[Dict[str, int]] = []
    if (not args.perm) and args.topology in ("full", "line"):
        classical = [best_classical(goal.rows, n, args.topology) for goal in goals]
    rows_out: List[Tuple[str, str, str, str, str, str]] = []

    def add_row(name: str, costs: NDArray, solved: NDArray, nodes: Optional[NDArray], secs: Optional[NDArray]) -> None:
        s: NDArray = solved.astype(bool)
        mean_cost: str = f"{costs[s].mean():.2f}" if s.any() else "-"
        nodes_str: str = f"{nodes[s].mean():,.0f}" if (nodes is not None and s.any()) else "-"
        secs_str: str = f"{secs[s].mean():.2f}" if (secs is not None and s.any()) else "-"
        rows_out.append((name, f"{100.0 * s.mean():.1f}%", mean_cost, nodes_str, secs_str, f"{int(s.sum())}/{num}"))

    optimal: Optional[NDArray] = None
    if args.dist is not None:
        optimal = _optimal_costs(goals, np.load(args.dist), args.perm)
        add_row("optimal (BFS)", optimal.astype(float), np.ones(num), None, None)
    exact_info: Optional[NDArray] = None
    if args.exact is not None:
        exact_info = np.load(args.exact)
        is_exact: NDArray = exact_info[:, 1].astype(bool)
        add_row("optimal (MITM, where proven)", exact_info[:, 0].astype(float), is_exact.astype(float), None, None)
    add_row("lower bound", domain.lower_bound(data["states"], goals).astype(float), np.ones(num), None, None)
    if classical and args.topology == "full":
        add_row("Gauss-Jordan", np.array([c["gauss"] for c in classical], dtype=float), np.ones(num), None, None)
        add_row("PMH (best section size)", np.array([c["pmh_best"] for c in classical], dtype=float), np.ones(num), None, None)
    elif classical:
        add_row("Steiner-Gauss (line)", np.array([c["steiner"] for c in classical], dtype=float), np.ones(num), None, None)

    for res_path in args.results:
        res_file: str = os.path.join(res_path, "results.pkl") if os.path.isdir(res_path) else res_path
        res: Dict[str, Any] = _load(res_file)
        k: int = len(res["solved"])
        solved: NDArray = np.zeros(num)
        solved[:k] = np.array(res["solved"], dtype=float)
        costs: NDArray = np.full(num, np.inf)
        costs[:k] = np.array(res["path_costs"], dtype=float)
        nodes: NDArray = np.zeros(num)
        nodes[:k] = np.array(res["num_nodes_generated"], dtype=float)
        secs: NDArray = np.zeros(num)
        secs[:k] = np.array(res["times"], dtype=float)
        label: str = os.path.basename(os.path.normpath(res_path))
        add_row(label, costs, solved, nodes, secs)
        if classical and solved.any():
            s: NDArray = solved.astype(bool)
            best: NDArray = np.array([c["classical_best"] for c in classical], dtype=float)
            print(f"[{label}] vs best classical on solved instances: fewer CNOTs on {np.mean(costs[s] < best[s]) * 100:.1f}%, "
                  f"equal on {np.mean(costs[s] == best[s]) * 100:.1f}%, more on {np.mean(costs[s] > best[s]) * 100:.1f}%; "
                  f"mean saving {np.mean(best[s] - costs[s]):.2f} CNOTs")
        if (optimal is not None) and solved.any():
            s = solved.astype(bool)
            print(f"[{label}] optimal on {np.mean(costs[s] == optimal[s]) * 100:.1f}% of solved instances; "
                  f"mean gap {np.mean(costs[s] - optimal[s]):.3f} CNOTs")
        if (exact_info is not None) and solved.any():
            s = solved.astype(bool)
            value: NDArray = exact_info[:, 0].astype(float)
            ex: NDArray = exact_info[:, 1].astype(bool)
            # certified optimal: equals the exact distance, or equals the MITM lower bound when the distance is unknown
            certified: NDArray = s & (costs == value)
            print(f"[{label}] certified optimal on {certified.sum()}/{s.sum()} solved instances "
                  f"({(certified & ex).sum()} with exact distance, {(certified & ~ex).sum()} matching the lower bound); "
                  f"mean gap where exact: {np.mean(costs[s & ex] - value[s & ex]):.3f} CNOTs")

    header: Tuple[str, ...] = ("method", "solved", "mean CNOTs", "mean nodes gen.", "mean secs", "count")
    widths: List[int] = [max(len(str(r[i])) for r in [header] + rows_out) for i in range(len(header))]
    print(f"\n{num} instances, {n} qubits{' (perm goals)' if args.perm else ''} from {args.file}")
    for r in [header] + rows_out:
        print("  ".join(str(v).ljust(w) for v, w in zip(r, widths)))


def _phase_family_terms(family: str, n: int, rng: np.random.Generator, args: argparse.Namespace) -> List[int]:
    if family == "zz_all":  # diagonal Coulomb operator: every pair (i, j)
        return [(1 << i) | (1 << j) for i in range(n) for j in range(i + 1, n)]
    if family == "zz_random":  # truncated diagonal Coulomb operator / Ising-type interaction graph G(n, p)
        return [(1 << i) | (1 << j) for i in range(n) for j in range(i + 1, n) if rng.random() < args.p]
    if family == "jw":  # Jordan-Wigner Z-strings: parities of contiguous qubit ranges i..j (j > i)
        ranges: List[int] = [sum(1 << q for q in range(i, j + 1)) for i in range(n) for j in range(i + 1, n)]
        return [int(x) for x in rng.choice(ranges, size=min(args.terms, len(ranges)), replace=False)]
    if family == "random":  # random parities of weight >= 2
        pool: List[int] = [p for p in range(1 << n) if _popcount(p) >= 2]
        return [int(x) for x in rng.choice(pool, size=min(args.terms, len(pool)), replace=False)]
    raise ValueError(family)


def _cmd_make_phase_insts(args: argparse.Namespace) -> None:
    rng: np.random.Generator = np.random.default_rng(args.seed)
    n: int = args.n
    states: List[PhaseState]
    goals: List[CNOTGoal]
    if args.family == "walk":
        np.random.seed(args.seed)
        domain: CNOTPhaseSynth = CNOTPhaseSynth(n=n)
        states, goals = domain.sample_problem_instances(rng.integers(args.walk_min, args.walk_max + 1, size=args.num).tolist())
    else:
        num: int = 1 if args.family == "zz_all" else args.num
        term_sets: List[List[int]] = [_phase_family_terms(args.family, n, rng, args) for _ in range(num)]
        states = [make_phase_start(n, terms) for terms in term_sets]
        goals = make_goals(np.tile(identity_rows(n), (num, 1)))  # a Trotter step must return to the identity
    data: Dict[str, Any] = {"states": states, "goals": goals, "info": {"n": n, "family": args.family, "seed": args.seed}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(data, f, protocol=-1)
    k: NDArray = np.array([int(s.rem.sum()) for s in states])
    print(f"Saved {len(states)} {args.family} instances on {n} qubits to {args.out}; terms needing CNOTs: mean {k.mean():.1f}, "
          f"min {k.min()}, max {k.max()}")


def _cmd_compare_phase(args: argparse.Namespace) -> None:
    data: Dict[str, Any] = _load(args.file)
    states: List[PhaseState] = data["states"]
    goals: List[CNOTGoal] = data["goals"]
    n: int = _goal_n(goals)
    num: int = len(goals)
    domain: CNOTPhaseSynth = CNOTPhaseSynth(n=n, line=args.topology == "line", perm=args.perm)
    term_lists: List[List[int]] = [np.flatnonzero(s.rem).tolist() for s in states]
    table: List[Tuple[str, str, str]] = []

    def row(name: str, costs: List[float]) -> None:
        arr: NDArray = np.array(costs, dtype=float)
        ok: NDArray = np.isfinite(arr)
        table.append((name, f"{arr[ok].mean():.2f}" if ok.any() else "-", f"{int(ok.sum())}/{num}"))

    row("terms needing CNOTs", [len(t) for t in term_lists])
    row("lower bound", domain.lower_bound(states, goals).tolist())
    best_classical_costs: Optional[NDArray] = None
    if args.topology == "full":
        naive: List[float] = []
        gray: List[float] = []
        for terms, goal in zip(term_lists, goals):
            for name, fn, out in (("naive", synth_phase_naive, naive), ("gray", synth_phase_graysynth, gray)):
                ops = fn(terms, goal.rows, n)
                assert simulate_phase(n, terms, ops, goal.rows, perm=False), f"{name} circuit is wrong"
                out.append(len(ops))
        row("per-term CNOT ladders", naive)
        row("Gray-synth + PMH", gray)
        best_classical_costs = np.minimum(np.array(naive, dtype=float), np.array(gray, dtype=float))
        row("best classical (per instance)", best_classical_costs.tolist())
    if args.topology == "line":
        fan_costs: List[float] = []
        cut_costs: List[float] = []
        for terms, goal in zip(term_lists, goals):
            is_identity: bool = list(goal.rows) == list(identity_rows(n))
            fan_ops: Optional[List[Tuple[int, int]]] = synth_zz_line_fans(terms, n) if is_identity else None
            cut_ops: Optional[List[Tuple[int, int]]] = synth_zz_swap_network_cut(terms, n) if (is_identity and args.perm) else None
            for ops_l, out_l, perm_ok in ((fan_ops, fan_costs, False), (cut_ops, cut_costs, True)):
                if ops_l is None:
                    out_l.append(np.inf)
                    continue
                assert all(abs(c - t) == 1 for c, t in ops_l), "line baseline uses a non-adjacent CNOT"
                assert simulate_phase(n, terms, ops_l, goal.rows, perm=perm_ok), "line baseline circuit is wrong"
                out_l.append(float(len(ops_l)))
        candidates: List[NDArray] = []
        if np.isfinite(fan_costs).any():
            row("per-qubit CNOT fans (line)", fan_costs)
            candidates.append(np.array(fan_costs))
        if np.isfinite(cut_costs).any():
            if data.get("info", {}).get("family") == "zz_all":
                ops = synth_zz_swap_network(n)
                assert simulate_phase(n, term_lists[0], ops, goals[0].rows, perm=True)
                row("swap network, 3n(n-1)/2 (ends permuted)", [len(ops)])
            row("swap network cut after last needed pair", cut_costs)
            candidates.append(np.array(cut_costs))
        if data.get("info", {}).get("family") == "zz_all" and args.perm and n >= 3:
            # Not re-implemented here: the published count of the clean two-body generator G_2(n) of Dreier et al.,
            # "Connectivity-aware synthesis of quantum algorithms" (arXiv:2501.14020, Cor. C.3), which ends reversed.
            row("Parity Twine G_2(n), n^2-1 (published count)", [n * n - 1])
            candidates.append(np.array([float(n * n - 1)]))
        if candidates:
            best_classical_costs = np.min(np.stack(candidates), axis=0)
            row("best classical (per instance)", best_classical_costs.tolist())
    if args.exact:
        opt: List[float] = []
        for terms, goal in zip(term_lists, goals):
            value: Optional[int] = phase_bfs_optimal(n, terms, goal.rows, args.topology, args.perm)
            opt.append(np.inf if value is None else value)
        row("optimal (BFS)", opt)
    if args.astar:
        opt_a: List[float] = []
        for terms, goal in zip(term_lists, goals):
            start_time: float = time.time()
            value, expansions = phase_astar_optimal(n, terms, goal.rows, args.topology, args.perm, args.astar_budget)
            opt_a.append(np.inf if value is None else value)
            print(f"A*: optimum {value} after {expansions:,} expansions ({time.time() - start_time:.1f}s)")
        row("optimal (A* + admissible bound)", opt_a)
    if args.layered:
        opt_l: List[float] = []
        for terms, goal in zip(term_lists, goals):
            start_time = time.time()
            value, kept, _ = phase_layered_optimal(n, terms, goal.rows, args.topology, args.perm, args.max_bound)
            opt_l.append(np.inf if value is None else value)
            print(f"layered IDA*: optimum {value} ({kept:,} states in the last iteration, {time.time() - start_time:.1f}s)")
        row("optimal (layered IDA*)", opt_l)
    for res_path in args.results:
        res: Dict[str, Any] = _load(os.path.join(res_path, "results.pkl") if os.path.isdir(res_path) else res_path)
        costs: List[float] = [c if s else np.inf for c, s in zip(res["path_costs"], res["solved"])]
        costs += [np.inf] * (num - len(costs))
        label: str = os.path.basename(os.path.normpath(res_path))
        row(label, costs)
        if best_classical_costs is not None:
            c_arr: NDArray = np.array(costs)
            s_arr: NDArray = np.isfinite(c_arr)
            if s_arr.any():
                bc: NDArray = best_classical_costs[s_arr]
                print(f"[{label}] vs best classical on solved instances: fewer CNOTs on {np.mean(c_arr[s_arr] < bc) * 100:.1f}%, "
                      f"equal on {np.mean(c_arr[s_arr] == bc) * 100:.1f}%, more on {np.mean(c_arr[s_arr] > bc) * 100:.1f}%; "
                      f"mean saving {np.mean(bc - c_arr[s_arr]):.2f} CNOTs")
    widths: List[int] = [max(len(r[i]) for r in table + [("method", "mean CNOTs", "solved")]) for i in range(3)]
    print(f"\n{num} instances ({data.get('info', {}).get('family')}), {n} qubits, {args.topology}{', perm' if args.perm else ''}")
    for r in [("method", "mean CNOTs", "solved")] + table:
        print("  ".join(v.ljust(w) for v, w in zip(r, widths)))


def _cmd_zz_exact(args: argparse.Namespace) -> None:
    n: int = args.n
    terms: List[int] = [(1 << i) | (1 << j) for i in range(n) for j in range(i + 1, n)]
    start_time: float = time.time()
    opt, kept, ops = zz_all_optimal_symmetric(n, args.topology, max_bound=args.max_bound, max_states=args.max_states,
                                              verbose=True, min_bound=args.min_bound, keep_layers=not args.no_circuit,
                                              pair_only=args.pair)
    found: str = (f"optimum {opt}" if opt is not None else
                  "no optimum found: the search stopped at --max_bound or --max_states, so only the bounds reported above "
                  "as 'no solution' are ruled out")
    print(f"all {len(terms)} ZZ terms on {n} qubits ({args.topology}, free final order"
          f"{', pair model: an upper bound on the unrestricted optimum' if args.pair else ''}): {found} "
          f"({kept:,} canonical states in the last pass, {time.time() - start_time:.0f}s)")
    if ops is not None:
        assert simulate_phase(n, terms, ops, identity_rows(n), perm=True), "rebuilt circuit is wrong"
        assert all((c, t) in coupling_edges(n, args.topology) for c, t in ops), "rebuilt circuit uses a forbidden CNOT"
        print("verified optimal circuit: " + " ".join(f"CX({c},{t})" for c, t in ops))


def zz_tail_optimize(n: int, topology: str, ops: List[Tuple[int, int]], max_k: int = 30,
                     max_states: int = 20_000_000, verbose: bool = False) -> Tuple[List[Tuple[int, int]], int]:
    """Exact tail optimization of an all-pairs-ZZ circuit with a free final order. For k = 4, 5, ..., the state reached
    k CNOTs before the end is solved exactly (zz_all_optimal_symmetric from that start, bound k - 1). A shorter optimal
    completion replaces the tail and the scan restarts. Stops when a pass exceeds max_states or k reaches max_k.
    Returns (circuit, largest k whose tail is certified optimal)."""
    terms: List[int] = [(1 << i) | (1 << j) for i in range(n) for j in range(i + 1, n)]
    allowed: set = set(coupling_edges(n, topology))
    k: int = 4
    certified: int = 3
    while k <= min(max_k, len(ops)):
        rows: List[int] = [1 << i for i in range(n)]
        pending: set = set(terms)
        for c, t in ops[:len(ops) - k]:
            rows[t] ^= rows[c]
            pending.discard(rows[t])
        value, kept, tail = zz_all_optimal_symmetric(n, topology, max_bound=k - 1, max_states=max_states,
                                                     start=(rows, sorted(pending)))
        if value is not None and tail is not None:
            ops = ops[:len(ops) - k] + tail
            assert simulate_phase(n, terms, ops, identity_rows(n), perm=True) and all(e in allowed for e in ops)
            if verbose:
                print(f"  last {k} CNOTs -> {value}: circuit now {len(ops)} CNOTs", flush=True)
            k, certified = 4, 3
            continue
        if kept > max_states:
            if verbose:
                print(f"  stop at k = {k}: a pass would keep more than {max_states:,} states", flush=True)
            break
        certified = k
        k += 1
    return ops, certified


def _cmd_zz_tail_opt(args: argparse.Namespace) -> None:
    res: Dict[str, Any] = _load(os.path.join(args.results, "results.pkl") if os.path.isdir(args.results) else args.results)
    ops: List[Tuple[int, int]] = [(a.ctrl, a.targ) for a in res["actions"][0]]
    print(f"DeepXube circuit: {len(ops)} CNOTs")
    ops, certified = zz_tail_optimize(args.n, args.topology, ops, args.max_k, args.max_states, verbose=True)
    print(f"after exact tail optimization: {len(ops)} CNOTs (the last {certified} CNOTs are an optimal completion); "
          f"verified\n" + " ".join(f"CX({c},{t})" for c, t in ops))


class _ZZSpace:
    """States of the all-pairs ZZ problem with a free final order (wire rows A and the set R of pending pairs) for any
    n <= 11. Same canonical form as zz_all_optimal_symmetric (sort the columns of A, relabel R to match), but keys are
    packed into raw bytes (np.void), which numpy can sort, deduplicate and search for any n."""

    def __init__(self, n: int, topology: str):
        self.n: int = n
        pairs: List[Tuple[int, int]] = [(i, j) for i in range(n) for j in range(i + 1, n)]
        self.k: int = len(pairs)
        assert self.k <= 62, "the pending pairs must fit in one 64-bit word (n <= 11)"
        self.pair_idx: NDArray = np.zeros((n, n), dtype=np.int64)
        for q, (i, j) in enumerate(pairs):
            self.pair_idx[i, j] = self.pair_idx[j, i] = q
        self.pu: NDArray = np.array([i for i, _ in pairs], dtype=np.int64)
        self.pv: NDArray = np.array([j for _, j in pairs], dtype=np.int64)
        self.term_bit: NDArray = np.zeros(1 << n, dtype=np.int64)
        for q, (i, j) in enumerate(pairs):
            self.term_bit[(1 << i) | (1 << j)] = 1 << q
        self.pop_n: NDArray = np.array([_popcount(r) for r in range(1 << n)], dtype=np.int64)
        self.edges: List[Tuple[int, int]] = coupling_edges(n, topology)
        self.per_word: int = 64 // n
        self.words: int = -(-n // self.per_word)
        self.key_dtype: np.dtype = np.dtype((np.void, 8 * (self.words + 1)))
        ident: NDArray = np.array([[1 << i for i in range(n)]], dtype=np.int64)
        self.goal: NDArray = self.encode(ident, np.zeros(1, dtype=np.int64))  # every permutation canonicalizes to I
        self.start: NDArray = self.encode(*self.canon(ident, np.array([(1 << self.k) - 1], dtype=np.int64)))

    def canon(self, rows: NDArray, r: NDArray) -> Tuple[NDArray, NDArray]:
        n: int = self.n
        cols: NDArray = np.zeros(rows.shape, dtype=np.int64)
        for i in range(n):
            cols |= ((rows[:, i:i + 1] >> np.arange(n)) & 1) << i
        order: NDArray = np.argsort(cols, axis=1, kind="stable")
        new_rows: NDArray = np.zeros(rows.shape, dtype=np.int64)
        for m in range(n):
            new_rows |= ((rows >> order[:, m:m + 1]) & 1) << m
        sigma: NDArray = np.argsort(order, axis=1)  # old column -> new column
        new_r: NDArray = np.zeros(r.shape, dtype=np.int64)
        for q in range(self.k):
            new_r |= ((r >> q) & 1) << self.pair_idx[sigma[:, self.pu[q]], sigma[:, self.pv[q]]]
        return new_rows, new_r

    def encode(self, rows: NDArray, r: NDArray) -> NDArray:
        out: NDArray = np.zeros((rows.shape[0], self.words + 1), dtype=np.uint64)
        for i in range(self.n):
            w, s = divmod(i, self.per_word)
            out[:, w] |= rows[:, i].astype(np.uint64) << np.uint64(self.n * s)
        out[:, self.words] = r.astype(np.uint64)
        return np.ascontiguousarray(out).view(self.key_dtype).ravel()

    def decode(self, keys: NDArray) -> Tuple[NDArray, NDArray]:
        arr: NDArray = np.ascontiguousarray(keys).view(np.uint64).reshape(-1, self.words + 1)
        rows: NDArray = np.zeros((arr.shape[0], self.n), dtype=np.int64)
        for i in range(self.n):
            w, s = divmod(i, self.per_word)
            rows[:, i] = ((arr[:, w] >> np.uint64(self.n * s)) & np.uint64((1 << self.n) - 1)).astype(np.int64)
        return rows, arr[:, self.words].astype(np.int64)

    def h(self, rows: NDArray, r: NDArray) -> NDArray:
        """The admissible bound of zz_all_optimal_symmetric: |R| + #non-final wires (+1 if all final but R is not empty)."""
        pending: NDArray = np.zeros(r.shape, dtype=np.int64)
        for q in range(self.k):
            pending += (r >> q) & 1
        bad: NDArray = (self.pop_n[rows] != 1).sum(axis=1)
        return pending + bad + ((r != 0) & (bad == 0))

    def mobility(self, rows: NDArray, r: NDArray) -> NDArray:
        """Number of allowed CNOTs that would apply a pending term right away."""
        out: NDArray = np.zeros(rows.shape[0], dtype=np.int64)
        for c, t in self.edges:
            out += (self.term_bit[rows[:, t] ^ rows[:, c]] & r) != 0
        return out

    def children(self, keys: NDArray, g: int, bound: int, pair_only: bool):
        """Yield (edge index, parent positions, canonical child keys) for the children at depth g with g + h <= bound."""
        rows, r = self.decode(keys)
        for e, (c, t) in enumerate(self.edges):
            rows2: NDArray = rows.copy()
            rows2[:, t] ^= rows[:, c]
            r2: NDArray = r & ~self.term_bit[rows2[:, t]]
            keep: NDArray = g + self.h(rows2, r2) <= bound
            if pair_only:
                keep &= self.pop_n[rows2[:, t]] <= 2  # pair model: every wire holds one variable or a pair
            idx: NDArray = np.nonzero(keep)[0]
            if idx.size:
                yield e, idx, self.encode(*self.canon(rows2[idx], r2[idx]))

    def state_after(self, prefix: Sequence[Tuple[int, int]]) -> Tuple[NDArray, NDArray]:
        """(rows, pending pairs) after applying the CNOTs in `prefix` to the start (not canonicalized)."""
        rows: NDArray = np.array([[1 << i for i in range(self.n)]], dtype=np.int64)
        r: NDArray = np.array([(1 << self.k) - 1], dtype=np.int64)
        for c, t in prefix:
            rows[0, t] ^= rows[0, c]
            r &= ~self.term_bit[rows[:, t]]
        return rows, r

    def rebuild(self, layers: List[NDArray], depth: int) -> List[Tuple[int, int]]:
        """Walk back from the goal at `depth` through sorted layers (layers[g] holds states at depth g). Canonical
        relabeling permutes logical qubits only, never wires, so the wire operations found are the circuit."""
        ops: List[Tuple[int, int]] = []
        key: NDArray = self.goal.copy()
        for g in range(depth, 0, -1):
            rows, r = self.decode(key)
            hit: Optional[NDArray] = None
            for c, t in self.edges:
                rows_p: NDArray = rows.copy()
                rows_p[:, t] ^= rows[:, c]  # a CNOT is its own inverse on A
                applied: int = int(self.term_bit[rows[0, t]])
                for r_p in [int(r[0])] + ([int(r[0]) | applied] if applied & ~int(r[0]) else []):
                    key_p: NDArray = self.encode(*self.canon(rows_p, np.array([r_p], dtype=np.int64)))
                    if _in_sorted(key_p, layers[g - 1])[0]:
                        hit = key_p
                        break
                if hit is not None:
                    ops.append((c, t))
                    key = hit
                    break
            assert hit is not None, "no predecessor found while rebuilding the circuit"
        return ops[::-1]


class _ZZSpaceWide:
    """_ZZSpace for 12 <= n <= 16. C(n, 2) pending pairs no longer fit one 64-bit word, so they are kept in R words of
    62 bits (r has shape (B, R)). Same model, canonical form, bound h and mobility score; same interface."""
    BITS: int = 62

    def __init__(self, n: int, topology: str):
        assert n <= 16, "rows are stored as 16-bit masks"
        self.n: int = n
        pairs: List[Tuple[int, int]] = [(i, j) for i in range(n) for j in range(i + 1, n)]
        self.k: int = len(pairs)
        self.R: int = -(-self.k // self.BITS)
        self.pair_idx: NDArray = np.zeros((n, n), dtype=np.int64)
        for q, (i, j) in enumerate(pairs):
            self.pair_idx[i, j] = self.pair_idx[j, i] = q
        self.pu: NDArray = np.array([i for i, _ in pairs], dtype=np.int64)
        self.pv: NDArray = np.array([j for _, j in pairs], dtype=np.int64)
        self.term_word: NDArray = np.zeros(1 << n, dtype=np.int64)
        self.term_mask: NDArray = np.zeros(1 << n, dtype=np.int64)
        for q, (i, j) in enumerate(pairs):
            self.term_word[(1 << i) | (1 << j)] = q // self.BITS
            self.term_mask[(1 << i) | (1 << j)] = 1 << (q % self.BITS)
        self.pop16: NDArray = np.array([_popcount(x) for x in range(1 << 16)], dtype=np.int64)
        self.pop_n: NDArray = self.pop16[:1 << n]
        self.edges: List[Tuple[int, int]] = coupling_edges(n, topology)
        self.per_word: int = 64 // n
        self.words: int = -(-n // self.per_word)
        self.key_dtype: np.dtype = np.dtype((np.void, 8 * (self.words + self.R)))
        ident: NDArray = np.array([[1 << i for i in range(n)]], dtype=np.int64)
        self.goal: NDArray = self.encode(ident, np.zeros((1, self.R), dtype=np.int64))
        self.start: NDArray = self.encode(*self.canon(ident, self.full_r(1)))

    def full_r(self, b: int) -> NDArray:
        r: NDArray = np.zeros((b, self.R), dtype=np.int64)
        for q in range(self.k):
            r[:, q // self.BITS] |= 1 << (q % self.BITS)
        return r

    def clear_terms(self, r: NDArray, rows_t: NDArray) -> NDArray:
        r2: NDArray = r.copy()
        r2[np.arange(r.shape[0]), self.term_word[rows_t]] &= ~self.term_mask[rows_t]
        return r2

    def canon(self, rows: NDArray, r: NDArray) -> Tuple[NDArray, NDArray]:
        n: int = self.n
        cols: NDArray = np.zeros(rows.shape, dtype=np.int64)
        for i in range(n):
            cols |= ((rows[:, i:i + 1] >> np.arange(n)) & 1) << i
        order: NDArray = np.argsort(cols, axis=1, kind="stable")
        new_rows: NDArray = np.zeros(rows.shape, dtype=np.int64)
        for m in range(n):
            new_rows |= ((rows >> order[:, m:m + 1]) & 1) << m
        sigma: NDArray = np.argsort(order, axis=1)
        new_r: NDArray = np.zeros(r.shape, dtype=np.int64)
        for q in range(self.k):
            bit: NDArray = (r[:, q // self.BITS] >> (q % self.BITS)) & 1
            q2: NDArray = self.pair_idx[sigma[:, self.pu[q]], sigma[:, self.pv[q]]]
            for w in range(self.R):
                new_r[:, w] |= np.where(q2 // self.BITS == w, bit << (q2 % self.BITS), 0)
        return new_rows, new_r

    def encode(self, rows: NDArray, r: NDArray) -> NDArray:
        out: NDArray = np.zeros((rows.shape[0], self.words + self.R), dtype=np.uint64)
        for i in range(self.n):
            w, s = divmod(i, self.per_word)
            out[:, w] |= rows[:, i].astype(np.uint64) << np.uint64(self.n * s)
        out[:, self.words:] = r.astype(np.uint64)
        return np.ascontiguousarray(out).view(self.key_dtype).ravel()

    def decode(self, keys: NDArray) -> Tuple[NDArray, NDArray]:
        arr: NDArray = np.ascontiguousarray(keys).view(np.uint64).reshape(-1, self.words + self.R)
        rows: NDArray = np.zeros((arr.shape[0], self.n), dtype=np.int64)
        for i in range(self.n):
            w, s = divmod(i, self.per_word)
            rows[:, i] = ((arr[:, w] >> np.uint64(self.n * s)) & np.uint64((1 << self.n) - 1)).astype(np.int64)
        return rows, arr[:, self.words:].astype(np.int64)

    def h(self, rows: NDArray, r: NDArray) -> NDArray:
        pending: NDArray = np.zeros(r.shape[0], dtype=np.int64)
        for w in range(self.R):
            for s in (0, 16, 32, 48):
                pending += self.pop16[(r[:, w] >> s) & 0xFFFF]
        bad: NDArray = (self.pop_n[rows] != 1).sum(axis=1)
        return pending + bad + ((pending > 0) & (bad == 0))

    def mobility(self, rows: NDArray, r: NDArray) -> NDArray:
        out: NDArray = np.zeros(rows.shape[0], dtype=np.int64)
        idx: NDArray = np.arange(rows.shape[0])
        for c, t in self.edges:
            x: NDArray = rows[:, t] ^ rows[:, c]
            out += (r[idx, self.term_word[x]] & self.term_mask[x]) != 0
        return out

    def children(self, keys: NDArray, g: int, bound: int, pair_only: bool):
        rows, r = self.decode(keys)
        for e, (c, t) in enumerate(self.edges):
            rows2: NDArray = rows.copy()
            rows2[:, t] ^= rows[:, c]
            r2: NDArray = self.clear_terms(r, rows2[:, t])
            keep: NDArray = g + self.h(rows2, r2) <= bound
            if pair_only:
                keep &= self.pop_n[rows2[:, t]] <= 2
            idx: NDArray = np.nonzero(keep)[0]
            if idx.size:
                yield e, idx, self.encode(*self.canon(rows2[idx], r2[idx]))

    def state_after(self, prefix: Sequence[Tuple[int, int]]) -> Tuple[NDArray, NDArray]:
        rows: NDArray = np.array([[1 << i for i in range(self.n)]], dtype=np.int64)
        r: NDArray = self.full_r(1)
        for c, t in prefix:
            rows[0, t] ^= rows[0, c]
            r = self.clear_terms(r, rows[:, t])
        return rows, r

    def rebuild(self, layers: List[NDArray], depth: int) -> List[Tuple[int, int]]:
        ops: List[Tuple[int, int]] = []
        key: NDArray = self.goal.copy()
        for g in range(depth, 0, -1):
            rows, r = self.decode(key)
            hit: Optional[NDArray] = None
            for c, t in self.edges:
                rows_p: NDArray = rows.copy()
                rows_p[:, t] ^= rows[:, c]
                cands: List[NDArray] = [r]
                w, m = int(self.term_word[rows[0, t]]), int(self.term_mask[rows[0, t]])
                if m and not int(r[0, w]) & m:
                    r_p: NDArray = r.copy()
                    r_p[0, w] |= m
                    cands.append(r_p)
                for rp in cands:
                    key_p: NDArray = self.encode(*self.canon(rows_p, rp))
                    if _in_sorted(key_p, layers[g - 1])[0]:
                        hit = key_p
                        break
                if hit is not None:
                    ops.append((c, t))
                    key = hit
                    break
            assert hit is not None, "no predecessor found while rebuilding the circuit"
        return ops[::-1]


def _in_sorted(keys: NDArray, layer: NDArray) -> NDArray:
    if layer.size == 0:
        return np.zeros(keys.shape, dtype=bool)
    pos: NDArray = np.minimum(np.searchsorted(layer, keys), layer.size - 1)
    return layer[pos] == keys


def cnot_depth(ops: Sequence[Tuple[int, int]], n: int) -> int:
    """CNOT depth with as-soon-as-possible scheduling (a CNOT on wires c, t starts after both wires are free)."""
    ready: List[int] = [0] * n
    for c, t in ops:
        ready[c] = ready[t] = max(ready[c], ready[t]) + 1
    return max(ready) if ops else 0


def zz_terms(n: int) -> List[int]:
    return [(1 << i) | (1 << j) for i in range(n) for j in range(i + 1, n)]


def zz_beam_search(n: int, topology: str, bound: int, beam: int, mob: float = 0.5, seed: int = 0,
                   pair_only: bool = True, verbose: bool = False, prefix: Optional[Sequence[Tuple[int, int]]] = None,
                   wide: bool = False) -> Optional[List[Tuple[int, int]]]:
    """Beam-limited version of the symmetry-reduced layered search for all-pairs ZZ with a free final order, for any
    n <= 11 (the exact search stops at about 8 qubits). Children are pruned exactly as in zz_all_optimal_symmetric
    (g + h <= bound with the admissible h), restricted by default to the pair model (every wire holds one variable or a
    pair, which all optimal circuits for n <= 7 do). When a layer has more than `beam` canonical states, only the `beam`
    states with the lowest h - mob * (number of CNOTs that would apply a pending term right away) are kept, ties broken
    at random. A returned circuit is valid and has at most `bound` CNOTs; None proves nothing.
    With `prefix`, the circuit must start with those CNOTs (used by zz_lns). n <= 11 uses one-word keys; 12 <= n <= 16
    (or wide=True) uses _ZZSpaceWide."""
    sp: Any = _ZZSpaceWide(n, topology) if (wide or n > 11) else _ZZSpace(n, topology)
    rng: np.random.Generator = np.random.default_rng(seed)
    start_time: float = time.time()
    head: List[Tuple[int, int]] = list(prefix) if prefix else []
    start: NDArray = sp.encode(*sp.canon(*sp.state_after(head))) if head else sp.start
    bound -= len(head)
    if bound < 0:
        return None
    if _in_sorted(sp.goal, start)[0]:
        return head
    layers: List[NDArray] = [np.sort(start)]
    chunk: int = 1 << 18
    for g in range(1, bound + 1):
        frontier: NDArray = layers[-1]
        parts: List[NDArray] = []
        total: int = 0
        for lo in range(0, frontier.size, chunk):
            for _, _, ck in sp.children(frontier[lo:lo + chunk], g, bound, pair_only):
                parts.append(np.unique(ck))
                total += parts[-1].size
            if total > 6 * beam:  # keep memory bounded while a layer is being built
                parts = [np.unique(np.concatenate(parts))]
                total = parts[0].size
        cand: NDArray = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=sp.key_dtype)
        if g >= 2:
            cand = cand[~_in_sorted(cand, layers[g - 2])]  # undoing the last CNOT returns to depth g - 2
        if _in_sorted(sp.goal, cand)[0]:
            layers.append(cand)
            return head + sp.rebuild(layers, g)
        n_all: int = cand.size
        if cand.size > beam:
            score: NDArray = np.empty(cand.size, dtype=np.float64)
            for lo in range(0, cand.size, chunk):
                rows, r = sp.decode(cand[lo:lo + chunk])
                score[lo:lo + chunk] = sp.h(rows, r) - mob * sp.mobility(rows, r)
            score += 1e-3 * rng.random(cand.size)
            cand = np.sort(cand[np.argpartition(score, beam)[:beam]])
        layers.append(cand)
        if verbose:
            print(f"  depth {g}: {n_all:,} states, kept {cand.size:,} ({time.time() - start_time:.0f}s)", flush=True)
        if cand.size == 0:
            return None
    return None


def zz_lns(ops: Sequence[Tuple[int, int]], topology: str = "line", beam: int = 100_000, mob: float = 0.5,
           step: int = 3, seeds: int = 1, verbose: bool = False) -> List[Tuple[int, int]]:
    """Large-neighbourhood search for a shorter all-pairs ZZ circuit (free final order). For every cut point k, keep
    the first k CNOTs of the incumbent and ask zz_beam_search for a completion that makes the whole circuit at least
    one CNOT shorter. Do the same on the reversed circuit, which is also valid (it visits the same states with the
    qubits relabeled), so suffixes are re-optimized too. Each improvement becomes the incumbent; the scan resumes at the
    cut that improved. Returns the shortest verified circuit found (`ops` itself if nothing shorter)."""
    n: int = max(max(c, t) for c, t in ops) + 1
    best: List[Tuple[int, int]] = [(int(c), int(t)) for c, t in ops]
    assert zz_check(n, best, topology), "the input circuit is not a valid all-pairs ZZ circuit"
    resume: Dict[str, int] = {"forward": 0, "reverse": 0}
    improved: bool = True
    while improved:
        improved = False
        for direction in ("forward", "reverse"):
            base: List[Tuple[int, int]] = best if direction == "forward" else best[::-1]
            for k in range(resume[direction], max(len(base) - 8, 1), step):
                for seed in range(seeds):
                    start_time: float = time.time()
                    cand: Optional[List[Tuple[int, int]]] = zz_beam_search(n, topology, len(best) - 1, beam, mob,
                                                                           seed, prefix=base[:k])
                    found: bool = cand is not None and len(cand) < len(best) and zz_check(n, cand, topology)
                    if verbose:
                        print(f"  {direction} cut {k}, seed {seed}: "
                              f"{'found ' + str(len(cand)) + ' CNOTs' if found and cand else 'none'} "
                              f"({time.time() - start_time:.0f}s)", flush=True)
                    if found and cand is not None:
                        best = cand
                        resume = {"forward": k if direction == "forward" else 0,
                                  "reverse": k if direction == "reverse" else 0}
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
    return best


def zz_min_depth(n: int, topology: str, bound: int, pair_only: bool = False, all_lengths: bool = False,
                 max_states: int = 40_000_000, verbose: bool = False
                 ) -> Tuple[Optional[int], Optional[List[Tuple[int, int]]]]:
    """Exact minimum CNOT depth among all-pairs ZZ circuits (free final order) with exactly `bound` CNOTs.
    1. Layered search for every canonical state with g + h <= bound (deduplicated across layers, which is exact when
       `bound` is the optimum; all_lengths keeps a state at every depth it occurs, needed when bound > optimum).
    2. Backward pass: keep the states on some circuit that reaches the goal in exactly `bound` CNOTs.
    3. Forward dynamic program over those states with per-wire ready times (a CNOT on wires c, t runs at
       max(ready[c], ready[t]) + 1). Each state keeps its Pareto-minimal ready vectors and a witness circuit. Canonical
       relabeling permutes logical qubits only, never wires, so ready vectors are unaffected by it.
    Returns (minimum depth, a witness circuit), or (None, None) if no circuit has exactly `bound` CNOTs."""
    sp: _ZZSpace = _ZZSpace(n, topology)
    layers: List[NDArray] = [np.sort(sp.start)]
    seen: NDArray = layers[0]
    total: int = 1
    for g in range(1, bound + 1):
        parts: List[NDArray] = [ck for _, _, ck in sp.children(layers[-1], g, bound, pair_only)]
        cand: NDArray = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=sp.key_dtype)
        if not all_lengths:
            cand = cand[~_in_sorted(cand, seen)]
            seen = np.sort(np.concatenate([seen, cand]))
        total += cand.size
        if total > max_states:
            raise MemoryError(f"more than {max_states:,} states by depth {g}")
        layers.append(cand)
    if not _in_sorted(sp.goal, layers[bound])[0]:
        return None, None
    good: List[NDArray] = [np.zeros(0, dtype=sp.key_dtype)] * (bound + 1)
    good[bound] = sp.goal.copy()
    for g in range(bound - 1, -1, -1):
        keep: NDArray = np.zeros(layers[g].size, dtype=bool)
        for _, idx, ck in sp.children(layers[g], g + 1, bound, pair_only):
            keep[idx[_in_sorted(ck, good[g + 1])]] = True
        good[g] = layers[g][keep]
    if verbose:
        on_circuits: NDArray = np.concatenate(good)
        in_pair: bool = bool((sp.pop_n[sp.decode(on_circuits)[0]] <= 2).all())
        print(f"  {total:,} states searched; {on_circuits.size:,} canonical states lie on circuits with {bound} CNOTs, "
              f"{'all' if in_pair else 'not all'} in the pair model", flush=True)
    Entry = Tuple[Tuple[int, ...], Tuple[Tuple[int, int], ...]]
    front: Dict[bytes, List[Entry]] = {good[0][0].tobytes(): [(tuple([0] * n), ())]}
    for g in range(bound):
        names: List[bytes] = list(front.keys())
        keys: NDArray = np.frombuffer(b"".join(names), dtype=sp.key_dtype)
        nxt: Dict[bytes, List[Entry]] = {}
        for e, idx, ck in sp.children(keys, g + 1, bound, pair_only):
            ok: NDArray = _in_sorted(ck, good[g + 1])
            c, t = sp.edges[e]
            for pi, child in zip(idx[ok], ck[ok]):
                for vec, ops in front[names[pi]]:
                    v: List[int] = list(vec)
                    v[c] = v[t] = max(vec[c], vec[t]) + 1
                    nxt.setdefault(child.tobytes(), []).append((tuple(v), ops + ((c, t),)))
        for name, lst in nxt.items():  # keep the Pareto-minimal ready vectors
            lst.sort(key=lambda x: (max(x[0]), x[0]))
            kept: List[Entry] = []
            for vec, ops in lst:
                if not any(all(u <= w for u, w in zip(kv, vec)) for kv, _ in kept):
                    kept.append((vec, ops))
            nxt[name] = kept
        front = nxt
    best_vec, best_ops = min(front[sp.goal[0].tobytes()], key=lambda x: max(x[0]))
    ops_list: List[Tuple[int, int]] = list(best_ops)
    assert simulate_phase(n, zz_terms(n), ops_list, identity_rows(n), perm=True) and cnot_depth(ops_list, n) == max(best_vec)
    return max(best_vec), ops_list


def zz_check(n: int, ops: Sequence[Tuple[int, int]], topology: str = "line") -> bool:
    """True iff the CNOTs use only allowed wire pairs, every pair x_i xor x_j appears on some wire, and the circuit ends
    in a permutation of the single variables. Plain Python integers, so any n works (identity_rows is 16-bit)."""
    allowed: set = set(coupling_edges(n, topology))
    rows: List[int] = [1 << i for i in range(n)]
    seen: set = set()
    for c, t in ops:
        if (c, t) not in allowed:
            return False
        rows[t] ^= rows[c]
        seen.add(rows[t])
    return set(zz_terms(n)) <= seen and sorted(rows) == [1 << i for i in range(n)]


def zz_line_construction(n: int) -> List[Tuple[int, int]]:
    """A clean all-pairs ZZ circuit on a line for every n >= 3: (n-1)^2 + 1 CNOTs and CNOT depth 4n - 8 for n >= 4
    (Parity Twine: n^2 - 1 and 4n - 4). The wires hold the edges of a path through {0, x_1, ..., x_n} in wire order
    (wire q holds {p_q, p_q+1}; 0 stands for a single variable), and every pair that becomes adjacent in the path is a
    pair parity on a wire. Moves: swapping interior path positions q, q+1 is CX(q, q-1) CX(q, q+1) (2 CNOTs, 2 new
    adjacencies); swapping the two left-most positions is CX(0, 1); swapping the two right-most is CX(n-1, n-2).
    Schedule: an entry ladder gives the path x_1, 0, x_2, ..., x_n; the labels x_{n-3}, ..., x_2 move right in turn to
    position n-2 (insertion sort), and then x_1 after a left-end swap with 0; the last two labels swap at the right end
    once before the first move and after every move; an exit ladder returns to single variables. It is the exact
    optimum among such path ('spanning-line') circuits for n <= 8."""
    if n == 3:
        return [(1, 2), (0, 1), (2, 1), (0, 1), (1, 2)]
    assert n >= 4, "n must be at least 3"
    ops: List[Tuple[int, int]] = [(i, i + 1) for i in range(n - 2, 0, -1)]  # entry ladder
    ops.append((n - 1, n - 2))
    for j in range(1, n - 3):
        for q in range(n - 2 - j, n - 2):
            ops += [(q, q - 1), (q, q + 1)]
        ops.append((n - 1, n - 2))
    ops.append((0, 1))
    for q in range(1, n - 2):
        ops += [(q, q - 1), (q, q + 1)]
    ops.append((n - 1, n - 2))
    ops += [(i, i + 1) for i in range(n - 1)]  # exit ladder
    return ops


def _load_ops(path: str) -> List[Tuple[int, int]]:
    """A circuit from a pickled list of (control, target) pairs, or the first solution in a DeepXube results dir/file."""
    obj: Any = _load(os.path.join(path, "results.pkl") if os.path.isdir(path) else path)
    if isinstance(obj, dict):
        return [(int(a.ctrl), int(a.targ)) for a in obj["actions"][0]]
    return [(int(c), int(t)) for c, t in obj]


def _cmd_zz_beam(args: argparse.Namespace) -> None:
    start_time: float = time.time()
    prefix: Optional[List[Tuple[int, int]]] = None
    if args.prefix:
        prefix = _load_ops(args.prefix)
        prefix = prefix[:len(prefix) - args.drop] if args.drop else prefix
        assert max(max(c, t) for c, t in prefix) < args.n, "the prefix uses a wire beyond --n"
        print(f"starting from the first {len(prefix)} CNOTs of {args.prefix}")
    ops: Optional[List[Tuple[int, int]]] = zz_beam_search(args.n, args.topology, args.bound, args.beam, args.mob,
                                                          args.seed, pair_only=not args.full, verbose=args.verbose,
                                                          prefix=prefix)
    if ops is None:
        print(f"no circuit with <= {args.bound} CNOTs found with beam {args.beam:,} ({time.time() - start_time:.0f}s); "
              f"this proves nothing, try a larger --beam or --bound")
        return
    assert simulate_phase(args.n, zz_terms(args.n), ops, identity_rows(args.n), perm=True), "circuit is wrong"
    assert all(e in coupling_edges(args.n, args.topology) for e in ops), "circuit uses a forbidden CNOT"
    print(f"all {len(zz_terms(args.n))} ZZ terms on {args.n} qubits ({args.topology}, free final order): {len(ops)} CNOTs, "
          f"depth {cnot_depth(ops, args.n)}, verified ({time.time() - start_time:.0f}s)\n"
          + " ".join(f"CX({c},{t})" for c, t in ops))
    if args.out:
        with open(args.out, "wb") as f:
            pickle.dump(ops, f)
        print(f"saved to {args.out}")


def _cmd_zz_lns(args: argparse.Namespace) -> None:
    start_time: float = time.time()
    ops: List[Tuple[int, int]] = _load_ops(args.circuit)
    n: int = max(max(c, t) for c, t in ops) + 1
    print(f"{args.circuit}: {n} qubits, {len(ops)} CNOTs; large-neighbourhood search with beam {args.beam:,}")
    best: List[Tuple[int, int]] = zz_lns(ops, args.topology, args.beam, args.mob, args.step, args.seeds, args.verbose)
    assert zz_check(n, best, args.topology), "circuit is wrong"
    print(f"best: {len(best)} CNOTs, depth {cnot_depth(best, n)}, verified ({time.time() - start_time:.0f}s)\n"
          + " ".join(f"CX({c},{t})" for c, t in best))
    if args.out:
        with open(args.out, "wb") as f:
            pickle.dump(best, f)
        print(f"saved to {args.out}")


def _cmd_zz_mindepth(args: argparse.Namespace) -> None:
    start_time: float = time.time()
    depth, ops = zz_min_depth(args.n, args.topology, args.bound, args.pair, args.all_lengths, args.max_states,
                              verbose=True)
    model: str = " in the pair model" if args.pair else ""
    if depth is None or ops is None:
        print(f"no circuit with exactly {args.bound} CNOTs{model}")
        return
    print(f"minimum CNOT depth among circuits with {args.bound} CNOTs{model}: {depth} ({time.time() - start_time:.0f}s)\n"
          "witness (verified): " + " ".join(f"CX({c},{t})" for c, t in ops))


def phase_unitary(n: int, ops: Sequence[Tuple[int, int]], angles: Dict[int, float]) -> Tuple[NDArray, List[int], List[int]]:
    """The full 2^n x 2^n unitary of a CNOT + Rz circuit, gate by gate: the CNOTs in `ops`, plus Rz(2 theta) for the term
    exp(-i theta Z^p) on the first wire that holds the parity p. Wire q is bit q of the basis index. Returns (unitary,
    final wire contents, terms never applied)."""
    size: int = 1 << n
    u: NDArray = np.eye(size, dtype=np.complex128)
    basis: NDArray = np.arange(size)
    wires: List[int] = [1 << q for q in range(n)]
    todo: Dict[int, float] = dict(angles)

    def rotate(mat: NDArray, q: int) -> NDArray:  # Rz(phi) = diag(exp(-i phi/2), exp(i phi/2)) with phi = 2 theta
        theta: float = todo.pop(wires[q])
        return mat * np.where((basis >> q) & 1, np.exp(1j * theta), np.exp(-1j * theta))[:, None]

    for q in range(n):
        if wires[q] in todo:
            u = rotate(u, q)
    for c, t in ops:
        u = u[np.where((basis >> c) & 1, basis ^ (1 << t), basis)]
        wires[t] ^= wires[c]
        if wires[t] in todo:
            u = rotate(u, t)
    return u, wires, sorted(todo)


def phase_target(n: int, angles: Dict[int, float], wires: Sequence[int]) -> NDArray:
    """The unitary L exp(-i sum theta_p Z^p), built from the +-1 eigenvalues of Pauli Z products. L sends |x> to the
    basis state whose bit q is the parity wires[q] of x (a qubit permutation when every wire holds one variable)."""
    size: int = 1 << n
    x: NDArray = np.arange(size)
    z: List[NDArray] = [1.0 - 2.0 * ((x >> q) & 1) for q in range(n)]
    exponent: NDArray = np.zeros(size)
    for p, theta in angles.items():
        exponent += theta * np.prod([z[q] for q in range(n) if (p >> q) & 1], axis=0)
    y: NDArray = np.zeros(size, dtype=np.int64)
    for q in range(n):
        y |= (np.array([_popcount(int(v) & int(wires[q])) & 1 for v in x], dtype=np.int64)) << q
    v_mat: NDArray = np.zeros((size, size), dtype=np.complex128)
    v_mat[y, x] = np.exp(-1j * exponent)
    return v_mat


def unitary_error(n: int, terms: Sequence[int], ops: Sequence[Tuple[int, int]], rng: np.random.Generator,
                  reps: int = 2) -> Optional[float]:
    """Largest entry of |circuit - target| up to a global phase, over `reps` sets of random angles in (-pi, pi) for the
    terms and for one-qubit Z rotations; None if some term is never applied."""
    worst: float = 0.0
    for _ in range(reps):
        angles: Dict[int, float] = {int(p): float(rng.uniform(-np.pi, np.pi)) for p in terms}
        angles.update({1 << q: float(rng.uniform(-np.pi, np.pi)) for q in range(n)})
        u, wires, missing = phase_unitary(n, ops, angles)
        if missing:
            return None
        v_mat: NDArray = phase_target(n, angles, wires)
        row: int = int(np.argmax(np.abs(v_mat[:, 0])))
        phase: complex = complex(u[row, 0] / v_mat[row, 0])
        worst = max(worst, float(np.max(np.abs(u - phase * v_mat))))
    return worst


def verify_phase_circuit(n: int, ops: Sequence[Tuple[int, int]], terms: Sequence[int], topology: str,
                         goal_rows: Sequence[int], perm: bool, rng: np.random.Generator, reps: int = 2) -> Tuple[bool, str]:
    """Complete check of a CNOT + Rz circuit against its instance: every CNOT is allowed by the coupling graph; the final
    linear map is the requested goal map (with perm, any row permutation of it, i.e. a free output order); every term is
    applied; and the full 2^n x 2^n unitary, with Rz(2 theta) for random angles, equals the target exp(-i sum theta Z^p)
    followed by the final map, up to a global phase. Returns (passed, message)."""
    allowed: set = set(coupling_edges(n, topology))
    for c, t in ops:
        if (c, t) not in allowed:
            return False, f"CNOT({c},{t}) is not allowed on a {topology}"
    wires: List[int] = [1 << q for q in range(n)]
    for c, t in ops:
        wires[t] ^= wires[c]
    goal: List[int] = [int(r) for r in goal_rows]
    if (sorted(wires) != sorted(goal)) if perm else (wires != goal):
        return False, "the final map is not a goal map" + (" (no permutation of the goal rows)" if perm else "")
    err: Optional[float] = unitary_error(n, terms, ops, rng, reps)
    if err is None:
        return False, "a term is never applied"
    if err > 1e-9:
        return False, f"unitary WRONG (error {err:.1e})"
    return True, f"unitary correct (error {err:.1e})"


def _domain_options(res_path: str) -> Optional[Tuple[str, bool]]:
    """(topology, perm) from the --domain argument recorded in a deepxube solve results folder, if any."""
    out: str = os.path.join(res_path if os.path.isdir(res_path) else os.path.dirname(res_path), "output.txt")
    if not os.path.exists(out):
        return None
    m = re.search(r"--domain (\S+)", open(out, errors="ignore").read(4000))
    if m is None:
        return None
    dom: str = m.group(1)
    return ("line" if "_line" in dom else "ring" if "_ring" in dom else "full"), "_perm" in dom


def _cmd_unitary_check(args: argparse.Namespace) -> None:
    """Full quantum check: simulate every gate of the circuits and compare with the intended unitary. Exits with status 1
    if any circuit fails (disallowed CNOT, wrong final map, missing term or wrong unitary)."""
    rng: np.random.Generator = np.random.default_rng(args.seed)
    failures: int = 0
    for path in args.circuit:
        ops: List[Tuple[int, int]] = _load_ops(path)
        n: int = max(max(c, t) for c, t in ops) + 1
        if n > args.max_n:
            print(f"{path}: {n} qubits, skipped (--max_n {args.max_n})")
            continue
        goal: List[int] = ([1 << (n - 1 - q) for q in range(n)] if args.final == "reversed" else [1 << q for q in range(n)])
        ok, msg = verify_phase_circuit(n, ops, zz_terms(n), args.topology, goal, args.final == "any", rng, args.reps)
        failures += not ok
        order: List[int] = [w.bit_length() - 1 for w in phase_unitary(n, ops, {})[1]]
        print(f"{path}: {n} qubits, {len(ops)} CNOTs, {msg}; wire q ends with qubit {order}"
              + ("" if ok else f" [FAILED: {args.topology}, final order {args.final}]"))
    for res_path in args.results:
        res: Dict[str, Any] = _load(os.path.join(res_path, "results.pkl") if os.path.isdir(res_path) else res_path)
        opts: Optional[Tuple[str, bool]] = _domain_options(res_path)
        topology, perm = opts if opts is not None else (args.topology, args.final == "any")
        good: int = 0
        total: int = 0
        worst: List[str] = []
        for state, goal_st, acts, solved in zip(res["states"], res["goals"], res["actions"], res["solved"]):
            n = int(state.rows.shape[0])
            if not solved or n > args.max_n:
                continue
            total += 1
            ok, msg = verify_phase_circuit(n, [(a.ctrl, a.targ) for a in acts], np.flatnonzero(state.rem).tolist(), topology,
                                           goal_st.rows, perm, rng, args.reps)
            good += ok
            if not ok:
                worst.append(msg)
        failures += total - good
        print(f"{res_path}: {good}/{total} solved circuits pass ({topology}, {'free' if perm else 'fixed'} final order: "
              f"allowed CNOTs, goal map, all terms, correct unitary)" + (f"; first failure: {worst[0]}" if worst else ""))
    if failures:
        print(f"unitary_check: {failures} circuit(s) FAILED")
        sys.exit(1)


def _cmd_zz_construct(args: argparse.Namespace) -> None:
    print(" n   CNOTs   Parity Twine (n^2-1)   saved   depth   Parity Twine depth (4n-4)   verified")
    for n in range(args.n_min if args.n_min else args.n, args.n + 1):
        ops: List[Tuple[int, int]] = zz_line_construction(n)
        ok: bool = zz_check(n, ops, "line")
        print(f"{n:2d}  {len(ops):6d}   {n * n - 1:20d}   {n * n - 1 - len(ops):5d}   {cnot_depth(ops, n):5d}   "
              f"{4 * n - 4:25d}   {ok}")
    if args.out:
        with open(args.out, "wb") as f:
            pickle.dump(zz_line_construction(args.n), f)
        print(f"saved the {args.n}-qubit circuit to {args.out}")


def _cmd_zz_verify(args: argparse.Namespace) -> None:
    failed: bool = False
    for path in args.circuit:
        ops: List[Tuple[int, int]] = _load_ops(path)
        n: int = args.n if args.n else max(max(c, t) for c, t in ops) + 1
        ok: bool = zz_check(n, ops, "full")
        ok_edges: bool = all(e in coupling_edges(n, args.topology) for e in ops)
        print(f"{path}: {n} qubits, {len(ops)} CNOTs, depth {cnot_depth(ops, n)}; applies all {len(zz_terms(n))} ZZ terms "
              f"and ends in a qubit permutation: {ok}; only {args.topology} CNOTs: {ok_edges}")
        failed = failed or not (ok and ok_edges)
    if failed:
        print("zz_verify: at least one circuit FAILED")
        sys.exit(1)


def _cmd_selftest(_args: argparse.Namespace) -> None:
    del _args  # the argparse dispatch passes the parsed arguments; the self test needs none
    rng: np.random.Generator = np.random.default_rng(0)
    for n in [2, 3, 4, 5, 6, 8, 11, 16]:
        a: NDArray = random_invertible(200, n, rng)
        a_inv: NDArray = gf2_inv(a, n)
        ident: NDArray = np.tile(identity_rows(n), (a.shape[0], 1))
        assert np.array_equal(gf2_matmul(a, a_inv, n), ident) and np.array_equal(gf2_matmul(a_inv, a, n), ident)
        assert np.array_equal(gf2_transpose(gf2_transpose(a, n), n), a)
        for rows in a[:20]:
            best_classical(rows, n)  # asserts that every baseline circuit is valid
            best_classical(rows, n, "line")  # ... and that Steiner-Gauss only uses neighbouring qubits
    print("GF(2) helpers and classical baselines: OK")

    # transitions match left-multiplication by elementary matrices; features are consistent
    n = 6
    domain: CNOTSynth = CNOTSynth(n=n)
    states, goals = domain.sample_problem_instances(rng.integers(0, 30, size=300).tolist())
    actions: List[CNOTAction] = domain.sample_state_action(states)
    nxt, _ = domain.next_state(states, actions)
    for s, act, s2 in zip(states, actions, nxt):
        elem: NDArray = identity_rows(n).copy()
        elem[act.targ] ^= ROW_DTYPE(1 << act.ctrl)
        assert np.array_equal(gf2_matmul(elem[None], s.rows[None], n)[0], s2.rows)
    assert all(domain.is_solved([CNOTState(g.rows.copy())], [g])[0] for g in goals)
    print("transition function: OK")

    # the lower bound is admissible and the perm goal semantics are right (checked exhaustively against BFS for n=4)
    n = 4
    dist: NDArray = bfs_distances(n, verbose=False)
    codes: NDArray = np.nonzero(dist >= 0)[0]
    all_rows: NDArray = ((codes[:, None] >> (n * np.arange(n))) & ((1 << n) - 1)).astype(ROW_DTYPE)
    goals4: List[CNOTGoal] = [CNOTGoal(r) for r in all_rows]
    starts4: List[CNOTState] = [CNOTState(identity_rows(n)) for _ in goals4]
    lb: NDArray = CNOTSynth(n=n).lower_bound(starts4, goals4)
    assert np.all(lb <= dist[codes]), "lower bound not admissible"
    lb_perm: NDArray = CNOTSynth(n=n, perm=True).lower_bound(starts4, goals4)
    opt_perm: NDArray = _optimal_costs(goals4, dist, perm=True)
    assert np.all(lb_perm <= opt_perm), "perm lower bound not admissible"
    print(f"lower bound admissible on all {codes.size:,} matrices of GL(4,2) "
          f"(mean bound {lb.mean():.2f} vs mean distance {dist[codes].mean():.2f}; perm {lb_perm.mean():.2f} vs {opt_perm.mean():.2f})")

    # meet-in-the-middle search agrees with the full BFS table (radius 4 proves distances <= 8, else bound 9)
    dist5: NDArray = bfs_distances(5, verbose=False)
    ball_codes, ball_dists = ball_around_identity(5, 4)
    for rows in random_invertible(300, 5, rng):
        d_true: int = int(dist5[rows_to_code(rows, 5)][0])
        d_mitm, is_exact = mitm_distance(rows, 5, ball_codes, ball_dists, 4)
        assert (is_exact and d_mitm == d_true) or ((not is_exact) and d_true >= 9 and d_mitm == 9), (d_true, d_mitm)
    print("meet-in-the-middle exact distances: OK")

    # perm canonicalization: features are invariant to permuting the rows of the goal
    domain_p: CNOTSynth = CNOTSynth(n=5, perm=True)
    g_rows: NDArray = random_invertible(50, 5, rng)
    a_rows: NDArray = random_invertible(50, 5, rng)
    sts: List[CNOTState] = [CNOTState(r) for r in a_rows]
    f1 = domain_p.nn_features(sts, [CNOTGoal(r) for r in g_rows])
    f2 = domain_p.nn_features(sts, [CNOTGoal(r[rng.permutation(5)]) for r in g_rows])
    assert all(np.array_equal(x, y) for x, y in zip(f1, f2))
    print("perm canonicalization: OK")

    # full unitaries: small circuits implement exp(-i sum theta Z^p) exactly, and the check notices errors
    for n_u, terms_u, ops_u in [(2, [3], [(0, 1), (0, 1)]), (4, zz_terms(4), zz_line_construction(4)),
                                (5, zz_terms(5), zz_line_construction(5)), (5, zz_terms(5), synth_zz_swap_network(5)),
                                (4, [7, 11, 5], synth_phase_graysynth([7, 11, 5], identity_rows(4), 4))]:
        err_u: Optional[float] = unitary_error(n_u, terms_u, ops_u, rng)
        assert err_u is not None and err_u < 1e-12, (n_u, err_u)
    err_f: Optional[float] = unitary_error(4, zz_terms(4), zz_line_construction(4)[:-1] + [(2, 1)], rng)
    assert err_f is not None and err_f < 1e-12  # any final linear map is handled
    assert unitary_error(4, zz_terms(4), [(0, 1)], rng) is None  # missing terms are noticed
    u_half, w_half, _ = phase_unitary(2, [(0, 1), (0, 1)], {3: 0.7})
    assert np.max(np.abs(u_half - phase_target(2, {3: 0.35}, w_half))) > 0.1  # a factor 2 in the angle is noticed
    assert coupling_edges(2, "ring") == coupling_edges(2, "line")
    try:
        zz_all_optimal_symmetric(9, "line", max_bound=1)
        raise AssertionError("the 9-qubit guard is missing")
    except ValueError:
        pass
    # complete instance checks (unitary_check): connectivity, final map / permitted permutation, coverage, unitary
    good5: List[Tuple[int, int]] = _load_ops(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                          "data", "zz_line_best", "n5_15cnot.pkl")) \
        if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "zz_line_best",
                                       "n5_15cnot.pkl")) else zz_line_construction(5)
    ident5: List[int] = [1 << q for q in range(5)]
    assert verify_phase_circuit(5, good5, zz_terms(5), "line", ident5, True, rng)[0]
    assert not verify_phase_circuit(5, good5, zz_terms(5), "line", ident5, False, rng)[0]       # own wires required: fails
    assert not verify_phase_circuit(5, good5 + [(0, 2)], zz_terms(5), "line", ident5, True, rng)[0]  # non-neighbor CNOT
    assert not verify_phase_circuit(5, good5 + [(0, 1)], zz_terms(5), "line", ident5, True, rng)[0]  # not a permutation
    assert not verify_phase_circuit(5, good5[:-1], zz_terms(5), "full", ident5, True, rng)[0]       # end state broken
    print("full unitaries of CNOT + Rz circuits and complete instance checks: OK")

    # ---- stage 2 (cnotphase) ----
    ns: argparse.Namespace = argparse.Namespace(p=0.5, terms=6)
    for n in [3, 4, 5, 6, 8]:
        for family in ["zz_all", "zz_random", "jw", "random"]:
            for _ in range(5):
                terms: List[int] = _phase_family_terms(family, n, rng, ns)
                f_rows: NDArray = random_invertible(1, n, rng)[0] if rng.random() < 0.5 else identity_rows(n)
                for fn in (synth_phase_naive, synth_phase_graysynth):
                    ops: List[Tuple[int, int]] = fn(terms, f_rows, n)
                    assert simulate_phase(n, terms, ops, f_rows, perm=False), (fn.__name__, family, n)
                    # replaying the circuit through the domain's transition function reaches the goal
                    dom: CNOTPhaseSynth = CNOTPhaseSynth(n=n)
                    st: PhaseState = make_phase_start(n, terms)
                    for c, t in ops:
                        st = dom.next_state([st], [dom.actions_fixed[dom.edge_to_idx[(c, t)]]])[0][0]
                    assert dom.is_solved([st], make_goals(f_rows[None]))[0]
        assert simulate_phase(n, _phase_family_terms("zz_all", n, rng, ns), synth_zz_swap_network(n), identity_rows(n), perm=True)
    for n in range(2, 9):  # line baselines for ZZ sets: nearest-neighbour only, correct, and the cut network's size
        assert len(synth_zz_swap_network_cut(_phase_family_terms("zz_all", n, rng, ns), n)) == 3 * n * (n - 1) // 2 - 1
        for p_edge in (0.2, 0.5, 1.0):
            for _ in range(10):
                terms = _phase_family_terms("zz_random", n, rng, argparse.Namespace(p=p_edge))
                for fn, perm_ok in ((synth_zz_line_fans, False), (synth_zz_swap_network_cut, True)):
                    ops = fn(terms, n)
                    assert ops is not None and all(abs(c - t) == 1 for c, t in ops), (fn.__name__, n)
                    assert simulate_phase(n, terms, ops, identity_rows(n), perm=perm_ok), (fn.__name__, n, terms)
    assert synth_zz_line_fans([0b111], 3) is None and synth_zz_swap_network_cut([0b111], 3) is None
    print("stage-2 baselines (ladders, Gray-synth, swap network, line fans, cut swap network) and transitions: OK")

    # the stage-2 lower bound is admissible (exact BFS on small instances, all-to-all and line, with and without perm)
    checked: int = 0
    for n, topology, perm in [(3, "full", False), (3, "line", True), (4, "full", False), (4, "full", True), (4, "line", False)]:
        dom = CNOTPhaseSynth(n=n, line=topology == "line", perm=perm)
        for family in ["zz_all", "jw", "random"]:
            for _ in range(4 if family != "zz_all" else 1):
                terms = _phase_family_terms(family, n, rng, argparse.Namespace(p=0.5, terms=min(5, n + 1)))
                f_rows = random_invertible(1, n, rng)[0] if rng.random() < 0.5 else identity_rows(n)
                opt: Optional[int] = phase_bfs_optimal(n, terms, f_rows, topology, perm)
                lb_val: int = int(dom.lower_bound([make_phase_start(n, terms)], make_goals(f_rows[None]))[0])
                assert opt is not None and lb_val <= opt, (n, topology, perm, family, lb_val, opt)
                assert phase_astar_optimal(n, terms, f_rows, topology, perm)[0] == opt, "A* disagrees with BFS"
                assert phase_layered_optimal(n, terms, f_rows, topology, perm)[0] == opt, "layered IDA* disagrees with BFS"
                checked += 1
        walk_states, walk_goals = dom.sample_problem_instances([6] * 5)
        for st, gl in zip(walk_states, walk_goals):
            opt = phase_bfs_optimal(n, np.flatnonzero(st.rem).tolist(), gl.rows, topology, perm)
            assert opt is not None and opt <= 6 and dom.lower_bound([st], [gl])[0] <= opt
            checked += 1
    print(f"stage-2 lower bound admissible, and A* and layered IDA* optimal, on {checked} instances solved exactly by BFS: OK")

    # the symmetry-reduced solver for all pairs agrees with the plain one, and its circuits are valid
    for n in (3, 4, 5):
        zz: List[int] = _phase_family_terms("zz_all", n, rng, ns)
        for topology in ("line", "full"):
            opt_s, _, ops_s = zz_all_optimal_symmetric(n, topology)
            assert opt_s == phase_layered_optimal(n, zz, identity_rows(n), topology, True)[0], (n, topology)
            assert ops_s is not None and len(ops_s) == opt_s and simulate_phase(n, zz, ops_s, identity_rows(n), perm=True)
            assert topology == "full" or all(abs(c - t) == 1 for c, t in ops_s)
    # exact tail optimization turns the 29-CNOT cut swap network on a 5-qubit line into a certified optimal circuit
    zz5: List[int] = _phase_family_terms("zz_all", 5, rng, ns)
    swap_ops: Optional[List[Tuple[int, int]]] = synth_zz_swap_network_cut(zz5, 5)
    assert swap_ops is not None and len(swap_ops) == 29
    tail_ops, certified = zz_tail_optimize(5, "line", swap_ops, max_k=29)
    assert len(tail_ops) == 15 and certified == 15 and simulate_phase(5, zz5, tail_ops, identity_rows(5), perm=True)
    print("symmetry-reduced exact solver and tail optimization for all-pairs ZZ: OK")

    # pair-model exact search, beam search and minimum depth agree with the exact optima (line, free final order)
    for n, opt_line in ((4, 9), (5, 15), (6, 23)):
        assert zz_all_optimal_symmetric(n, "line", pair_only=True)[0] == opt_line, n
        ops_b: Optional[List[Tuple[int, int]]] = zz_beam_search(n, "line", opt_line, beam=1000)
        assert ops_b is not None and len(ops_b) == opt_line, n
        assert simulate_phase(n, zz_terms(n), ops_b, identity_rows(n), perm=True) and all(abs(c - t) == 1 for c, t in ops_b)
    assert zz_min_depth(4, "line", 9)[0] == 9 and zz_min_depth(5, "line", 15)[0] == 13
    assert zz_min_depth(4, "line", 10, all_lengths=True)[0] == 8
    for n in range(3, 41):  # the construction for every n: valid, (n-1)^2 + 1 CNOTs, depth 4n - 8
        ops_c: List[Tuple[int, int]] = zz_line_construction(n)
        assert zz_check(n, ops_c, "line") and len(ops_c) == (n - 1) ** 2 + 1, n
        assert n == 3 or cnot_depth(ops_c, n) == 4 * n - 8, n
    # the multi-word state space (used for 12-16 qubits) gives the same optimum, and LNS shortens a weak circuit
    ops_w: Optional[List[Tuple[int, int]]] = zz_beam_search(6, "line", 23, beam=1000, wide=True)
    assert ops_w is not None and len(ops_w) == 23 and zz_check(6, ops_w, "line")
    sp_w: _ZZSpaceWide = _ZZSpaceWide(12, "line")
    assert int(sp_w.h(*sp_w.state_after([]))[0]) == 67
    assert _in_sorted(sp_w.goal, sp_w.encode(*sp_w.canon(*sp_w.state_after(zz_line_construction(12)))))[0]
    ops_l: List[Tuple[int, int]] = zz_lns(zz_line_construction(7), beam=3000)
    assert len(ops_l) <= 33 and zz_check(7, ops_l, "line")
    print("pair-model search, beam search, minimum-depth solver, the (n-1)^2+1 construction and large-neighbourhood "
          "search for all-pairs ZZ: OK\n"
          "all self tests passed")


def run_cli() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(prog="python domains/cnot_synth.py",
                                                              description="Tools for the CNOT synthesis DeepXube domain")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("make_insts", help="Generate a .pkl file of problem instances (start = empty circuit)")
    p.add_argument("--n", type=int, required=True, help="number of qubits")
    p.add_argument("--num", type=int, default=100, help="number of instances")
    p.add_argument("--kind", choices=["uniform", "walk"], default="uniform",
                   help="uniform: targets drawn uniformly from GL(n,2); walk: DeepXube random walks of CNOTs")
    p.add_argument("--walk_min", type=int, default=0)
    p.add_argument("--walk_max", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, required=True)
    p.set_defaults(func=_cmd_make_insts)

    p = sub.add_parser("subset", help="Save a contiguous slice of an instance file (e.g. for slow UCS runs)")
    p.add_argument("--file", type=str, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--num", type=int, required=True)
    p.add_argument("--out", type=str, required=True)
    p.set_defaults(func=_cmd_subset)

    p = sub.add_parser("bfs", help="Exact CNOT distances for every matrix in GL(n,2), n <= 5")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--topology", choices=["full", "line", "ring"], default="full")
    p.add_argument("--out", type=str, required=True, help=".npy file for the distance table")
    p.set_defaults(func=_cmd_bfs)

    p = sub.add_parser("compare", help="Compare DeepXube solve results with classical baselines (and BFS optimum)")
    p.add_argument("--file", type=str, required=True, help="instance .pkl file that was solved")
    p.add_argument("--results", type=str, nargs="*", default=[], help="deepxube solve --results directories")
    p.add_argument("--dist", type=str, default=None, help="optional BFS distance table (.npy) for exact optimum")
    p.add_argument("--exact", type=str, default=None, help="optional output of the `exact` command (.npy)")
    p.add_argument("--perm", action="store_true", help="instances were solved with the perm goal option")
    p.add_argument("--topology", choices=["full", "line", "ring"], default="full", help="coupling graph used when solving")
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser("exact", help="Exact CNOT counts by meet-in-the-middle search (proves d <= 2*radius)")
    p.add_argument("--file", type=str, required=True, help="instance .pkl file")
    p.add_argument("--radius", type=int, default=6, help="radius of the ball around the identity (6 is ~10M for n=6)")
    p.add_argument("--topology", choices=["full", "line", "ring"], default="full")
    p.add_argument("--out", type=str, required=True, help=".npy output: per instance (distance or lower bound, is_exact)")
    p.set_defaults(func=_cmd_exact)

    p = sub.add_parser("make_phase_insts", help="Generate CNOT+Rz (phase polynomial) instances for the cnotphase domain")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--family", choices=["zz_all", "zz_random", "jw", "random", "walk"], required=True,
                   help="zz_all: diagonal Coulomb operator (all pairs); zz_random: random interaction graphs G(n,p); "
                        "jw: Jordan-Wigner contiguous Z-strings; random: random parities; walk: training distribution")
    p.add_argument("--num", type=int, default=100)
    p.add_argument("--p", type=float, default=0.5, help="edge probability for zz_random")
    p.add_argument("--terms", type=int, default=10, help="number of terms for jw / random")
    p.add_argument("--walk_min", type=int, default=0)
    p.add_argument("--walk_max", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, required=True)
    p.set_defaults(func=_cmd_make_phase_insts)

    p = sub.add_parser("compare_phase", help="Baselines (+ exact BFS for small n) and DeepXube results for cnotphase")
    p.add_argument("--file", type=str, required=True)
    p.add_argument("--results", type=str, nargs="*", default=[])
    p.add_argument("--topology", choices=["full", "line", "ring"], default="full")
    p.add_argument("--perm", action="store_true")
    p.add_argument("--exact", action="store_true", help="also compute the optimum by BFS (small n and few terms only)")
    p.add_argument("--astar", action="store_true", help="also compute the optimum by A* with the admissible bound")
    p.add_argument("--astar_budget", type=int, default=20_000_000, help="maximum A* expansions per instance")
    p.add_argument("--layered", action="store_true",
                   help="also compute the optimum by layered IDA* (numpy, scales further than --astar)")
    p.add_argument("--max_bound", type=int, default=None, help="give up the layered IDA* above this many CNOTs")
    p.set_defaults(func=_cmd_compare_phase)

    p = sub.add_parser("zz_exact", help="Exact CNOT optimum of all-pairs ZZ (diagonal Coulomb operator) with a free "
                                        "final qubit order, by symmetry-reduced layered IDA*")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--topology", choices=["full", "line", "ring"], default="line")
    p.add_argument("--min_bound", type=int, default=None, help="start at this bound (all smaller ones already ruled out)")
    p.add_argument("--max_bound", type=int, default=None, help="stop after ruling out this bound")
    p.add_argument("--max_states", type=int, default=40_000_000, help="give up if a pass keeps more canonical states")
    p.add_argument("--no_circuit", action="store_true", help="do not keep the layers (less memory, no circuit)")
    p.add_argument("--pair", action="store_true", help="restrict to the pair model (every wire holds one variable or a "
                                                        "pair): the 7-qubit optimum in about a minute")
    p.set_defaults(func=_cmd_zz_exact)

    p = sub.add_parser("zz_tail_opt", help="Shorten a DeepXube all-pairs ZZ circuit (free final order) by replacing its "
                                           "tail with an exact optimal completion")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--topology", choices=["full", "line", "ring"], default="line")
    p.add_argument("--results", type=str, required=True, help="deepxube solve --results directory (first instance)")
    p.add_argument("--max_k", type=int, default=30, help="longest tail to re-solve")
    p.add_argument("--max_states", type=int, default=20_000_000, help="memory cap per exact pass")
    p.set_defaults(func=_cmd_zz_tail_opt)

    p = sub.add_parser("zz_beam", help="Short all-pairs ZZ circuits (free final order) for n <= 16: beam search with the "
                                       "exact pruning of zz_exact (gives upper bounds)")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--topology", choices=["full", "line", "ring"], default="line")
    p.add_argument("--bound", type=int, required=True, help="keep only states that can still finish within this many CNOTs")
    p.add_argument("--beam", type=int, default=100_000, help="canonical states kept per layer")
    p.add_argument("--mob", type=float, default=0.5, help="score bonus per CNOT that would apply a pending term")
    p.add_argument("--seed", type=int, default=0, help="random tie-breaking")
    p.add_argument("--full", action="store_true", help="do not restrict to the pair model")
    p.add_argument("--prefix", type=str, default=None,
                   help="start with the CNOTs of this circuit (e.g. the best (n-1)-qubit circuit, to grow it by one qubit)")
    p.add_argument("--drop", type=int, default=0, help="leave out this many CNOTs at the end of --prefix")
    p.add_argument("--out", type=str, default=None, help="save the circuit (a list of (control, target)) to this .pkl")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=_cmd_zz_beam)

    p = sub.add_parser("zz_lns", help="Shorten an all-pairs ZZ circuit (free final order) by re-searching everything after "
                                      "each cut point with zz_beam, forwards and backwards")
    p.add_argument("--circuit", type=str, required=True, help=".pkl list of (control, target) or a deepxube results dir")
    p.add_argument("--topology", choices=["full", "line", "ring"], default="line")
    p.add_argument("--beam", type=int, default=100_000)
    p.add_argument("--mob", type=float, default=0.5)
    p.add_argument("--step", type=int, default=3, help="distance between cut points")
    p.add_argument("--seeds", type=int, default=1, help="random tie-breaking seeds per cut point")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=_cmd_zz_lns)

    p = sub.add_parser("zz_mindepth", help="Exact minimum CNOT depth among all-pairs ZZ circuits with a given CNOT count")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--topology", choices=["full", "line", "ring"], default="line")
    p.add_argument("--bound", type=int, required=True, help="CNOT count (the optimum, or more with --all_lengths)")
    p.add_argument("--pair", action="store_true", help="restrict to the pair model")
    p.add_argument("--all_lengths", action="store_true", help="needed when --bound is larger than the optimum")
    p.add_argument("--max_states", type=int, default=40_000_000)
    p.set_defaults(func=_cmd_zz_mindepth)

    p = sub.add_parser("zz_construct", help="The all-pairs ZZ line construction for any n: (n-1)^2+1 CNOTs, depth 4n-8")
    p.add_argument("--n", type=int, required=True, help="number of qubits (largest, with --n_min)")
    p.add_argument("--n_min", type=int, default=None, help="also report every size from this one up to --n")
    p.add_argument("--out", type=str, default=None, help="save the --n circuit (a list of (control, target)) to this .pkl")
    p.set_defaults(func=_cmd_zz_construct)

    p = sub.add_parser("zz_verify", help="Check all-pairs ZZ circuits: every pair applied, ends in a qubit permutation, "
                                         "only allowed CNOTs")
    p.add_argument("--circuit", type=str, nargs="+", required=True,
                   help=".pkl lists of (control, target), or deepxube solve --results directories")
    p.add_argument("--n", type=int, default=None, help="number of qubits (default: highest wire used + 1)")
    p.add_argument("--topology", choices=["full", "line", "ring"], default="line")
    p.set_defaults(func=_cmd_zz_verify)

    p = sub.add_parser("unitary_check", help="Check circuits as quantum operations: the full 2^n x 2^n unitary of the CNOT + "
                                             "Rz circuit against exp(-i sum theta Z^p) with random angles")
    p.add_argument("--circuit", type=str, nargs="*", default=[], help="all-pairs ZZ circuits (as for zz_verify)")
    p.add_argument("--results", type=str, nargs="*", default=[], help="deepxube solve --results directories (cnotphase)")
    p.add_argument("--max_n", type=int, default=9, help="skip larger circuits (the matrix has 4^n entries)")
    p.add_argument("--reps", type=int, default=2, help="sets of random angles per circuit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--topology", type=str, default="line", choices=["line", "ring", "full"],
                   help="coupling graph for --circuit files (results folders use the domain recorded in output.txt)")
    p.add_argument("--final", type=str, default="any", choices=["any", "identity", "reversed"],
                   help="required final qubit order for --circuit files: any permutation, own wires, or reversed")
    p.set_defaults(func=_cmd_unitary_check)

    p = sub.add_parser("selftest", help="Sanity checks for the domain, baselines and lower bound")
    p.set_defaults(func=_cmd_selftest)

    args: argparse.Namespace = parser.parse_args()
    args.func(args)
