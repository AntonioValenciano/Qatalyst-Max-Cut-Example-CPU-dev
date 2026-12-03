"""QCentroid solver entry point — Max-Cut via annealing-guided tabu search.

Do not rename this file and do not change the run() signature: the platform's
execution engine looks specifically for qcentroid.py::run().

Approach (solver_description):
  1. Build the exact QUBO of the Max-Cut problem
         min Q(x) = 2 * sum_{(i,j) in E} w_ij x_i x_j  -  sum_{i in V} d_i x_i
     as a dimod BinaryQuadraticModel (BQM).
  2. Explore it with simulated annealing (dwave-samplers, local CPU).
  3. Feed the annealing population as `initial_states` into a tabu search
     (dwave-samplers TabuSampler) -> "annealing-guided tabu search".
  4. Report the best configuration found together with the benchmark metrics
     Q_x (lower is better), CutSize (higher is better) and Efficiency
     (higher is better).
"""

import json
import logging
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import dimod
import matplotlib

matplotlib.use("Agg")  # headless platform: figures are files under additional_output/
import matplotlib.pyplot as plt

from dwave.samplers import SimulatedAnnealingSampler, TabuSampler

logger = logging.getLogger("qcentroid-user-log")

ADDITIONAL_OUTPUT_DIR = "additional_output"

# ---------------------------------------------------------------------------
# Contract: the exact set of keys this solver understands.
# ---------------------------------------------------------------------------
KNOWN_INPUT_DATA_KEYS = {"V", "E", "Aij", "wij"}
KNOWN_SOLVER_PARAMS = {
    "sa_num_reads",
    "sa_num_sweeps",
    "tabu_num_reads",
    "tabu_tenure",
    "tabu_timeout_ms",
    "tabu_num_restarts",
    "seed",
    "break_symmetry",
    "vertex_index_base",
    "generate_plots",
}


# Catches typos (e.g. "Aij" -> "AIj") that .get(key, default) would otherwise
# silently swallow by falling back to a default with no error at all.
def validate_input_data_keys(input_data: dict) -> None:
    unknown = set(input_data) - KNOWN_INPUT_DATA_KEYS
    if unknown:
        raise ValueError(
            f"Unknown input_data key(s): {sorted(unknown)}. "
            f"Valid keys are: {sorted(KNOWN_INPUT_DATA_KEYS)}."
        )


def validate_solver_params(solver_params: dict) -> None:
    unknown = set(solver_params) - KNOWN_SOLVER_PARAMS
    if unknown:
        raise ValueError(
            f"Unknown solver_params key(s): {sorted(unknown)}. "
            f"Valid keys are: {sorted(KNOWN_SOLVER_PARAMS)}."
        )


# Like dict.get(key, default), but leaves a trace in qcentroid-user-log whenever
# the default is applied, so an omitted key is visible in the Execution logs.
def get_with_default(source: dict, key: str, default, label: str):
    if key in source:
        return source[key]
    logger.info(f"{label}: '{key}' not provided, using default {default!r}")
    return default


# ---------------------------------------------------------------------------
# Data loading & validation
# ---------------------------------------------------------------------------

# Data extraction — sets V, parameters A_ij, w_ij and E of the formulation.
def load_problem_data(input_data: dict) -> Tuple[int, int, np.ndarray, np.ndarray]:
    validate_input_data_keys(input_data)

    if "V" not in input_data:
        raise ValueError("Missing mandatory input_data key 'V' (number of vertices).")
    if "Aij" not in input_data:
        raise ValueError("Missing mandatory input_data key 'Aij' (adjacency matrix).")

    V = int(input_data["V"])
    A = np.array(input_data["Aij"], dtype=int)

    # w_ij is optional: the unweighted Max-Cut uses w_ij = 1 on every edge.
    w_raw = get_with_default(input_data, "wij", None, "input_data")
    if w_raw is None:
        W_mat = A.astype(float)
    else:
        W_mat = np.array(w_raw, dtype=float)

    # E is optional metadata; when supplied it is cross-checked against A_ij.
    E_declared = get_with_default(input_data, "E", None, "input_data")
    E_declared = int(E_declared) if E_declared is not None else None

    return V, E_declared, A, W_mat


# Data validation — A_ij must encode a simple undirected graph (symmetric,
# binary, zero diagonal); w_ij must be symmetric and non-negative.
def validate_matrices(V: int, A: np.ndarray, W_mat: np.ndarray) -> None:
    if V <= 0:
        raise ValueError(f"V must be a positive integer, got {V}.")
    if A.shape != (V, V):
        raise ValueError(f"Adjacency matrix shape {A.shape} does not match V={V}.")
    if not np.array_equal(A, A.T):
        raise ValueError("Adjacency matrix 'Aij' must be symmetric (undirected graph).")
    if not np.all(np.diag(A) == 0):
        raise ValueError("Adjacency matrix 'Aij' diagonal must be zero (no self-loops).")
    if not np.all((A == 0) | (A == 1)):
        raise ValueError("Adjacency matrix 'Aij' must contain only 0/1 values.")

    if W_mat.shape != (V, V):
        raise ValueError(f"Weight matrix shape {W_mat.shape} does not match V={V}.")
    if not np.allclose(W_mat, W_mat.T):
        raise ValueError("Weight matrix 'wij' must be symmetric.")
    if np.any(W_mat < 0):
        raise ValueError("Weight matrix 'wij' must be non-negative.")


# Edge construction — E = {(i,j) : i < j, A_ij = 1}; internal labels are 0-based.
def build_edge_set(V: int, A: np.ndarray) -> List[Tuple[int, int]]:
    edges: List[Tuple[int, int]] = []
    for i in range(V):
        for j in range(i + 1, V):
            if A[i, j] == 1:
                edges.append((i, j))
    return edges


# Consistency check between the declared |E| and the edges derived from A_ij.
def validate_edge_count(E_declared, edges: List[Tuple[int, int]]) -> None:
    if E_declared is not None and E_declared != len(edges):
        raise ValueError(
            f"Declared E={E_declared} does not match the {len(edges)} edge(s) found in "
            f"'Aij'. Fix either 'E' or the adjacency matrix."
        )


# Edge weights w_ij restricted to actual edges (defaults to 1 if w_ij is 0 on an edge).
def build_edge_weights(
    edges: List[Tuple[int, int]], W_mat: np.ndarray
) -> Dict[Tuple[int, int], float]:
    weights: Dict[Tuple[int, int], float] = {}
    for i, j in edges:
        w = float(W_mat[i, j])
        if w == 0.0:
            logger.info(
                f"Edge ({i}, {j}) exists in 'Aij' but has weight 0 in 'wij'; "
                f"using default weight 1.0"
            )
            w = 1.0
        weights[(i, j)] = w
    return weights


# Degree calculation — d_i = sum_{j in N(i)} w_ij  (weighted degree).
def compute_degrees(V: int, weights: Dict[Tuple[int, int], float]) -> Dict[int, float]:
    degrees = {i: 0.0 for i in range(V)}
    for (i, j), w in weights.items():
        degrees[i] += w
        degrees[j] += w
    return degrees


# ---------------------------------------------------------------------------
# QUBO model
# ---------------------------------------------------------------------------

# Objective function — implements
#   min Q(x) = 2 * sum_{(i,j) in E} w_ij x_i x_j - sum_{i in V} d_i x_i
# i.e. canonical QUBO with Q_ii = -d_i and Q_ij = Q_ji = w_ij.
def build_qubo(
    V: int, weights: Dict[Tuple[int, int], float], degrees: Dict[int, float]
) -> Tuple[dimod.BinaryQuadraticModel, np.ndarray]:
    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    for i in range(V):
        bqm.add_variable(i, -float(degrees[i]))  # linear term  -d_i
    for (i, j), w in weights.items():
        bqm.add_interaction(i, j, 2.0 * w)  # quadratic term 2 w_ij

    # Symmetric matrix representation of Q (used for the heatmap / sanity check).
    Q_matrix = np.zeros((V, V), dtype=float)
    for i in range(V):
        Q_matrix[i, i] = -float(degrees[i])
    for (i, j), w in weights.items():
        Q_matrix[i, j] = w
        Q_matrix[j, i] = w
    return bqm, Q_matrix


# ---------------------------------------------------------------------------
# Solver: annealing-guided tabu search (local, dwave-samplers)
# ---------------------------------------------------------------------------

# Stage 1 — simulated annealing over the exact QUBO energy landscape.
def solve_with_simulated_annealing(
    bqm: dimod.BinaryQuadraticModel, num_reads: int, num_sweeps: int, seed
):
    sampler = SimulatedAnnealingSampler()
    return sampler.sample(bqm, num_reads=num_reads, num_sweeps=num_sweeps, seed=seed)


# Stage 2 — tabu search seeded with the annealing population (initial_states).
def solve_with_tabu(
    bqm: dimod.BinaryQuadraticModel,
    initial_states,
    num_reads: int,
    tenure,
    timeout_ms: int,
    num_restarts: int,
    seed,
):
    sampler = TabuSampler()
    kwargs = {
        "initial_states": initial_states,
        "initial_states_generator": "tile",
        "num_reads": num_reads,
        "timeout": timeout_ms,
        "num_restarts": num_restarts,
        "seed": seed,
    }
    # tenure must stay strictly below the number of variables; omit it when the
    # user leaves it unset so the library picks its own heuristic value.
    if tenure is not None:
        tenure = int(tenure)
        max_tenure = max(1, bqm.num_variables - 1)
        if tenure > max_tenure:
            logger.info(f"tabu_tenure={tenure} too large, clamping to {max_tenure}")
            tenure = max_tenure
        kwargs["tenure"] = tenure
    return sampler.sample(bqm, **kwargs)


# ---------------------------------------------------------------------------
# Solution evaluation
# ---------------------------------------------------------------------------

# Cut evaluation — C(x) = sum_{(i,j) in E} w_ij (x_i + x_j - 2 x_i x_j).
def calculate_cut(
    x: List[int], weights: Dict[Tuple[int, int], float]
) -> Tuple[float, List[Tuple[int, int]]]:
    cut_value = 0.0
    cut_edges: List[Tuple[int, int]] = []
    for (i, j), w in weights.items():
        if x[i] != x[j]:
            cut_value += w
            cut_edges.append((i, j))
    return cut_value, cut_edges


# Output construction — V_A = {i : x_i = 1}, V_B = {i : x_i = 0}.
def build_partitions(x: List[int], base: int) -> Tuple[List[int], List[int]]:
    V_A = [i + base for i, xi in enumerate(x) if xi == 1]
    V_B = [i + base for i, xi in enumerate(x) if xi == 0]
    return V_A, V_B


# Optional symmetry breaking — C(x) = C(1 - x), so flipping every bit so that
# x_1 = 0 yields a canonical, reproducible representative of the optimum.
def apply_symmetry_breaking(x: List[int]) -> List[int]:
    if x and x[0] == 1:
        logger.info("Symmetry breaking: flipping all labels so that x_1 = 0")
        return [1 - xi for xi in x]
    return x


def sample_to_vector(sample, V: int) -> List[int]:
    return [int(sample[i]) for i in range(V)]


# ---------------------------------------------------------------------------
# additional_output/ assets
# ---------------------------------------------------------------------------

# Written unconditionally so every platform job keeps a record of the exact
# resolved input. extra_arguments is deliberately excluded: it may carry
# platform-injected credential context and assets are user-visible.
def save_input_snapshot(out_dir: str, input_data: dict, solver_params: dict) -> str:
    path = os.path.join(out_dir, "input_used.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"data": input_data, "solver_params": solver_params}, f, indent=2)
    return path


def save_metadata_json(out_dir: str, metadata: dict) -> str:
    path = os.path.join(out_dir, "metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return path


def circular_layout(V: int, radius: float = 1.0) -> Dict[int, Tuple[float, float]]:
    positions = {}
    for idx in range(V):
        angle = 2.0 * math.pi * idx / max(1, V)
        positions[idx] = (radius * math.cos(angle), radius * math.sin(angle))
    return positions


# The problem IS a graph: the node-link diagram with severed edges highlighted
# is the most direct visual answer to "what partition did the solver return?".
def save_graph_partition_plot(
    out_dir: str,
    V: int,
    weights: Dict[Tuple[int, int], float],
    x: List[int],
    cut_edges: List[Tuple[int, int]],
    cut_size: float,
    efficiency: float,
    base: int,
) -> str:
    positions = circular_layout(V)
    cut_set = set(cut_edges)
    fig, ax = plt.subplots(figsize=(8, 8))
    for (i, j), w in weights.items():
        x1, y1 = positions[i]
        x2, y2 = positions[j]
        is_cut = (i, j) in cut_set
        ax.plot(
            [x1, x2],
            [y1, y2],
            color="crimson" if is_cut else "lightgray",
            linewidth=2.8 if is_cut else 1.2,
            linestyle="-" if is_cut else "--",
            alpha=0.95 if is_cut else 0.65,
            zorder=1,
        )
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        ax.text(mx, my, f"{w:g}", fontsize=8, color="dimgray", ha="center", va="center", zorder=2)
    for i in range(V):
        px, py = positions[i]
        color = "royalblue" if x[i] == 1 else "darkorange"
        label = "A" if x[i] == 1 else "B"
        ax.scatter(px, py, s=900, color=color, edgecolor="black", linewidth=1.5, zorder=3)
        ax.text(
            px,
            py,
            f"{i + base}\n{label}",
            ha="center",
            va="center",
            color="white",
            fontsize=10,
            fontweight="bold",
            zorder=4,
        )
    ax.set_title(
        f"Max-Cut partition (red = severed edges)\nCutSize = {cut_size:g}, "
        f"Efficiency = {efficiency:.2%}",
        fontsize=14,
        fontweight="bold",
    )
    ax.axis("equal")
    ax.axis("off")
    path = os.path.join(out_dir, "graph_partition.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# The objective is a matrix-valued parameter Q: a heatmap makes it easy to
# sanity-check the formulation (diagonal = -d_i, off-diagonal = w_ij).
def save_qubo_matrix_plot(out_dir: str, Q_matrix: np.ndarray, base: int) -> str:
    V = Q_matrix.shape[0]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(Q_matrix, cmap="coolwarm", interpolation="nearest")
    ax.set_title("QUBO matrix $Q$ of $\\min\\ x^T Q x$", fontsize=14, fontweight="bold")
    ax.set_xlabel("Vertex")
    ax.set_ylabel("Vertex")
    ax.set_xticks(range(V))
    ax.set_yticks(range(V))
    ax.set_xticklabels([str(i + base) for i in range(V)])
    ax.set_yticklabels([str(i + base) for i in range(V)])
    for i in range(V):
        for j in range(V):
            ax.text(
                j,
                i,
                f"{Q_matrix[i, j]:g}",
                ha="center",
                va="center",
                fontsize=8,
                color="black",
            )
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("QUBO coefficient")
    path = os.path.join(out_dir, "qubo_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# Two multi-read samplers run in sequence: comparing their energy distributions
# shows how much the tabu refinement improved on the annealing seeds.
def save_energy_distribution_plot(out_dir: str, sa_energies, tabu_energies) -> str:
    sa = np.asarray(sa_energies, dtype=float)
    tb = np.asarray(tabu_energies, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(sa, bins=min(30, max(5, len(sa))), color="slateblue", edgecolor="black", alpha=0.85)
    axes[0].axvline(sa.min(), color="crimson", linestyle="--", label=f"best = {sa.min():g}")
    axes[0].set_title("Stage 1 — simulated annealing energies", fontweight="bold")
    axes[0].set_xlabel("QUBO energy $Q(x)$")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].hist(tb, bins=min(30, max(5, len(tb))), color="seagreen", edgecolor="black", alpha=0.85)
    axes[1].axvline(tb.min(), color="crimson", linestyle="--", label=f"best = {tb.min():g}")
    axes[1].set_title("Stage 2 — annealing-guided tabu energies", fontweight="bold")
    axes[1].set_xlabel("QUBO energy $Q(x)$")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "energy_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# Direct view of the returned Output Data fields and of the three benchmark
# metrics Q_x / CutSize / Efficiency.
def save_solution_summary_plot(
    out_dir: str,
    V_A: List[int],
    V_B: List[int],
    cut_size: float,
    total_weight: float,
    q_x: float,
    efficiency: float,
) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].bar(
        ["Partition A\n$x_i=1$", "Partition B\n$x_i=0$"],
        [len(V_A), len(V_B)],
        color=["royalblue", "darkorange"],
        edgecolor="black",
    )
    axes[0].set_title("Partition sizes", fontweight="bold")
    axes[0].set_ylabel("Number of vertices")
    axes[0].grid(axis="y", alpha=0.3)

    uncut = max(0.0, total_weight - cut_size)
    axes[1].bar(
        ["Severed weight\n(CutSize)", "Remaining weight"],
        [cut_size, uncut],
        color=["crimson", "lightgray"],
        edgecolor="black",
    )
    axes[1].set_title(f"Edge weight split (W = {total_weight:g})", fontweight="bold")
    axes[1].set_ylabel("Edge weight")
    axes[1].grid(axis="y", alpha=0.3)

    names = ["Q_x\n(lower better)", "CutSize\n(higher better)", "Efficiency\n(higher better)"]
    values = [q_x, cut_size, efficiency]
    bars = axes[2].bar(names, values, color=["indianred", "seagreen", "steelblue"], edgecolor="black")
    for bar, value in zip(bars, values):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{value:g}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontweight="bold",
        )
    axes[2].axhline(0.0, color="black", linewidth=0.8)
    axes[2].set_title("Benchmark metrics", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, "solution_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run(input_data: dict, solver_params: dict, extra_arguments: dict) -> dict:
    logger.info("Starting Max-Cut QUBO solver (annealing-guided tabu search)...")
    start_time = time.time()

    # --- 1. Load & validate the problem instance -----------------------------
    validate_input_data_keys(input_data)
    validate_solver_params(solver_params)

    V, E_declared, A, W_mat = load_problem_data(input_data)
    validate_matrices(V, A, W_mat)

    # --- 2. Solver parameters (validated; defaults are logged) ---------------
    sa_num_reads = int(get_with_default(solver_params, "sa_num_reads", 100, "solver_params"))
    sa_num_sweeps = int(get_with_default(solver_params, "sa_num_sweeps", 1000, "solver_params"))
    tabu_num_reads = int(get_with_default(solver_params, "tabu_num_reads", 10, "solver_params"))
    tabu_tenure = get_with_default(solver_params, "tabu_tenure", None, "solver_params")
    tabu_timeout_ms = int(get_with_default(solver_params, "tabu_timeout_ms", 100, "solver_params"))
    tabu_num_restarts = int(
        get_with_default(solver_params, "tabu_num_restarts", 1000000, "solver_params")
    )
    seed = get_with_default(solver_params, "seed", 42, "solver_params")
    seed = int(seed) if seed is not None else None
    break_symmetry = bool(get_with_default(solver_params, "break_symmetry", True, "solver_params"))
    vertex_index_base = int(get_with_default(solver_params, "vertex_index_base", 1, "solver_params"))
    generate_plots = bool(get_with_default(solver_params, "generate_plots", True, "solver_params"))

    if sa_num_reads < 1 or tabu_num_reads < 1:
        raise ValueError("'sa_num_reads' and 'tabu_num_reads' must both be >= 1.")
    if vertex_index_base not in (0, 1):
        raise ValueError("'vertex_index_base' must be either 0 or 1.")

    # --- 3. Traceability snapshot (always written) ---------------------------
    os.makedirs(ADDITIONAL_OUTPUT_DIR, exist_ok=True)
    save_input_snapshot(ADDITIONAL_OUTPUT_DIR, input_data, solver_params)

    # --- 4. Graph structures: E, w_ij, d_i, W --------------------------------
    edges = build_edge_set(V, A)
    validate_edge_count(E_declared, edges)
    weights = build_edge_weights(edges, W_mat)
    degrees = compute_degrees(V, weights)
    total_weight = float(sum(weights.values()))
    logger.info(
        f"Graph loaded: |V|={V}, |E|={len(edges)}, total edge weight W={total_weight:g}"
    )

    # --- 5. Build the exact QUBO --------------------------------------------
    bqm, Q_matrix = build_qubo(V, weights, degrees)
    logger.info(
        f"QUBO built: {bqm.num_variables} binary variable(s), "
        f"{bqm.num_interactions} coupling(s)"
    )

    # --- 6. Stage 1: simulated annealing ------------------------------------
    logger.info(
        f"Running SimulatedAnnealingSampler (num_reads={sa_num_reads}, "
        f"num_sweeps={sa_num_sweeps}, seed={seed})..."
    )
    sa_start = time.time()
    sa_sampleset = solve_with_simulated_annealing(bqm, sa_num_reads, sa_num_sweeps, seed)
    sa_elapsed = time.time() - sa_start
    if sa_sampleset is None or len(sa_sampleset) == 0:
        raise RuntimeError(
            "Simulated annealing returned no samples. Increase 'sa_num_reads' or check "
            "that the adjacency matrix defines a non-empty graph."
        )
    sa_best_energy = float(sa_sampleset.first.energy)
    logger.info(
        f"Annealing finished in {sa_elapsed:.3f}s, best energy Q(x)={sa_best_energy:g}"
    )

    # --- 7. Stage 2: tabu search seeded with the annealing population --------
    logger.info(
        f"Running TabuSampler guided by annealing states (num_reads={tabu_num_reads}, "
        f"tenure={tabu_tenure}, timeout={tabu_timeout_ms} ms, "
        f"num_restarts={tabu_num_restarts}, seed={seed})..."
    )
    tabu_start = time.time()
    tabu_sampleset = solve_with_tabu(
        bqm,
        initial_states=sa_sampleset,
        num_reads=tabu_num_reads,
        tenure=tabu_tenure,
        timeout_ms=tabu_timeout_ms,
        num_restarts=tabu_num_restarts,
        seed=seed,
    )
    tabu_elapsed = time.time() - tabu_start
    if tabu_sampleset is None or len(tabu_sampleset) == 0:
        raise RuntimeError(
            "Tabu search returned no samples. Increase 'tabu_timeout_ms' or "
            "'tabu_num_reads'."
        )
    tabu_best_energy = float(tabu_sampleset.first.energy)
    logger.info(
        f"Tabu search finished in {tabu_elapsed:.3f}s, best energy Q(x)={tabu_best_energy:g}"
    )

    # --- 8. Pick the overall best configuration x* --------------------------
    if tabu_best_energy <= sa_best_energy:
        best_record = tabu_sampleset.first
        best_stage = "tabu"
    else:
        best_record = sa_sampleset.first
        best_stage = "simulated_annealing"
        logger.info("Annealing solution kept: tabu search did not improve on it.")

    x_star = sample_to_vector(best_record.sample, V)
    if break_symmetry:
        x_star = apply_symmetry_breaking(x_star)

    # --- 9. Evaluate the solution: Q(x*), CutSize, Efficiency, E_cut --------
    cut_size, cut_edges = calculate_cut(x_star, weights)
    q_x = -cut_size  # C(x) = -Q(x) for this exact (penalty-free) QUBO
    efficiency = (cut_size / total_weight) if total_weight > 0 else 0.0
    V_A, V_B = build_partitions(x_star, vertex_index_base)
    E_cut = [[i + vertex_index_base, j + vertex_index_base] for i, j in cut_edges]

    # Cross-check against the energy reported by the sampler.
    model_energy = float(bqm.energy({i: x_star[i] for i in range(V)}))
    if not math.isclose(model_energy, q_x, rel_tol=1e-9, abs_tol=1e-9):
        raise RuntimeError(
            f"Inconsistent objective: BQM energy {model_energy} != -CutSize {q_x}. "
            f"The QUBO construction and the cut evaluation disagree."
        )

    elapsed = time.time() - start_time
    logger.info(
        f"Best solution ({best_stage}): Q_x={q_x:g}, CutSize={cut_size:g}, "
        f"Efficiency={efficiency:.4f}"
    )
    logger.info(f"Solver finished in {elapsed:.3f}s")

    # --- 10. Diagnostics -> additional_output/ (never in the return dict) ----
    metadata = {
        "benchmark_metrics": {
            "Q_x": q_x,
            "CutSize": cut_size,
            "Efficiency": efficiency,
        },
        "graph": {
            "V": V,
            "E": len(edges),
            "total_edge_weight_W": total_weight,
            "degrees": {str(i + vertex_index_base): degrees[i] for i in range(V)},
        },
        "assignment": {str(i + vertex_index_base): int(x_star[i]) for i in range(V)},
        "solver_metadata": {
            "pipeline": "dwave-samplers SimulatedAnnealingSampler -> TabuSampler(initial_states)",
            "best_from_stage": best_stage,
            "sa_best_energy": sa_best_energy,
            "tabu_best_energy": tabu_best_energy,
            "sa_num_reads": sa_num_reads,
            "sa_num_sweeps": sa_num_sweeps,
            "tabu_num_reads": tabu_num_reads,
            "tabu_tenure": tabu_tenure,
            "tabu_timeout_ms": tabu_timeout_ms,
            "tabu_num_restarts": tabu_num_restarts,
            "seed": seed,
            "break_symmetry": break_symmetry,
            "vertex_index_base": vertex_index_base,
            "sa_elapsed_seconds": round(sa_elapsed, 3),
            "tabu_elapsed_seconds": round(tabu_elapsed, 3),
            "total_elapsed_seconds": round(elapsed, 3),
        },
    }

    saved_files: List[str] = [save_metadata_json(ADDITIONAL_OUTPUT_DIR, metadata)]
    if generate_plots:
        saved_files.append(
            save_graph_partition_plot(
                ADDITIONAL_OUTPUT_DIR,
                V,
                weights,
                x_star,
                cut_edges,
                cut_size,
                efficiency,
                vertex_index_base,
            )
        )
        saved_files.append(save_qubo_matrix_plot(ADDITIONAL_OUTPUT_DIR, Q_matrix, vertex_index_base))
        saved_files.append(
            save_energy_distribution_plot(
                ADDITIONAL_OUTPUT_DIR,
                sa_sampleset.record.energy,
                tabu_sampleset.record.energy,
            )
        )
        saved_files.append(
            save_solution_summary_plot(
                ADDITIONAL_OUTPUT_DIR, V_A, V_B, cut_size, total_weight, q_x, efficiency
            )
        )
    logger.info(f"Saved {len(saved_files)} file(s) to '{ADDITIONAL_OUTPUT_DIR}/'")

    # --- 11. Schema-compliant output (JSON-serializable native types) -------
    output = {
        "x": [int(v) for v in x_star],
        "V_A": [int(v) for v in V_A],
        "V_B": [int(v) for v in V_B],
        "E_cut": [[int(i), int(j)] for i, j in E_cut],
        "Q_x": float(q_x),
        "CutSize": float(cut_size),
        "Efficiency": float(efficiency),
    }
    logger.info("Ending Solver...")
    return output
