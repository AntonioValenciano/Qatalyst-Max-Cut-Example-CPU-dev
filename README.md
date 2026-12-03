# Max-Cut — Annealing-Guided Tabu Search (QCentroid Solver)

Exact QUBO formulation of the **Maximum Cut** problem, solved locally with the
D-Wave Ocean classical samplers (`dwave-samplers`): simulated annealing first,
then a tabu search seeded with the annealing population.

## Problem

Given an undirected graph `G(V, E)` with adjacency matrix `A_ij` and edge weights
`w_ij`, split the vertices into two subsets `V_A`, `V_B` so that the total weight of
the severed edges is maximal:

```
max C(x) = sum_{(i,j) in E} w_ij (x_i + x_j - 2 x_i x_j),      x_i in {0,1}
```

Negating gives the canonical, penalty-free QUBO actually solved:

```
min Q(x) = 2 * sum_{(i,j) in E} w_ij x_i x_j - sum_{i in V} d_i x_i
         = x^T Q x,     Q_ii = -d_i,   Q_ij = Q_ji = w_ij,   d_i = sum_{j in N(i)} w_ij
```

There are **no hard constraints** — every binary vector is a feasible bipartition —
so the QUBO global minimum coincides with the true maximum cut, and `CutSize = -Q(x*)`.
Because `C(x) = C(1-x)`, the optional symmetry-breaking convention `x_1 = 0` is applied
by default as a post-processing label flip (it never changes the objective value).

## Benchmark metrics

| Metric | Goal | Where it appears |
|---|---|---|
| `Q_x` | lower is better | returned by `run()`, `metadata.json`, `solution_summary.png` |
| `CutSize` | higher is better | returned by `run()`, `metadata.json`, both plots |
| `Efficiency` | higher is better | returned by `run()` (`CutSize / W`), `metadata.json`, plots |

## Files

| File | Purpose |
|---|---|
| `qcentroid.py` | Mandatory solver entry point (`run()`), deployed to the platform |
| `app.py` | Local test harness — static, loads `input.json` and calls `run()` |
| `input.json` | Local fixture: `{"data": ..., "solver_params": ...}` — edit this to try scenarios |
| `requirements.txt` | Pinned non-stdlib dependencies (Python 3.11) |
| `README.md` | This document |
| `pseudocode.txt` | Step-by-step walkthrough of `run()` |
| `mermaid_flow_chart` | Flowchart of the execution path |
| `summary` | Short run summary for the end user |

## Input format (`input_data`)

```json
{
  "V": 5,
  "E": 6,
  "Aij": [[0,1,1,0,0],[1,0,0,1,0],[1,0,0,1,1],[0,1,1,0,1],[0,0,1,1,0]],
  "wij": [[0,1,1,0,0],[1,0,0,1,0],[1,0,0,1,1],[0,1,1,0,1],[0,0,1,1,0]]
}
```

- `V` (required): number of vertices.
- `Aij` (required): `V x V` symmetric 0/1 adjacency matrix with zero diagonal.
- `wij` (optional): `V x V` symmetric non-negative weight matrix; defaults to `Aij`
  (unweighted Max-Cut, `w_ij = 1` on every edge).
- `E` (optional): declared edge count; cross-checked against `Aij` and a mismatch
  raises `ValueError`.

Unrecognized keys raise a `ValueError` instead of being silently ignored.

## Solver parameters (`solver_params`)

| Key | Default | Description |
|---|---|---|
| `sa_num_reads` | `100` | Independent simulated-annealing reads (stage 1 seed population) |
| `sa_num_sweeps` | `1000` | Monte-Carlo sweeps per annealing read |
| `tabu_num_reads` | `10` | Tabu restarts launched from the annealing states (`initial_states_generator="tile"`) |
| `tabu_tenure` | `null` | Tabu list length; `null` lets the library choose, values are clamped to `V-1` |
| `tabu_timeout_ms` | `100` | Wall-clock budget per tabu read, in milliseconds |
| `tabu_num_restarts` | `1000000` | Max number of internal tabu restarts before stopping |
| `seed` | `42` | RNG seed shared by both samplers (`null` = non-reproducible run) |
| `break_symmetry` | `true` | Flip all labels so `x_1 = 0` (canonical representative; objective unchanged) |
| `vertex_index_base` | `1` | Vertex labelling of the output (`1` = math definition `V={1..V}`, `0` = matrix rows) |
| `generate_plots` | `true` | Write the four PNG visualizations to `additional_output/` |

Unrecognized keys raise a `ValueError`. A known-but-omitted key still defaults, and that
fallback is logged to `qcentroid-user-log` — check the Execution logs (or stdout locally)
to see which defaults a job actually used.

## Output (`run()` return value)

```json
{
  "x": [0, 1, 1, 0, 0],
  "V_A": [2, 3],
  "V_B": [1, 4, 5],
  "E_cut": [[1, 2], [1, 3], [2, 4], [3, 4], [3, 5]],
  "Q_x": -5.0,
  "CutSize": 5.0,
  "Efficiency": 0.8333333333333334
}
```

Matches the registered output schema exactly. Everything else (degrees, per-stage best
energies, timings, full assignment) goes to `additional_output/metadata.json`.

## Visualizations

Written to `additional_output/` (job Assets tab) when `generate_plots` is `true`:

- `graph_partition.png` — node-link diagram of the graph, severed edges in red.
- `qubo_matrix.png` — heatmap of the QUBO matrix `Q` (diagonal `-d_i`, off-diagonal `w_ij`).
- `energy_distribution.png` — annealing vs. tabu energy histograms (how much stage 2 improved).
- `solution_summary.png` — partition sizes, severed vs. remaining weight, and the three
  benchmark metrics `Q_x`, `CutSize`, `Efficiency`.

`input_used.json` (the resolved `data` + `solver_params`) and `metadata.json` are always written.

## Running locally

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Edit `input.json` to try a different graph or tuning — `app.py` never needs touching.

## Deploying to QCentroid

1. Register a use case whose input spec matches `{"V", "E", "Aij", "wij"}`.
2. Push this repository to Git (do not rename `qcentroid.py` or change `run()`'s signature).
3. Connect the repo via SSH deploy key on the platform, then pull and build.
4. Run jobs and inspect Execution logs and the Assets tab.
