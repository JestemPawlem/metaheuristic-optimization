# IHCPOptimization

A C++23 framework and Python orchestration pipeline for evaluating metaheuristic optimization algorithms on standard benchmark functions and the Inverse Heat Conduction Problem (IHCP).

## Project Overview

The repository is split into two main components:

1. **Computational Engine (`solver/`, C++23)** – high-performance implementations of metaheuristics and mathematical models, driven by `.cfg` files and outputting run metrics to `.csv` files and iteration trajectories to `.log` files.
2. **Orchestration & Analysis (`analysis/`, Python 3.12)** – parallel experiment runners, **YAML + Pydantic** configuration validation, log/CSV aggregation, and generation of convergence curves, heatmaps, boxplots, and statistical summaries.

```text
.
├── solver/                     # C++ computational engine (builds optimizer.exe)
├── results/                    # Timestamped experiment sessions & generated artifacts
└── analysis/
    ├── configs/                # YAML experiment definitions
    ├── scripts/                # CLI experiment & plotting pipelines
    │   ├── run_budget_convergence.py
    │   ├── run_convergence.py
    │   ├── run_grid_search.py
    │   └── run_ihcp.py
    └── src/
        ├── core/
        │   ├── config/         # Modular Pydantic configuration schemas
        │   ├── common.py       # Shared paths, optimizer registry, helpers
        │   ├── logger.py       # Logging setup
        │   └── runner.py       # Multiprocess C++ execution
        └── ihcp/               # IHCP-specific constants and helpers
```

## Inverse Heat Conduction Problem (IHCP)

The `ihcp` model simulates 1D casting solidification. The optimization goal is to reconstruct two boundary parameters from temperature readings recorded by 2 thermocouples (100 measurements each, with optional Gaussian noise):

- **$q$** – heat flux density extracted during the first cooling stage ($t \le 110\text{ s}$), reference value: $400\,000\text{ W/m}^2$, search bounds: $[100\,000,\; 600\,000]$.
- **$\alpha$** – convective heat transfer coefficient during the second cooling stage ($t > 110\text{ s}$), reference value: $4\,000\text{ W/(m}^2\cdot\text{K)}$, search bounds: $[1\,000,\; 8\,000]$.

The objective function is the weighted sum of squared temperature reconstruction errors at the measurement points. Mean Absolute Error (MAE, in $\text{K}$) is also recorded for each run.

## Benchmark Functions

Standard test functions are supported across dimensions 2D to 10D (e.g., `sphere3`, `rosenbrock5`, `rastrigin6`, `ackley10`):

- **Scalable (2D–10D):** `sphere`, `rosenbrock`, `rastrigin`, `ackley`
- **Fixed 2D:** `bukin`, `beale`

## Implemented Algorithms

- **ACO (`aco`)** – Ant Colony Optimization (continuous domain)
- **AOA (`aoa`)** – Archimedes Optimization Algorithm
- **CS (`cs`)** – Cuckoo Search
- **GTOA (`gtoa`)** – Group Teaching Optimization Algorithm
- **GWO (`gwo`)** – Grey Wolf Optimizer
- **PSO (`pso`)** – Particle Swarm Optimization
- **RCGA (`rcga`)** – Real-Coded Genetic Algorithm
- **SCA (`sca`)** – Sine Cosine Algorithm

## Requirements

- A compiler supporting the **C++23** standard (build the solver in **Release** mode so `solver/out/build/x64-Release/optimizer.exe` is available)
- **Python 3.12+** and the **[uv](https://docs.astral.sh/uv/)** package manager

## YAML Configuration

The `convergence`, `budget_convergence`, and `grid_search` scripts are driven by YAML files placed in `analysis/configs/`. All configs are strictly validated at startup using **Pydantic v2** (`src/core/config/`) before launching simulations.

When an experiment starts, a copy of the active YAML file is automatically saved as `config.yaml` inside the session directory in `results/` for full reproducibility.

### Example: `analysis/configs/convergence.yaml`

```yaml
seed: 0
n_runs: 20

problems:
  - name: sphere5
    n_solutions: 20
    max_evaluations: 1000

  - name: ihcp
    n_solutions: 20
    max_evaluations: 480
    params:
      ihcp.noise: 0.03

optimizers:
  aco:
    aco.locality: 0.3
    aco.evaporation: 0.85
  cs:
    cs.pa: 0.25
  gtoa: {}
  gwo: {}
  pso:
    pso.inertia: 0.7
    pso.c1: 1.5
    pso.c2: 1.5
  rcga:
    rcga.crossover_rate: 0.8
    rcga.mutation_rate: 0.1
```

## Usage Instructions

Execute all commands below from the **`analysis/`** directory. Dependencies are automatically resolved and installed by `uv` on the first run.

Every pipeline supports:
- `--workers <N>` – number of parallel worker processes
- `--plot-only [SESSION_DIR]` – skip C++ simulations and regenerate plots/tables from the latest matching session (if omitted) or a specified session directory

### 1. Trajectory Convergence (`run_convergence.py`)

Parses iteration logs (`run_*.log`) and plots log-scale convergence curves (all runs + median) per problem.

```bash
uv run -m scripts.run_convergence --config convergence.yaml
```

**Artifacts (`results/convergence_<timestamp>/`):**
- `convergence_history.csv` – parsed per-iteration fitness across all runs.
- `artifacts/<problem>/fitness_vs_iteration.png` – multi-panel convergence grid.
- `artifacts/<problem>/convergence_summary.csv` – final-iteration stats (median, IQR, mean, best).

### 2. Budget Convergence (`run_budget_convergence.py`)

Evaluates algorithms across increasing evaluation budgets and population sizes defined in YAML.

```bash
uv run -m scripts.run_budget_convergence --config budget_convergence.yaml
```

**Artifacts (`results/budget_convergence_<timestamp>/`):**
- `aggregated_results.csv` – merged raw data from `run_*.csv`.
- `artifacts/<problem>/fitness_vs_evaluations.png` – median fitness vs. evaluation budget.
- `artifacts/<problem>/summary_stats.csv` – final-budget stats (median, IQR, mean, std, best).

### 3. Hyperparameter Grid Search (`run_grid_search.py`)

Runs parallel 1D/2D/3D hyperparameter sweeps and visualizes median fitness landscapes.

```bash
uv run -m scripts.run_grid_search --config grid_search.yaml
```

**Artifacts (`results/grid_search_<timestamp>/`):**
- `aggregated_results.csv`, `grid_search_aggregated.csv` – raw and aggregated grid results.
- `artifacts/grid_search_<optimizer>_<problem>_curve.png` – 1D sensitivity curve (`x` only).
- `artifacts/grid_search_<optimizer>_<problem>_heatmaps.png` – 2D/3D log-scale heatmaps (`y` / `z`).

### 4. IHCP Pipeline (`run_ihcp.py`)

Runs the IHCP benchmark across evaluation budgets (200–480) and noise levels via CLI arguments.

```bash
uv run -m scripts.run_ihcp --optimizers pso gwo gtoa cs aco rcga
```

**Artifacts (`results/ihcp_<timestamp>/artifacts/noise_<level>/`):**
- `*_vs_evaluations.png` – median fitness, MAE, $q$, and $\alpha$ vs. evaluations.
- `final_budget_*_boxplot.png` – final-budget metric and parameter distributions.
- `summary_stats.csv` – summary statistics and relative identification errors (%).