# Distributed Matrix Multiplication Engine

A local parallel processing demonstration that multiplies large dense matrices using Python's `multiprocessing` module, with an interactive Streamlit dashboard visualizing Behrooz Parhami's parallel performance metrics in real time.

## Theoretical Background

This project implements and visualizes the five key performance metrics from **Behrooz Parhami's "Introduction to Parallel Processing"**:

| Metric | Formula | Description |
|--------|---------|-------------|
| **Speedup S(p)** | `T(1) / T(p)` | How many times faster the parallel version is vs. sequential |
| **Efficiency E(p)** | `S(p) / p` | Speedup achieved per processor (ideal = 1.0) |
| **Redundancy R(p)** | `W(p) / W(1)` | Ratio of total parallel work to sequential work (ideal = 1.0) |
| **Utilization U(p)** | `E(p) × R(p)` | Fraction of processor time spent on computation |
| **Quality Q(p)** | `S(p)³ / (p² × R(p))` | Composite metric penalizing low speedup, excess processors, and redundancy |

Where:
- **T(1)** = Execution time on a single processor (sequential)
- **T(p)** = Execution time on p processors (parallel)
- **W(1)** = Total work (FLOPs) performed sequentially = `2n³ - n²`
- **W(p)** = Total work performed by all p processors (including redundant work)

## Architecture

```
┌────────────────────────────────────────────────────────┐
│                   Streamlit Frontend                    │
│  ┌──────────┐  ┌──────────────┐  ┌──────────────────┐ │
│  │ Sidebar   │  │  KPI Cards   │  │  Plotly Charts   │ │
│  │ Controls  │  │  S, E, R,    │  │  - Speedup       │ │
│  │           │  │  U, Q        │  │  - Efficiency     │ │
│  └──────────┘  └──────────────┘  │  - Quality        │ │
│                                   └──────────────────┘ │
├────────────────────────────────────────────────────────┤
│              Python Multiprocessing Backend             │
│                                                        │
│  Matrix A ──┬── Chunk 1 ──► Worker 1 ──► Result 1 ─┐  │
│             ├── Chunk 2 ──► Worker 2 ──► Result 2 ─┤  │
│             ├── Chunk 3 ──► Worker 3 ──► Result 3 ─┼─►│ np.vstack() ──► C
│             └── Chunk p ──► Worker p ──► Result p ─┘  │
│                                                        │
│  Matrix B is shared (sent to each worker)              │
└────────────────────────────────────────────────────────┘
```

- **Sequential baseline** forces NumPy to use a single BLAS thread via environment variables (`OMP_NUM_THREADS=1`, etc.), ensuring a fair comparison.
- **Parallel execution** uses `multiprocessing.Pool` to distribute row-wise chunks of matrix A across p local CPU cores.
- **Redundancy injection** optionally adds overlapping boundary rows to each chunk. These extra rows are computed but discarded, artificially inflating W(p) to demonstrate how R(p) > 1 degrades Quality Q(p).

## Prerequisites

- Python 3.10+ (tested with 3.13)
- Conda or Python venv + pip

## Setup

### Option 1: Conda (recommended)

```bash
conda env create -f environment.yml
conda activate matrix_engine
```

### Option 2: Python venv + pip

```bash
# Create and activate a virtual environment
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS / Linux
source venv/bin/activate

# Install dependencies
pip install numpy streamlit plotly
```

## Usage

```bash
streamlit run app.py
```

This opens an interactive dashboard in your browser (typically `http://localhost:8501`).

### Sidebar Controls

| Control | Description |
|---------|-------------|
| **Matrix Size (N×N)** | Dimensions of the square matrices (100 to 1000) |
| **Number of Processors (p)** | Worker count — dynamically capped by your CPU cores |
| **Redundancy Injection (%)** | Adds overlapping boundary rows to inflate W(p) |

### Run Modes

- **Run Single Computation**: Executes one sequential + one parallel multiplication with the selected parameters. Displays KPI cards, metric interpretations, and raw timing data.
- **Run Full Sweep**: Runs for every p from 1 to max, generating three interactive charts and a comprehensive 7-section analysis:
  1. **Speedup vs. Processors** — actual S(p) vs. ideal linear speedup
  2. **Efficiency & Utilization vs. Processors** — how E(p) and U(p) change with scale
  3. **Quality vs. Processors** — bar chart comparing Q(p) with and without redundancy

## Project Structure

```
PP_Matrix_Python/
├── app.py              # Streamlit frontend (UI, charts, session state)
├── engine.py           # Computation backend (worker, matrix ops, metrics)
├── environment.yml     # Conda environment specification
├── Details.md          # In-depth theoretical and code documentation
└── README.md           # This file
```

## Key Implementation Details

- **Two-file architecture**: `engine.py` holds all computation logic; `app.py` holds the Streamlit UI. This split is **required on Windows** because Streamlit's script runner modifies `__main__`, breaking pickle resolution for multiprocessing worker functions. Importing from a separate module resolves this.
- **BLAS thread control**: Environment variables are set at the very top of `engine.py`, *before* importing NumPy, because OpenBLAS reads them at library load time.
- **Windows multiprocessing safety**: The worker function is defined at module top-level in `engine.py` (not nested) for pickling compatibility with Windows' `spawn` start method. It is resolved via `sys.modules` at call time to avoid Streamlit's `exec()` identity mismatch.
- **Session state persistence**: Results are stored in `st.session_state` so they remain visible after the computation finishes (Streamlit re-runs the entire script on every interaction).
- **Dynamic CPU detection**: `multiprocessing.cpu_count()` detects available cores at runtime — no hardcoded values.

## Author

Master's degree assignment — Parallel Processing course.
