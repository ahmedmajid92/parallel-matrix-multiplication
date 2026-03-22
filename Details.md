# Distributed Matrix Multiplication Engine — Detailed Documentation

---

## Part 1: Theoretical Background

### 1.1 The Problem: Evaluating Parallel Performance

When we parallelize a computation across multiple processors, the obvious question is: *"How much faster did it get?"* But raw speedup alone does not tell the whole story. A system might be fast but waste most of its processors' capacity, or it might keep every processor busy but only because it duplicates work unnecessarily.

Behrooz Parhami, in his textbook **"Introduction to Parallel Processing: Algorithms and Architectures"**, defines five complementary metrics that together give a complete picture of parallel performance. This project implements all five metrics in the context of dense matrix multiplication.

### 1.2 Matrix Multiplication as a Benchmark

Matrix multiplication `C = A × B` for two N×N matrices is one of the most studied problems in parallel computing because:

- **It is compute-intensive**: The operation requires exactly `N² × (2N - 1) = 2N³ - N²` floating-point operations (FLOPs). Each element `C[i][j]` needs N multiplications and N-1 additions.
- **It is easily decomposable**: The rows of matrix A can be split independently — each row-chunk can be multiplied against the full matrix B without any dependency on other chunks.
- **It has a clear sequential baseline**: A single-threaded `np.dot(A, B)` provides an unambiguous T(1) reference point.

For example, with N = 500:
```
W(1) = 2 × 500³ - 500² = 250,000,000 - 250,000 = 249,750,000 FLOPs
```

### 1.3 The Five Parhami Metrics

#### Speedup — S(p) = T(1) / T(p)

Speedup measures how many times faster the parallel computation runs compared to the sequential baseline.

- **Ideal (linear) speedup**: S(p) = p, meaning p processors make the computation p times faster.
- **In practice**: S(p) < p due to overhead from process spawning, data serialization (pickling), inter-process communication, and result collection.
- **Superlinear speedup** (S(p) > p) is theoretically possible when parallel execution benefits from better cache utilization, but it is rare.
- **Sublinear speedup** (S(p) < 1) means the parallel version is actually *slower* than sequential — the overhead exceeds the computation time. This typically happens with small matrices where T(1) is already very short.

**Amdahl's Law** provides an upper bound on speedup: if a fraction `f` of the program is inherently sequential (cannot be parallelized), then the maximum speedup is `S(p) ≤ 1 / (f + (1-f)/p)`. As p → ∞, the speedup approaches `1/f`. This explains why adding more processors yields diminishing returns.

#### Efficiency — E(p) = S(p) / p

Efficiency measures how well each processor is utilized relative to its theoretical maximum.

- **Ideal**: E(p) = 1.0, meaning every processor contributes 100% of its capacity.
- **In practice**: E(p) decreases as p increases because the overhead per processor grows while each processor's share of useful work shrinks.
- **Interpretation**: E(p) = 0.75 means each processor operates at 75% of its ideal capacity. The remaining 25% is lost to communication, synchronization, and load imbalance.

Efficiency is directly related to speedup: `S(p) = p × E(p)`. A system with high efficiency at large p is highly scalable.

#### Redundancy — R(p) = W(p) / W(1)

Redundancy measures how much extra work the parallel system performs compared to the sequential version.

- **Ideal**: R(p) = 1.0, meaning no computation is duplicated.
- **R(p) > 1**: Some work is repeated across processors. In this project, redundancy is artificially injected by adding overlapping boundary rows to each chunk.
- **Real-world example**: In distributed physics simulations, each processor needs a "halo" or "ghost zone" of neighboring cells to compute boundary conditions. This overlap is necessary for correctness but represents redundant computation.

Total parallel work is computed as:
```
W(p) = Σ (rows_per_worker[i]) × (2N² - N)    for i = 1 to p
```

When redundancy = 0%, each row of A is processed by exactly one worker, so W(p) = W(1). With redundancy injection, boundary rows are shared between adjacent workers, inflating W(p).

#### Utilization — U(p) = E(p) × R(p)

Utilization measures the fraction of total available processor-time spent on *any* computation (both useful and redundant), as opposed to idle time or overhead.

- **Ideal**: U(p) = 1.0, meaning processors are never idle.
- **Key insight**: U(p) can be *higher* than E(p) when R(p) > 1. This is because redundant work keeps processors busy even though the extra computation is wasted. **High utilization with high redundancy is misleading** — processors are occupied, but not productively.
- **When R = 1**: U(p) = E(p), so both metrics measure the same thing.

#### Quality — Q(p) = S(p)³ / (p² × R(p))

Quality is Parhami's composite figure of merit that captures the overall "bang for the buck" of a parallel system.

- **Numerator S(p)³**: Heavily rewards high speedup (cubic growth).
- **Denominator p²**: Penalizes using many processors (quadratic cost).
- **Denominator R(p)**: Penalizes redundant computation.
- **Interpretation**: Quality answers the question *"Is the speedup I gained worth the processors I used and the extra work I did?"*

A system with Q(p) > 1 is generally considered to have good parallel quality. The optimal processor count is the p that maximizes Q(p) — beyond this point, adding processors hurts more than it helps.

### 1.4 Relationships Between Metrics

The five metrics are not independent. Key relationships:

| Relationship | Meaning |
|---|---|
| `S(p) = p × E(p)` | Speedup is efficiency scaled by processor count |
| `U(p) = E(p) × R(p)` | Utilization combines efficiency with redundancy |
| `Q(p) = S³ / (p² × R)` | Quality balances benefit (S³) against cost (p² × R) |
| When R = 1: `Q = S³ / p²` | Without redundancy, quality depends only on speedup vs. processors |
| When R = 1: `U = E` | Without redundancy, utilization equals efficiency |

### 1.5 Why BLAS Thread Control Matters

NumPy's `np.dot()` calls highly optimized BLAS (Basic Linear Algebra Subprograms) libraries like OpenBLAS or Intel MKL. By default, these libraries **automatically use all available CPU cores** for matrix operations.

This creates a measurement problem: if the "sequential" baseline already uses all 20 cores internally, then the measured T(1) is artificially fast, and the computed speedup S(p) = T(1)/T(p) becomes meaninglessly small.

The solution is to force BLAS to use exactly one thread for the sequential baseline:
```python
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
```

These variables **must** be set before `import numpy`, because BLAS reads them at library load time and ignores later changes.

### 1.6 Parallelization Strategy: Row-Wise Decomposition

The project uses **row-wise (1D block) decomposition**:

1. Matrix A (N×N) is split into p horizontal chunks, each containing approximately N/p rows.
2. Each worker receives its chunk of A and the entire matrix B.
3. Each worker computes `chunk_A @ B`, producing a partial result matrix.
4. The main process assembles the final result using `np.vstack()`.

This strategy has these characteristics:
- **No inter-worker communication**: Each worker operates independently — it does not need data from other workers.
- **Load balance**: `np.array_split` distributes rows as evenly as possible (some chunks get one extra row if N is not divisible by p).
- **Data duplication**: Matrix B is sent to every worker, which is a communication cost but not a computation redundancy (unless boundary rows are added).

---

## Part 2: Code Documentation

### 2.1 Project Structure

```
PP_Matrix_Python/
├── engine.py           # Computation backend (all math and multiprocessing)
├── app.py              # Streamlit frontend (UI, charts, session state)
├── environment.yml     # Conda environment specification
├── Details.md          # This file
└── README.md           # Quick-start guide
```

The two-file split (`engine.py` + `app.py`) is **required on Windows** because Streamlit's script runner modifies the `__main__` context via `exec()`. If the multiprocessing worker function were defined in `app.py`, Python's `pickle` module could not resolve it in worker processes, raising `PicklingError`. Placing all computation in a separate importable module (`engine.py`) avoids this entirely.

---

### 2.2 engine.py — Computation Backend

This module contains all computation logic: matrix generation, sequential and parallel multiplication, and Parhami's metrics. It has **no Streamlit dependency** and can be imported independently.

#### Environment Preamble (Lines 19-24)

```python
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
```

Sets BLAS thread-control variables **before** `import numpy`. This forces all NumPy linear algebra operations to use a single CPU thread, ensuring the sequential baseline T(1) reflects true single-processor performance.

#### Constant: `MAX_CORES`

```python
MAX_CORES = multiprocessing.cpu_count()
```

Detects the number of available CPU cores at runtime. Used by the frontend to cap the processor slider dynamically. No hardcoded values — the app adapts to any machine.

#### Function: `_worker_multiply(args)`

```python
def _worker_multiply(args: Tuple[np.ndarray, np.ndarray]) -> np.ndarray
```

- **Purpose**: The function executed by each worker process in the multiprocessing pool.
- **Input**: A tuple `(chunk_of_A, B)` where `chunk_of_A` is a row-slice of matrix A and `B` is the full matrix B.
- **Output**: The matrix product `chunk_of_A @ B`.
- **Why top-level**: Must be defined at module scope (not nested inside another function or class) so that Python's `pickle` module can serialize it for Windows' `spawn` multiprocessing start method. Nested functions or lambdas cannot be pickled.

#### Function: `generate_matrices(n)`

```python
def generate_matrices(n: int) -> Tuple[np.ndarray, np.ndarray]
```

- **Purpose**: Creates two N×N dense random matrices with values in [0, 1).
- **Fixed seed**: Uses `np.random.default_rng(seed=42)` so the same N always produces the same matrices. This ensures reproducible results across runs.
- **Returns**: Tuple `(A, B)`, each of shape `(n, n)`.

#### Function: `sequential_multiply(A, B)`

```python
def sequential_multiply(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, float, int]
```

- **Purpose**: Multiplies A × B using NumPy's `np.dot()`, constrained to a single BLAS thread.
- **Timing**: Uses `time.perf_counter()` (highest-resolution monotonic clock) to measure wall-clock time T(1).
- **Work calculation**: `W(1) = 2N³ - N²` FLOPs (N multiplications + N-1 additions per element, N² elements total).
- **Returns**: Tuple `(result_matrix, T1_seconds, W1_flops)`.

#### Function: `parallel_multiply(A, B, p, redundancy_pct)`

```python
def parallel_multiply(A: np.ndarray, B: np.ndarray, p: int, redundancy_pct: float) -> Tuple[np.ndarray, float, int]
```

- **Purpose**: Multiplies A × B using `multiprocessing.Pool` with p worker processes.
- **Strategy**:
  1. **Chunk splitting**: Splits A into p row-wise chunks using `np.array_split`.
  2. **Redundancy injection**: If `redundancy_pct > 0`, each chunk is padded with overlapping boundary rows from adjacent chunks. These extra rows are computed but **discarded** during result assembly.
  3. **Task distribution**: Builds a task list of `(chunk, B)` tuples and distributes via `pool.map()`.
  4. **Result assembly**: Strips redundant boundary rows from each result, then stacks with `np.vstack()`.
- **Timing**: Only `pool.map()` and result assembly are timed as T(p). Pool creation overhead is excluded (analogous to hardware provisioning, not computation).
- **Pickle safety**: The worker function is resolved via `sys.modules[__name__]._worker_multiply` to guarantee the exact same object that pickle will look up during deserialization, avoiding Streamlit's `exec()` identity mismatch.
- **Work calculation**: `W(p) = Σ actual_rows_per_worker[i] × (2N² - N)` for all workers, including redundant rows.
- **Returns**: Tuple `(result_matrix, Tp_seconds, Wp_flops)`.

#### Function: `compute_metrics(T1, Tp, W1, Wp, p)`

```python
def compute_metrics(T1: float, Tp: float, W1: int, Wp: int, p: int) -> Dict[str, float]
```

- **Purpose**: Computes all five Parhami metrics from raw timing and work data.
- **Input**: Sequential time T1, parallel time Tp, sequential work W1, parallel work Wp, processor count p.
- **Output**: Dictionary with keys `S` (Speedup), `E` (Efficiency), `R` (Redundancy), `U` (Utilization), `Q` (Quality), each rounded to 4 decimal places.
- **Safety**: Guards against division by zero for extremely fast computations (Tp ≤ 0 is clamped to 1e-10).

---

### 2.3 app.py — Streamlit Frontend

This module contains the entire user interface: sidebar controls, matrix preview, KPI cards, Plotly charts, and the detailed analysis section. It imports all computation functions from `engine.py`.

#### Function: `run_single_computation(A, B, p, redundancy_pct)`

```python
def run_single_computation(A: np.ndarray, B: np.ndarray, p: int, redundancy_pct: float) -> Tuple[float, int, float, int]
```

- **Purpose**: Runs both the sequential baseline and the parallel multiplication in a single call.
- **Input**: Pre-generated matrices A and B (avoids regenerating them), processor count p, and redundancy percentage.
- **Returns**: Tuple `(T1, W1, Tp, Wp)`.

#### Function: `run_scaling_sweep(A, B, max_p, redundancy_pct)`

```python
def run_scaling_sweep(A: np.ndarray, B: np.ndarray, max_p: int, redundancy_pct: float) -> List[Dict]
```

- **Purpose**: Runs parallel multiplication for every processor count from p=1 to p=max_p and computes all five Parhami metrics for each.
- **Input**: Pre-generated matrices, maximum processor count, and redundancy percentage.
- **Returns**: A list of dictionaries, one per processor count, each containing all 5 metrics plus raw timing data (T1, Tp, W1, Wp).
- **Usage**: Powers the full sweep mode with its three charts and detailed analysis.

#### Page Configuration

```python
st.set_page_config(page_title="Parallel Matrix Multiplication Engine", page_icon="...", layout="wide")
```

Sets the browser tab title and uses a wide layout to accommodate side-by-side charts.

#### Sidebar Controls

The sidebar provides three interactive controls:

| Control | Widget | Range | Purpose |
|---------|--------|-------|---------|
| Matrix Size (N×N) | `st.selectbox` | 100, 200, 300, 500, 750, 1000 | Sets the dimension of both square matrices |
| Number of Processors (p) | `st.slider` | 1 to min(CPU cores, N) | Sets the worker count for parallel execution |
| Redundancy Injection (%) | `st.slider` | 0% to 50% (step 5%) | Controls the percentage of overlapping boundary rows |

The processor slider is **dynamically capped** by `min(MAX_CORES, N)` to prevent requesting more workers than available cores or matrix rows.

The sidebar also includes a **Metrics Reference** section with the formulas and explanations of all five Parhami metrics.

#### Matrix Preview Section

```python
with st.expander("Preview Generated Matrices"):
```

Displays the top-left 6×6 corner of both matrices A and B using `st.code()` with NumPy's formatted output. Uses `np.printoptions(precision=4)` for clean display.

#### Session State for Result Persistence

Streamlit re-runs the entire script on every user interaction (button click, slider change). Without persistence, computation results would vanish after the script re-executes. The solution uses `st.session_state`:

- **`st.session_state["single_result"]`**: Stores the results of a single computation (T1, W1, Tp, Wp, metrics, parameters).
- **`st.session_state["sweep_result"]`**: Stores the full sweep results (list of metric dicts for each p, plus a no-redundancy comparison sweep if redundancy > 0).

When a button is clicked, results are computed and stored in session state. The display logic reads from session state, so results persist across reruns.

#### Single Computation Display

When `"single_result"` exists in session state, the app shows:

1. **5 KPI Cards**: Speedup, Efficiency, Redundancy, Utilization, Quality — each with a delta indicator.
2. **Metric Interpretation**: A 5-column section with plain-language explanations of what each number means for this specific run.
3. **Raw Measurements**: T(1), T(p), W(1), W(p) with tooltips explaining each value.

#### Full Sweep Display

When `"sweep_result"` exists in session state, the app shows:

1. **KPI Cards** for the user-selected p value.
2. **Chart A — Speedup vs. Processors**: Blue line (actual S(p)) vs. orange dashed line (ideal S=p). Built with `plotly.graph_objects.Scatter`.
3. **Chart B — Efficiency & Utilization vs. Processors**: Green solid line (Efficiency) and red dashed line with square markers (Utilization). The dashed styling prevents Utilization from hiding Efficiency when R=1 (they overlap).
4. **Chart C — Quality vs. Processors**: Bar chart. If redundancy > 0, shows a grouped comparison (red bars = with redundancy, green bars = without). Includes an explanatory info box about the redundancy impact.
5. **Detailed Results Table**: An expandable markdown table with all metrics and raw data for every p.
6. **7-Section Analysis**: A comprehensive, dynamically-generated analysis:
   - Section 1: Experiment Overview (matrix size, baseline time, work calculation)
   - Section 2: Speedup Analysis (peak speedup, ideal vs. actual, overhead sources)
   - Section 3: Efficiency Analysis (best/worst efficiency, Amdahl's Law connection)
   - Section 4: Redundancy Analysis (impact of boundary rows, real-world analogies)
   - Section 5: Utilization Analysis (highest/lowest U, relationship to E and R)
   - Section 6: Quality Analysis (optimal p, why Q drops at high p, redundancy penalty)
   - Section 7: Key Takeaways (summary box with the five most important findings)

#### Default State

When no computation has been run yet, the app displays:

- An instructional info box pointing to the sidebar controls.
- An expanded section explaining all five Parhami metrics with a comparison table.
- An expandable section explaining the FLOPs calculation formula.

---

### 2.4 environment.yml — Conda Environment

```yaml
name: matrix_engine
channels:
  - defaults
  - conda-forge
dependencies:
  - python=3.13
  - numpy
  - pip
  - pip:
    - streamlit
    - plotly
```

- **python=3.13**: The tested Python version. Python 3.10+ is the minimum requirement.
- **numpy**: Provides `np.dot()` for matrix multiplication and `np.array_split()` for chunking.
- **streamlit** (via pip): The web dashboard framework.
- **plotly** (via pip): Interactive charting library used for the three sweep visualizations.

Streamlit and Plotly are installed via pip because they are not always available in conda's default channels.
