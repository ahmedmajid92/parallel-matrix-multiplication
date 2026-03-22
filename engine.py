# =============================================================================
# engine.py — Computation Backend for the Matrix Multiplication Engine
# =============================================================================
# This module is kept SEPARATE from app.py so that Python's multiprocessing
# (which uses the "spawn" start method on Windows) can correctly pickle the
# worker function. When Streamlit runs app.py, it modifies the __main__
# context in a way that breaks pickle resolution for functions defined there.
# By placing the worker and all computation logic in this importable module,
# both the main Streamlit process and spawned worker processes can resolve
# the function reference reliably.
# =============================================================================

# =============================================================================
# CRITICAL: Set BLAS thread-control environment variables BEFORE importing numpy.
# OpenBLAS/MKL read these at library load time. Without this, np.dot() silently
# uses all CPU cores, making the "sequential" baseline unfairly fast and
# invalidating all Parhami metrics.
# =============================================================================
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# =============================================================================
# Standard library and numerical imports (safe to import now)
# =============================================================================
import numpy as np
import time
import sys
import multiprocessing
from typing import Tuple, List, Dict

# =============================================================================
# Detect the number of available CPU cores dynamically.
# This ensures the app works on ANY machine without hardcoding.
# =============================================================================
MAX_CORES = multiprocessing.cpu_count()


# =============================================================================
# MULTIPROCESSING WORKER FUNCTION
# MUST be defined at the module's top level (not nested inside another function
# or class) so that Windows' "spawn" start method can pickle it correctly.
# If this were a lambda or nested function, multiprocessing would raise:
#   AttributeError: Can't get attribute '_worker_multiply' on <module '__main__'>
# =============================================================================
def _worker_multiply(args: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """
    Worker function executed by each process in the Pool.

    Parameters
    ----------
    args : tuple of (chunk_of_A, B)
        chunk_of_A : np.ndarray — a row-slice of matrix A (possibly with
                     redundant boundary rows).
        B          : np.ndarray — the full matrix B.

    Returns
    -------
    np.ndarray
        The product chunk_of_A @ B.
    """
    chunk, B = args
    return chunk @ B


# =============================================================================
# MATRIX GENERATION
# =============================================================================
def generate_matrices(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate two n x n dense random matrices with values in [0, 1).

    A fixed random seed (42) is used so that the same (n) always produces
    the same matrices. This is important for Streamlit's @st.cache_data —
    identical inputs must yield identical outputs for the cache to be valid.

    Parameters
    ----------
    n : int
        Dimension of the square matrices.

    Returns
    -------
    tuple of (np.ndarray, np.ndarray)
        Matrices A and B, each of shape (n, n).
    """
    rng = np.random.default_rng(seed=42)
    A = rng.random((n, n))
    B = rng.random((n, n))
    return A, B


# =============================================================================
# SEQUENTIAL (SINGLE-THREADED) MATRIX MULTIPLICATION
# =============================================================================
def sequential_multiply(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, float, int]:
    """
    Multiply matrices A and B using numpy's optimized BLAS routine,
    constrained to a single thread via the environment variables set above.

    Work Calculation (W1):
        For an n x n matrix multiplication, each element of the result
        requires n multiplications and (n-1) additions = (2n - 1) FLOPs.
        Total elements = n^2, so:
            W(1) = n^2 * (2n - 1) = 2n^3 - n^2

    Parameters
    ----------
    A, B : np.ndarray
        Square matrices of shape (n, n).

    Returns
    -------
    tuple of (np.ndarray, float, int)
        (result_matrix, T1_seconds, W1_flops)
    """
    n = A.shape[0]
    W1 = 2 * (n ** 3) - (n ** 2)

    # time.perf_counter() provides the highest-resolution monotonic clock
    start = time.perf_counter()
    C = np.dot(A, B)
    end = time.perf_counter()

    T1 = end - start
    return C, T1, W1


# =============================================================================
# PARALLEL MATRIX MULTIPLICATION WITH OPTIONAL REDUNDANCY
# =============================================================================
def parallel_multiply(
    A: np.ndarray,
    B: np.ndarray,
    p: int,
    redundancy_pct: float
) -> Tuple[np.ndarray, float, int]:
    """
    Parallel matrix multiplication using multiprocessing.Pool.

    Strategy:
        1. Split matrix A into p row-wise chunks.
        2. Optionally add overlapping boundary rows to each chunk
           (redundancy injection — purely to demonstrate Parhami's
           Redundancy metric R(p) > 1).
        3. Distribute chunks to p worker processes via Pool.map().
        4. Collect results, strip redundant rows, and reassemble.

    Timing:
        Only the Pool.map() execution and result assembly are timed.
        Pool creation overhead is excluded because it is a one-time
        setup cost (analogous to hardware provisioning, not computation).

    Parameters
    ----------
    A, B : np.ndarray
        Square matrices of shape (n, n).
    p : int
        Number of worker processes (processors).
    redundancy_pct : float
        Percentage of redundant boundary rows to add per chunk (0-50).
        At 0%, R(p) = 1.0 (no redundancy). Higher values increase R(p).

    Returns
    -------
    tuple of (np.ndarray, float, int)
        (result_matrix, Tp_seconds, Wp_flops)
    """
    n = A.shape[0]

    # -------------------------------------------------------------------------
    # Step 1: Compute base chunk boundaries
    # np.array_split handles uneven divisions gracefully (some chunks get +1 row)
    # -------------------------------------------------------------------------
    indices = np.array_split(np.arange(n), p)
    base_ranges = [(idx[0], idx[-1] + 1) for idx in indices]  # (start, end) per chunk

    # -------------------------------------------------------------------------
    # Step 2: Build augmented chunks with redundancy overlap
    # For each chunk, we add extra boundary rows from neighboring chunks.
    # These extra rows produce results that are DISCARDED — they exist only
    # to inflate W(p) and demonstrate the Redundancy metric.
    # -------------------------------------------------------------------------
    augmented_chunks = []
    top_overlaps = []      # How many extra rows were added at the top of each chunk
    bottom_overlaps = []   # How many extra rows were added at the bottom
    actual_rows_per_worker = []

    for i, (start, end) in enumerate(base_ranges):
        base_size = end - start

        # Calculate overlap: number of extra rows per side
        overlap = int(redundancy_pct / 100.0 * base_size)
        top_extra = overlap // 2
        bottom_extra = overlap - top_extra

        # Clamp to matrix boundaries (first chunk has no rows above,
        # last chunk has no rows below)
        aug_start = max(0, start - top_extra)
        aug_end = min(n, end + bottom_extra)

        # Track actual overlap added (may be less than requested at boundaries)
        actual_top = start - aug_start
        actual_bottom = aug_end - end

        top_overlaps.append(actual_top)
        bottom_overlaps.append(actual_bottom)

        # Extract the augmented chunk from A
        augmented_chunk = A[aug_start:aug_end, :]
        augmented_chunks.append(augmented_chunk)
        actual_rows_per_worker.append(augmented_chunk.shape[0])

    # -------------------------------------------------------------------------
    # Step 3: Build task list for Pool.map()
    # Each task is a tuple (chunk_of_A, B) sent to _worker_multiply
    # -------------------------------------------------------------------------
    tasks = [(chunk, B) for chunk in augmented_chunks]

    # -------------------------------------------------------------------------
    # Step 4: Execute parallel multiplication
    # Pool is created BEFORE timing starts. We only time the actual computation
    # (map + result assembly), not the process spawning overhead.
    #
    # IMPORTANT: We look up the worker function via sys.modules to guarantee
    # the exact same object that pickle will resolve during deserialization.
    # Streamlit's exec() re-runs app.py in a modified namespace, which can
    # cause the bare name `_worker_multiply` to differ (by identity) from
    # sys.modules['engine']._worker_multiply, triggering a PicklingError.
    # -------------------------------------------------------------------------
    worker_fn = sys.modules[__name__]._worker_multiply
    pool = multiprocessing.Pool(processes=p)

    start_time = time.perf_counter()
    results = pool.map(worker_fn, tasks)

    # -------------------------------------------------------------------------
    # Step 5: Strip redundant boundary rows and reassemble the result matrix
    # -------------------------------------------------------------------------
    final_chunks = []
    for i, result in enumerate(results):
        top_strip = top_overlaps[i]
        bottom_strip = bottom_overlaps[i]
        # Slice off the redundant rows from top and bottom
        if bottom_strip > 0:
            final_chunks.append(result[top_strip: result.shape[0] - bottom_strip, :])
        else:
            final_chunks.append(result[top_strip:, :])

    C = np.vstack(final_chunks)
    end_time = time.perf_counter()

    # Clean up the pool
    pool.close()
    pool.join()

    Tp = end_time - start_time

    # -------------------------------------------------------------------------
    # Step 6: Compute total parallel work W(p)
    # Each worker processes actual_rows[i] rows against n columns of B.
    # FLOPs per worker = actual_rows[i] * n * (2n - 1)
    #                   = actual_rows[i] * (2n^2 - n)
    # -------------------------------------------------------------------------
    Wp = sum(rows * (2 * n * n - n) for rows in actual_rows_per_worker)

    return C, Tp, Wp


# =============================================================================
# PARHAMI'S PARALLEL PERFORMANCE METRICS
# Reference: Behrooz Parhami, "Introduction to Parallel Processing"
# =============================================================================
def compute_metrics(T1: float, Tp: float, W1: int, Wp: int, p: int) -> Dict[str, float]:
    """
    Compute the five key parallel performance metrics defined by Parhami.

    Parameters
    ----------
    T1 : float — Sequential execution time
    Tp : float — Parallel execution time with p processors
    W1 : int   — Sequential work (FLOPs)
    Wp : int   — Parallel work (total FLOPs across all processors)
    p  : int   — Number of processors

    Returns
    -------
    dict with keys: S (Speedup), E (Efficiency), R (Redundancy),
                    U (Utilization), Q (Quality)

    Formulas
    --------
    S(p) = T(1) / T(p)
        Speedup: how many times faster the parallel version is.
        Ideal: S(p) = p (linear speedup).

    E(p) = S(p) / p = T(1) / (p * T(p))
        Efficiency: fraction of ideal speedup achieved.
        Ideal: E(p) = 1.0 (100% efficient).

    R(p) = W(p) / W(1)
        Redundancy: ratio of total parallel work to sequential work.
        Ideal: R(p) = 1.0 (no redundant computation).

    U(p) = E(p) * R(p)
        Utilization: fraction of aggregate processor time spent doing
        useful + redundant work (as opposed to idle/overhead).
        Derived from U = W(p) / (p * T(p) * processing_rate), normalized.

    Q(p) = S(p)^3 / (p^2 * R(p))
        Quality of parallelism: a composite metric that penalizes
        low speedup, excessive processors, and redundant work.
        Higher is better.
    """
    # Guard against division by zero (e.g., extremely fast computation)
    if Tp <= 0:
        Tp = 1e-10
    if W1 <= 0:
        W1 = 1

    S = T1 / Tp                                    # Speedup
    E = S / p                                       # Efficiency
    R = Wp / W1 if W1 > 0 else 1.0                 # Redundancy
    U = E * R                                       # Utilization
    Q = (S ** 3) / (p ** 2 * R) if R > 0 else 0.0  # Quality

    return {"S": round(S, 4), "E": round(E, 4), "R": round(R, 4),
            "U": round(U, 4), "Q": round(Q, 4)}
