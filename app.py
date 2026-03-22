# =============================================================================
# app.py — Streamlit Frontend for the Matrix Multiplication Engine
# =============================================================================
# All computation logic (worker function, matrix generation, sequential and
# parallel multiplication, metrics) lives in engine.py. This separation is
# REQUIRED on Windows because Streamlit's script runner modifies the __main__
# context, which breaks pickle resolution for multiprocessing worker functions.
# By importing from engine.py, both the Streamlit process and spawned workers
# can resolve the function reference correctly.
# =============================================================================

from engine import (
    generate_matrices,
    sequential_multiply,
    parallel_multiply,
    compute_metrics,
    MAX_CORES,
)
from typing import Tuple, List, Dict
import numpy as np
import streamlit as st
import plotly.graph_objects as go


# =============================================================================
# Computation functions (no caching — fresh run every time)
# Matrices are generated ONCE and passed in to avoid redundant generation.
# =============================================================================
def run_single_computation(
    A: np.ndarray, B: np.ndarray, p: int, redundancy_pct: float
) -> Tuple[float, int, float, int]:
    """Run sequential + parallel multiplication. Returns (T1, W1, Tp, Wp)."""
    _, T1, W1 = sequential_multiply(A, B)
    _, Tp, Wp = parallel_multiply(A, B, p, redundancy_pct)
    return T1, W1, Tp, Wp


def run_scaling_sweep(
    A: np.ndarray, B: np.ndarray, max_p: int, redundancy_pct: float
) -> List[Dict]:
    """
    Run parallel multiplication for every p in [1, max_p] and
    compute all Parhami metrics for each.
    """
    _, T1, W1 = sequential_multiply(A, B)

    results = []
    for proc_count in range(1, max_p + 1):
        _, Tp, Wp = parallel_multiply(A, B, proc_count, redundancy_pct)
        metrics = compute_metrics(T1, Tp, W1, Wp, proc_count)
        metrics["p"] = proc_count
        metrics["T1"] = round(T1, 6)
        metrics["Tp"] = round(Tp, 6)
        metrics["W1"] = W1
        metrics["Wp"] = Wp
        results.append(metrics)

    return results


# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="Parallel Matrix Multiplication Engine",
    page_icon="🧮",
    layout="wide",
)

st.title("Distributed Matrix Multiplication Engine")
st.caption(
    "Demonstrating parallel processing effectiveness using "
    "Behrooz Parhami's performance metrics — powered by Python "
    "multiprocessing."
)

# =============================================================================
# SIDEBAR CONTROLS
# =============================================================================
with st.sidebar:
    st.header("⚙️ Parameters")

    st.markdown(f"**Detected CPU Cores:** `{MAX_CORES}`")

    N = st.selectbox(
        "Matrix Size (N × N)",
        options=[100, 200, 300, 500, 750, 1000],
        index=3,
        help="Larger matrices show better parallel speedup but take longer."
    )

    max_allowed_p = min(MAX_CORES, N)
    p = st.slider(
        "Number of Processors (p)",
        min_value=1,
        max_value=max_allowed_p,
        value=min(4, max_allowed_p),
        help=f"Limited to min(CPU cores={MAX_CORES}, matrix rows={N})."
    )

    redundancy_pct = st.slider(
        "Redundancy Injection (%)",
        min_value=0.0,
        max_value=50.0,
        value=0.0,
        step=5.0,
        help=(
            "Artificially adds overlapping boundary rows to each chunk. "
            "This inflates W(p) relative to W(1), increasing R(p) > 1 "
            "and degrading Quality Q(p)."
        ),
    )

    st.divider()

    run_single = st.button(
        "▶ Run Single Computation",
        use_container_width=True,
        help="Run one sequential + one parallel multiplication with current settings."
    )
    run_sweep = st.button(
        "📊 Run Full Sweep (all p values)",
        use_container_width=True,
        help=f"Run for every p from 1 to {max_allowed_p} to generate scaling charts."
    )

    st.divider()
    st.markdown("### Metrics Reference (Parhami)")
    st.markdown(
        "**S(p) = T(1) / T(p)** — *Speedup*\n"
        "How many times faster the parallel execution is compared to "
        "the sequential baseline. Ideal (linear) speedup equals p.\n\n"
        "**E(p) = S(p) / p** — *Efficiency*\n"
        "The fraction of ideal speedup actually achieved per processor. "
        "A value of 1.0 means every processor contributes perfectly; "
        "values below 1.0 indicate overhead or idle time.\n\n"
        "**R(p) = W(p) / W(1)** — *Redundancy*\n"
        "Ratio of total work done by all processors to the work done "
        "sequentially. R = 1.0 means no wasted computation; R > 1 means "
        "some processors repeat work that others already did.\n\n"
        "**U(p) = E(p) × R(p)** — *Utilization*\n"
        "The fraction of total processor time spent doing actual "
        "computation (both useful and redundant). Low utilization means "
        "processors sit idle due to communication or synchronization.\n\n"
        "**Q(p) = S(p)³ / (p² × R(p))** — *Quality*\n"
        "A composite figure of merit that rewards high speedup and "
        "penalizes using too many processors or doing redundant work. "
        "Higher Q means better overall parallel efficiency."
    )

# =============================================================================
# MATRIX PREVIEW
# =============================================================================
A, B = generate_matrices(N)

with st.expander(f"🔢 Preview Generated Matrices (N = {N})", expanded=False):
    st.markdown(
        f"Both matrices are **{N} × {N}** with randomly generated values in "
        f"**[0, 1)**. A fixed random seed (`seed=42`) ensures the same size "
        f"always produces the same matrices for reproducible results."
    )

    PREVIEW = min(6, N)

    st.markdown(f"**Matrix A** &nbsp; ({N}×{N}) — top-left {PREVIEW}×{PREVIEW} preview:")
    with np.printoptions(precision=4, suppress=True, linewidth=120):
        st.code(str(A[:PREVIEW, :PREVIEW]), language=None)

    st.markdown(f"**Matrix B** &nbsp; ({N}×{N}) — top-left {PREVIEW}×{PREVIEW} preview:")
    with np.printoptions(precision=4, suppress=True, linewidth=120):
        st.code(str(B[:PREVIEW, :PREVIEW]), language=None)

    if N > PREVIEW:
        st.caption(
            f"Showing the first {PREVIEW} rows and {PREVIEW} columns of each "
            f"{N}×{N} matrix. Full matrices contain **{N*N:,}** elements each."
        )

# =============================================================================
# COMPUTATION TRIGGERS — store results in session_state so they persist
# =============================================================================
if run_single:
    with st.spinner("Running sequential + parallel computation..."):
        T1, W1, Tp, Wp = run_single_computation(A, B, p, redundancy_pct)
    st.session_state["single_result"] = {
        "T1": T1, "W1": W1, "Tp": Tp, "Wp": Wp,
        "metrics": compute_metrics(T1, Tp, W1, Wp, p),
        "N": N, "p": p, "redundancy_pct": redundancy_pct,
    }
    # Clear sweep results so both don't show at once
    st.session_state.pop("sweep_result", None)

if run_sweep:
    with st.spinner(
        f"Running sweep for p = 1 to {max_allowed_p} with N={N}... "
        "This may take a moment for large matrices."
    ):
        sweep_data = run_scaling_sweep(A, B, max_allowed_p, redundancy_pct)
    # For the quality comparison chart, also run without redundancy
    sweep_no_red = None
    if redundancy_pct > 0:
        with st.spinner("Running baseline sweep (0% redundancy) for comparison..."):
            sweep_no_red = run_scaling_sweep(A, B, max_allowed_p, 0.0)
    st.session_state["sweep_result"] = {
        "sweep_data": sweep_data,
        "sweep_no_red": sweep_no_red,
        "N": N, "max_p": max_allowed_p,
        "redundancy_pct": redundancy_pct, "selected_p": p,
    }
    # Clear single results so both don't show at once
    st.session_state.pop("single_result", None)

# =============================================================================
# SINGLE COMPUTATION DISPLAY
# =============================================================================
if "single_result" in st.session_state:
    sr = st.session_state["single_result"]
    T1, W1 = sr["T1"], sr["W1"]
    Tp, Wp = sr["Tp"], sr["Wp"]
    metrics = sr["metrics"]
    sp = sr["p"]

    # ----- KPI Cards -----
    st.subheader("Performance Metrics")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Speedup  S(p)", f"{metrics['S']:.4f}",
                 delta=f"{'%.1f' % (metrics['S']/sp*100)}% of ideal",
                 delta_color="normal")
    col2.metric("Efficiency  E(p)", f"{metrics['E']:.4f}",
                 delta=f"{'%.1f' % (metrics['E']*100)}%",
                 delta_color="normal")
    col3.metric("Redundancy  R(p)", f"{metrics['R']:.4f}",
                 delta="No redundancy" if metrics['R'] == 1.0 else f"+{(metrics['R']-1)*100:.1f}% extra work",
                 delta_color="off" if metrics['R'] == 1.0 else "inverse")
    col4.metric("Utilization  U(p)", f"{metrics['U']:.4f}",
                 delta=f"{'%.1f' % (metrics['U']*100)}%",
                 delta_color="normal")
    col5.metric("Quality  Q(p)", f"{metrics['Q']:.4f}")

    # ----- Metric Interpretation -----
    st.divider()
    st.markdown("#### What Do These Numbers Mean?")
    interp_cols = st.columns(5)
    interp_cols[0].markdown(
        f"**Speedup = {metrics['S']:.2f}x**\n\n"
        f"The parallel version is **{metrics['S']:.2f} times** "
        f"{'faster' if metrics['S'] > 1 else 'slower'} than sequential. "
        f"With p={sp} processors, ideal (linear) speedup would be **{sp}.0x**. "
        f"You achieved **{metrics['S']/sp*100:.1f}%** of that ideal."
    )
    interp_cols[1].markdown(
        f"**Efficiency = {metrics['E']*100:.1f}%**\n\n"
        f"Each processor contributes **{metrics['E']*100:.1f}%** of its "
        f"theoretical maximum. A value of 100% means zero overhead; "
        f"lower values indicate time lost to communication, "
        f"synchronization, or load imbalance between workers."
    )
    interp_cols[2].markdown(
        f"**Redundancy = {metrics['R']:.2f}**\n\n"
        + (
            "R = 1.0 means **no redundant computation** — every FLOP "
            "performed by the parallel workers was necessary. "
            "Increase the Redundancy slider to see R > 1."
            if metrics['R'] == 1.0 else
            f"The parallel system performed **{(metrics['R']-1)*100:.1f}% "
            f"more total work** than the sequential baseline. This extra "
            f"work (overlapping boundary rows) was computed but discarded."
        )
    )
    interp_cols[3].markdown(
        f"**Utilization = {metrics['U']*100:.1f}%**\n\n"
        f"Of the total available processor-time (p × T(p)), "
        f"**{metrics['U']*100:.1f}%** was spent on actual computation "
        f"(useful + redundant). The remaining "
        f"**{(1-metrics['U'])*100:.1f}%** was idle time or overhead "
        f"(data transfer, synchronization)."
    )
    interp_cols[4].markdown(
        f"**Quality = {metrics['Q']:.4f}**\n\n"
        f"Q combines speedup, processor count, and redundancy into one "
        f"score: Q = S\u00b3 / (p\u00b2 \u00d7 R). Higher is better. "
        f"Quality drops when you add more processors without proportional "
        f"speedup gains, or when redundant work inflates R(p)."
    )

    # ----- Raw Timings -----
    st.divider()
    st.markdown("#### Raw Measurements")
    tc1, tc2, tc3, tc4 = st.columns(4)
    tc1.metric("T(1) Sequential", f"{T1:.6f} s",
                help="Wall-clock time for single-threaded np.dot (BLAS forced to 1 thread)")
    tc2.metric(f"T({sp}) Parallel", f"{Tp:.6f} s",
                help=f"Wall-clock time for multiprocessing.Pool with {sp} workers (excludes pool creation)")
    tc3.metric("W(1) Seq. FLOPs", f"{W1:,}",
                help="Total floating-point operations: 2N\u00b3 - N\u00b2 (N mults + N-1 adds per element)")
    tc4.metric(f"W({sp}) Par. FLOPs", f"{Wp:,}",
                help="Sum of FLOPs across all workers, including redundant boundary rows")

# =============================================================================
# FULL SWEEP DISPLAY
# =============================================================================
elif "sweep_result" in st.session_state:
    sw = st.session_state["sweep_result"]
    sweep_data = sw["sweep_data"]
    sweep_no_red = sw["sweep_no_red"]
    sN = sw["N"]
    s_max_p = sw["max_p"]
    s_redundancy = sw["redundancy_pct"]
    sp = sw["selected_p"]

    # Extract data series
    p_vals = [d["p"] for d in sweep_data]
    s_vals = [d["S"] for d in sweep_data]
    e_vals = [d["E"] for d in sweep_data]
    r_vals = [d["R"] for d in sweep_data]
    u_vals = [d["U"] for d in sweep_data]
    q_vals = [d["Q"] for d in sweep_data]

    # KPI for the user-selected p value
    selected = sweep_data[min(sp, len(sweep_data)) - 1]
    st.subheader(f"Metrics at p = {sp} (selected in sidebar)")
    kc1, kc2, kc3, kc4, kc5 = st.columns(5)
    kc1.metric("Speedup  S(p)", f"{selected['S']:.4f}",
                delta=f"{'%.1f' % (selected['S']/sp*100)}% of ideal",
                delta_color="normal")
    kc2.metric("Efficiency  E(p)", f"{selected['E']:.4f}",
                delta=f"{'%.1f' % (selected['E']*100)}%",
                delta_color="normal")
    kc3.metric("Redundancy  R(p)", f"{selected['R']:.4f}",
                delta="No redundancy" if selected['R'] == 1.0 else f"+{(selected['R']-1)*100:.1f}% extra work",
                delta_color="off" if selected['R'] == 1.0 else "inverse")
    kc4.metric("Utilization  U(p)", f"{selected['U']:.4f}",
                delta=f"{'%.1f' % (selected['U']*100)}%",
                delta_color="normal")
    kc5.metric("Quality  Q(p)", f"{selected['Q']:.4f}")

    st.divider()

    # =================================================================
    # CHART A: Speedup vs. Processors
    # =================================================================
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Speedup vs. Processors")
        st.caption(
            "**S(p) = T(1) / T(p)** — The blue line shows how much faster "
            "the parallel computation is for each processor count. The dashed "
            "orange line represents **ideal (linear) speedup** where doubling "
            "processors doubles speed. The gap between them reveals overhead "
            "from inter-process communication, data serialization, and "
            "load imbalance."
        )
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=p_vals, y=s_vals,
            mode="lines+markers",
            name="Actual S(p)",
            line=dict(color="#1f77b4", width=3),
            marker=dict(size=8),
        ))
        fig1.add_trace(go.Scatter(
            x=p_vals, y=p_vals,
            mode="lines",
            name="Ideal S(p) = p",
            line=dict(color="#ff7f0e", width=2, dash="dash"),
        ))
        fig1.update_layout(
            xaxis_title="Number of Processors (p)",
            yaxis_title="Speedup S(p)",
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
            height=450,
            margin=dict(t=20),
        )
        st.plotly_chart(fig1, use_container_width=True)

    # =================================================================
    # CHART B: Efficiency & Utilization vs. Processors
    # =================================================================
    with chart_col2:
        st.subheader("Efficiency & Utilization vs. Processors")
        st.caption(
            "**E(p) = S(p) / p** measures how well each processor is used. "
            "**U(p) = E(p) \u00d7 R(p)** measures the fraction of total "
            "processor-time spent computing (useful + redundant work). "
            "Efficiency typically drops as p grows (Amdahl's Law), while "
            "Utilization stays higher when redundancy is injected because "
            "processors are kept busy with extra (redundant) computation."
        )
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=p_vals, y=u_vals,
            mode="lines+markers",
            name="Utilization U(p)",
            line=dict(color="#d62728", width=3, dash="dash"),
            marker=dict(size=10, symbol="square"),
        ))
        fig2.add_trace(go.Scatter(
            x=p_vals, y=e_vals,
            mode="lines+markers",
            name="Efficiency E(p)",
            line=dict(color="#2ca02c", width=3),
            marker=dict(size=8),
        ))
        fig2.add_hline(
            y=1.0, line_dash="dot", line_color="gray",
            annotation_text="Perfect Efficiency (1.0)",
            annotation_position="top right",
        )
        fig2.update_layout(
            xaxis_title="Number of Processors (p)",
            yaxis_title="Value",
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
            height=450,
            margin=dict(t=20),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # =================================================================
    # CHART C: Quality vs. Processors
    # =================================================================
    st.subheader("Quality of Parallelism vs. Processors")
    st.caption(
        "**Q(p) = S(p)\u00b3 / (p\u00b2 \u00d7 R(p))** — Quality is "
        "Parhami's composite metric that captures the overall \"bang for "
        "the buck\" of a parallel system. It **rewards** high speedup and "
        "**penalizes** using many processors inefficiently or doing "
        "redundant work. A high-quality parallel system achieves good "
        "speedup with few processors and no wasted computation."
    )

    if s_redundancy > 0 and sweep_no_red is not None:
        q_no_red = [d["Q"] for d in sweep_no_red]
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(
            x=p_vals, y=q_vals,
            name=f"Q(p) with R={s_redundancy:.0f}% redundancy",
            marker_color="#d62728", opacity=0.8,
        ))
        fig3.add_trace(go.Bar(
            x=p_vals, y=q_no_red,
            name="Q(p) with 0% redundancy",
            marker_color="#2ca02c", opacity=0.8,
        ))
        fig3.update_layout(
            barmode="group",
            xaxis_title="Number of Processors (p)",
            yaxis_title="Quality Q(p)",
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
            height=450, margin=dict(t=20),
        )
        st.plotly_chart(fig3, use_container_width=True)
        st.info(
            f"**Redundancy Impact Analysis:**\n\n"
            f"With **{s_redundancy:.0f}% redundancy injection**, each worker "
            f"processes overlapping boundary rows from adjacent chunks. These "
            f"extra rows are computed but **discarded** when assembling the final "
            f"result.\n\n"
            f"- **R(p) \u2248 {r_vals[-1]:.3f}** — the parallel system performed "
            f"**{(r_vals[-1]-1)*100:.1f}% more total FLOPs** than the sequential "
            f"baseline.\n"
            f"- Since **Q(p) = S\u00b3 / (p\u00b2 \u00d7 R)**, the inflated R in "
            f"the denominator directly **reduces Quality**.\n"
            f"- Compare the **red bars** (with redundancy) to **green bars** "
            f"(without) \u2014 the redundant work provides **zero speedup benefit** "
            f"but actively degrades the quality score.\n\n"
            f"This demonstrates a key insight from Parhami: **redundant "
            f"computation is pure waste** that hurts parallel efficiency, even "
            f"though it keeps processors busy (high Utilization)."
        )
    else:
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(
            x=p_vals, y=q_vals,
            name="Quality Q(p)",
            marker_color="#1f77b4", opacity=0.8,
        ))
        fig3.update_layout(
            xaxis_title="Number of Processors (p)",
            yaxis_title="Quality Q(p)",
            height=450, margin=dict(t=20),
        )
        st.plotly_chart(fig3, use_container_width=True)
        st.info(
            "**No redundancy injected** \u2014 R(p) = 1.0 for all processor counts.\n\n"
            "This means every FLOP computed by the parallel workers was "
            "**necessary and unique** \u2014 no overlapping or duplicated work. "
            "Quality Q(p) is at its best possible value for the observed speedup.\n\n"
            "**Try it:** Increase the **Redundancy Injection (%)** slider in the "
            "sidebar and re-run the sweep to see how R(p) > 1 actively degrades "
            "the Quality metric Q(p), even though Utilization U(p) may stay high."
        )

    # =================================================================
    # DETAILED RESULTS TABLE
    # =================================================================
    with st.expander("📋 Detailed Sweep Results Table"):
        header = "| p | S(p) | E(p) | R(p) | U(p) | Q(p) | T(1) s | T(p) s | W(1) | W(p) |"
        separator = "|---|------|------|------|------|------|--------|--------|------|------|"
        rows = [header, separator]
        for d in sweep_data:
            rows.append(
                f"| {d['p']} | {d['S']:.4f} | {d['E']:.4f} | {d['R']:.4f} "
                f"| {d['U']:.4f} | {d['Q']:.4f} | {d['T1']:.6f} "
                f"| {d['Tp']:.6f} | {d['W1']:,} | {d['Wp']:,} |"
            )
        st.markdown("\n".join(rows))

    # =================================================================
    # COMPREHENSIVE RESULTS ANALYSIS
    # =================================================================
    st.divider()
    st.subheader("📝 Detailed Analysis of Results")

    best_s_entry = max(sweep_data, key=lambda d: d["S"])
    best_e_entry = max(sweep_data, key=lambda d: d["E"])
    best_q_entry = max(sweep_data, key=lambda d: d["Q"])
    worst_e_entry = min(sweep_data, key=lambda d: d["E"])
    T1_val = sweep_data[0]["T1"]
    W1_val = sweep_data[0]["W1"]

    # ---- Section 1: Experiment Overview ----
    st.markdown("#### 1. Experiment Overview")
    st.markdown(
        f"This sweep multiplied two **{sN}×{sN}** matrices "
        f"(each containing **{sN*sN:,}** elements) using processor counts "
        f"ranging from **p = 1** to **p = {s_max_p}**"
        + (f" with **{s_redundancy:.0f}% redundancy injection**." if s_redundancy > 0
           else " with **no redundancy injection**.")
        + f"\n\n"
        f"- **Sequential baseline T(1)** = {T1_val:.6f} seconds "
        f"(single-threaded NumPy BLAS)\n"
        f"- **Sequential work W(1)** = {W1_val:,} FLOPs "
        f"(formula: 2N\u00b3 - N\u00b2 = 2\u00d7{sN}\u00b3 - {sN}\u00b2 = {W1_val:,})\n"
        f"- **Best parallel time T(p)** = {best_s_entry['Tp']:.6f} seconds "
        f"at p = {best_s_entry['p']}"
    )

    # ---- Section 2: Speedup Analysis ----
    st.markdown("#### 2. Speedup Analysis — S(p) = T(1) / T(p)")
    any_speedup = any(d["S"] > 1.0 for d in sweep_data)
    if any_speedup:
        st.markdown(
            f"The **peak speedup** was **S({best_s_entry['p']}) = "
            f"{best_s_entry['S']:.4f}x**, meaning the parallel version "
            f"with {best_s_entry['p']} processors ran **{best_s_entry['S']:.2f} "
            f"times faster** than the sequential baseline.\n\n"
            f"- **Ideal speedup** at p = {best_s_entry['p']} would be "
            f"**{best_s_entry['p']}.0x** (linear scaling). The actual speedup "
            f"achieved **{best_s_entry['S']/best_s_entry['p']*100:.1f}%** of "
            f"that ideal.\n"
            f"- The gap between actual and ideal speedup is caused by "
            f"**parallelization overhead**: process spawning, data serialization "
            f"(pickling matrices to send to workers), inter-process communication, "
            f"and result collection.\n"
            f"- As p increases beyond the peak, speedup may plateau or even "
            f"decrease because the overhead of managing more workers outweighs "
            f"the benefit of splitting the work further."
        )
    else:
        st.markdown(
            f"**Speedup remained below 1.0 for all processor counts**, meaning "
            f"the parallel version was **slower** than the sequential baseline "
            f"for this matrix size.\n\n"
            f"- The best result was S({best_s_entry['p']}) = "
            f"{best_s_entry['S']:.4f}x at p = {best_s_entry['p']}.\n"
            f"- This happens because the **parallelization overhead** "
            f"(spawning processes, pickling {sN}\u00d7{sN} matrices, IPC) exceeds "
            f"the computation time T(1) = {T1_val:.6f}s.\n"
            f"- **Solution**: Use a larger matrix size (N = 750 or 1000). "
            f"Larger matrices have more computation relative to overhead, "
            f"making parallel execution worthwhile."
        )

    # ---- Section 3: Efficiency Analysis ----
    st.markdown("#### 3. Efficiency Analysis — E(p) = S(p) / p")
    st.markdown(
        f"Efficiency measures **how well each processor is utilized** relative "
        f"to its theoretical maximum contribution.\n\n"
        f"- **Best efficiency**: E({best_e_entry['p']}) = "
        f"{best_e_entry['E']:.4f} ({best_e_entry['E']*100:.1f}%) at "
        f"p = {best_e_entry['p']}. "
        + ("This is at p = 1, which trivially has 100% efficiency since "
           "there is no parallelization overhead.\n"
           if best_e_entry['p'] == 1 else
           f"Each of the {best_e_entry['p']} processors contributed "
           f"{best_e_entry['E']*100:.1f}% of its ideal capacity.\n")
        + f"- **Lowest efficiency**: E({worst_e_entry['p']}) = "
        f"{worst_e_entry['E']:.4f} ({worst_e_entry['E']*100:.1f}%) at "
        f"p = {worst_e_entry['p']}.\n"
        f"- **Why efficiency drops with more processors**: Each additional "
        f"processor adds overhead (process creation, data transfer, "
        f"synchronization) but processes a smaller chunk of work. This is "
        f"consistent with **Amdahl's Law**, which states that the sequential "
        f"fraction of a program limits the maximum achievable speedup."
    )

    # ---- Section 4: Redundancy Analysis ----
    st.markdown("#### 4. Redundancy Analysis — R(p) = W(p) / W(1)")
    if s_redundancy > 0:
        max_r = max(r_vals)
        st.markdown(
            f"With **{s_redundancy:.0f}% redundancy injection**, each worker "
            f"received overlapping boundary rows from neighboring chunks. These "
            f"extra rows were multiplied against Matrix B but their results were "
            f"**discarded** during reassembly.\n\n"
            f"- **Redundancy ranged from** R = {min(r_vals):.4f} to "
            f"R = {max_r:.4f} across all processor counts.\n"
            f"- At the maximum, the parallel system performed "
            f"**{(max_r - 1)*100:.1f}% more total FLOPs** than necessary.\n"
            f"- This extra work **did not improve speedup** — it only inflated "
            f"W(p), demonstrating that redundancy is pure overhead.\n"
            f"- **Real-world analogy**: In distributed physics simulations, "
            f"each processor needs a \"halo\" of neighboring cells to compute "
            f"boundary conditions. This overlap is necessary for correctness "
            f"but represents redundant computation."
        )
    else:
        st.markdown(
            f"With **0% redundancy**, R(p) = 1.0 for all processor counts. "
            f"Every FLOP performed by the parallel workers was **unique and "
            f"necessary** — no computation was duplicated across workers.\n\n"
            f"- W(p) = W(1) = {W1_val:,} FLOPs for all values of p.\n"
            f"- This is the ideal scenario: all processor time is spent on "
            f"useful work, not duplicated effort.\n"
            f"- **To observe redundancy effects**: Increase the Redundancy "
            f"Injection slider above 0% and re-run the sweep. You will see "
            f"R(p) rise above 1.0, which will degrade the Quality metric."
        )

    # ---- Section 5: Utilization Analysis ----
    st.markdown("#### 5. Utilization Analysis — U(p) = E(p) × R(p)")
    best_u = max(sweep_data, key=lambda d: d["U"])
    worst_u = min(sweep_data, key=lambda d: d["U"])
    st.markdown(
        f"Utilization measures **what fraction of total processor-time** is "
        f"spent doing computation (both useful and redundant), as opposed to "
        f"sitting idle or handling overhead.\n\n"
        f"- **Highest utilization**: U({best_u['p']}) = {best_u['U']:.4f} "
        f"({best_u['U']*100:.1f}%) at p = {best_u['p']}.\n"
        f"- **Lowest utilization**: U({worst_u['p']}) = {worst_u['U']:.4f} "
        f"({worst_u['U']*100:.1f}%) at p = {worst_u['p']}.\n"
    )
    if s_redundancy > 0:
        st.markdown(
            f"- **Key insight**: Notice that Utilization can be **higher than "
            f"Efficiency** when redundancy is injected. This is because U = E × R, "
            f"and R > 1 inflates U. **High utilization with high redundancy is "
            f"misleading** — processors are busy, but wasting effort on "
            f"duplicated work. Efficiency is the truer measure of useful work."
        )
    else:
        st.markdown(
            f"- With no redundancy (R = 1.0), **Utilization equals Efficiency** "
            f"for all p values. Both measure the same thing: how much of "
            f"the available processor-time is doing useful computation."
        )

    # ---- Section 6: Quality Analysis ----
    st.markdown("#### 6. Quality Analysis — Q(p) = S(p)\u00b3 / (p\u00b2 × R(p))")
    st.markdown(
        f"Quality is Parhami's **composite figure of merit** that balances "
        f"speedup gained against resources consumed (processors and redundant work).\n\n"
        f"- **Best quality**: Q({best_q_entry['p']}) = {best_q_entry['Q']:.4f} "
        f"at p = {best_q_entry['p']}. This processor count offers the best "
        f"\"bang for the buck\" — the most speedup relative to the cost of "
        f"processors and redundancy.\n"
        f"- **Why quality drops at high p**: The p\u00b2 term in the denominator "
        f"grows quadratically, so adding processors is \"expensive\" in the "
        f"quality formula. Unless speedup (S\u00b3 in the numerator) grows fast "
        f"enough to compensate, quality declines.\n"
    )
    if s_redundancy > 0:
        st.markdown(
            f"- **Redundancy penalty**: The R term in the denominator further "
            f"reduces Q. With R \u2248 {r_vals[-1]:.3f}, quality is divided by an "
            f"additional factor of {r_vals[-1]:.3f} compared to the no-redundancy "
            f"case. This confirms that **redundant work actively hurts the "
            f"quality of parallelism**."
        )
    st.markdown(
        f"- **Practical interpretation**: If you had to choose one processor "
        f"count for this workload, **p = {best_q_entry['p']}** offers the "
        f"optimal trade-off between speed and resource usage."
    )

    # ---- Section 7: Key Takeaways ----
    st.markdown("#### 7. Key Takeaways")
    st.success(
        f"**Summary for {sN}\u00d7{sN} matrix multiplication"
        + (f" with {s_redundancy:.0f}% redundancy" if s_redundancy > 0 else "")
        + f":**\n\n"
        f"1. **Optimal processor count**: p = {best_q_entry['p']} "
        f"(best Quality Q = {best_q_entry['Q']:.4f})\n"
        f"2. **Peak speedup**: S = {best_s_entry['S']:.4f}x at "
        f"p = {best_s_entry['p']} "
        f"({'faster' if best_s_entry['S'] > 1 else 'slower'} than sequential)\n"
        f"3. **Efficiency trend**: Drops from "
        f"{sweep_data[0]['E']*100:.1f}% (p=1) to "
        f"{sweep_data[-1]['E']*100:.1f}% (p={s_max_p}) — "
        f"consistent with Amdahl's Law\n"
        f"4. **Redundancy**: R = {r_vals[-1]:.4f} — "
        + ("no wasted computation" if r_vals[-1] == 1.0
           else f"{(r_vals[-1]-1)*100:.1f}% extra work performed but discarded")
        + f"\n"
        f"5. **Adding more processors has diminishing returns** — "
        f"overhead grows while per-worker chunk size shrinks. "
        f"Larger matrices (higher N) benefit more from parallelism."
    )

# =============================================================================
# DEFAULT STATE — show instructions when nothing has been run yet
# =============================================================================
if "single_result" not in st.session_state and "sweep_result" not in st.session_state:
    st.info(
        "👈 Configure parameters in the sidebar and click one of the "
        "run buttons to start the computation."
    )

    with st.expander("📖 About Parhami's Parallel Performance Metrics", expanded=True):
        st.markdown("""
### The Five Metrics

| Metric | Formula | Ideal Value | What It Tells You |
|--------|---------|:-----------:|-------------------|
| **Speedup S(p)** | T(1) / T(p) | S = p | How many times faster the parallel version runs compared to sequential. If S(4) = 3.2, the 4-processor version is 3.2x faster. **Ideal (linear) speedup** means doubling processors doubles speed. |
| **Efficiency E(p)** | S(p) / p | E = 1.0 | The fraction of ideal speedup you actually achieved, **per processor**. E = 0.80 means each processor contributes 80% of its theoretical maximum. The rest is lost to overhead (communication, synchronization, load imbalance). |
| **Redundancy R(p)** | W(p) / W(1) | R = 1.0 | How much **extra work** the parallel version does compared to the sequential one. R = 1.0 means no wasted computation. R = 1.2 means 20% of the total parallel FLOPs were duplicated across workers. |
| **Utilization U(p)** | E(p) × R(p) | U = 1.0 | The fraction of total processor-time spent doing **any** computation (useful or redundant). Low U means processors idle; high U with high R means processors are busy but wasting effort on duplicated work. |
| **Quality Q(p)** | S(p)³ / (p² × R(p)) | High | Parhami's **composite figure of merit**. It rewards high speedup and penalizes excessive processor count and redundant work. A system with Q(p) > 1 is considered to have good parallel quality. |

### Key Relationships

- **S(p) = p × E(p)** — Speedup is efficiency scaled by processor count
- **U(p) = E(p) × R(p)** — Utilization combines efficiency with redundancy
- **Q(p) = S(p)³ / (p² × R(p))** — Quality penalizes the "cost" (p² × R) relative to the "benefit" (S³)
- When **R = 1** (no redundancy): Q simplifies to **S³ / p²**, and U equals E

### How This Engine Works

**Sequential Baseline:** Matrix A (N×N) is multiplied with Matrix B (N×N) using NumPy's `np.dot()`,
forced to a **single BLAS thread** via environment variables (`OMP_NUM_THREADS=1`, etc.).
This ensures T(1) reflects true single-processor performance.

**Parallel Execution:** Matrix A is split into **p row-wise chunks**. Each chunk is sent to a
separate worker process via Python's `multiprocessing.Pool`. Each worker independently computes
`chunk @ B` and returns its result. The main process assembles the final matrix with `np.vstack()`.

**Redundancy Injection:** When the slider is set above 0%, each chunk is **padded with overlapping
boundary rows** from adjacent chunks. For example, at 20% redundancy, a 100-row chunk gets ~20
extra rows from its neighbors. These extra rows **are computed but discarded**, artificially
inflating W(p) to demonstrate how R(p) > 1 degrades Quality Q(p) without helping Speedup.
        """)

    with st.expander("📐 Work Calculation (FLOPs)"):
        st.markdown("""
For an N×N matrix multiplication C = A × B:

- Each element C[i][j] requires **N multiplications** and **N-1 additions** = **(2N - 1) FLOPs**
- The result matrix has **N²** elements
- **Total work: W = N² × (2N - 1) = 2N³ - N²**

For example, with N = 500: W = 2 × 500³ - 500² = 249,750,000 FLOPs.

In the parallel version, W(p) is the **sum of FLOPs across all workers**, including
any redundant boundary rows. When redundancy = 0%, W(p) = W(1). When redundancy > 0%,
W(p) > W(1) because workers compute extra rows that get thrown away.
        """)
