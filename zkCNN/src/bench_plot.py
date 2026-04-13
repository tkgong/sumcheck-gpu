"""
FC sumcheck benchmark: Runtime and Speedup from 128x128 to 4096x4096.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.lines as mlines
import numpy as np

# ── Raw benchmark data ──────────────────────────────────────────────────────
sizes = [128, 256, 512, 1024, 2048, 4096]

# CPU timings (ms), seed=42
cpu = {
    "gemm":         [0.552,   2.204,   8.771,   35.135,  140.286,  567.045],
    "phase1_init":  [0.563,   2.279,  10.506,   54.987,  371.188, 2218.302],
    "phase1_rounds":[0.040,   0.082,   0.163,    0.330,    0.686,    1.394],
    "phase2_init":  [1.132,   4.703,  18.807,   83.597,  330.504, 1345.518],
    "phase2_rounds":[5.191,  20.922,  84.135,  344.043, 1407.358, 5667.661],
    "total":        [7.483,  30.200, 122.399,  518.128, 2250.100, 9800.061],
}

# GPU timings (ms), seed=42
gpu = {
    "gemm":         [0.11,  0.28,  0.55,  1.31,  2.68,  5.50],
    "phase1_init":  [0.10,  0.28,  0.56,  1.11,  2.48,  4.98],
    "phase1_rounds":[0.09,  0.10,  0.12,  0.14,  0.16,  0.18],
    "phase2_init":  [0.01,  0.01,  0.03,  0.11,  0.54,  2.39],
    "phase2_rounds":[0.22,  0.26,  0.34,  0.59,  1.58,  5.07],
}
gpu["total"] = [
    gpu["gemm"][i] + gpu["phase1_init"][i] + gpu["phase1_rounds"][i] +
    gpu["phase2_init"][i] + gpu["phase2_rounds"][i]
    for i in range(len(sizes))
]

phases = [
    ("gemm",          "GEMM (forward)",   "#e74c3c"),
    ("phase1_init",   "Phase1 init",      "#e67e22"),
    ("phase1_rounds", "Phase1 rounds",    "#f1c40f"),
    ("phase2_init",   "Phase2 init",      "#2ecc71"),
    ("phase2_rounds", "Phase2 rounds",    "#3498db"),
    ("total",         "End-to-end total", "#2c3e50"),
]

x  = np.array(sizes)
lx = np.log2(x).astype(int)          # 7..12

# ── Helpers ─────────────────────────────────────────────────────────────────
def fmt_size(n):
    return f"{n}×{n}"

def speedup(phase):
    return [cpu[phase][i] / gpu[phase][i] for i in range(len(sizes))]

# ── Figure 1 – Runtime ──────────────────────────────────────────────────────
fig1, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=False)
fig1.suptitle("FC Sumcheck Runtime: CPU vs GPU  (BLS12-381 field)", fontsize=13, fontweight="bold", y=1.01)

markers = ["o", "s", "^", "D", "P", "*"]

for ax, (label, data_dict, title) in zip(axes, [
        ("CPU", cpu, "CPU Runtime (ms)"),
        ("GPU", gpu, "GPU Runtime (ms)"),
]):
    for (key, ph_label, color), mk in zip(phases, markers):
        ls = "--" if key == "total" else "-"
        lw = 2.2 if key == "total" else 1.6
        ax.plot(sizes, data_dict[key], marker=mk, color=color,
                linestyle=ls, linewidth=lw, markersize=6, label=ph_label)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.get_xaxis().set_major_formatter(
        mticker.FuncFormatter(lambda v, _: fmt_size(int(v))))
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    ax.set_xlabel("Matrix size (in × out)", fontsize=10)
    ax.set_ylabel("Time (ms, log scale)", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.grid(True, which="both", alpha=0.3, linestyle=":")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: (f"{v:.1f}" if v < 10 else f"{int(v):,}")))

# Shared legend below both panels
handles, labels = axes[0].get_legend_handles_labels()
fig1.legend(handles, labels, loc="lower center", ncol=3,
            fontsize=9, framealpha=0.9,
            bbox_to_anchor=(0.5, -0.10))

fig1.tight_layout()
fig1.savefig("fc_runtime.png", dpi=150, bbox_inches="tight")
print("Saved fc_runtime.png")

# ── Figure 2 – Speedup ──────────────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(8, 5.5))
fig2.suptitle("GPU Speedup over CPU  (per phase & end-to-end)", fontsize=13, fontweight="bold")

for (key, ph_label, color), mk in zip(phases, markers):
    sp = speedup(key)
    ls = "--" if key == "total" else "-"
    lw = 2.8 if key == "total" else 1.8
    ax2.plot(sizes, sp, marker=mk, color=color,
             linestyle=ls, linewidth=lw, markersize=7, label=ph_label)
    # Annotate the 4096 value
    ax2.annotate(f"{sp[-1]:.0f}×",
                 xy=(4096, sp[-1]),
                 xytext=(8, 0), textcoords="offset points",
                 va="center", fontsize=7.5, color=color, fontweight="bold")

ax2.axhline(1, color="gray", linewidth=0.8, linestyle=":")
ax2.set_xscale("log", base=2)
ax2.set_yscale("log")
ax2.set_xticks(sizes)
ax2.get_xaxis().set_major_formatter(
    mticker.FuncFormatter(lambda v, _: fmt_size(int(v))))
ax2.tick_params(axis="x", labelrotation=30, labelsize=8)
ax2.set_xlabel("Matrix size (in × out)", fontsize=10)
ax2.set_ylabel("Speedup  (CPU time / GPU time, log scale)", fontsize=10)
ax2.grid(True, which="both", alpha=0.3, linestyle=":")

# Y-axis: nice multiples
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda v, _: f"{int(v)}×" if v >= 1 else f"{v:.1f}×"))

ax2.legend(fontsize=9, loc="upper left", framealpha=0.9)
fig2.tight_layout()
fig2.savefig("fc_speedup.png", dpi=150, bbox_inches="tight")
print("Saved fc_speedup.png")

# ── Figure 3 – Stacked area: where does the CPU time go? ───────────────────
fig3, axes3 = plt.subplots(1, 2, figsize=(13, 5))
fig3.suptitle("FC Sumcheck: Time Breakdown by Phase", fontsize=13, fontweight="bold", y=1.01)

stack_phases = [
    ("gemm",          "GEMM",          "#e74c3c"),
    ("phase1_init",   "Phase1 init",   "#e67e22"),
    ("phase1_rounds", "Phase1 rounds", "#f1c40f"),
    ("phase2_init",   "Phase2 init",   "#2ecc71"),
    ("phase2_rounds", "Phase2 rounds", "#3498db"),
]

x_pos = np.arange(len(sizes))
bar_w = 0.55

for ax, (label, data_dict) in zip(axes3, [("CPU", cpu), ("GPU", gpu)]):
    bottom = np.zeros(len(sizes))
    for key, ph_label, color in stack_phases:
        vals = np.array(data_dict[key])
        ax.bar(x_pos, vals, bar_w, bottom=bottom, label=ph_label, color=color)
        bottom += vals

    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([fmt_size(s) for s in sizes], rotation=30, fontsize=8)
    ax.set_xlabel("Matrix size", fontsize=10)
    ax.set_ylabel("Time (ms, log scale)", fontsize=10)
    ax.set_title(f"{label} Runtime Breakdown", fontsize=11)
    ax.grid(True, axis="y", which="both", alpha=0.3, linestyle=":")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: (f"{v:.2f}" if v < 1 else
                      (f"{v:.1f}" if v < 10 else f"{int(v):,}"))))

handles3, labels3 = axes3[0].get_legend_handles_labels()
fig3.legend(handles3, labels3, loc="lower center", ncol=5,
            fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, -0.10))

fig3.tight_layout()
fig3.savefig("fc_breakdown.png", dpi=150, bbox_inches="tight")
print("Saved fc_breakdown.png")

# ── Shared legend handles ────────────────────────────────────────────────────
phase_handles = [
    mlines.Line2D([], [], color=c, linewidth=1.8, marker=mk,
                  markersize=6, label=lbl)
    for (key, lbl, c), mk in zip(phases, markers)
]
style_handles = [
    mlines.Line2D([], [], color="dimgray", linewidth=2, linestyle="-",  label="CPU"),
    mlines.Line2D([], [], color="dimgray", linewidth=2, linestyle=":",
                  marker="o", markersize=5, markerfacecolor="white",
                  markeredgecolor="dimgray", label="GPU"),
]

# ── Figure 4 – Runtime (CPU solid + GPU dotted) ──────────────────────────────
fig4, ax_rt = plt.subplots(figsize=(8, 5.5))
fig4.suptitle("FC Sumcheck (BLS12-381) — Runtime vs Matrix Size",
              fontsize=13, fontweight="bold")

for (key, ph_label, color), mk in zip(phases, markers):
    lw_base = 2.4 if key == "total" else 1.6
    ls_cpu  = "--" if key == "total" else "-"
    ax_rt.plot(sizes, cpu[key], color=color, linestyle=ls_cpu,
               linewidth=lw_base, marker=mk, markersize=6)
    ax_rt.plot(sizes, gpu[key], color=color, linestyle=":",
               linewidth=lw_base * 0.85, marker=mk, markersize=5,
               markerfacecolor="white", markeredgecolor=color,
               markeredgewidth=1.4)

ax_rt.set_xscale("log", base=2)
ax_rt.set_xticks(sizes)
ax_rt.get_xaxis().set_major_formatter(
    mticker.FuncFormatter(lambda v, _: fmt_size(int(v))))
ax_rt.tick_params(axis="x", labelrotation=35, labelsize=9)
ax_rt.set_xlabel("Matrix size  (in × out)", fontsize=11)
ax_rt.set_ylabel("Runtime  (ms)", fontsize=11)
ax_rt.grid(True, which="major", alpha=0.3, linestyle=":")
ax_rt.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:.2f}"))

fig4.legend(handles=phase_handles + style_handles,
            loc="lower center", ncol=4,
            fontsize=9, framealpha=0.9,
            bbox_to_anchor=(0.5, -0.02))
fig4.tight_layout(rect=[0, 0.18, 1, 1])
fig4.savefig("fc_runtime_combined.png", dpi=150, bbox_inches="tight")
print("Saved fc_runtime_combined.png")

# ── Figure 5 – Speedup ───────────────────────────────────────────────────────
fig5, ax_sp = plt.subplots(figsize=(8, 5.5))
fig5.suptitle("FC Sumcheck (BLS12-381) — GPU Speedup over CPU",
              fontsize=13, fontweight="bold")

for (key, ph_label, color), mk in zip(phases, markers):
    sp = [cpu[key][i] / gpu[key][i] for i in range(len(sizes))]
    lw = 2.6 if key == "total" else 1.8
    ls = "--" if key == "total" else "-"
    ax_sp.plot(sizes, sp, color=color, linestyle=ls,
               linewidth=lw, marker=mk, markersize=6)
    ax_sp.annotate(
        f"{sp[-1]:.0f}×",
        xy=(4096, sp[-1]),
        xytext=(6, 0), textcoords="offset points",
        va="center", fontsize=8, color=color, fontweight="bold")

ax_sp.axhline(1, color="gray", linewidth=0.9, linestyle=":", zorder=0)
ax_sp.set_xscale("log", base=2)
ax_sp.set_yscale("log")
ax_sp.set_xticks(sizes)
ax_sp.get_xaxis().set_major_formatter(
    mticker.FuncFormatter(lambda v, _: fmt_size(int(v))))
ax_sp.tick_params(axis="x", labelrotation=35, labelsize=9)
ax_sp.set_xlabel("Matrix size  (in × out)", fontsize=11)
ax_sp.set_ylabel("Speedup  (CPU / GPU)", fontsize=11)
ax_sp.grid(True, which="both", alpha=0.3, linestyle=":")
ax_sp.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda v, _: f"{int(v)}×" if v >= 1 else f"{v:.1f}×"))

fig5.legend(handles=phase_handles,
            loc="lower center", ncol=3,
            fontsize=9, framealpha=0.9,
            bbox_to_anchor=(0.5, -0.02))
fig5.tight_layout(rect=[0, 0.14, 1, 1])
fig5.savefig("fc_speedup_combined.png", dpi=150, bbox_inches="tight")
print("Saved fc_speedup_combined.png")

# ── Console summary table ────────────────────────────────────────────────────
print("\n=== Speedup summary ===")
header = f"{'Size':>10}  {'GEMM':>7}  {'P1-init':>8}  {'P1-rnd':>7}  {'P2-init':>8}  {'P2-rnd':>7}  {'Total':>7}"
print(header)
print("-" * len(header))
for i, sz in enumerate(sizes):
    row = f"{fmt_size(sz):>10}"
    for key, _, _ in phases:
        sp = cpu[key][i] / gpu[key][i]
        row += f"  {sp:>7.1f}x"
    print(row)
