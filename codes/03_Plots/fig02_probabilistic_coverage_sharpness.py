from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
XLSX = HERE.parent / "02_Excel" / "fig02_probabilistic_coverage_sharpness.xlsx"
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ==============================================================================
# 1. MATPLOTLIB CONFIGURATION (IDENTICAL to Graph 1 final)
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 40,
    "axes.titlesize": 44,
    "axes.titleweight": "bold",
    "axes.labelsize": 42,
    "xtick.labelsize": 35,
    "ytick.labelsize": 38,
    "legend.fontsize": 38,
    "axes.linewidth": 2.0,
    "xtick.major.width": 2.4,
    "ytick.major.width": 2.4,
    "xtick.major.size": 10,
    "ytick.major.size": 10,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "svg.fonttype": "path",
})

# ==============================================================================


from openpyxl import load_workbook
book = load_workbook(XLSX, data_only=True, read_only=True)

def columns(name):
    rows = book[name].values
    return {key: np.array(values) for key, values in zip(next(rows), zip(*rows), strict=True)}

colors = ["#5DADE2", "#7F8C8D", "#F5B041", "#58D68D", "#1F4E79"]
markers = ["s", "^", "D", "v", "o"]
linestyles = ["--", "-.", ":", "--", "-"]
data = columns("Models")
methods = data["methods"]
data = columns("Coverage")
nominal_levels = data["nominal_levels"]
cov_mean = {m: data[m+" mean"] for m in methods}
cov_std = {m: data[m+" std"] for m in methods}
data = columns("NLL")
vis_groups = data["vis_groups"]
nll_mean = {m: data[m+" mean"] for m in methods}
nll_std = {m: data[m+" std"] for m in methods}
data = columns("overall_nll")
overall_nll = dict(zip(data["method"], zip(data["mean"], data["std"])))
data = columns("sharpness_90")
sharpness_90 = dict(zip(data["method"], zip(data["mean"], data["std"])))
book.close()
# 3. PLOTTING ROUTINE (large figure to fit big fonts + bottom legend)
# ==============================================================================
fig, (ax1, ax2, ax3) = plt.subplots(
    1, 3,
    figsize=(35.0, 11.0),        # scaled to accommodate doubled fonts across 3 panels
    gridspec_kw={"width_ratios": [1.0, 1.28, 1.02]}
)

# --- Panel (a): Empirical Uncertainty Coverage ---
ideal_x = np.linspace(45, 95, 100)
ax1.plot(ideal_x, ideal_x, color="black", linestyle=":", linewidth=2.4,
         label="Ideal Calibration ($y=x$)", zorder=2)
ax1.fill_between(ideal_x, ideal_x - 3, ideal_x + 3, color="#D5D8DC", alpha=0.35,
                 label=r"$\pm 3\%$ Tolerance Band", zorder=1)

for idx, m in enumerate(methods):
    is_ours = "F-VAPL" in m
    ax1.errorbar(
        nominal_levels, cov_mean[m], yerr=cov_std[m],
        color=colors[idx], marker=markers[idx], linestyle=linestyles[idx],
        linewidth=4.2 if is_ours else 2.8,
        markersize=16.0 if is_ours else 13.5,
        capsize=6.5, elinewidth=2.2,
        zorder=4 if is_ours else 3,
        label=m,
    )

ax1.set_xticks(nominal_levels)
ax1.set_xticklabels(["50%", "80%", "90%"])
ax1.set_xlim(45, 95)
ax1.set_ylim(33, 96)
ax1.yaxis.set_major_locator(MultipleLocator(10))
ax1.set_xlabel("Nominal Confidence Level")
ax1.set_ylabel("Empirical Coverage (%)")
ax1.set_title("(a) Uncertainty Calibration", pad=22)
ax1.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)
for s in ax1.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax1.tick_params(axis="x", length=0, pad=16)
ax1.tick_params(axis="y", length=10, width=2.4, pad=10)

# --- Panel (b): Visibility-Stratified NLL ---
x = np.arange(len(vis_groups))
n_methods = len(methods)
bar_w = 0.80 / n_methods
offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * bar_w

for idx, m in enumerate(methods):
    is_ours = "F-VAPL" in m
    means = np.array(nll_mean[m])
    stds  = np.array(nll_std[m])
    ax2.bar(
        x + offsets[idx], means,
        width=bar_w * 0.92, yerr=stds, capsize=5.5,
        color=colors[idx],
        edgecolor="black" if is_ours else "#2C3E50",
        linewidth=1.8 if is_ours else 1.2,
        alpha=0.95 if is_ours else 0.86,
        error_kw=dict(ecolor="#222222", lw=1.7, capthick=1.7),
        zorder=3,
    )
    if is_ours:
        for g in range(len(vis_groups)):
            ax2.text(
                x[g] + offsets[idx],
                means[g] - stds[g] - 0.22,
                f"{means[g]:.2f}",
                ha="center", va="top",
                fontsize=29, fontweight="bold",
                color="#1F4E79", zorder=5,
            )

ax2.axhline(0.0, color="#333333", linewidth=1.6, zorder=2)
ax2.set_xticks(x)
ax2.set_xticklabels(vis_groups)
ax2.set_ylim(-7.8, 1.3)
ax2.yaxis.set_major_locator(MultipleLocator(1.5))
ax2.set_ylabel(r"Gaussian Mixture NLL")
ax2.set_title("(b) Probabilistic NLL Across Visibility", pad=22)
ax2.yaxis.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)
for s in ax2.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax2.tick_params(axis="x", length=0, pad=16)
ax2.tick_params(axis="y", length=10, width=2.4, pad=10)

# --- Panel (c): Sharpness vs. Overall NLL Trade-Off ---
label_offsets = {
    "Gaussian YOLOv3":       (0.11, -0.0065),
    "A2 (Single Diag.)":     (0.11,  0.0040),
    "A3 (Single Full-Cov.)": (0.11,  0.0042),
    "A4 (6-Comp. Diag.)":    (0.11,  0.0040),
    "F-VAPL (6-Comp. Full)": (0.11, -0.0060),
}

for idx, m in enumerate(methods):
    is_ours = "F-VAPL" in m
    nx, nx_err = overall_nll[m]
    sy, sy_err = sharpness_90[m]
    cov90 = cov_mean[m][-1]

    ax3.errorbar(
        nx, sy, xerr=nx_err, yerr=sy_err,
        fmt=markers[idx], color=colors[idx],
        markeredgecolor="black" if is_ours else "#2C3E50",
        markeredgewidth=1.8 if is_ours else 1.2,
        markersize=22.0 if is_ours else 18.0,
        capsize=6.0, elinewidth=2.2,
        zorder=4 if is_ours else 3,
    )

    dx, dy = label_offsets[m]
    short_name = m.split(" (")[0] if not is_ours else "F-VAPL"
    ax3.text(
        nx + dx, sy + dy,
        f"{short_name}\n(Cov90: {cov90:.1f}%)",
        fontsize=28,
        fontweight="bold" if is_ours else "normal",
        color="#1F4E79" if is_ours else "#222222",
        ha="left", va="center",
        linespacing=0.98, zorder=5,
    )

ax3.annotate(
    "Better NLL & Sharper",
    xy=(-5.95, 0.062), xytext=(-4.75, 0.062),
    arrowprops=dict(arrowstyle="->", color="#1F4E79", lw=2.4),
    fontsize=29, fontweight="bold", color="#1F4E79", va="center",
)

ax3.set_xlim(-6.2, -2.1)
ax3.set_ylim(0.058, 0.105)
ax3.xaxis.set_major_locator(MultipleLocator(1.0))
ax3.yaxis.set_major_locator(MultipleLocator(0.01))
ax3.set_xlabel(r"Overall NLL ($\downarrow$ better)")
ax3.set_ylabel(r"Mean 90% Interval")
ax3.set_title("(c) NLL vs. Sharpness & Coverage", pad=22)
ax3.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)
for s in ax3.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax3.tick_params(axis="x", length=0, pad=16)
ax3.tick_params(axis="y", length=10, width=2.4, pad=10)

# ==============================================================================
# LEGEND BELOW THE FIGURE — WITH VISIBLE FRAME BOX
# ==============================================================================
handles, labels = ax1.get_legend_handles_labels()
legend = fig.legend(
    handles, labels,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.09),
    ncol=4,
    frameon=True,
    fancybox=False,
    shadow=False,
    edgecolor="black",
    facecolor="white",
    framealpha=1.0,
    columnspacing=2.6,
    handletextpad=0.9,
    handlelength=2.6,
    borderaxespad=0.0,
    borderpad=1.0,
)
legend.get_frame().set_linewidth(2.0)

plt.tight_layout(rect=[0.0, 0.08, 1.0, 1.0])

# ==============================================================================
# 4. SAVE AS SVG
# ==============================================================================

OUT_SVG = HERE / "fig02_probabilistic_coverage_sharpness.svg"
fig.savefig(OUT_SVG, bbox_inches="tight", transparent=False)
fig.savefig(OUT_SVG.with_suffix(".png"), dpi=100, bbox_inches="tight", transparent=False)
plt.close(fig)
print("Saved", OUT_SVG)
