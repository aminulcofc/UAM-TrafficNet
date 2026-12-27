from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
XLSX = HERE.parent / "02_Excel" / "fig01_visibility_stratified_comparison.xlsx"
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ==============================================================================
# 1. MATPLOTLIB CONFIGURATION (font sizes doubled again)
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

colors  = ["#7F8C8D", "#5DADE2", "#F5B041", "#58D68D", "#1F4E79"]
hatches = ["", "//", "..", "\\\\", ""]
data = columns("Models")
methods = data["methods"]
data = columns("AP50")
states_6_labels = data["states_6_labels"]
ap50_6states_mean = {m: data[m+" mean"] for m in methods}
ap50_6states_std = {m: data[m+" std"] for m in methods}
data = columns("mAP")
grouped_4_labels = data["grouped_4_labels"]
map_grouped_mean = {m: data[m+" mean"] for m in methods}
map_grouped_std = {m: data[m+" std"] for m in methods}
book.close()
# 3. PLOTTING ROUTINE
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(30.0, 12.0),
    gridspec_kw={"width_ratios": [1.35, 1.0]}
)

def plot_grouped_bars(ax, x_labels, mean_dict, std_dict, ylabel, title, y_max,
                      annotate_gain=True):
    n_groups  = len(x_labels)
    n_methods = len(methods)
    x = np.arange(n_groups)
    total_width = 0.80
    bar_w    = total_width / n_methods
    offsets  = (np.arange(n_methods) - (n_methods - 1) / 2.0) * bar_w

    bars_by_method = {}
    for idx, m in enumerate(methods):
        means = np.array(mean_dict[m])
        stds  = np.array(std_dict[m])
        is_ours = (m == "F-VAPL (Ours)")
        bars = ax.bar(
            x + offsets[idx], means,
            width=bar_w * 0.94,
            yerr=stds, capsize=5.5,
            color=colors[idx],
            edgecolor="black" if is_ours else "#2C3E50",
            linewidth=1.8 if is_ours else 1.2,
            hatch=hatches[idx],
            alpha=0.95 if is_ours else 0.88,
            error_kw=dict(ecolor="#222222", lw=1.7, capthick=1.7),
            zorder=3, label=m,
        )
        bars_by_method[m] = (bars, means, stds, offsets[idx])

    # Annotate F-VAPL value and absolute gain over YOLO11s baseline
    _, base_means, _, _                = bars_by_method["YOLO11s (Baseline)"]
    _, ours_means, ours_stds, ours_off = bars_by_method["F-VAPL (Ours)"]
    for g in range(n_groups):
        val  = ours_means[g]
        err  = ours_stds[g]
        gain = val - base_means[g]
        label_txt = f"{val:.1f}"
        if annotate_gain:
            label_txt += f"\n(+{gain:.1f})"
        ax.text(
            x[g] + ours_off,
            val + err + y_max * 0.015,
            label_txt,
            ha="center", va="bottom",
            fontsize=29, fontweight="bold",
            color="#1F4E79", linespacing=0.95, zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=20)
    ax.set_ylim(0, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(10 if y_max >= 45 else 5))
    ax.yaxis.grid(True, linestyle="--", linewidth=1.3, alpha=0.45, zorder=0)

    # All four spines visible (panel border)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(2.0)

    ax.tick_params(axis="x", length=0, pad=16)
    ax.tick_params(axis="y", length=10, width=2.4, pad=10)

# Panel (a)
plot_grouped_bars(
    ax1, states_6_labels, ap50_6states_mean, ap50_6states_std,
    ylabel=r"$\mathrm{AP}_{50}$ (%)",
    title=r"(a) Performance Across Six Joint Visibility States",
    y_max=56, annotate_gain=True,
)

# Panel (b)
plot_grouped_bars(
    ax2, grouped_4_labels, map_grouped_mean, map_grouped_std,
    ylabel=r"$\mathrm{mAP}_{50\text{--}95}$ (%)",
    title=r"(b) Performance Across Grouped Visibility",
    y_max=36, annotate_gain=True,
)

# ==============================================================================
# LEGEND BELOW THE FIGURE — WITH VISIBLE FRAME BOX
# ==============================================================================
handles, labels = ax1.get_legend_handles_labels()
legend = fig.legend(
    handles, labels,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.04),
    ncol=3,
    frameon=True,               # <-- frame ON
    fancybox=False,             # <-- square corners (IEEE-style)
    shadow=False,
    edgecolor="black",          # <-- frame border colour
    facecolor="white",          # <-- frame fill colour
    framealpha=1.0,             # <-- opaque frame
    columnspacing=3.0,
    handletextpad=1.0,
    handlelength=2.6,
    borderaxespad=0.0,
    borderpad=1.0,              # <-- inner padding inside the box
)
legend.get_frame().set_linewidth(2.0)   # <-- border thickness

# Reserve space at the bottom for the legend
plt.tight_layout(rect=[0.0, 0.10, 1.0, 1.0])

# ==============================================================================
# 4. SAVE AS SVG
# ==============================================================================

OUT_SVG = HERE / "fig01_visibility_stratified_comparison.svg"
fig.savefig(OUT_SVG, bbox_inches="tight", transparent=False)
fig.savefig(OUT_SVG.with_suffix(".png"), dpi=100, bbox_inches="tight", transparent=False)
plt.close(fig)
print("Saved", OUT_SVG)
