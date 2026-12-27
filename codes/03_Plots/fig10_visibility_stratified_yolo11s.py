from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
XLSX = HERE.parent / "02_Excel" / "fig10_visibility_stratified_yolo11s.xlsx"
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ============================================================
# 1. GLOBAL PLOT SETTINGS (matches Graphs 1-9)
# ============================================================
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
    "savefig.dpi": 600,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "path",
})

BLUE = "#1f77b4"
ORANGE = "#ff7f0e"
GRID = "#d9d9d9"

# ============================================================


from openpyxl import load_workbook
book = load_workbook(XLSX, data_only=True, read_only=True)

def columns(name):
    rows = book[name].values
    return {key: np.array(values) for key, values in zip(next(rows), zip(*rows), strict=True)}

data = columns("Visibility")
visibility_categories = data["visibility_categories"]
vehicle_counts = data["vehicle_counts"]
data = columns("Occlusion")
occlusion_categories = data["occlusion_categories"]
occlusion_ap = data["occlusion_ap"]
occlusion_recall = data["occlusion_recall"]
data = columns("Truncation")
truncation_categories = data["truncation_categories"]
truncation_ap = data["truncation_ap"]
truncation_recall = data["truncation_recall"]
total_vehicles = vehicle_counts.sum()
visibility_percentages = vehicle_counts / total_vehicles * 100
book.close()
# 3. CREATE FIGURE AND THREE PANELS (enlarged for doubled fonts)
# ============================================================
fig, (ax1, ax2, ax3) = plt.subplots(
    1, 3,
    figsize=(44.0, 15.0),
    gridspec_kw={"width_ratios": [1.55, 1, 1]}
)


# ============================================================
# 4. PANEL (a): JOINT VISIBILITY-STATE DISTRIBUTION
# ============================================================
y_pos = np.arange(len(visibility_categories))

bars = ax1.barh(
    y_pos, visibility_percentages,
    height=0.62, color=BLUE, edgecolor="none", zorder=3
)

ax1.set_yticks(y_pos)
ax1.set_yticklabels(visibility_categories)
ax1.invert_yaxis()

for i, (bar, count, percentage) in enumerate(
    zip(bars, vehicle_counts, visibility_percentages)
):
    ax1.text(
        percentage + 0.55,
        bar.get_y() + bar.get_height() / 2,
        f"{count:,} ({percentage:.2f}%)",
        va="center", ha="left", fontsize=30
    )

ax1.set_xlim(0, 57)
ax1.set_xticks(np.arange(0, 51, 10))
ax1.set_xlabel("Share of annotated vehicles (%)", labelpad=16)
ax1.set_title("(a) Joint visibility-state distribution", pad=22)
ax1.grid(axis="x", linestyle="--", linewidth=1.3, color=GRID, zorder=0)
ax1.set_axisbelow(True)



# ============================================================
# 5. PANEL (b): PERFORMANCE BY OCCLUSION
# ============================================================
x = np.arange(len(occlusion_categories))
bar_width = 0.36

bars_ap = ax2.bar(
    x - bar_width / 2, occlusion_ap, bar_width,
    color=BLUE, edgecolor="none", zorder=3
)
bars_recall = ax2.bar(
    x + bar_width / 2, occlusion_recall, bar_width,
    color=ORANGE, edgecolor="none", zorder=3
)

for bars_group in [bars_ap, bars_recall]:
    for bar in bars_group:
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.8,
            f"{height:.1f}",
            ha="center", va="bottom", fontsize=30
        )

ax2.set_xticks(x)
ax2.set_xticklabels(occlusion_categories)
ax2.set_ylim(0, 65)
ax2.set_yticks(np.arange(0, 61, 10))
ax2.set_ylabel("Performance (%)", labelpad=16)
ax2.set_title("(b) Performance by occlusion", pad=22)
ax2.grid(axis="y", linestyle="--", linewidth=1.3, color=GRID, zorder=0)
ax2.set_axisbelow(True)

# ============================================================
# 6. PANEL (c): PERFORMANCE BY TRUNCATION
# ============================================================
x2 = np.arange(len(truncation_categories))

bars_ap2 = ax3.bar(
    x2 - bar_width / 2, truncation_ap, bar_width,
    color=BLUE, edgecolor="none", zorder=3
)
bars_recall2 = ax3.bar(
    x2 + bar_width / 2, truncation_recall, bar_width,
    color=ORANGE, edgecolor="none", zorder=3
)

for bars_group in [bars_ap2, bars_recall2]:
    for bar in bars_group:
        height = bar.get_height()
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.8,
            f"{height:.1f}",
            ha="center", va="bottom", fontsize=30
        )

ax3.set_xticks(x2)
ax3.set_xticklabels(truncation_categories)
ax3.set_ylim(0, 65)
ax3.set_yticks(np.arange(0, 61, 10))
ax3.set_ylabel("Performance (%)", labelpad=16)
ax3.set_title("(c) Performance by truncation", pad=22)
ax3.grid(axis="y", linestyle="--", linewidth=1.3, color=GRID, zorder=0)
ax3.set_axisbelow(True)

# ============================================================
# 7. COMMON FORMATTING — ALL 4 SPINES VISIBLE
# ============================================================
for ax in [ax1, ax2, ax3]:
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("black")
        s.set_linewidth(2.0)
    ax.tick_params(axis="x", length=0, pad=14)
    ax.tick_params(axis="y", length=10, width=2.4, pad=10)

# ============================================================
# 8. SHARED LEGEND BELOW THE FIGURE — WITH VISIBLE FRAME BOX
# ============================================================
legend_handles = [
    Patch(facecolor=BLUE, edgecolor="black", linewidth=1.4, label="AP@0.5"),
    Patch(facecolor=ORANGE, edgecolor="black", linewidth=1.4, label="Recall@0.25"),
]
legend = fig.legend(
    handles=legend_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.02),
    ncol=2,
    frameon=True, fancybox=False, shadow=False,
    edgecolor="black", facecolor="white", framealpha=1.0,
    fontsize=38, columnspacing=3.0, handletextpad=1.0, handlelength=2.6,
    borderaxespad=0.0, borderpad=1.0,
)
legend.get_frame().set_linewidth(2.0)

# ============================================================
# 9. ADJUST SPACING
# ============================================================
fig.subplots_adjust(
    left=0.10,
    right=0.99,
    bottom=0.14,
    top=0.88,
    wspace=0.32
)

# ============================================================
# 10. SAVE AS SVG
# ============================================================

OUT_SVG = HERE / "fig10_visibility_stratified_yolo11s.svg"
fig.savefig(OUT_SVG, bbox_inches="tight", transparent=False)
fig.savefig(OUT_SVG.with_suffix(".png"), dpi=100, bbox_inches="tight", transparent=False)
plt.close(fig)
print("Saved", OUT_SVG)
