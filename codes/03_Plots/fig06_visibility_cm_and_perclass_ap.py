from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
XLSX = HERE.parent / "02_Excel" / "fig06_visibility_cm_and_perclass_ap.xlsx"
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator

# ==============================================================================
# 1. MATPLOTLIB CONFIGURATION (IDENTICAL to Graphs 1-5 final)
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

data = columns("Confusion")
vis_labels = data.pop("actual")
cm_counts = np.column_stack(list(data.values()))
cm_norm = cm_counts / cm_counts.sum(axis=1, keepdims=True) * 100
data = columns("Class AP")
classes_8 = data["classes_8"]
cls_yolo11s_mean = data["cls_yolo11s_mean"]
cls_yolo11s_std = data["cls_yolo11s_std"]
cls_fvapl_mean = data["cls_fvapl_mean"]
cls_fvapl_std = data["cls_fvapl_std"]
book.close()
# 3. PLOTTING ROUTINE (enlarged to fit doubled fonts + bottom legend)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(40.0, 16.0),       # was 14.4 × 5.1
    gridspec_kw={"width_ratios": [1.05, 1.15]}
)

# --- Panel (a): 6-State Visibility Confusion Matrix ---
cmap = LinearSegmentedColormap.from_list(
    "cm_blues", ["#F8F9F9", "#D4E6F1", "#7FB3D5", "#2980B9", "#154360"]
)
im = ax1.imshow(cm_norm, cmap=cmap, vmin=0.0, vmax=90.0, aspect="equal")

ax1.set_xticks(np.arange(-0.5, 6, 1), minor=True)
ax1.set_yticks(np.arange(-0.5, 6, 1), minor=True)
ax1.grid(which="minor", color="white", linestyle="-", linewidth=2.4)
ax1.tick_params(which="minor", bottom=False, left=False)

for i in range(6):
    for j in range(6):
        pct = cm_norm[i, j]
        cnt = cm_counts[i, j]
        txt_col = "white" if pct >= 48.0 else "#1B2631"
        fw = "bold" if i == j else "normal"
        ax1.text(
            j, i, f"{pct:.1f}%\n({cnt:,})",
            ha="center", va="center", fontsize=26,
            color=txt_col, fontweight=fw, linespacing=0.98
        )

ax1.set_xticks(range(6))
ax1.set_yticks(range(6))
ax1.set_xticklabels(vis_labels, rotation=22, ha="right")
ax1.set_yticklabels(vis_labels)
ax1.set_xlabel("Predicted Joint Visibility State", labelpad=16)
ax1.set_ylabel("Ground-Truth Joint Visibility State", labelpad=16)
ax1.set_title("(a) Factorized 6-State Visibility Confusion Matrix", pad=22)

# All 4 spines visible on the heatmap
for s in ax1.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax1.tick_params(axis="x", length=0, pad=12)
ax1.tick_params(axis="y", length=0, pad=12)

# Colorbar
cbar = fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.03)
cbar.set_label("Row-Normalized Recall (%)", fontsize=42, labelpad=22)
cbar.ax.tick_params(labelsize=34, length=8, width=2.0)
for s in cbar.ax.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)

# --- Panel (b): Per-Class AP@0.5 ---
x = np.arange(len(classes_8))
bar_w = 0.37

b1 = ax2.bar(
    x - bar_w / 2, cls_yolo11s_mean, width=bar_w, yerr=cls_yolo11s_std,
    capsize=4.0, color="#85929E", edgecolor="#2C3E50", linewidth=1.4,
    error_kw=dict(ecolor="#222222", lw=1.7, capthick=1.7), zorder=3,
    label="YOLO11s (Baseline)",
)
b2 = ax2.bar(
    x + bar_w / 2, cls_fvapl_mean, width=bar_w, yerr=cls_fvapl_std,
    capsize=4.0, color="#1F4E79", edgecolor="black", linewidth=1.8,
    error_kw=dict(ecolor="#222222", lw=1.7, capthick=1.7), zorder=3,
    label="F-VAPL (Ours)",
)

for i in range(len(classes_8)):
    gain = cls_fvapl_mean[i] - cls_yolo11s_mean[i]
    ax2.text(
        x[i] + bar_w / 2, cls_fvapl_mean[i] + cls_fvapl_std[i] + 0.9,
        f"{cls_fvapl_mean[i]:.1f}\n(+{gain:.1f})",
        ha="center", va="bottom", fontsize=27,
        fontweight="bold", color="#1F4E79", linespacing=0.95, zorder=5,
    )

# Mean reference lines
mean_base = cls_yolo11s_mean.mean()
mean_ours = cls_fvapl_mean.mean()
ax2.axhline(mean_base, color="#566573", linestyle="--", linewidth=2.0, zorder=2,
            label=f"Baseline Mean AP50 ({mean_base:.1f}%)")
ax2.axhline(mean_ours, color="#1F4E79", linestyle="-.", linewidth=2.2, zorder=2,
            label=f"F-VAPL Mean AP50 ({mean_ours:.1f}%)")

ax2.set_xticks(x)
ax2.set_xticklabels(classes_8, rotation=15, ha="right")
ax2.set_ylim(0, 92)
ax2.yaxis.set_major_locator(MultipleLocator(15))
ax2.set_ylabel(r"Per-Class $\mathrm{AP}_{50}$ (%) $\uparrow$")
ax2.set_xlabel("VisDrone2019-DET Vehicle Category", labelpad=16)
ax2.set_title(r"(b) Class-Wise $\mathrm{AP}_{50}$ Across Eight Vehicle Categories", pad=22)
ax2.yaxis.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)
for s in ax2.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax2.tick_params(axis="x", length=0, pad=14)
ax2.tick_params(axis="y", length=10, width=2.4, pad=10)

# ==============================================================================
# 4. LEGEND BELOW THE FIGURE — WITH VISIBLE FRAME BOX
# ==============================================================================
handles, labels = ax2.get_legend_handles_labels()
legend = fig.legend(
    handles, labels,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.020),
    ncol=len(handles),
    frameon=True, fancybox=False, shadow=False,
    edgecolor="black", facecolor="white", framealpha=1.0,
    columnspacing=1.0, handletextpad=1.0, handlelength=2.6,
    borderaxespad=0.0, borderpad=1.0,
)
legend.get_frame().set_linewidth(2.0)

plt.tight_layout(rect=[0.0, 0.08, 1.0, 1.0])

# ==============================================================================
# 5. SAVE AS SVG
# ==============================================================================

OUT_SVG = HERE / "fig06_visibility_cm_and_perclass_ap.svg"
fig.savefig(OUT_SVG, bbox_inches="tight", transparent=False)
fig.savefig(OUT_SVG.with_suffix(".png"), dpi=100, bbox_inches="tight", transparent=False)
plt.close(fig)
print("Saved", OUT_SVG)
