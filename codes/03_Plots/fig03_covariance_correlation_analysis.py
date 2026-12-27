from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
XLSX = HERE.parent / "02_Excel" / "fig03_covariance_correlation_analysis.xlsx"
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator

# ==============================================================================
# 1. MATPLOTLIB CONFIGURATION (IDENTICAL to Graphs 1 & 2 final)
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

data = columns("Spread")
state_titles = data["state_titles"]
state_short = data["state_short"]
sigma_xc_mean = data["sigma_xc_mean"]
sigma_xc_std = data["sigma_xc_std"]
sigma_yc_mean = data["sigma_yc_mean"]
sigma_yc_std = data["sigma_yc_std"]
sigma_lw_mean = data["sigma_lw_mean"]
sigma_lw_std = data["sigma_lw_std"]
sigma_lh_mean = data["sigma_lh_mean"]
sigma_lh_std = data["sigma_lh_std"]
abs_corr_states = []
for j in range(6):
    data = columns(f"State {j+1}")
    coord_labels = data.pop("coordinate")
    abs_corr_states.append(np.column_stack(list(data.values())))
book.close()
# 3. PLOTTING ROUTINE (enlarged to fit doubled fonts)
# ==============================================================================
fig = plt.figure(figsize=(40.0, 16.5))   # was 15.4 × 6.2
outer_gs = gridspec.GridSpec(1, 2, width_ratios=[1.58, 1.0], wspace=0.25)

# Left sub-grid: 2x3 heatmaps + dedicated colorbar column
left_gs = gridspec.GridSpecFromSubplotSpec(
    2, 4,
    subplot_spec=outer_gs[0],
    width_ratios=[1, 1, 1, 0.07],
    hspace=0.32,
    wspace=0.16,
)

# Custom clean academic blue-navy colormap
cmap = LinearSegmentedColormap.from_list(
    "fvapl_blues", ["#F7FBFF", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"]
)
cmap.set_bad(color="#EAECEE")

im_handle = None
for idx in range(6):
    r, c = divmod(idx, 3)
    ax_hm = fig.add_subplot(left_gs[r, c])

    mat = abs_corr_states[idx].copy()
    masked_mat = np.ma.masked_where(np.eye(4, dtype=bool), mat)

    im_handle = ax_hm.imshow(
        masked_mat, cmap=cmap, vmin=0.0, vmax=0.70, aspect="equal",
    )

    # White grid lines between cells
    ax_hm.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax_hm.grid(which="minor", color="white", linestyle="-", linewidth=2.4)
    ax_hm.tick_params(which="minor", bottom=False, left=False)

    # Cell annotations (scaled to match doubled fonts)
    for i in range(4):
        for j in range(4):
            if i == j:
                ax_hm.text(j, i, "1.00", ha="center", va="center",
                           fontsize=26, color="#7F8C8D", style="italic")
            else:
                val = mat[i, j]
                txt_color = "white" if val >= 0.42 else "#1B2631"
                weight = "bold" if val >= 0.45 else "normal"
                ax_hm.text(j, i, f"{val:.2f}", ha="center", va="center",
                           fontsize=27, color=txt_color, fontweight=weight)

    ax_hm.set_xticks(range(4))
    ax_hm.set_yticks(range(4))
    ax_hm.set_xticklabels(coord_labels)
    ax_hm.set_yticklabels(coord_labels)
    ax_hm.set_title(state_titles[idx], fontsize=36, pad=14)

    # ALL 4 SPINES visible (heatmap border)
    for s in ax_hm.spines.values():
        s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
    ax_hm.tick_params(axis="x", length=0, pad=6)
    ax_hm.tick_params(axis="y", length=0, pad=6)

# Shared colorbar
cbar_ax = fig.add_subplot(left_gs[:, 3])
cbar = fig.colorbar(im_handle, cax=cbar_ax)
cbar.set_label(r"Mean Absolute Correlation $|\rho_{ab}|$",
               fontsize=42, labelpad=20)
cbar.ax.tick_params(labelsize=34, length=8, width=2.0)
# Visible frame for the colorbar
for s in cbar_ax.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)

# Overall title for Panel (a)
fig.text(
    0.30, 0.975,
    "(a) Visibility-Conditioned Off-Diagonal Coordinate Correlations Across Six States",
    ha="center", va="top", fontsize=46, fontweight="bold"
)

# Right sub-grid: 2 stacked bar charts
right_gs = gridspec.GridSpecFromSubplotSpec(
    2, 1, subplot_spec=outer_gs[1], hspace=0.40,
)

x = np.arange(len(state_short))
bar_w = 0.36

# --- Panel (b): Center Coordinate Uncertainties ---
ax_b = fig.add_subplot(right_gs[0])
ax_b.bar(
    x - bar_w / 2, sigma_xc_mean, width=bar_w, yerr=sigma_xc_std,
    capsize=5.5, color="#2E86C1", edgecolor="#1B4F72", linewidth=1.4,
    error_kw=dict(ecolor="#222222", lw=1.7, capthick=1.7), zorder=3,
    label=r"$\sigma(x_c / W)$",
)
ax_b.bar(
    x + bar_w / 2, sigma_yc_mean, width=bar_w, yerr=sigma_yc_std,
    capsize=5.5, color="#5DADE2", edgecolor="#1B4F72", linewidth=1.4,
    hatch="//", error_kw=dict(ecolor="#222222", lw=1.7, capthick=1.7), zorder=3,
    label=r"$\sigma(y_c / H)$",
)
ax_b.set_xticks(x)
ax_b.set_xticklabels(state_short)
ax_b.set_ylim(0, 0.065)
ax_b.yaxis.set_major_locator(MultipleLocator(0.015))
ax_b.set_ylabel(r"Normalized Center Std $\bar{\sigma}$")
ax_b.set_title("(b) Center Position Uncertainty by Visibility State", pad=18)
ax_b.yaxis.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)
for s in ax_b.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax_b.tick_params(axis="x", length=0, pad=12)
ax_b.tick_params(axis="y", length=10, width=2.4, pad=10)
ax_b.legend(loc="upper left", frameon=False, ncol=2, fontsize=36)

# --- Panel (c): Log-Scale Size Uncertainties ---
ax_c = fig.add_subplot(right_gs[1])
ax_c.bar(
    x - bar_w / 2, sigma_lw_mean, width=bar_w, yerr=sigma_lw_std,
    capsize=5.5, color="#1F4E79", edgecolor="black", linewidth=1.4,
    error_kw=dict(ecolor="#222222", lw=1.7, capthick=1.7), zorder=3,
    label=r"$\sigma(\ln(w / W))$",
)
ax_c.bar(
    x + bar_w / 2, sigma_lh_mean, width=bar_w, yerr=sigma_lh_std,
    capsize=5.5, color="#85929E", edgecolor="black", linewidth=1.4,
    hatch="..", error_kw=dict(ecolor="#222222", lw=1.7, capthick=1.7), zorder=3,
    label=r"$\sigma(\ln(h / H))$",
)
ax_c.set_xticks(x)
ax_c.set_xticklabels(state_short)
ax_c.set_xlabel("Joint Visibility State $(T_i, O_i)$", labelpad=16)
ax_c.set_ylim(0, 0.34)
ax_c.yaxis.set_major_locator(MultipleLocator(0.08))
ax_c.set_ylabel(r"Log-Size Std $\bar{\sigma}$")
ax_c.set_title("(c) Bounding-Box Scale Uncertainty by Visibility State", pad=18)
ax_c.yaxis.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)
for s in ax_c.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax_c.tick_params(axis="x", length=0, pad=12)
ax_c.tick_params(axis="y", length=10, width=2.4, pad=10)
ax_c.legend(loc="upper left", frameon=False, ncol=2, fontsize=36)

# ==============================================================================
# LEGEND BELOW THE FIGURE — WITH VISIBLE FRAME BOX
# NOTE: panels (b)/(c) each have their own legend (they share the same 2 labels
# but different colors per row). A single shared legend would be ambiguous,
# so we keep both panel legends INSIDE their panels but frame them.
# ==============================================================================
# Re-draw the two panel legends WITH a frame box
leg_b = ax_b.get_legend()
leg_b.get_frame().set_visible(True)
leg_b.get_frame().set_edgecolor("black")
leg_b.get_frame().set_linewidth(1.6)
leg_b.get_frame().set_facecolor("white")
leg_b.get_frame().set_alpha(1.0)

leg_c = ax_c.get_legend()
leg_c.get_frame().set_visible(True)
leg_c.get_frame().set_edgecolor("black")
leg_c.get_frame().set_linewidth(1.6)
leg_c.get_frame().set_facecolor("white")
leg_c.get_frame().set_alpha(1.0)

plt.subplots_adjust(left=0.045, right=0.985, top=0.87, bottom=0.09)

# ==============================================================================
# 4. SAVE AS SVG
# ==============================================================================

OUT_SVG = HERE / "fig03_covariance_correlation_analysis.svg"
fig.savefig(OUT_SVG, bbox_inches="tight", transparent=False)
fig.savefig(OUT_SVG.with_suffix(".png"), dpi=100, bbox_inches="tight", transparent=False)
plt.close(fig)
print("Saved", OUT_SVG)
