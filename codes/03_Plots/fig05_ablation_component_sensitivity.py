from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
XLSX = HERE.parent / "02_Excel" / "fig05_ablation_component_sensitivity.xlsx"
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MultipleLocator

# ==============================================================================
# 1. MATPLOTLIB CONFIGURATION (IDENTICAL to Graphs 1-4 final)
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

data = columns("Ablation")
ablation_ids = data["ablation_ids"]
a_map_mean = data["a_map_mean"]
a_map_std = data["a_map_std"]
a_ece_mean = data["a_ece_mean"]
a_ece_std = data["a_ece_std"]
data = columns("Components")
K_vals = data["K_vals"]
nll_full_mean = data["nll_full_mean"]
nll_full_std = data["nll_full_std"]
nll_diag_mean = data["nll_diag_mean"]
nll_diag_std = data["nll_diag_std"]
map_full_mean = data["map_full_mean"]
map_full_std = data["map_full_std"]
map_diag_mean = data["map_diag_mean"]
map_diag_std = data["map_diag_std"]
data = columns("Visibility")
vis_variants = data["vis_variants"]
c_overall_map_mean = data["c_overall_map_mean"]
c_overall_map_std = data["c_overall_map_std"]
c_trunc_ap50_mean = data["c_trunc_ap50_mean"]
c_trunc_ap50_std = data["c_trunc_ap50_std"]
k_pos = np.arange(len(K_vals))
book.close()
# 3. PLOTTING ROUTINE (enlarged for doubled fonts)
# ==============================================================================
fig = plt.figure(figsize=(40.0, 14.0))   # was 15.6 × 4.95
outer_gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.05, 1.10], wspace=0.30)

# ------------------------------------------------------------------------------
# Panel (a): Stacked Shared-X Ablation Progression
# ------------------------------------------------------------------------------
left_gs = gridspec.GridSpecFromSubplotSpec(
    2, 1, subplot_spec=outer_gs[0], hspace=0.10
)
ax_a_top = fig.add_subplot(left_gs[0])
ax_a_bot = fig.add_subplot(left_gs[1], sharex=ax_a_top)

x_a = np.arange(len(ablation_ids))
bar_colors_a = [
    "#95A5A6", "#85929E",
    "#5DADE2", "#3498DB",
    "#58D68D", "#2E86C1",
    "#F5B041", "#1F4E79",
]

bars_a = ax_a_top.bar(
    x_a, a_map_mean, width=0.62, yerr=a_map_std, capsize=4.0,
    color=bar_colors_a, edgecolor="#1B2631", linewidth=1.4,
    error_kw=dict(ecolor="#222222", lw=1.7, capthick=1.7), zorder=3,
)
bars_a[-1].set_edgecolor("black")
bars_a[-1].set_linewidth(2.0)

for idx, (val, err) in enumerate(zip(a_map_mean, a_map_std)):
    ax_a_top.text(
        x_a[idx], val + err + 0.14, f"{val:.1f}",
        ha="center", va="bottom", fontsize=28,
        fontweight="bold" if idx == 7 else "normal",
        color="#1F4E79" if idx == 7 else "#222222",
    )

for sep in [1.5, 3.5, 5.5]:
    ax_a_top.axvline(sep, color="#BDC3C7", linestyle=":", linewidth=2.0, zorder=1)
    ax_a_bot.axvline(sep, color="#BDC3C7", linestyle=":", linewidth=2.0, zorder=1)

ax_a_top.set_ylim(19.5, 25.4)
ax_a_top.yaxis.set_major_locator(MultipleLocator(1.5))
ax_a_top.set_ylabel(r"$\mathrm{mAP}_{50\text{--}95}$ (%) $\uparrow$")
ax_a_top.set_title("(a) Progressive Ablation", pad=20)
ax_a_top.yaxis.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)
for s in ax_a_top.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
plt.setp(ax_a_top.get_xticklabels(), visible=False)
ax_a_top.tick_params(axis="x", length=0)
ax_a_top.tick_params(axis="y", length=10, width=2.4, pad=10)

ax_a_bot.errorbar(
    x_a, a_ece_mean, yerr=a_ece_std,
    color="#1F4E79", marker="o", markersize=13.0, linewidth=3.4,
    capsize=4.5, elinewidth=1.9, zorder=4, label="ECE (%)"
)
ax_a_bot.fill_between(x_a, 0, a_ece_mean, color="#1F4E79", alpha=0.09, zorder=2)

for idx, (val, err) in enumerate(zip(a_ece_mean, a_ece_std)):
    ax_a_bot.text(
        x_a[idx], val + err + 0.45, f"{val:.1f}%",
        ha="center", va="bottom", fontsize=28,
        fontweight="bold" if idx >= 6 else "normal",
        color="#1F4E79" if idx == 7 else "#222222",
    )

ax_a_bot.set_xticks(x_a)
ax_a_bot.set_xticklabels(ablation_ids, fontweight="bold")
ax_a_bot.set_ylim(0, 12.6)
ax_a_bot.yaxis.set_major_locator(MultipleLocator(3))
ax_a_bot.set_ylabel(r"ECE (%) $\downarrow$")
ax_a_bot.set_xlabel("Ablation Configuration", labelpad=16)
ax_a_bot.yaxis.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)
for s in ax_a_bot.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax_a_bot.tick_params(axis="x", length=0, pad=14)
ax_a_bot.tick_params(axis="y", length=10, width=2.4, pad=10)

# Regime annotations at top of Panel (a)
ax_a_top.text(0.5, 25.05, "Det.",  ha="center", fontsize=26, color="#566573")
ax_a_top.text(2.5, 25.05, "1-Comp", ha="center", fontsize=26, color="#2E86C1")
ax_a_top.text(4.5, 25.05, "6-Comp", ha="center", fontsize=26, color="#1F4E79")
ax_a_top.text(6.5, 25.05, "Calib.", ha="center", fontsize=26, color="#B7950B")

# ------------------------------------------------------------------------------
# Panel (b): Gaussian Component Sensitivity
# ------------------------------------------------------------------------------
ax_b = fig.add_subplot(outer_gs[1])
ax_b_twin = ax_b.twinx()

l1 = ax_b.errorbar(
    k_pos, nll_full_mean, yerr=nll_full_std,
    color="#1F4E79", marker="o", linestyle="-", linewidth=3.6,
    markersize=14.5, capsize=5.0, elinewidth=2.0, zorder=4,
    label=r"Full Cov. — NLL ($\downarrow$)",
)
l2 = ax_b.errorbar(
    k_pos, nll_diag_mean, yerr=nll_diag_std,
    color="#5DADE2", marker="s", linestyle="--", linewidth=3.0,
    markersize=13.0, capsize=4.5, elinewidth=1.9, zorder=3,
    label=r"Diag. Cov. — NLL ($\downarrow$)",
)
l3 = ax_b_twin.errorbar(
    k_pos, map_full_mean, yerr=map_full_std,
    color="#C0392B", marker="^", linestyle="-", linewidth=3.2,
    markersize=14.0, capsize=4.5, elinewidth=1.9, zorder=4,
    label=r"Full Cov. — $\mathrm{mAP}_{50\text{--}95}$ ($\uparrow$)",
)
l4 = ax_b_twin.errorbar(
    k_pos, map_diag_mean, yerr=map_diag_std,
    color="#E67E22", marker="v", linestyle=":", linewidth=3.0,
    markersize=13.0, capsize=4.0, elinewidth=1.8, zorder=3,
    label=r"Diag. Cov. — $\mathrm{mAP}_{50\text{--}95}$ ($\uparrow$)",
)

ax_b.set_xticks(k_pos)
ax_b.set_xticklabels([f"K = {k}" for k in K_vals], fontweight="bold")
ax_b.set_xlabel("Number of Gaussian Mixture Components ($K$)", labelpad=16)
ax_b.set_ylabel(r"Gaussian Mixture NLL ($\downarrow$)", color="#1F4E79")
ax_b_twin.set_ylabel(r"$\mathrm{mAP}_{50\text{--}95}$ (%) ($\uparrow$)", color="#C0392B")

ax_b.set_ylim(-6.2, -3.5)
ax_b.yaxis.set_major_locator(MultipleLocator(0.5))
ax_b_twin.set_ylim(20.6, 25.0)
ax_b_twin.yaxis.set_major_locator(MultipleLocator(1.0))

ax_b.tick_params(axis="y", colors="#1F4E79", length=10, width=2.4, pad=10)
ax_b_twin.tick_params(axis="y", colors="#C0392B", length=10, width=2.4, pad=10)
ax_b.set_title("(b) Component & Covariance Sensitivity", pad=20)
ax_b.grid(True, linestyle="--", linewidth=1.3, alpha=0.38, zorder=0)

# ALL 4 SPINES visible on both ax_b and ax_b_twin
for s in ax_b.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
for s in ax_b_twin.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax_b.tick_params(axis="x", length=0, pad=16)

lines_b  = [l1, l2, l3, l4]
labels_b = [ln.get_label() for ln in lines_b]
leg_b = ax_b.legend(
    lines_b, labels_b, loc="lower left",
    frameon=True, fancybox=False, shadow=False,
    framealpha=1.0, edgecolor="black", facecolor="white",
    fontsize=27, borderpad=0.9, labelspacing=0.5,
)
leg_b.get_frame().set_linewidth(1.8)

# ------------------------------------------------------------------------------
# Panel (c): Boundary Descriptor & Visibility Formulation Ablation
# ------------------------------------------------------------------------------
ax_c = fig.add_subplot(outer_gs[2])

x_c = np.arange(len(vis_variants))
w_c = 0.36

b_ov = ax_c.bar(
    x_c - w_c / 2, c_overall_map_mean, width=w_c, yerr=c_overall_map_std,
    capsize=4.0, color="#5DADE2", edgecolor="#1B4F72", linewidth=1.4,
    error_kw=dict(ecolor="#222222", lw=1.7, capthick=1.7), zorder=3,
    label=r"Overall $\mathrm{mAP}_{50\text{--}95}$ (%)",
)
b_tr = ax_c.bar(
    x_c + w_c / 2, c_trunc_ap50_mean, width=w_c, yerr=c_trunc_ap50_std,
    capsize=4.0, color="#1F4E79", edgecolor="black", linewidth=1.6,
    hatch="//", error_kw=dict(ecolor="#222222", lw=1.7, capthick=1.7), zorder=3,
    label=r"Truncated $\mathrm{AP}_{50}$ (%)",
)

for b_pair in (b_ov[-1], b_tr[-1]):
    b_pair.set_linewidth(2.2)
    b_pair.set_edgecolor("black")

for i in range(len(vis_variants)):
    ax_c.text(
        x_c[i] - w_c / 2, c_overall_map_mean[i] + c_overall_map_std[i] + 0.35,
        f"{c_overall_map_mean[i]:.1f}", ha="center", va="bottom",
        fontsize=27, fontweight="bold" if i == 4 else "normal", color="#1B4F72"
    )
    ax_c.text(
        x_c[i] + w_c / 2, c_trunc_ap50_mean[i] + c_trunc_ap50_std[i] + 0.35,
        f"{c_trunc_ap50_mean[i]:.1f}", ha="center", va="bottom",
        fontsize=27, fontweight="bold" if i == 4 else "normal", color="#1F4E79"
    )

ax_c.annotate(
    r"$+3.9\%$ from $\mathbf{d}_i$",
    xy=(x_c[4] + w_c / 2, 28.5),
    xytext=(x_c[2] + 0.35, 30.8),
    arrowprops=dict(arrowstyle="->", color="#1F4E79", lw=2.0),
    fontsize=29, fontweight="bold", color="#1F4E79", ha="center"
)

ax_c.set_xticks(x_c)
ax_c.set_xticklabels(vis_variants, fontsize=30)
ax_c.set_ylim(16, 33.5)
ax_c.yaxis.set_major_locator(MultipleLocator(4))
ax_c.set_ylabel(r"Detection & Localization Score (%) $\uparrow$")
ax_c.set_xlabel("Visibility & Boundary Formulation", labelpad=16)
ax_c.set_title(r"(c) Factorization & Boundary Descriptor", pad=20)
ax_c.yaxis.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)
for s in ax_c.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax_c.tick_params(axis="x", length=0, pad=14)
ax_c.tick_params(axis="y", length=10, width=2.4, pad=10)
leg_c = ax_c.legend(
    loc="upper left",
    frameon=True, fancybox=False, shadow=False,
    framealpha=1.0, edgecolor="black", facecolor="white",
    fontsize=27, borderpad=0.9, labelspacing=0.5,
)
leg_c.get_frame().set_linewidth(1.8)

plt.subplots_adjust(left=0.045, right=0.985, top=0.88, bottom=0.14)

# ==============================================================================
# 4. SAVE AS SVG
# ==============================================================================

OUT_SVG = HERE / "fig05_ablation_component_sensitivity.svg"
fig.savefig(OUT_SVG, bbox_inches="tight", transparent=False)
fig.savefig(OUT_SVG.with_suffix(".png"), dpi=100, bbox_inches="tight", transparent=False)
plt.close(fig)
print("Saved", OUT_SVG)
