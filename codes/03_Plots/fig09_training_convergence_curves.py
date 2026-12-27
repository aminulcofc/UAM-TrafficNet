from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
XLSX = HERE.parent / "02_Excel" / "fig09_training_convergence_curves.xlsx"
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ==============================================================================
# 1. MATPLOTLIB CONFIGURATION (IDENTICAL to Graphs 1-6 final)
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
    "legend.fontsize": 25,      # slightly smaller — these legends have long entries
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

data = columns("Training")
epochs, cos_lr = data["epochs"], data["cos_lr"]
stats = {k[:-5]: (data[k], data[k[:-5]+"_std"]) for k in data if k.endswith("_mean")}
best_ep, stop_ep = [int(v[0]) for v in columns("Selection").values()]
book.close()
sl = slice(0, int(stop_ep))
def plot_band(ax, x, mean, std, color, label, ls="-", lw=2.8, zorder=3):
    ax.plot(x, mean, color=color, linestyle=ls, linewidth=lw, label=label, zorder=zorder)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.20, zorder=zorder - 1)

# ==============================================================================
# 3. PLOTTING ROUTINE (enlarged for doubled fonts)
# ==============================================================================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(38.0, 12.5))

# --- Panel (a): Detection, Visibility & Total Loss ---
ax1.axvspan(1, 5, color="#FDEBD0", alpha=0.65, zorder=0, label="5-Epoch Warmup")
plot_band(ax1, epochs[sl], stats["L_tot"][0][sl], stats["L_tot"][1][sl],
          color="#1F4E79", label=r"Total Objective ($\mathcal{L}_{\mathrm{total}}$)", lw=3.2, zorder=5)
plot_band(ax1, epochs[sl], stats["L_det"][0][sl], stats["L_det"][1][sl],
          color="#2E86C1", label=r"Detection Loss ($\mathcal{L}_{\mathrm{det}}$)", ls="--", lw=2.6)
plot_band(ax1, epochs[sl], stats["L_vis"][0][sl], stats["L_vis"][1][sl],
          color="#117A65", label=r"Visibility Loss ($\mathcal{L}_{\mathrm{vis}}$)", ls="-.", lw=2.6)

ax1_lr = ax1.twinx()
ax1_lr.plot(epochs[sl], cos_lr[sl], color="#7F8C8D", linestyle=":", linewidth=2.0, alpha=0.85)
ax1_lr.set_ylim(0, 1.18)
ax1_lr.set_yticks([0.0, 0.5, 1.0])
ax1_lr.set_ylabel("Normalized LR Multiplier", color="#7F8C8D", fontsize=38)
ax1_lr.tick_params(axis="y", colors="#7F8C8D", labelsize=32, length=10, width=2.4, pad=10)

max_y1 = np.max(stats["L_tot"][0][sl] + stats["L_tot"][1][sl])
ax1.set_xlim(1, stop_ep + 8)
ax1.set_ylim(0, np.ceil(max_y1 * 1.08))
ax1.xaxis.set_major_locator(MultipleLocator(30))
ax1.yaxis.set_major_locator(MultipleLocator(1.0))
ax1.set_xlabel("Training Epoch")
ax1.set_ylabel(r"Training Loss ($\downarrow$)")
ax1.set_title("(a) Detection, Visibility & Total Loss", pad=22)
ax1.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)

# All 4 spines visible on BOTH ax1 and ax1_lr
for s in ax1.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
for s in ax1_lr.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)

ax1.tick_params(axis="x", length=0, pad=16)
ax1.tick_params(axis="y", length=10, width=2.4, pad=10)
leg1 = ax1.legend(
    loc="upper right",
    frameon=True, fancybox=False, shadow=False,
    framealpha=1.0, edgecolor="black", facecolor="white",
    fontsize=30, borderpad=0.9, labelspacing=0.5,
)
leg1.get_frame().set_linewidth(1.8)

# --- Panel (b): Probabilistic NLL Loss Convergence ---
ax2.axvspan(1, 5, color="#FDEBD0", alpha=0.65, zorder=0, label="5-Epoch Warmup")
ax2.axhline(0.0, color="#566573", linestyle="--", linewidth=2.0, zorder=1)
plot_band(ax2, epochs[sl], stats["L_mix"][0][sl], stats["L_mix"][1][sl],
          color="#1F4E79", label=r"Mixture NLL ($\mathcal{L}_{\mathrm{mix}}$)", lw=3.2, zorder=4)
plot_band(ax2, epochs[sl], stats["L_cond"][0][sl], stats["L_cond"][1][sl],
          color="#D35400", label=r"Conditional NLL ($\mathcal{L}_{\mathrm{cond}}$)", ls="--", lw=2.8, zorder=4)

ax2.set_xlim(1, stop_ep + 8)
ax2.set_ylim(-7.0, 3.0)
ax2.xaxis.set_major_locator(MultipleLocator(30))
ax2.yaxis.set_major_locator(MultipleLocator(1.5))
ax2.set_xlabel("Training Epoch")
ax2.set_ylabel(r"Probabilistic NLL Loss ($\downarrow$)")
ax2.set_title("(b) Localization Loss Convergence", pad=22)
ax2.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)
for s in ax2.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax2.tick_params(axis="x", length=0, pad=16)
ax2.tick_params(axis="y", length=10, width=2.4, pad=10)
leg2 = ax2.legend(
    loc="upper right",
    frameon=True, fancybox=False, shadow=False,
    framealpha=1.0, edgecolor="black", facecolor="white",
    fontsize=30, borderpad=0.9, labelspacing=0.5,
)
leg2.get_frame().set_linewidth(1.8)

# --- Panel (c): Dev-Set Convergence ---
ax3.axvspan(best_ep, stop_ep, color="#EAECEE", alpha=0.65, zorder=0,
            label="Patience Window (40 ep.)")
plot_band(ax3, epochs[sl], stats["val_yolo"][0][sl], stats["val_yolo"][1][sl],
          color="#7F8C8D", label=r"YOLO11s Baseline ($\mathrm{val}_{\mathrm{dev}}$)", ls="--", lw=2.6)
plot_band(ax3, epochs[sl], stats["val_fvapl"][0][sl], stats["val_fvapl"][1][sl],
          color="#1F4E79", label=r"F-VAPL (Ours, $\mathrm{val}_{\mathrm{dev}}$)", ls="-", lw=3.2, zorder=5)

best_val = stats["val_fvapl"][0][best_ep - 1]
ax3.scatter([best_ep], [best_val], color="#C0392B", s=280, zorder=6,
            edgecolor="white", linewidth=1.8,
            label=f"Best Model (Ep. {best_ep}: {best_val:.1f}%)")
ax3.axvline(stop_ep, color="#C0392B", linestyle=":", linewidth=2.2, zorder=2)
ax3.text(stop_ep - 3, 14.5, f"Early Stop\n(Ep. {stop_ep})", ha="right", va="center",
         fontsize=28, color="#C0392B", fontweight="bold",
         bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="black", lw=1.4, alpha=0.92))

ax3.set_xlim(1, stop_ep + 10)
ax3.set_ylim(1.0, 27.0)
ax3.xaxis.set_major_locator(MultipleLocator(30))
ax3.yaxis.set_major_locator(MultipleLocator(4.0))
ax3.set_xlabel("Training Epoch")
ax3.set_ylabel(r"Validation $\mathrm{mAP}_{50\text{--}95}$ (%) $\uparrow$")
ax3.set_title(r"(c) Dev-Set Convergence", pad=22)
ax3.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)
for s in ax3.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax3.tick_params(axis="x", length=0, pad=16)
ax3.tick_params(axis="y", length=10, width=2.4, pad=10)
leg3 = ax3.legend(
    loc="lower right",
    frameon=True, fancybox=False, shadow=False,
    framealpha=1.0, edgecolor="black", facecolor="white",
    fontsize=28, borderpad=0.9, labelspacing=0.5,
)
leg3.get_frame().set_linewidth(1.8)

plt.tight_layout(w_pad=1.0)

# ==============================================================================
# 4. SAVE AS SVG
# ==============================================================================

OUT_SVG = HERE / "fig09_training_convergence_curves.svg"
fig.savefig(OUT_SVG, bbox_inches="tight", transparent=False)
fig.savefig(OUT_SVG.with_suffix(".png"), dpi=100, bbox_inches="tight", transparent=False)
plt.close(fig)
print("Saved", OUT_SVG)
