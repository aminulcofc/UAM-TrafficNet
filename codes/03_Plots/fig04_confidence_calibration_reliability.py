from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
XLSX = HERE.parent / "02_Excel" / "fig04_confidence_calibration_reliability.xlsx"
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ==============================================================================
# 1. MATPLOTLIB CONFIGURATION (IDENTICAL to Graphs 1-3 final)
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

data = columns("res_a0")
res_a0 = (data["confidence"], data["accuracy"], data["CI95_half_width"], data["ECE_percent"][0], data["Brier"][0])
data = columns("res_a5")
res_a5 = (data["confidence"], data["accuracy"], data["CI95_half_width"], data["ECE_percent"][0], data["Brier"][0])
data = columns("res_a6")
res_a6 = (data["confidence"], data["accuracy"], data["CI95_half_width"], data["ECE_percent"][0], data["Brier"][0])
data = columns("res_a7")
res_a7 = (data["confidence"], data["accuracy"], data["CI95_half_width"], data["ECE_percent"][0], data["Brier"][0])
data = columns("A6_visible")
A6_visible = (data["confidence"], data["accuracy"], data["CI95_half_width"], data["ECE_percent"][0], data["Brier"][0])
data = columns("A6_incomplete")
A6_incomplete = (data["confidence"], data["accuracy"], data["CI95_half_width"], data["ECE_percent"][0], data["Brier"][0])
data = columns("A7_visible")
A7_visible = (data["confidence"], data["accuracy"], data["CI95_half_width"], data["ECE_percent"][0], data["Brier"][0])
data = columns("A7_incomplete")
A7_incomplete = (data["confidence"], data["accuracy"], data["CI95_half_width"], data["ECE_percent"][0], data["Brier"][0])
mean_ece = columns("mean_ece")
regimes = mean_ece.pop("regime")
std_ece = columns("std_ece")
regimes = std_ece.pop("regime")
book.close()
# 4. PLOTTING ROUTINE (enlarged for doubled fonts)
# ==============================================================================
fig, (ax1, ax2, ax3) = plt.subplots(
    1, 3,
    figsize=(37.0, 12.0),        # was 15.4 × 4.7
    gridspec_kw={"width_ratios": [1.08, 1.05, 1.15]}
)

# --- Panel (a): Overall 15-Bin Equal-Frequency Reliability Diagram ---
diag = np.linspace(0.0, 1.0, 100)
ax1.plot(diag, diag, color="black", linestyle="--", linewidth=2.4,
         label="Perfect Calibration ($y=x$)", zorder=2)

ax1.fill_between(
    res_a0[0], res_a0[1], res_a0[0],
    color="#E74C3C", alpha=0.11,
    label="A0 Overconfidence Gap", zorder=1
)

curve_configs = [
    ("A0",          res_a0, "#7F8C8D", "s", "--"),
    ("A5",  res_a5, "#E67E22", "^", "-."),
    ("A6",  res_a6, "#2E86C1", "D", ":"),
    ("A7",  res_a7, "#1F4E79", "o", "-"),
]

for name, (bx, by, bse, ece, brier), col, mk, ls in curve_configs:
    is_ours = "A7" in name
    ax1.errorbar(
        bx, by, yerr=bse,
        color=col, marker=mk, linestyle=ls,
        linewidth=3.6 if is_ours else 2.4,
        markersize=13.0 if is_ours else 10.5,
        capsize=4.0, elinewidth=1.7, alpha=0.95,
        zorder=5 if is_ours else 3,
        label=f"{name} (ECE={ece:.1f}%, Brier={brier:.3f})",
    )

ax1.plot(res_a7[0], np.full_like(res_a7[0], 0.015), "|", color="#1F4E79",
         markersize=14, alpha=0.7, zorder=4)

ax1.set_xlim(0.0, 1.0)
ax1.set_ylim(0.0, 1.0)
ax1.xaxis.set_major_locator(MultipleLocator(0.2))
ax1.yaxis.set_major_locator(MultipleLocator(0.2))
ax1.set_xlabel("Reliability Score")
ax1.set_ylabel(r"Empirical Accuracy ($\mathrm{IoU} \geq 0.50$)")
ax1.set_title("(a) Overall Reliability", pad=22)
ax1.grid(True, linestyle="--", linewidth=1.3, alpha=0.38, zorder=0)
for s in ax1.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax1.tick_params(axis="x", length=0, pad=16)
ax1.tick_params(axis="y", length=10, width=2.4, pad=10)
leg1 = ax1.legend(
    loc="upper left",
    frameon=True, fancybox=False, shadow=False,
    framealpha=1.0, edgecolor="black", facecolor="white",
    fontsize=30, borderpad=0.9, labelspacing=0.5,
)
leg1.get_frame().set_linewidth(1.8)

# --- Panel (b): Stratified Reliability ---
ax2.plot(diag, diag, color="black", linestyle="--", linewidth=2.4, zorder=2)


strat_configs = [
    ("A6", A6_visible, "#5DADE2", "s", "--"),
    ("A6", A6_incomplete, "#E74C3C", "^", "--"),
    ("A7", A7_visible, "#1F4E79", "o", "-"),
    ("A7", A7_incomplete, "#117A65", "D", "-"),
]
for label_txt, (bx, by, bse, ece, _), col, mk, ls in strat_configs:
    is_ours = "A7" in label_txt
    ax2.errorbar(
        bx, by, yerr=bse,
        color=col, marker=mk, linestyle=ls,
        linewidth=3.4 if is_ours else 2.5,
        markersize=12.0 if is_ours else 10.5,
        capsize=3.8, elinewidth=1.7, alpha=0.94,
        zorder=4 if is_ours else 3,
        label=f"{label_txt} (ECE={ece:.1f}%)",
    )

ax2.annotate(
    "Global Temp. Scaling\nremains overconfident\non Occ./Trunc. targets",
    xy=(0.68, 0.52), xytext=(0.43, 0.18),
    arrowprops=dict(arrowstyle="->", color="#C0392B", lw=2.0),
    fontsize=29, color="#C0392B", fontweight="bold",
    ha="left", va="center",
)

ax2.set_xlim(0.0, 1.0)
ax2.set_ylim(0.0, 1.0)
ax2.xaxis.set_major_locator(MultipleLocator(0.2))
ax2.yaxis.set_major_locator(MultipleLocator(0.2))
ax2.set_xlabel("Reliability Score")
ax2.set_ylabel(r"Empirical Accuracy ($\mathrm{IoU} \geq 0.50$)")
ax2.set_title("(b) Visible vs. Incomplete", pad=22)
ax2.grid(True, linestyle="--", linewidth=1.3, alpha=0.38, zorder=0)
for s in ax2.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax2.tick_params(axis="x", length=0, pad=16)
ax2.tick_params(axis="y", length=10, width=2.4, pad=10)
leg2 = ax2.legend(
    loc="upper left",
    frameon=True, fancybox=False, shadow=False,
    framealpha=1.0, edgecolor="black", facecolor="white",
    fontsize=28, borderpad=0.9, labelspacing=0.5,
)
leg2.get_frame().set_linewidth(1.8)

# --- Panel (c): ECE (%) Across Visibility Regimes ---

bar_models = [
    ("A0",         "A0", "#7F8C8D", ""),
    ("A5", "A5", "#E67E22", "//"),
    ("A6", "A6", "#2E86C1", ".."),
    ("A7", "A7", "#1F4E79", ""),
]

x = np.arange(len(regimes))
bar_w = 0.78 / len(bar_models)
offsets = (np.arange(len(bar_models)) - (len(bar_models) - 1) / 2.0) * bar_w

for idx, (label_m, key, col, ht) in enumerate(bar_models):
    is_ours = (key == "A7")
    ax3.bar(
        x + offsets[idx], mean_ece[key],
        width=bar_w * 0.92, yerr=std_ece[key], capsize=4.0,
        color=col,
        edgecolor="black" if is_ours else "#2C3E50",
        linewidth=1.8 if is_ours else 1.1,
        hatch=ht,
        alpha=0.95 if is_ours else 0.88,
        error_kw=dict(ecolor="#222222", lw=1.7, capthick=1.7),
        zorder=3, label=label_m,
    )
    if is_ours:
        for g in range(len(regimes)):
            v = mean_ece[key][g]
            e = std_ece[key][g]
            ax3.text(
                x[g] + offsets[idx], v + e + 0.35, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=28,
                fontweight="bold", color="#1F4E79", zorder=5,
            )

ax3.set_xticks(x)
ax3.set_xticklabels(regimes)
ax3.set_ylim(0, 21.5)
ax3.yaxis.set_major_locator(MultipleLocator(4))
ax3.set_ylabel(r"ECE (%) ($\downarrow$)")
ax3.set_title("(c) Visibility-Stratified ECE", pad=22)
ax3.yaxis.grid(True, linestyle="--", linewidth=1.3, alpha=0.4, zorder=0)
for s in ax3.spines.values():
    s.set_visible(True); s.set_color("black"); s.set_linewidth(2.0)
ax3.tick_params(axis="x", length=0, pad=16)
ax3.tick_params(axis="y", length=10, width=2.4, pad=10)
leg3 = ax3.legend(
    loc="upper left",
    frameon=True, fancybox=False, shadow=False,
    framealpha=1.0, edgecolor="black", facecolor="white",
    fontsize=28, borderpad=0.9, labelspacing=0.5,
)
leg3.get_frame().set_linewidth(1.8)

plt.tight_layout(w_pad=0.5)

# ==============================================================================
# 5. SAVE AS SVG
# ==============================================================================

OUT_SVG = HERE / "fig04_confidence_calibration_reliability.svg"
fig.savefig(OUT_SVG, bbox_inches="tight", transparent=False)
fig.savefig(OUT_SVG.with_suffix(".png"), dpi=100, bbox_inches="tight", transparent=False)
plt.close(fig)
print("Saved", OUT_SVG)
