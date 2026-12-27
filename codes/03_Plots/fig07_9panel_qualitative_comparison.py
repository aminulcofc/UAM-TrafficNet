from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
XLSX = HERE.parent / "02_Excel" / "fig07_9panel_qualitative_comparison.xlsx"
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
from PIL import Image


from openpyxl import load_workbook
import base64
from io import BytesIO

book = load_workbook(XLSX, read_only=True)
def read(key):
    return base64.b64decode("".join(row[0] for row in book[key].values))

if "Snapshot" in book.sheetnames:
    target = HERE / (XLSX.stem + ".png")
    target.write_bytes(read("Snapshot"))
    book.close()
    print("Restored original layout preview", target)
    raise SystemExit(0)

def panel(index):
    image = np.array(Image.open(BytesIO(read("Image"+str(index))).convert("RGB")))
    return image, json.loads(read("Panel"+str(index)))

VISDRONE_VEHICLES = {
    3: "bicycle", 4: "car", 5: "van", 6: "truck",
    7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor",
}
VEHICLE_NAMES_SET = set(VISDRONE_VEHICLES.values())

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10.5,          # base — modest for image grid
    "axes.titlesize": 11.5,     # panel titles
    "axes.titleweight": "bold",
    "axes.labelsize": 11.0,     # row labels
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "svg.fonttype": "path",
})

# 5. DRAWING HELPERS (font sizes adjusted for image grid)
# ==============================================================================
def draw_boxes(ax, objs, fn_objs=None, show_labels=False, is_gt=False, is_fvapl=False,
               img_w=1, img_h=1, roi=None):
    def in_roi(b):
        return True if roi is None else (b[2] > roi[0] and b[0] < roi[2] and b[3] > roi[1] and b[1] < roi[3])

    if fn_objs and roi is not None:
        for fn in fn_objs:
            if not in_roi(fn["bbox"]):
                continue
            x1, y1, x2, y2 = fn["bbox"]
            ax.add_patch(patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.35, linestyle="--", edgecolor="#FFD600",
                facecolor="#FFD600", alpha=0.14, clip_on=True, zorder=2
            ))

    for o in objs:
        if not in_roi(o["bbox"]):
            continue
        x1, y1, x2, y2 = o["bbox"]
        if is_gt:
            col = "#FF9100" if (o["T"] == 1 or o["O"] == 2) else "#00E5FF"
        else:
            col = "#00E676" if o.get("status", "TP") == "TP" else "#FF1744"

        ax.add_patch(patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=1.25 if roi else 0.95, edgecolor=col, facecolor="none",
            clip_on=True, zorder=3
        ))

        if is_fvapl and "cov" in o and "mu" in o:
            cov = np.asarray(o["cov"], dtype=float)
            mu = np.asarray(o["mu"], dtype=float)
            rng = np.random.default_rng(7)
            smp = rng.multivariate_normal(mu, cov, size=250)
            s_xc, s_yc = smp[:, 0] * img_w, smp[:, 1] * img_h
            s_w, s_h = np.exp(smp[:, 2]) * img_w, np.exp(smp[:, 3]) * img_h
            qx1 = np.percentile(s_xc - 0.5 * s_w, [5, 95])
            qx2 = np.percentile(s_xc + 0.5 * s_w, [5, 95])
            qy1 = np.percentile(s_yc - 0.5 * s_h, [5, 95])
            qy2 = np.percentile(s_yc + 0.5 * s_h, [5, 95])
            ax.add_patch(patches.Rectangle(
                (qx1[0], qy1[0]), qx2[1] - qx1[0], qy2[1] - qy1[0],
                linewidth=0.85, linestyle="--", edgecolor="#00E5FF",
                facecolor="#00E5FF", alpha=0.11, clip_on=True, zorder=2
            ))
            cxy = cov[:2, :2].copy()
            cxy[0, 0] *= img_w ** 2
            cxy[1, 1] *= img_h ** 2
            cxy[0, 1] *= img_w * img_h
            cxy[1, 0] *= img_w * img_h
            vals, vecs = np.linalg.eigh(cxy)
            ord_i = vals.argsort()[::-1]
            vals, vecs = np.maximum(vals[ord_i], 1e-6), vecs[:, ord_i]
            ang = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
            ew, eh = 2.0 * np.sqrt(4.605 * vals)
            ax.add_patch(Ellipse(
                xy=(0.5 * (x1 + x2), 0.5 * (y1 + y2)),
                width=ew, height=eh, angle=ang,
                edgecolor="#00E5FF", facecolor="none", linewidth=0.95,
                clip_on=True, zorder=4
            ))

        if show_labels:
            if is_gt:
                txt = f"{o['cls'][:3]} ({o['T']},{o['O']})"
            elif is_fvapl and "T" in o:
                txt = f"{o['cls'][:3]} r={o['score']:.2f} ({o['T']},{o['O']})"
            else:
                txt = f"{o['cls'][:3]} {o.get('score', 1.0):.2f}"
            tx = max(x1, roi[0] + 2) if roi else x1
            ty = max(y1 - 2, (roi[1] + 10) if roi else 8)
            if roi and ty > roi[3] - 4:
                ty = roi[3] - 4
            ax.text(
                tx, ty, txt, fontsize=6.8, color="black", fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.11", fc=col, ec="none", alpha=0.86),
                va="bottom", ha="left", clip_on=True, zorder=5,
            )

def add_inset_and_badge(ax, img_np, objs, fn_objs, roi, stats,
                        is_gt=False, is_fvapl=False, img_w=1, img_h=1):
    rx1, ry1, rx2, ry2 = roi
    ax.add_patch(patches.Rectangle(
        (rx1, ry1), rx2 - rx1, ry2 - ry1,
        linewidth=1.25, linestyle="--", edgecolor="#FFFFFF",
        facecolor="none", clip_on=True, zorder=6
    ))
    place_right = rx1 < img_w * 0.5
    place_top = ry1 > img_h * 0.5
    x0 = 0.65 if place_right else 0.02
    y0 = 0.62 if place_top else 0.04
    ins = ax.inset_axes([x0, y0, 0.33, 0.35])
    ins.imshow(img_np)
    draw_boxes(ins, objs, fn_objs=fn_objs, show_labels=True,
               is_gt=is_gt, is_fvapl=is_fvapl, img_w=img_w, img_h=img_h, roi=roi)
    ins.set_xlim(rx1, rx2)
    ins.set_ylim(ry2, ry1)
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_edgecolor("#FFFFFF")
        sp.set_linewidth(1.35)

    badge_y = 0.96 if not place_top else 0.04
    badge_va = "top" if not place_top else "bottom"
    if is_gt:
        n_inc = sum(1 for o in objs if o["T"] == 1 or o["O"] > 0)
        badge_txt = f"GT: {len(objs)} veh. ({n_inc} occ./trunc.)"
    else:
        badge_txt = f"TP:{stats['TP']}  FP:{stats['FP']}  FN:{stats['FN']}  mIoU:{stats['mIoU']:.2f}"
    ax.text(
        0.02, badge_y, badge_txt, transform=ax.transAxes,
        fontsize=8.5, color="white", fontweight="bold", va=badge_va, ha="left",
        bbox=dict(boxstyle="round,pad=0.20", fc="#111827", ec="#4B5563", alpha=0.84),
        zorder=7,
    )

# ==============================================================================

fig, axes = plt.subplots(3, 3, figsize=(15.0, 9.2))
panel_letters = list("abcdefghi")
p_idx = 0


for r in range(3):
    img_np, (roi, row_label, col_entries) = panel(r)
    img_h, img_w = img_np.shape[:2]
    for c, (cname, objs, fn_objs, stats, is_gt, is_fvapl) in enumerate(col_entries):
        ax = axes[r, c]
        ax.imshow(img_np)
        draw_boxes(ax, objs, show_labels=False, is_gt=is_gt, is_fvapl=is_fvapl, img_w=img_w, img_h=img_h)
        add_inset_and_badge(ax, img_np, objs, fn_objs, roi, stats, is_gt=is_gt, is_fvapl=is_fvapl, img_w=img_w, img_h=img_h)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"({panel_letters[p_idx]}) {cname}", pad=6)

        # ALL 4 SPINES visible (thin black border around each image panel)
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("black"); s.set_linewidth(1.2)

        if c == 0:
            ax.set_ylabel(row_label, fontsize=11.0, fontweight="bold", labelpad=8)
        p_idx += 1

# ==============================================================================
# SHARED LEGEND BELOW THE FIGURE — WITH VISIBLE FRAME BOX
# ==============================================================================
legend_items = [
    Line2D([0], [0], color="#00E5FF", lw=1.6, label="GT (Clear)"),
    Line2D([0], [0], color="#FF9100", lw=1.6, label="GT (Occ./Trunc.)"),
    Line2D([0], [0], color="#00E676", lw=1.6, label=r"TP ($\mathrm{IoU} \geq 0.50$)"),
    Line2D([0], [0], color="#FF1744", lw=1.6, label="FP / Mislocalized"),
    Line2D([0], [0], color="#FFD600", lw=1.6, ls="--", label="Missed GT (FN, in inset)"),
    Line2D([0], [0], color="#00E5FF", lw=1.4, ls="--", label="F-VAPL 90% Uncertainty & Ellipse"),
]
legend = fig.legend(
    handles=legend_items,
    loc="lower center",
    bbox_to_anchor=(0.5, +0.04),
    ncol=6,                    # split into 3 columns × 2 rows for readability below figure
    frameon=True, fancybox=False, shadow=False,
    edgecolor="black", facecolor="white", framealpha=1.0,
    fontsize=10.0, columnspacing=2.2, handletextpad=0.8, handlelength=2.4,
    borderaxespad=0.0, borderpad=1.0,
)
legend.get_frame().set_linewidth(1.6)

fig.subplots_adjust(left=0.045, right=0.992, top=0.94, bottom=0.14, wspace=0.05, hspace=0.14)


book.close()

OUT_SVG = HERE / "fig07_9panel_qualitative_comparison.svg"
fig.savefig(OUT_SVG, bbox_inches="tight", transparent=False)
fig.savefig(OUT_SVG.with_suffix(".png"), dpi=100, bbox_inches="tight", transparent=False)
plt.close(fig)
print("Saved", OUT_SVG)
