from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
XLSX = HERE.parent / "02_Excel" / "fig08_failure_case_uncertainty_strip.xlsx"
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
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.0,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "svg.fonttype": "path",
})

fig, axes = plt.subplots(2, 2, figsize=(15.0, 13.5))
axes = axes.flatten()

for idx in range(4):
    img_np, (target_gt, roi, title, y_pred, y_iou, f_pred, f_iou, is_preview) = panel(idx)
    ax = axes[idx]

    img_h, img_w = img_np.shape[:2]
    rx1, ry1, rx2, ry2 = roi

    ax.imshow(img_np)

    # 1) GT target
    gx1, gy1, gx2, gy2 = target_gt["bbox"]
    ax.add_patch(patches.Rectangle(
        (gx1, gy1), gx2 - gx1, gy2 - gy1,
        linewidth=1.8, linestyle="--", edgecolor="#FFD600",
        facecolor="none", clip_on=True, zorder=3
    ))


    if y_pred is not None:
        yx1, yy1, yx2, yy2 = y_pred["bbox"]
        ax.add_patch(patches.Rectangle(
            (yx1, yy1), yx2 - yx1, yy2 - yy1,
            linewidth=1.7, edgecolor="#FF1744", facecolor="none",
            clip_on=True, zorder=4
        ))
        yolo_str = f"YOLO11s: conf={y_pred['score']:.2f} | IoU={y_iou:.2f}"
    else:
        yolo_str = "YOLO11s: Missed (FN)"


    if f_pred is not None:
        fx1, fy1, fx2, fy2 = f_pred["bbox"]
        ax.add_patch(patches.Rectangle(
            (fx1, fy1), fx2 - fx1, fy2 - fy1,
            linewidth=1.75, edgecolor="#00E5FF", facecolor="none",
            clip_on=True, zorder=5
        ))
        if "cov" in f_pred and "mu" in f_pred:
            cov = np.asarray(f_pred["cov"], dtype=float)
            mu = np.asarray(f_pred["mu"], dtype=float)
            rng = np.random.default_rng(7)
            smp = rng.multivariate_normal(mu, cov, size=300)
            s_xc, s_yc = smp[:, 0] * img_w, smp[:, 1] * img_h
            s_w, s_h = np.exp(smp[:, 2]) * img_w, np.exp(smp[:, 3]) * img_h
            qx1 = np.percentile(s_xc - 0.5 * s_w, [5, 95])
            qx2 = np.percentile(s_xc + 0.5 * s_w, [5, 95])
            qy1 = np.percentile(s_yc - 0.5 * s_h, [5, 95])
            qy2 = np.percentile(s_yc + 0.5 * s_h, [5, 95])
            ax.add_patch(patches.Rectangle(
                (qx1[0], qy1[0]), qx2[1] - qx1[0], qy2[1] - qy1[0],
                linewidth=1.2, linestyle="--", edgecolor="#00E5FF",
                facecolor="#00E5FF", alpha=0.14, clip_on=True, zorder=2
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
                xy=(0.5 * (fx1 + fx2), 0.5 * (fy1 + fy2)),
                width=ew, height=eh, angle=ang,
                edgecolor="#00E5FF", facecolor="none", linewidth=1.3,
                clip_on=True, zorder=6
            ))
        fvapl_str = f"F-VAPL: r={f_pred['score']:.2f} | IoU={f_iou:.2f} | ({f_pred.get('T',target_gt['T'])},{f_pred.get('O',target_gt['O'])})"
    else:
        fvapl_str = "F-VAPL: Missed (FN)"

    # Diagnostic badge
    badge = f"GT: {target_gt['cls']} ({target_gt['T']},{target_gt['O']})\n{yolo_str}\n{fvapl_str}"
    ax.text(
        0.03, 0.97, badge, transform=ax.transAxes,
        fontsize=8.5, color="white", fontweight="bold", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="#111827", ec="#4B5563", alpha=0.86),
        linespacing=1.15, zorder=8
    )

    ax.set_xlim(rx1, rx2)
    ax.set_ylim(ry2, ry1)
    ax.set_xticks([])
    ax.set_yticks([])
    suffix = " [Preview]" if is_preview else ""
    ax.set_title(f"{title}{suffix}", pad=8)

    # ALL 4 SPINES visible (thin black border around each zoom panel)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("black"); s.set_linewidth(1.2)

# ==============================================================================
# SHARED LEGEND BELOW THE FIGURE — WITH VISIBLE FRAME BOX
# ==============================================================================
legend_items = [
    Line2D([0], [0], color="#FFD600", lw=1.8, ls="--", label="Ground Truth Target"),
    Line2D([0], [0], color="#FF1744", lw=1.8, label="YOLO11s (Deterministic)"),
    Line2D([0], [0], color="#00E5FF", lw=1.8, label="F-VAPL Mean Prediction"),
    Line2D([0], [0], color="#00E5FF", lw=1.3, ls="--", label="F-VAPL 90% Uncertainty Envelope & Ellipse"),
]
legend = fig.legend(
    handles=legend_items,
    loc="lower center",
    bbox_to_anchor=(0.5, +0.07),
    ncol=4,                    # 2 columns × 2 rows below figure for readability
    frameon=True, fancybox=False, shadow=False,
    edgecolor="black", facecolor="white", framealpha=1.0,
    fontsize=10.5, columnspacing=2.2, handletextpad=0.8, handlelength=2.4,
    borderaxespad=0.0, borderpad=1.0,
)
legend.get_frame().set_linewidth(1.6)

fig.subplots_adjust(left=0.03, right=0.97, top=0.94, bottom=0.10, wspace=0.06, hspace=-0.05)


book.close()

OUT_SVG = HERE / "fig08_failure_case_uncertainty_strip.svg"
fig.savefig(OUT_SVG, bbox_inches="tight", transparent=False)
fig.savefig(OUT_SVG.with_suffix(".png"), dpi=100, bbox_inches="tight", transparent=False)
plt.close(fig)
print("Saved", OUT_SVG)
