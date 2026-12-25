
from pathlib import Path
import csv
from collections import Counter

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.chart import BarChart, Reference
from openpyxl.utils import get_column_letter

ROOT = Path(r"D:\PhD_Urban_Traffic_Monitoring")

FOLDER = ROOT / "results" / "baseline" / "visibility_corrected"

METRICS_FILE = FOLDER / "corrected_visibility_metrics.csv"
GT_FILE = FOLDER / "ground_truth_visibility.csv"

OUTPUT = FOLDER / "UAM_TrafficNet_Corrected_Visibility_Analysis.xlsx"

# --------------------------------------------------
# READ CSV FILES
# --------------------------------------------------

with open(METRICS_FILE, encoding="utf-8-sig", newline="") as f:
    metrics = list(csv.DictReader(f))

with open(GT_FILE, encoding="utf-8-sig", newline="") as f:
    annotations = list(csv.DictReader(f))

print("Metrics records:", len(metrics))
print("Ground-truth records:", len(annotations))

# --------------------------------------------------
# CREATE WORKBOOK
# --------------------------------------------------

wb = Workbook()

ws = wb.active
ws.title = "All Metrics"

headers = list(metrics[0].keys())
ws.append(headers)

for row in metrics:
    ws.append([
        float(row[h]) if h in {
            "Ground_truth",
            "Evaluated_detections",
            "AP50",
            "Precision_at_0.25",
            "Recall_at_0.25",
            "F1_at_0.25"
        } and row[h] not in ("", "nan")
        else row[h]
        for h in headers
    ])

# --------------------------------------------------
# FORMAT WORKSHEETS
# --------------------------------------------------

def format_sheet(sheet):

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions

    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(
            "solid", fgColor="24476B"
        )
        cell.alignment = Alignment(horizontal="center")

    for column in sheet.columns:

        letter = get_column_letter(column[0].column)

        width = min(
            max(len(str(c.value or "")) for c in column) + 3,
            32
        )

        sheet.column_dimensions[letter].width = width


format_sheet(ws)

# --------------------------------------------------
# SEPARATE OCCLUSION AND TRUNCATION SHEETS
# --------------------------------------------------

for attribute in ["occlusion", "truncation"]:

    sheet = wb.create_sheet(attribute.title())

    subset = [
        row for row in metrics
        if row["Attribute"] == attribute
    ]

    sheet.append(headers)

    for row in subset:
        sheet.append([
            float(row[h]) if h in {
                "Ground_truth",
                "Evaluated_detections",
                "AP50",
                "Precision_at_0.25",
                "Recall_at_0.25",
                "F1_at_0.25"
            } and row[h] not in ("", "nan")
            else row[h]
            for h in headers
        ])

    format_sheet(sheet)

# --------------------------------------------------
# GROUND-TRUTH SHEET
# --------------------------------------------------

gt_sheet = wb.create_sheet("Ground Truth")

gt_headers = list(annotations[0].keys())
gt_sheet.append(gt_headers)

for row in annotations:
    gt_sheet.append([
        int(row[h]) if h in ("Occlusion", "Truncation")
        else row[h]
        for h in gt_headers
    ])

format_sheet(gt_sheet)

# --------------------------------------------------
# DISTRIBUTION SHEET
# --------------------------------------------------

distribution = wb.create_sheet("Distributions")

distribution.append(["Occlusion condition", "Objects"])

occlusion_names = {
    0: "No occlusion",
    1: "Partial occlusion",
    2: "Heavy occlusion"
}

occlusion_counts = Counter(
    int(row["Occlusion"]) for row in annotations
)

for level, name in occlusion_names.items():
    distribution.append([
        name,
        occlusion_counts[level]
    ])

distribution.append([])
distribution.append(["Truncation condition", "Objects"])

truncation_names = {
    0: "Non-truncated",
    1: "Truncated"
}

truncation_counts = Counter(
    int(row["Truncation"]) for row in annotations
)

for level, name in truncation_names.items():
    distribution.append([
        name,
        truncation_counts[level]
    ])

format_sheet(distribution)

# --------------------------------------------------
# SUMMARY CHARTS
# --------------------------------------------------

def add_performance_chart(sheet, attribute, title):

    subset = [
        row for row in metrics
        if row["Attribute"] == attribute
        and row["Class"] == "Macro average"
    ]

    if not subset:
        return

    start = sheet.max_row + 3

    sheet.cell(start, 1, title)

    sheet.cell(start + 1, 1, "Condition")
    sheet.cell(start + 1, 2, "AP50")
    sheet.cell(start + 1, 3, "Precision")
    sheet.cell(start + 1, 4, "Recall")
    sheet.cell(start + 1, 5, "F1")

    for i, row in enumerate(subset, start + 2):

        sheet.cell(i, 1, row["Condition"])

        for col, key in enumerate([
            "AP50",
            "Precision_at_0.25",
            "Recall_at_0.25",
            "F1_at_0.25"
        ], 2):

            value = row[key]
            sheet.cell(
                i, col,
                float(value) if value not in ("", "nan") else None
            )

    chart = BarChart()
    chart.type = "col"
    chart.style = 10
    chart.title = title
    chart.y_axis.title = "Score"
    chart.x_axis.title = "Visibility condition"
    chart.y_axis.scaling.min = 0
    chart.y_axis.scaling.max = 1

    data = Reference(
        sheet,
        min_col=2,
        max_col=5,
        min_row=start + 1,
        max_row=start + 1 + len(subset)
    )

    categories = Reference(
        sheet,
        min_col=1,
        min_row=start + 2,
        max_row=start + 1 + len(subset)
    )

    chart.add_data(data, titles_from_data=True)
    chart.set_categories(categories)
    chart.height = 8
    chart.width = 16

    sheet.add_chart(
        chart,
        f"G{start + 1}"
    )


summary = wb.create_sheet("Performance Charts")

add_performance_chart(
    summary,
    "occlusion",
    "Performance under Occlusion"
)

add_performance_chart(
    summary,
    "truncation",
    "Performance under Truncation"
)

format_sheet(summary)

# --------------------------------------------------
# SAVE
# --------------------------------------------------

wb.save(OUTPUT)

print("\n" + "=" * 60)
print("VISIBILITY REPORT GENERATED SUCCESSFULLY")
print("=" * 60)

print("Workbook:", OUTPUT)
print("Ground-truth objects:", len(annotations))
print("Metrics records:", len(metrics))

print("\nNo model inference was performed.")
print("No model weights were modified.")
